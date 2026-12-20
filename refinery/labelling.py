"""refinery/labelling.py: run a Qwen reader over documents in packs, and the development set's fixed splits.

  dev_halves(keys)    the development documents in a seeded order, cut in two: the first half makes choices and runs
                      the release gate's precision check, the second sets one accept threshold per core field (D14)
  review_set(keys)    the first REVIEW_DOCS of the first half: the documents the review reads in Stage 1 (D20)
  check_set(keys)     the next CHECK_DOCS of that half: the readers' error measured again on documents the
                      review's rules did not come from (D21)
  label(...)          one reader over documents, packed by readers.packs, up to WORKERS requests in flight. A pack
                      whose answer is cut off or skips documents is asked again in two halves (at most SPLIT_DEPTH
                      times); a document still without an answer is kept, every field unresolved, never dropped.

Every call goes through clients.QwenClient, so it is cached (a rerun costs nothing), charged to its stage's
sub-cap, and refused by the STOP file.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import clients, config, readers
from .docs import stream
from .kinds import kinds_text

REVIEW_DOCS, CHECK_DOCS, WORKERS, SPLIT_DEPTH = 150, 40, 8, 3
OUT_TOKENS = {1: 2_000, 8: 6_000, 25: 16_000}  # room for every field and quote of a full pack
BUILDING = config.RUNS / "session_a" / "runs" / "home" / "building.parquet"  # session A's copy home


def load_pool(pool: str, path: Path | None = None, keys: list[str] | None = None) -> list[readers.Doc]:
    """One building pool (development, embed_pool, kind_tests, training) as Docs, sorted by key, optionally only
    the given keys; only those rows are turned into Python objects."""
    t = pq.read_table(path or BUILDING, columns=["key", "pool", "text", "page_ends", "date"])
    t = t.filter(pc.equal(t["pool"], pool))
    if keys is not None:
        t = t.filter(pc.is_in(t["key"], value_set=pa.array(sorted(set(keys)))))
    t = t.sort_by("key")
    return [readers.Doc(key=r["key"], text=r["text"], page_ends=r["page_ends"], crawl_date=r["date"])
            for r in t.to_pylist()]


def dev_halves(keys: list[str]) -> tuple[list[str], list[str]]:
    order = stream(config.DRAW_SEED, "development_halves").sample(sorted(keys), len(keys))
    mid = len(order) // 2
    return order[:mid], order[mid:]


def review_set(keys: list[str]) -> list[str]:
    return dev_halves(keys)[0][:REVIEW_DOCS]


def check_set(keys: list[str]) -> list[str]:
    """The next CHECK_DOCS of the first half: documents the review's rules were not drawn from, so the readers'
    error under the written-out rules is measured on documents that did not shape them (D21)."""
    return dev_halves(keys)[0][REVIEW_DOCS:REVIEW_DOCS + CHECK_DOCS]


def pool_keys(pool: str, path: Path | None = None) -> list[str]:
    """The keys of one building pool, without reading any text."""
    t = pq.read_table(path or BUILDING, columns=["key", "pool"])
    return sorted(t.filter(pc.equal(t["pool"], pool))["key"].to_pylist())


def out_tokens(n_docs: int) -> int:
    return next(v for k, v in sorted(OUT_TOKENS.items()) if n_docs <= k)


@dataclass
class Spec:
    """What one reader is asked: its instructions, its one tool, the closing line of each message, and the parser
    that turns the tool's arguments into labels (readers.parse for the core fields)."""
    system: str
    tool: dict
    parse: Callable
    ask: str | None = None  # None: readers.message's own closing line
    head_tokens: int = readers.HEAD_TOKENS  # the view: 6,000 for the readers, 8,000 for the gold labellers
    thinking: bool = False

    @property
    def name(self) -> str:
        return self.tool["function"]["name"]


def core_spec(kinds: list[dict] | None = None, field_rules: dict[str, str] | None = None) -> Spec:
    """The core fields, plus each document's kind once the kinds are known."""
    names = [k["name"] for k in kinds] if kinds else None
    return Spec(readers.instructions(kinds_text(kinds) if kinds else None, field_rules), readers.tool_schema(names),
                lambda args, pack: readers.parse(args, pack, names))


def _ask(qwen: clients.QwenClient, model: str, pack: list[readers.Doc], role: str, run: str, spec: Spec):
    msgs = [{"role": "system", "content": spec.system},
            {"role": "user", "content": readers.message(pack, spec.ask, spec.head_tokens)}]
    r = qwen.chat(model, msgs, role=role, tools=[spec.tool], max_tokens=out_tokens(len(pack)), run=run,
                  thinking=spec.thinking)
    call = next((c for c in r.tool_calls if c["name"] == spec.name and isinstance(c["arguments"], dict)), None)
    return r, call


def _with_salvage(args: dict, call: dict | None, spec: Spec, n_docs: int) -> tuple[dict, int]:
    """The call's entries, plus any that readers.salvage cuts out of its raw text for ids the entries lack (D22)."""
    have = {e.get("id") for e in readers.entries(args) if isinstance(e, dict)}
    if not call or len(have) >= n_docs:
        return args, 0
    found = [e for e in readers.salvage(call.get("raw")) if e.get("id") not in have]
    found = list({e["id"]: e for e in reversed(found)}.values())[::-1]  # an id given twice: the first kept
    if not found:
        return args, 0
    extra = clients.coerce({"documents": found}, spec.tool["function"]["parameters"])["documents"]
    return {**args, "documents": [*(args.get("documents") or []), *extra]}, len(extra)


def _label_pack(qwen, model, pack, role, run, depth, log, spec: Spec) -> list[dict]:
    r, call = _ask(qwen, model, pack, role, run, spec)
    args, salvaged = _with_salvage(call["arguments"] if call else {}, call, spec, len(pack))
    labels, problems = spec.parse(args, pack)
    missing = {lab.key for lab in labels if all(v.reason == "no valid entry" for v in lab.values.values())}
    log.append({"docs": len(pack), "depth": depth, "ok": r.ok, "stop": r.stop_reason, "tool_call": call is not None,
                "repaired": bool(call and call.get("repaired")), "recovered": bool(call and call.get("recovered")),
                "salvaged": salvaged, "missing": len(missing), "problems": problems[:5],
                "cached": r.cached})
    all_missing = missing == {d.key for d in pack}
    # some skipped: ask for those again as one pack; none answered (cut off, no call): ask again in two halves.
    # A single document with no answer is not asked again: an identical request would only replay the cache.
    if missing and depth < SPLIT_DEPTH and (not all_missing or len(pack) > 1):
        again = [d for d in pack if d.key in missing]
        halves = [again] if not all_missing else [again[: len(again) // 2], again[len(again) // 2:]]
        redo = {}
        for h in halves:
            if not h:
                continue
            try:
                for row in _label_pack(qwen, model, h, role, run, depth + 1, log, spec):
                    redo[row["key"]] = row
            except clients.CacheMiss:
                # a cache-only replay cannot ask again for a pack it never asked; those documents keep what this
                # answer gave them (D22)
                log.append({"docs": len(h), "depth": depth + 1, "not_asked": "cache-only replay"})
        rows = [redo.get(lab.key) or readers.to_row(lab) for lab in labels]
    else:
        rows = [readers.to_row(lab) for lab in labels]
    for row in rows:
        row.setdefault("model", model.rsplit("/", 1)[-1])
        row.setdefault("pack", len(pack))
    return rows


def label(qwen: clients.QwenClient, model: str, docs: list[readers.Doc], *, role: str,
          max_docs: int = readers.PACK_DOCS, run: str = "", workers: int = WORKERS,
          kinds: list[dict] | None = None, spec: Spec | None = None) -> tuple[list[dict], list[dict]]:
    """Rows for every document, in the input order, and a log line per request (with every re-ask). The reader
    asks for the core fields (with each document's kind when `kinds` is given) unless a `spec` says otherwise.

    No size guard: labelling is API requests, which the plan runs on this PC so the keys never leave it; the local
    work per document is building a prompt and finding quotes."""
    spec = spec or core_spec(kinds)
    packs = readers.packs(docs, max_docs=max_docs, head_tokens=spec.head_tokens)
    logs: list[list[dict]] = [[] for _ in packs]
    with ThreadPoolExecutor(max(1, min(workers, len(packs)))) as ex:
        futs = [ex.submit(_label_pack, qwen, model, p, role, run, 0, logs[i], spec) for i, p in enumerate(packs)]
        by_key = {row["key"]: row for f in futs for row in f.result()}
    return [by_key[d.key] for d in docs], [x for lg in logs for x in lg]
