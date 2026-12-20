"""refinery/tier200.py: the cheaper tier that runs on every one of the 206.9M documents (session C).

One small row per document:
  counts on the full text, by Arrow's regex kernels (RE2) over the whole batch: characters, pages, table lines,
  heading lines
  kind: the two likeliest kinds from the classifier (fastText on the VM), read from the document's head
  core fields: the kind's program run on the first HEAD and the last TAIL characters (head first, then tail),
  each value stored as character positions in the pinned text plus its normalized form

Positions are characters, never bytes (D9): Arrow's utf8_slice_codeunits cuts UTF-8 bytes and splits a
character such as "é" in half, so documents are sliced in Python by characters.
"""

from __future__ import annotations

from collections.abc import Callable

import pyarrow as pa
import pyarrow.compute as pc

from . import config, programs

HEAD, TAIL = 3_500, 800
TIER_PATTERN_MS = 2.0  # a pattern dearer than this per document of its kind is left out of the tier (D39)
TABLE_LINE = r"(?m)^[ \t]*\|[^\n]*\|"
HEADING_LINE = r"(?m)^#{1,6}[ \t]"

Classifier = Callable[[list[str]], list[tuple[str, float, str, float]]]  # heads -> (kind1, p1, kind2, p2)


def regions(n: int) -> list[tuple[int, int, str]]:
    """The character spans the programs read: the whole text when it is short, else its head and its tail."""
    if n <= HEAD + TAIL:
        return [(0, n, "head")]
    return [(0, HEAD, "head"), (n - TAIL, n, "tail")]


def core_only(p: dict) -> programs.Program | None:
    """The program cut to the core fields the tier stores and the patterns they use (D36): the same chooser, so each
    core field gets the value the whole program gives it, without the scans and chooser calls of the kind's own
    fields. None when the program fills no core field."""
    from .matching import CORE_FIELDS

    fields = {f: list(names) for f, names in p["fields"].items() if f in CORE_FIELDS and names}
    used = {n for names in fields.values() for n in names}
    if not fields:
        return None
    return programs.Program(**{**p, "fields": fields, "patterns": {n: x for n, x in p["patterns"].items() if n in used}})


def without(p: programs.Program, names: set[str]) -> programs.Program | None:
    """The program without the patterns `names` (D39): each field keeps its other patterns and a field left with
    none is dropped, with the same chooser, so a field that did not use them keeps its values. None when no field
    is left."""
    fields = {f: [n for n in ns if n not in names] for f, ns in p.fields.items()}
    fields = {f: ns for f, ns in fields.items() if ns}
    if not fields:
        return None
    used = {n for ns in fields.values() for n in ns}
    return programs.Program(kind=p.kind, patterns={n: x for n, x in p.patterns.items() if n in used}, fields=fields,
                            chooser=p.chooser, name=p.name, version=p.version)


def tier_programs(programs_art: dict, drop: dict[str, list[str]] | None = None) -> dict[str, programs.Program]:
    """Each kind's one program for the tier: of the programs loop 2 kept for it, the best mean F1 over the core
    fields its validation documents (the repairs pool) hold; a tie goes to the first kept. The tier runs it cut to
    those core fields (core_only), without the patterns `drop` names for its kind (slow_patterns, D39)."""
    from .matching import CORE_FIELDS

    out = {}
    for kind, r in programs_art.items():
        best, best_f1 = None, -1.0
        for p in r.get("programs", []):
            f1s = [v["f1"] for f, v in ((p.get("val") or {}).get("fields") or {}).items()
                   if f in CORE_FIELDS and v.get("found")]
            m = sum(f1s) / len(f1s) if f1s else 0.0
            if m > best_f1:
                best, best_f1 = p, m
        cut = core_only(best["program"]) if best is not None else None
        if cut is not None and drop and drop.get(kind):
            cut = without(cut, set(drop[kind]))
        if cut is not None:
            out[kind] = cut
    return out


def pattern_costs(compiled: dict[str, programs.Compiled], texts: list[str], kinds: list[str]) -> dict[str, dict]:
    """Each tier pattern's cost per document of its kind (D39): the time to find its hits in every region the tier
    reads, when the prefilter lets it run, as Compiled.run spends it (a tail is counted even where the head filled
    every field, so a cost is never under). Only a measure: it runs on the VM, whose speed the tier will have.
    {kind: {"documents": n, "ms": {pattern: milliseconds per document}}}."""
    import time

    out: dict[str, dict] = {}
    for text, kind in zip(texts, kinds):
        cp = compiled.get(kind)
        if cp is None:
            continue
        d = out.setdefault(kind, {"documents": 0, "ms": {n: 0.0 for n in cp.rx}})
        d["documents"] += 1
        for a, b, _ in regions(len(text)):
            view = text[a:b]
            raw, cmap = programs.encode_region(view)
            live = cp.could_match(raw)
            for n, rx in cp.rx.items():
                if live is None or n in live:
                    t0 = time.perf_counter()
                    programs.spans_of(rx, view, raw, cmap)
                    d["ms"][n] += time.perf_counter() - t0
    for d in out.values():
        d["ms"] = {n: round(1000 * s / d["documents"], 4) for n, s in d["ms"].items()}
    return out


def slow_patterns(costs: dict[str, dict], limit_ms: float = TIER_PATTERN_MS) -> dict[str, list[str]]:
    """The patterns pattern_costs found dearer than limit_ms per document of their kind (D39): the plan's first
    fallback for a slow tier is fewer patterns. One pattern then costs the tier at most about three times its whole
    budget per document (the gate's 1.2 ms per vCPU, about 0.7 ms in one process)."""
    return {k: sorted(n for n, ms in d["ms"].items() if ms > limit_ms) for k, d in costs.items()
            if any(ms > limit_ms for ms in d["ms"].values())}


def run_batch(table: pa.Table, keys: list[str], classify: Classifier,
              program_for: Callable[[str], programs.Compiled | None]) -> pa.Table:
    """The tier's rows for one batch (one shard). `program_for(kind)` gives that kind's compiled program."""
    return pa.Table.from_pylist(batch_rows(table, keys, classify, program_for))


def batch_rows(table: pa.Table, keys: list[str], classify: Classifier,
               program_for: Callable[[str], programs.Compiled | None]) -> list[dict]:
    """run_batch's rows as dicts (session C's pass flattens them to the lake's tier schema, refinery/passrun.py)."""
    config.size_guard(table.num_rows, "tier200")
    text = table["text"]
    n_chars = pc.utf8_length(text).to_pylist()  # code points, the same unit as Python's len
    n_pages = pc.fill_null(pc.list_value_length(table["page_ends"]), 0).to_pylist()
    n_tables = pc.count_substring_regex(text, TABLE_LINE).to_pylist()
    n_heads = pc.count_substring_regex(text, HEADING_LINE).to_pylist()
    texts = text.to_pylist()
    kinds = classify([t[:HEAD] for t in texts])
    rows = []
    for i, t in enumerate(texts):
        k1, p1, k2, p2 = kinds[i]
        row = {"key": keys[i], "chars": n_chars[i], "pages": n_pages[i], "table_lines": n_tables[i],
               "heading_lines": n_heads[i], "kind": k1, "kind_p": p1, "kind2": k2, "kind2_p": p2}
        cp = program_for(k1)
        fields: dict[str, dict] = {}
        if cp is not None:
            for a, b, where in regions(len(t)):
                if where == "tail" and all(f in fields for f in cp.program.fields):
                    break  # the head's values win, so a tail can change nothing once the head has them all (D36)
                res, _ = cp.run(t, region=(a, b))
                for f, x in res.items():
                    if x is not None and f not in fields:  # the head's value wins over the tail's
                        fields[f] = {"value": x.value, "start": x.start, "end": x.end, "region": where}
        row["fields"] = fields
        rows.append(row)
    return rows
