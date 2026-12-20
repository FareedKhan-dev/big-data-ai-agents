"""refinery/examdata.py: what Stage 3 reads from session C's results, from the shards that hold the exam documents
only, never the whole lake (17 GB).

Session C's pass stopped for the night and session C2 finished it (D59), so every reader below looks in both homes,
session C's first: a shard C2 read again replaces C's rows for the same document.

  exam_rows      each listed exam document's row from runs/pass/exam_texts (D47): its text, address and columns
  stored_values  our stored value of each field, whatever its status (D43's follow-up), decoded (D49); the reader's
                 overlay lake (the documents it read, voted again) replaces the pass's row for the same field
  tier_rows      the cheap tier's row of each document, D60's prelude files first
  tier_values    the tier's value of each core field: the span of the text it points at, the date and identifier as
                 the tier normalized them
  first_page     a document's first page, cut at the dataset's own page boundary
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import config, lake
from .matching import CORE_FIELDS

HOMES = [config.RUNS / "session_c" / "runs", config.RUNS / "session_c2" / "runs"]
C_HOME = HOMES[0]  # session C's own home
FIELD_COLUMNS = ["key", "field", "status", "value", "start", "end", "prob", "source"]
TREE = config.DATA / "finepdfs" / "tree.json"


def shard_of(key: str) -> str:
    return key.rsplit(":", 1)[0]


def _by_shard(keys) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for k in keys:
        out[shard_of(k)].add(k)
    return out


def lakes(homes: list[Path] | None = None) -> list[Path]:
    """The 10M lake in session C's home, then C2's, then C2's reader overlay: later roots win (stored_values)."""
    h = homes or HOMES
    return [h[0] / "lake" / "c", h[-1] / "lake" / "c", h[-1] / "lake" / "c_reader"]


def exam_rows(keys, root: Path | None = None, homes: list[Path] | None = None) -> dict[str, dict]:
    """Each listed exam document's row, read from the shards' files under runs/pass/exam_texts (either home)."""
    roots = [Path(root)] if root else [h / "pass" / "exam_texts" for h in (homes or HOMES)]
    out: dict[str, dict] = {}
    for shard, ks in sorted(_by_shard(keys).items()):
        for r in roots:
            p = r / f"{shard.replace('/', '_')}.parquet"
            if p.exists():
                out.update({x["key"]: x for x in pq.read_table(p).to_pylist() if x["key"] in ks})
                break
    return out


def stored_values(keys, roots: list[Path] | None = None, fields=CORE_FIELDS) -> dict[str, dict[str, dict]]:
    """key -> field -> the stored row (status, value, place, chance, source), from each root in turn: a later root
    replaces an earlier one's row for the same document and field (the reader's overlay after the pass)."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    want = set(fields) if fields is not None else None
    for root in roots if roots is not None else lakes():
        for shard, ks in sorted(_by_shard(keys).items()):
            p = lake.path_for(Path(root), "fields", shard)
            if not p.exists():
                continue
            for r in pq.read_table(p, columns=FIELD_COLUMNS).to_pylist():
                if r["key"] in ks and (want is None or r["field"] in want):
                    r["value"] = lake.decode_value(r["field"], r["value"])
                    out[r["key"]][r["field"]] = r
    return dict(out)


def lake_done(keys, roots: list[Path] | None = None) -> set[str]:
    """The documents whose shard the 10M lake finished (its documents table, written last), in either home."""
    done = set()
    for shard, ks in _by_shard(keys).items():
        if any(lake.path_for(Path(r), "documents", shard).exists() for r in (roots or lakes()[:2])):
            done |= ks
    return done


def _file_index() -> dict[str, int]:
    files = json.loads(TREE.read_text("utf-8"))
    files = files.get("files", files) if isinstance(files, dict) else files
    return {Path(f["path"] if isinstance(f, dict) else f).name.split(".")[0]: i for i, f in enumerate(files)}


def tier_rows(keys, homes: list[Path] | None = None) -> dict[str, dict]:
    """The cheap tier's row of each document: from the prelude's files first (D60: exam and outside shards only),
    then from the main tier file of the document's own data file (tier/NNN.parquet, NNN its place in the tree)."""
    homes = homes or HOMES
    want = set(keys)
    out: dict[str, dict] = {}
    for h in homes:
        for p in sorted((h / "pass" / "prelude_tier").glob("*.parquet")):
            out.update({r["key"]: r for r in pq.read_table(p).to_pylist() if r["key"] in want and r["key"] not in out})
    left = want - set(out)
    if not left:
        return out
    index = _file_index()
    by_file: dict[int, set[str]] = defaultdict(set)
    for k in left:
        i = index.get(k.split("/", 1)[0])
        if i is not None:
            by_file[i].add(k)
    for i, ks in sorted(by_file.items()):
        for h in homes:
            p = h / "pass" / "tier" / f"{i:03d}.parquet"
            if p.exists():
                t = pq.read_table(p)
                t = t.filter(pc.is_in(t["key"], value_set=pa.array(sorted(ks))))
                out.update({r["key"]: r for r in t.to_pylist() if r["key"] not in out})
                break
    return out


def tier_values(row: dict | None, text: str) -> dict[str, str | None]:
    """The tier's value of each core field: the span of the text it points at, the date and identifier as the tier
    normalized them, None where it found nothing."""
    out: dict[str, str | None] = {}
    for f in CORE_FIELDS:
        if not row:
            out[f] = None
        elif f in ("date", "identifier") and row.get(f):
            out[f] = row.get(f)
        else:
            a, b = row.get(f"{f}_start"), row.get(f"{f}_end")
            out[f] = " ".join(text[a:b].split()) if a is not None and b is not None and b > a else None
    return out


def value_of(row: dict | None):
    """The value a field's stored row gives, None for a field with no value (not found, not stated)."""
    if not row or row.get("status") in ("not_found", "not_stated"):
        return None
    return row.get("value")


def first_page(row: dict) -> str:
    text, ends = row.get("text") or "", row.get("page_ends") or []
    return text[:ends[0]] if ends else text[:5_000]
