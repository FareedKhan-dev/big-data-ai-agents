"""refinery/lake.py: the stored tables (the plan, step 11), as Parquet with fixed schemas.

Three layers, after the data-lake "medallion" layout:

  bronze  the pinned dataset itself (config.DATASET at config.REVISION), never copied. Every position below is a
          character offset into one of its rows, so a document and each value's place can always be rebuilt.
  silver  each document's sections, its tables and their typed cells, and its ledger (characters by block kind,
          and every set-aside span with its reason), all stored as positions, never as copies of text.
  gold    each document's fields: the checked value with its place, its scores, the source that found it, and the
          versions of the program, model and schema behind it (lineage); unresolved values with their reason.

  documents  one row per document; straight_through when every core field is settled (accepted, or trusted absent)
  fields     one row per document and field (core and the kind's own)
  tables     one row per table: its block's span, its size and its header names
  cells      one row per table cell: position, row, column, parsed number and unit
  sections   one row per section: level, span and the end of its heading line
  ledger     one row per document and block kind: characters (they sum to the document's length)
  set_aside  one row per set-aside span (page numbers, repeated headers and footers) with its reason
  failures   the dead-letter queue: a document that failed a step, with its error and attempt
  tier       the 200M tier: one small row per document, core fields as positions plus normalized date and identifier

Each table is written one file per shard (lake/<table>/<file stem>/<row group>.parquet) through a temporary name
and a rename, documents last: a shard counts as done only when its documents file exists, so a killed task leaves
no half shard and a finished one is skipped on restart.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import split
from .matching import CORE_FIELDS

STATUSES = ("accepted", "unresolved", "not_found", "not_stated")
# a settled field needs no person: its value accepted, or its absence trusted (not_stated: no source gave a value and
# the release's absence rule holds for that field, refinery/calibrate.absences, D25); not_found is an absence the
# release does not trust
SETTLED = ("accepted", "not_stated")
COMPRESSION, LEVEL = "zstd", 6

_str, _i8, _i16, _i32, _f32, _f64 = pa.string(), pa.int8(), pa.int16(), pa.int32(), pa.float32(), pa.float64()
_dict = pa.dictionary(pa.int32(), pa.string())

# Counts that a long document can push past 32,767 (its sections, tables, a table's columns, a page) are 32-bit: a
# document in session B's trial had more than 32,767 of one of them, and its shard could not be written (D40).
SCHEMAS: dict[str, pa.Schema] = {
    "documents": pa.schema([
        ("key", _str), ("chars", _i32), ("pages", _i32), ("extractor", _dict), ("truncated", pa.bool_()),
        ("kind", _dict), ("kind_p", _f32), ("kind2", _dict), ("kind2_p", _f32),
        ("accepted", _i8), ("unresolved", _i8), ("straight_through", pa.bool_()), ("read_by", _dict),
        ("schema_version", _dict), ("pipeline_version", _dict)]),
    "fields": pa.schema([
        ("key", _str), ("field", _dict), ("kind_field", pa.bool_()), ("status", _dict), ("value", _str),
        ("start", _i32), ("end", _i32), ("page", _i32), ("where", _dict), ("source", _dict),
        ("sources", pa.list_(_str)), ("support", _f32), ("opposition", _f32), ("n_agree", _i16), ("n_values", _i16),
        ("prob", _f32), ("threshold", _f32), ("reason", _dict), ("masked", pa.list_(_str)),
        ("program_version", _dict), ("model_version", _dict)]),
    "tables": pa.schema([
        ("key", _str), ("table", _i32), ("start", _i32), ("end", _i32), ("n_rows", _i32), ("n_cols", _i32),
        ("header", pa.list_(_str))]),
    "cells": pa.schema([
        ("key", _str), ("table", _i32), ("row", _i32), ("col", _i32), ("start", _i32), ("end", _i32),
        ("value", _f64), ("unit", _dict)]),
    "sections": pa.schema([
        ("key", _str), ("section", _i32), ("level", _i8), ("start", _i32), ("end", _i32), ("heading_end", _i32)]),
    "ledger": pa.schema([("key", _str), ("block_kind", _dict), ("chars", _i32)]),
    "set_aside": pa.schema([("key", _str), ("start", _i32), ("end", _i32), ("reason", _dict), ("page", _i32)]),
    "failures": pa.schema([("key", _str), ("step", _dict), ("error", _str), ("attempt", _i8)]),
    "tier": pa.schema([
        ("key", _str), ("chars", _i32), ("pages", _i32), ("table_lines", _i32), ("heading_lines", _i32),
        ("kind", _dict), ("kind_p", _f32), ("kind2", _dict), ("kind2_p", _f32)]
        + [(f"{f}_{e}", _i32) for f in CORE_FIELDS for e in ("start", "end")]
        + [("date", _str), ("identifier", _str)]),
}
WRITE_ORDER = ("fields", "tables", "cells", "sections", "ledger", "set_aside", "failures", "tier", "documents")


def path_for(root: Path, table: str, shard: str) -> Path:
    stem, group = shard.split("/")
    return Path(root) / table / stem / f"{group}.parquet"


def write_table(root: Path, table: str, shard: str, rows: list[dict] | pa.Table) -> Path:
    """One table's rows for one shard, written atomically under the table's schema. The rows may come already as an
    Arrow table (the trial's workers build them, D41); its schema must then be the table's own."""
    if isinstance(rows, pa.Table):
        if not rows.schema.equals(SCHEMAS[table]):
            raise ValueError(f"table {table}: schema {rows.schema} is not the lake's {SCHEMAS[table]}")
        t = rows.combine_chunks()
    else:
        t = pa.Table.from_pylist(rows, schema=SCHEMAS[table])
    p = path_for(root, table, shard)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    pq.write_table(t, tmp, compression=COMPRESSION, compression_level=LEVEL)
    os.replace(tmp, p)
    return p


def write_shard(root: Path, shard: str, tables: dict[str, list[dict] | pa.Table]) -> list[Path]:
    """Every table of one shard, documents last (the done marker). Tables not given are written empty, so a done
    shard always has every file."""
    unknown = set(tables) - set(SCHEMAS)
    if unknown:
        raise ValueError(f"unknown tables {sorted(unknown)}")
    return [write_table(root, t, shard, tables.get(t, [])) for t in WRITE_ORDER]


def shard_done(root: Path, shard: str) -> bool:
    return path_for(root, "documents", shard).exists()


def read(root: Path, table: str, shard: str | None = None) -> pa.Table:
    if shard is not None:
        return pq.read_table(path_for(root, table, shard))
    files = sorted((Path(root) / table).glob("*/*.parquet"))
    return pa.concat_tables([pq.read_table(p) for p in files]) if files else SCHEMAS[table].empty_table()


def split_rows(key: str, sp: split.Split) -> dict[str, list[dict]]:
    """The silver rows of one document from its split: positions only, no copied text."""
    tables, cells, sections, ledger, aside = [], [], [], [], []
    for ti, t in enumerate(sp.tables):
        b = sp.blocks[t.block]
        tables.append({"key": key, "table": ti, "start": b.start, "end": b.end, "n_rows": t.n_rows,
                       "n_cols": t.n_cols, "header": list(t.header)})
        cells += [{"key": key, "table": ti, "row": c.row, "col": c.col, "start": c.start, "end": c.end,
                   "value": c.value, "unit": c.unit} for c in t.cells]
    heading_end = {b.start: b.end for b in sp.blocks if b.kind == "heading"}
    for si, s in enumerate(sp.sections):
        sections.append({"key": key, "section": si, "level": s.level, "start": s.start, "end": s.end,
                         "heading_end": heading_end.get(s.start, s.start) if s.level else s.start})
    for kind, n in sorted(sp.totals().items()):
        ledger.append({"key": key, "block_kind": kind, "chars": n})
    aside = [{"key": key, "start": b.start, "end": b.end, "reason": b.reason, "page": b.page}
             for b in sp.blocks if b.kind == "set_aside"]
    return {"tables": tables, "cells": cells, "sections": sections, "ledger": ledger, "set_aside": aside}


def decode_value(field: str, value):
    """A stored value as its field gives it (D49): field_row keeps authors' list of names as JSON text, so it comes
    back here as the list; every other value is returned as stored."""
    if field == "authors" and isinstance(value, str) and value.startswith("["):
        try:
            v = json.loads(value)
        except ValueError:
            return value
        return v if isinstance(v, list) else value
    return value


def field_row(key: str, field: str, status: str, *, value=None, start=None, end=None, page=None, where=None,
              source=None, vote: dict | None = None, prob=None, threshold=None, reason="", masked=(),
              kind_field: bool = False, program_version=None, model_version=None) -> dict:
    """One gold row. Authors are stored as a JSON list of names; every other value as text."""
    if status not in STATUSES:
        raise ValueError(f"status {status!r} is not one of {STATUSES}")
    v = vote or {}
    return {"key": key, "field": field, "kind_field": kind_field, "status": status,
            "value": json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value,
            "start": start, "end": end, "page": page, "where": where, "source": source or v.get("source"),
            "sources": v.get("sources", [source] if source else []), "support": v.get("support"),
            "opposition": v.get("opposition"), "n_agree": v.get("n_agree"), "n_values": v.get("n_values"),
            "prob": prob, "threshold": threshold, "reason": reason or None, "masked": list(masked),
            "program_version": program_version, "model_version": model_version}


def document_row(key: str, chars: int, pages: int, fields: list[dict], *, extractor=None, truncated=None,
                 kind=None, kind_p=None, kind2=None, kind2_p=None, read_by=None, schema_version=None,
                 pipeline_version=None) -> dict:
    core = [f for f in fields if not f["kind_field"]]
    accepted = sum(f["status"] == "accepted" for f in fields)
    return {"key": key, "chars": chars, "pages": pages, "extractor": extractor, "truncated": truncated,
            "kind": kind, "kind_p": kind_p, "kind2": kind2, "kind2_p": kind2_p, "accepted": accepted,
            "unresolved": sum(f["status"] == "unresolved" for f in fields),
            "straight_through": bool(core) and {f["field"] for f in core if f["status"] in SETTLED}
            == set(CORE_FIELDS),
            "read_by": read_by, "schema_version": schema_version, "pipeline_version": pipeline_version}


def tier_row(row: dict) -> dict:
    """One index row: counts, the two likeliest kinds and positions."""
    from .matching import norm_identifier
    from .toolbox import parse_date

    out = {k: row.get(k)
           for k in ("key", "chars", "pages", "table_lines", "heading_lines",
                     "kind", "kind_p", "kind2", "kind2_p")}
    fields = row.get("fields") or {}
    for f in CORE_FIELDS:
        # A value is kept as its place in the text, never as a copy
        x = fields.get(f) or {}
        out[f"{f}_start"] = x.get("start")
        out[f"{f}_end"] = x.get("end")
    out["date"] = (parse_date(str(fields["date"]["value"]))
                   if fields.get("date") else None)
    out["identifier"] = (norm_identifier(str(fields["identifier"]["value"]))
                         if fields.get("identifier") else None)
    return out


def check_shard(root: Path, shard: str) -> list[str]:
    """What must hold of a written shard: every table present, positions inside their document, accepted values
    with a place or a page, statuses known, every field and silver row belonging to a document, and each
    document's ledger summing to its length."""
    problems: list[str] = []
    if not shard_done(root, shard):
        return [f"{shard}: no documents file"]
    docs = read(root, "documents", shard).to_pylist()
    chars = {d["key"]: d["chars"] for d in docs}
    for t in WRITE_ORDER:
        if not path_for(root, t, shard).exists():
            problems.append(f"{shard}: no {t} file")
    if problems:
        return problems
    for t in ("fields", "tables", "cells", "sections", "set_aside"):
        for r in read(root, t, shard).to_pylist():
            n = chars.get(r["key"])
            if n is None:
                problems.append(f"{t}: {r['key']} has no documents row")
                continue
            s, e = r.get("start"), r.get("end")
            if s is not None and not (0 <= s <= e <= n):
                problems.append(f"{t}: {r['key']} span {s}..{e} outside 0..{n}")
            if t == "fields":
                if r["status"] not in STATUSES:
                    problems.append(f"fields: {r['key']} {r['field']} status {r['status']!r}")
                if r["status"] == "accepted" and s is None and r["page"] is None:
                    problems.append(f"fields: {r['key']} {r['field']} accepted with no place")
    sums: dict[str, int] = {}
    for r in read(root, "ledger", shard).to_pylist():
        sums[r["key"]] = sums.get(r["key"], 0) + r["chars"]
    for k, n in chars.items():
        if n and sums.get(k) != n:
            problems.append(f"ledger: {k} places {sums.get(k, 0)} of {n} characters")
    return problems


def sizes(root: Path) -> dict[str, int]:
    """Bytes on disk per table, which session B scales to a million documents."""
    return {t: sum(p.stat().st_size for p in (Path(root) / t).glob("*/*.parquet")) for t in SCHEMAS}
