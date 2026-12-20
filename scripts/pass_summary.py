"""scripts/pass_summary.py: what the single pass left at home, counted once for the notebook's production part.

    python scripts/pass_summary.py      writes runs/pass_summary.json

The full pipeline's lake (session C's home, then C2's; a shard in both counts once, the later home's copy) is counted
from the columns each count needs: the documents' kinds, extractors and statuses, the core fields' statuses and the
part that gave each stored value, the ledger's characters by block kind, and every silver table's rows from its
file's footer. The reader's overlay (C2's c_reader) is counted apart. The cheap tier's files (session C's, C2's and
C2's exam prelude) are counted by file: rows read against the file's rows (D56's share), kinds, core fields found,
dates and identifiers normalized, documents with table lines, and the shards read, so the prelude's exam and outside
rows that the main pass read again count once. Nothing is written but the summary.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from refinery import config  # noqa: E402
from refinery.matching import CORE_FIELDS  # noqa: E402

HOMES = [config.RUNS / "session_c" / "runs", config.RUNS / "session_c2" / "runs"]
DRAW = config.RUNS / "session_a" / "runs" / "pools" / "draw.json"
INDEX = config.RUNS / "session_a" / "runs" / "index" / "shards.parquet"
OUTSIDE_FULL = config.RUNS / "gpu" / "push_6" / "runs" / "home" / "pools" / "outside_full.json"
OUT = config.RUNS / "pass_summary.json"
FILL = config.RUNS / "tier_fill"  # the CPU machines' tier files (scripts/tier_fill.py), one folder per machine
SILVER = ("tables", "cells", "sections", "set_aside", "ledger", "failures", "tier")
DOC_COLS = ["kind", "extractor", "truncated", "straight_through", "accepted", "unresolved", "read_by", "chars",
            "pages"]
TIER_COLS = ["key", "kind", "chars", "table_lines", "date", "identifier", *[f"{f}_start" for f in CORE_FIELDS]]
THREADS = 8


def shards_of(lake_c: Path, need=("fields", "ledger", "failures")) -> dict[str, Path]:
    """shard id ('000_00000/0066') -> the lake root holding its documents file and the tables counted beside it (a
    shard still being copied home is left out until all of them are there)."""
    out = {}
    for p in (lake_c / "documents").glob("*/*.parquet"):
        if all((lake_c / t / p.parent.name / p.name).exists() for t in need):
            out[f"{p.parent.name}/{p.stem}"] = lake_c
    return out


def _counts(t, by: list[str], value: str | None = None) -> Counter:
    """Rows (or the sum of `value`) per group, counted inside Arrow; a one-column key stays a plain key."""
    agg = t.group_by(by).aggregate([(value, "sum")] if value else [(by[0], "count")])
    col = f"{value}_sum" if value else f"{by[0]}_count"
    out: Counter = Counter()
    for r in agg.to_pylist():
        k = tuple(r[b] for b in by)
        out[k[0] if len(by) == 1 else k] += r[col] or 0
    return out


def _sum(col) -> int:
    return int(pc.sum(col).as_py() or 0)


def count_shard(root: Path, shard: str) -> dict:
    stem, rg = shard.split("/")
    rel = Path(stem) / f"{rg}.parquet"
    d = pq.read_table(root / "documents" / rel, columns=DOC_COLS)
    f = pq.read_table(root / "fields" / rel, columns=["field", "kind_field", "status", "source"])
    led = pq.read_table(root / "ledger" / rel, columns=["block_kind", "chars"])
    fail = pq.read_table(root / "failures" / rel, columns=["step"])
    core = f.filter(pc.invert(f["kind_field"]))
    stored = core.filter(pc.not_equal(core["status"], "not_found"))
    out = {"documents": d.num_rows, "kinds": _counts(d, ["kind"]), "extractors": _counts(d, ["extractor"]),
           "truncated": _sum(pc.cast(d["truncated"], "int64")),
           "straight_through": _sum(pc.cast(d["straight_through"], "int64")),
           "accepted": _sum(d["accepted"]), "unresolved": _sum(d["unresolved"]),
           "read_by": _counts(d.filter(pc.is_valid(d["read_by"])), ["read_by"]) if d.num_rows else Counter(),
           "chars": _sum(d["chars"]), "pages": _sum(d["pages"]),
           "core": _counts(core, ["field", "status"]) if core.num_rows else Counter(),
           "core_source": _counts(stored, ["field", "source"]) if stored.num_rows else Counter(),
           "kind_fields": _counts(f.filter(f["kind_field"]), ["status"]) if f.num_rows else Counter(),
           "ledger": _counts(led, ["block_kind"], "chars") if led.num_rows else Counter(),
           "failures": _counts(fail, ["step"]) if fail.num_rows else Counter(), "rows": {}, "bytes": {}}
    for k in ("kinds", "extractors", "read_by", "kind_fields", "failures"):
        out[k] = Counter({kk: v for kk, v in out[k].items() if kk is not None})
    for t in (*SILVER, "fields", "documents"):
        p = root / t / rel
        if p.exists():
            out["rows"][t] = pq.read_metadata(p).num_rows
            out["bytes"][t] = p.stat().st_size
    return out


def add(total: dict, part: dict) -> None:
    for k, v in part.items():
        if isinstance(v, Counter):
            total.setdefault(k, Counter()).update(v)
        elif isinstance(v, dict):
            t = total.setdefault(k, Counter())
            t.update(v)
        else:
            total[k] = total.get(k, 0) + v


def plain(c) -> dict:
    """A Counter keyed by (field, value) pairs as nested dicts, others as plain dicts, most common first."""
    if c and isinstance(next(iter(c)), tuple):
        out: dict = defaultdict(dict)
        for (a, b), n in sorted(c.items()):
            out[a][b] = n
        return dict(out)
    return dict(c.most_common()) if isinstance(c, Counter) else c


def full_part(ten_m: set[str], exam: set[str], outside_full: set[str]) -> dict:
    found: dict[str, Path] = {}
    by_home = {}
    for h in HOMES:
        s = shards_of(h / "lake" / "c")
        by_home[h.parent.name] = len(s)
        found.update(s)  # the later home wins
    total: dict = {}
    with ThreadPoolExecutor(THREADS) as ex:
        for part in ex.map(lambda kv: count_shard(kv[1], kv[0]), sorted(found.items())):
            add(total, part)
    rep = {k: plain(v) if isinstance(v, Counter) else v for k, v in total.items()}
    rep["shards"] = len(found)
    rep["by_home"] = by_home
    rep["ten_m_shards"] = sum(1 for s in found if s in ten_m)
    rep["exam_shards"] = sum(1 for s in found if s in exam)
    rep["outside_full_shards"] = sum(1 for s in found if s in outside_full)
    rep["other_shards"] = sorted(s for s in found if s not in ten_m and s not in outside_full)[:20]
    over = HOMES[-1] / "lake" / "c_reader"
    ov = shards_of(over, need=()) if (over / "documents").exists() else {}
    rep["overlay"] = {"shards": len(ov),
                      "documents": sum(pq.read_metadata(r / "documents" / Path(s.split("/")[0]) /
                                                         f"{s.split('/')[1]}.parquet").num_rows for s, r in ov.items()),
                      "fields": sum(pq.read_metadata(r / "fields" / Path(s.split("/")[0]) /
                                                      f"{s.split('/')[1]}.parquet").num_rows for s, r in ov.items()
                                    if (r / "fields" / Path(s.split("/")[0]) / f"{s.split('/')[1]}.parquet").exists())}
    return rep


def tier_files() -> list[tuple[str, Path, str]]:
    """(home, path, source) for every tier file home: 'main' for tier/NNN, 'prelude' for C2's exam prelude."""
    out = []
    for h in HOMES:
        for p in sorted((h / "pass" / "tier").glob("*.parquet")):
            out.append((h.parent.name, p, "main"))
        for p in sorted((h / "pass" / "prelude_tier").glob("*.parquet")):
            out.append((h.parent.name, p, "prelude"))
    for m in sorted(FILL.glob("home_*")):  # the fill: row groups no pass file holds, so never counted twice
        for p in sorted((m / "tier").glob("*.parquet")):
            out.append((m.name, p, "fill"))
    return out


def count_tier(path: Path, drop: set[str] | None = None) -> dict:
    t = pq.read_table(path, columns=[c for c in TIER_COLS if c in pq.read_schema(path).names])
    all_rows = t.num_rows
    if drop:  # row groups another file already counts: left out here, so no row is counted twice
        t = t.filter(pc.invert(pc.is_in(pc.utf8_slice_codeunits(t["key"], 0, 14), value_set=pa.array(sorted(drop)))))
    shards = pc.unique(pc.utf8_slice_codeunits(t["key"], 0, 14)).to_pylist()
    rows = t.num_rows
    found = {f: rows - t[f"{f}_start"].null_count for f in CORE_FIELDS}
    side = path.with_suffix(".json")
    sc = json.loads(side.read_text("utf-8")) if side.exists() else None
    kinds = Counter({d["values"]: d["counts"] for d in pc.value_counts(t["kind"]).to_pylist()})  # same as a list count
    return {"rows": rows, "shards": shards, "kinds": kinds, "found": found,
            "date": rows - t["date"].null_count, "identifier": rows - t["identifier"].null_count,
            "table_docs": pc.sum(pc.greater(t["table_lines"], 0)).as_py() or 0,
            "chars": pc.sum(t["chars"]).as_py() or 0, "bytes": path.stat().st_size * rows // max(1, all_rows),
            "sidecar": sc}


def tier_part(file_rows: dict[str, int]) -> dict:
    files = tier_files()
    with ThreadPoolExecutor(THREADS) as ex:
        parts = list(ex.map(lambda x: count_tier(x[1]), files))
    main_files: dict[str, dict] = {}  # file number -> its record (a file read in both homes counts once, C2's)
    main_shards: set[str] = set()
    tot = {"kinds": Counter(), "found": Counter(), "date": 0, "identifier": 0, "table_docs": 0, "chars": 0,
           "bytes": 0, "rows": 0}
    pre_rows, pre_dup, pre_shards = 0, 0, set()
    fill_rows, fill_files, fill_shards = 0, Counter(), set()
    for (home, path, src), part in zip(files, parts):
        if src == "main":
            main_files[path.stem] = {"home": home, **{k: v for k, v in part.items() if k != "shards"}}
            main_shards.update(part["shards"])
    for (home, path, src), part in zip(files, parts):
        if src == "main" and main_files[path.stem]["home"] != home:
            continue  # the same file in both homes: the later home's copy
        if src == "fill":
            fill_rows += part["rows"]
            fill_files[path.stem] += part["rows"]
            fill_shards.update(part["shards"])
        if src == "prelude":
            pre_shards.update(part["shards"])
            pre_rows += part["rows"]
            again = set(part["shards"]) & main_shards
            if again == set(part["shards"]):
                pre_dup += part["rows"]
                continue
            if again:  # the main pass read some of its row groups again: count only the others, once
                kept = count_tier(path, drop=again)
                pre_dup += part["rows"] - kept["rows"]
                part = kept
        for k in ("date", "identifier", "table_docs", "chars", "bytes", "rows"):
            tot[k] += part[k]
        tot["kinds"].update(part["kinds"])
        tot["found"].update(part["found"])
    shares = {n: (r["sidecar"] or {}).get("share", 1.0) for n, r in main_files.items()}
    of_rows = {n: (r["sidecar"] or {}).get("of_rows", r["rows"]) for n, r in main_files.items()}
    opened = set(main_files)
    stems = {n: s for n, s in file_rows.items()}
    # the prelude's rows in files the main pass never opened are read (counted in rows_read), not left out
    pre_unopened = sum(part["rows"] for (home, path, src), part in zip(files, parts)
                       if src == "prelude" and path.stem not in opened)
    pass_by_file = Counter({n: r["rows"] for n, r in main_files.items()})
    for (home, path, src), part in zip(files, parts):
        if src == "prelude" and path.stem not in opened:
            pass_by_file[path.stem] += part["rows"]
    if fill_shards & (main_shards | pre_shards):
        raise AssertionError(f"{len(fill_shards & (main_shards | pre_shards))} fill shards are also in the pass's files")
    if tot["rows"] > sum(file_rows.values()):
        raise AssertionError(f"{tot['rows'] - sum(file_rows.values()):,} more rows counted than the dataset holds")
    return {"files_opened": len(opened), "files": len(file_rows),
            "rows_read": tot["rows"], "rows_read_by_the_pass": tot["rows"] - fill_rows,
            "fill": {"rows": fill_rows, "files": len(fill_files), "shards": len(fill_shards),
                     "machines": len({h for h, _, src in files if src == "fill"}),
                     "rows_by_file": dict(sorted(fill_files.items()))},
            "rows_never_read": sum(file_rows.values()) - tot["rows"],
            "pass_rows_by_file": dict(sorted(pass_by_file.items())),
            "rows_in_files_opened": sum(of_rows.values()),
            "rows_left_out_in_files_opened": sum(of_rows.values()) - sum(r["rows"] for r in main_files.values()),
            "rows_in_files_not_opened": sum(v for k, v in stems.items() if k not in opened) - pre_unopened,
            "prelude": {"rows": pre_rows, "read_again_by_the_main_pass": pre_dup, "shards": len(pre_shards)},
            "files_with_a_share": sum(1 for r in main_files.values() if r["sidecar"]),
            "share_by_file": dict(sorted(shares.items())),
            "kinds": dict(tot["kinds"].most_common()), "found": dict(tot["found"]), "date": tot["date"],
            "identifier": tot["identifier"], "table_docs": tot["table_docs"], "chars": tot["chars"],
            "bytes": tot["bytes"], "by_home": dict(Counter(r["home"] for r in main_files.values()))}


def main() -> None:
    t0 = time.time()
    lists = json.loads(DRAW.read_text("utf-8"))["lists"]
    ten_m, exam = set(lists["ten_m"]), set(lists["exam"])
    outside_full = set(json.loads(OUTSIDE_FULL.read_text("utf-8")))
    idx = pq.read_table(INDEX, columns=["file", "rows"]).to_pydict()
    file_rows: dict[str, int] = defaultdict(int)
    for f, r in zip(idx["file"], idx["rows"]):
        file_rows[f"{f:03d}"] += r  # a tier file is named by its file's number (passrun.Pass.tier_path)
    rep = {"written_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
           "draw": {"ten_m": len(ten_m), "exam": len(exam), "outside_full": len(outside_full)},
           "dataset": {"files": len(file_rows), "rows": sum(file_rows.values())},
           "full": full_part(ten_m, exam, outside_full)}
    rep["tier"] = tier_part(dict(file_rows))
    rep["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("written_utc", "draw", "seconds")}, indent=1))
    print(json.dumps({k: rep["full"][k] for k in ("shards", "by_home", "ten_m_shards", "exam_shards",
                                                  "outside_full_shards", "documents", "overlay")}, indent=1))
    print(json.dumps({k: v for k, v in rep["tier"].items() if k not in ("share_by_file", "kinds")}, indent=1))


if __name__ == "__main__":
    main()
