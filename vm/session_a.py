"""vm/session_a.py: session A's data steps on the VM, each resumable, run in order by vm/chain.py.

    python vm/session_a.py index | draw | read | docs | neardup  [--threads N]

  index    every file's footer (one counted request and one ranged read per file) -> runs/index/shards.parquet,
           checked against the file listing and the dataset's row count
  draw     the D7 shard draw -> runs/pools/draw.json (lists, counts, sha256 of each list and of the code)
  read     the 1,400 shards session A needs (exam 300, outside 100, building 1,000), one ranged read each, saved
           as runs/shards/<file>/<row group>.parquet
  docs     the D8 document lists -> runs/pools/docs.json; the building documents -> runs/home/building.parquet
  neardup  every building document against every exam document (exact and MinHash) -> runs/pools/neardup.json,
           and the flagged ones are removed from runs/home/building.parquet

Big work: every step refuses to run off the VM unless the job is small (config.size_guard).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from refinery import config, data, docs, neardup, pools  # noqa: E402

KEEP_COLUMNS = None  # every column of a shard is kept on the VM


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8", newline="\n")
    tmp.replace(path)


def code_sha() -> dict[str, str]:
    """The sha256 of each module a draw depends on, written beside the draw."""
    root = Path(__file__).resolve().parents[1]
    return {p: hashlib.sha256((root / p).read_bytes()).hexdigest()
            for p in ("refinery/pools.py", "refinery/docs.py", "refinery/neardup.py", "refinery/config.py")}


# ---- index
def step_index(runs: Path, tree: list[dict], reader: data.HubReader, threads: int = 24,
               expected_rows: int = config.N_ROWS) -> dict:
    config.size_guard(len(tree) * 100, "index")  # a footer (about 2 MB) counts as 100 documents: 6 or more need the VM
    per_file = runs / "index" / "files"
    per_file.mkdir(parents=True, exist_ok=True)

    def one(f_index: int) -> int:
        out = per_file / f"{data.file_stem(tree[f_index]['path'])}.json"
        if out.exists():
            return 0
        meta, _ = reader.footer(tree[f_index]["path"], tree[f_index]["size"])
        _write_json(out, pools.index_rows(tree[f_index]["path"], f_index, meta))
        return 1

    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:
        done = sum(ex.map(one, range(len(tree))))
    rows = [r for f in tree for r in json.loads((per_file / f"{data.file_stem(f['path'])}.json").read_text("utf-8"))]
    totals = pools.check_index(rows, tree, expected_rows)
    pq.write_table(pa.Table.from_pylist(rows), runs / "index" / "shards.parquet", compression="zstd")
    report = {**totals, "files_read_now": done, "seconds": round(time.time() - t0, 1),
              "counted_requests": reader.counted, "ranged_reads": reader.ranged, "bytes": reader.bytes,
              "commit_served": reader.commit, "governor_waited_s": reader.governor.waited_s}
    if reader.commit not in (None, config.REVISION):
        raise AssertionError(f"the host served commit {reader.commit}, not the pinned {config.REVISION}")
    _write_json(runs / "index" / "check.json", report)
    return report


# ---- draw
def step_draw(runs: Path, excluded: set[str], sizes: dict | None = None) -> dict:
    rows = pq.read_table(runs / "index" / "shards.parquet").to_pylist()
    d = pools.draw(rows, excluded, **(sizes or {}))
    out = {"manifest": d.manifest(), "code_sha256": code_sha(),
           "lists": {k: getattr(d, k) for k in ("ten_m", "exam", "trial", "building", "outside", "production_only")}}
    _write_json(runs / "pools" / "draw.json", out)
    return out["manifest"]


def shard_rows(runs: Path) -> dict[str, dict]:
    return {r["shard"]: r for r in pq.read_table(runs / "index" / "shards.parquet").to_pylist()}


def shard_path(runs: Path, shard: str) -> Path:
    stem, rg = shard.split("/")
    return runs / "shards" / stem / f"{rg}.parquet"


# ---- read
def step_read(runs: Path, tree: list[dict], reader: data.HubReader, threads: int = 16) -> dict:
    lists = json.loads((runs / "pools" / "draw.json").read_text("utf-8"))["lists"]
    wanted = sorted(set(lists["exam"]) | set(lists["outside"]) | set(lists["building"]))
    config.size_guard(len(wanted) * config.SHARD_ROWS, "read")
    index, metas, sizes = shard_rows(runs), {}, {f["path"]: f["size"] for f in tree}

    def meta_of(path: str):
        if path not in metas:
            metas[path] = reader.footer(path, sizes[path])[0]
        return metas[path]

    def one(shard: str) -> int:
        out = shard_path(runs, shard)
        if out.exists() and pq.read_metadata(out).num_rows == index[shard]["rows"]:
            return 0
        r = index[shard]
        t = reader.row_group(r["path"], sizes[r["path"]], meta_of(r["path"]), r["row_group"], KEEP_COLUMNS)
        if t.num_rows != r["rows"]:
            raise AssertionError(f"{shard}: {t.num_rows} rows read, the index says {r['rows']}")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        pq.write_table(t, tmp, compression="zstd")
        tmp.replace(out)
        return 1

    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:  # footers first, one thread per file, so no two threads parse one footer
        list(ex.map(meta_of, sorted({index[s]["path"] for s in wanted})))
        done = sum(ex.map(one, wanted))
    report = {"shards": len(wanted), "read_now": done, "seconds": round(time.time() - t0, 1),
              "counted_requests": reader.counted, "ranged_reads": reader.ranged, "bytes": reader.bytes}
    _write_json(runs / "pools" / "read.json", report)
    return report


def iter_shards(runs: Path, shards: list[str], columns: list[str] | None = None, keep: set[str] | None = None):
    """One shard at a time as a table with a `key` column, optionally only the documents in `keep`, so memory
    holds one shard plus what is kept (a shard is about 25 MB of text; 1,000 at once would not fit)."""
    for s in shards:
        t = pq.read_table(shard_path(runs, s), columns=columns)
        if "extractor" in t.column_names:  # one plain type, so tables from different shards concatenate
            t = t.set_column(t.column_names.index("extractor"), "extractor", t["extractor"].cast(pa.string()))
        t = t.append_column("key", pa.array([docs.doc_key(s, i) for i in range(t.num_rows)]))
        if keep is not None:
            t = t.filter(pa.array([k in keep for k in t["key"].to_pylist()]))
        yield t


# ---- docs
def first_page(text: str, page_ends: list[int] | None) -> str:
    end = page_ends[0] if page_ends else 3000
    return text[:max(1, min(len(text), int(end), 6000))]


def step_docs(runs: Path) -> dict:
    lists = json.loads((runs / "pools" / "draw.json").read_text("utf-8"))["lists"]
    index = shard_rows(runs)
    rows_of = {s: index[s]["rows"] for s in index}
    exam = docs.draw_exam({s: rows_of[s] for s in lists["exam"]})
    outside = docs.draw_outside({s: rows_of[s] for s in lists["outside"]})
    building = docs.draw_building({s: rows_of[s] for s in lists["building"]})
    found = {}
    for t in iter_shards(runs, lists["exam"], ["url", "text", "page_ends"]):
        for k, url, text, pe in zip(t["key"].to_pylist(), t["url"].to_pylist(), t["text"].to_pylist(),
                                    t["page_ends"].to_pylist()):
            src = docs.registry_source(url, first_page(text, pe))
            if src:
                found[k] = src
    registry = docs.draw_registry(found)
    out = {**exam, **outside, **building, "registry": registry,
           "registry_found": {s: sum(1 for v in found.values() if v == s) for s in ("arxiv", "govinfo", "eric", "crossref")}}
    docs.check_disjoint(out, [["exam_random", "questions", "spare"],
                              ["development", "embed_pool", "kind_tests", "training"]])
    _write_json(runs / "pools" / "docs.json", out)
    member = {}
    for name in ("development", "embed_pool", "kind_tests", "training"):
        for k in out[name]:
            member[k] = name
    shards_needed = sorted({k.split(":")[0] for k in member})
    b = pa.concat_tables(list(iter_shards(runs, shards_needed, keep=set(member))))
    b = b.append_column("pool", pa.array([member[k] for k in b["key"].to_pylist()]))
    if b.num_rows != len(member):
        raise AssertionError(f"{b.num_rows} building documents written, {len(member)} drawn")
    (runs / "home").mkdir(parents=True, exist_ok=True)
    pq.write_table(b, runs / "home" / "building.parquet", compression="zstd")
    return {k: len(v) for k, v in out.items() if isinstance(v, (list, dict)) and k != "registry_found"}


# ---- near-duplicates
def step_neardup(runs: Path) -> dict:
    d = json.loads((runs / "pools" / "docs.json").read_text("utf-8"))
    exam_keys = set(d["exam_random"]) | set(d["questions"]) | set(d["spare"]) | set(d["registry"]) | set(d["new_docs"])
    exam = {}
    for t in iter_shards(runs, sorted({k.split(":")[0] for k in exam_keys}), ["text"], keep=exam_keys):
        exam.update(zip(t["key"].to_pylist(), t["text"].to_pylist()))
    if len(exam) != len(exam_keys):
        raise AssertionError(f"{len(exam)} exam documents loaded, {len(exam_keys)} listed")
    b = pq.read_table(runs / "home" / "building.parquet")
    other = dict(zip(b["key"].to_pylist(), b["text"].to_pylist()))
    flagged = neardup.flag(exam, other)
    keep = pa.array([k not in flagged for k in b["key"].to_pylist()])
    pq.write_table(b.filter(keep), runs / "home" / "building.parquet", compression="zstd")
    report = {"exam_docs": len(exam), "building_docs": len(other), "flagged": len(flagged),
              "by_how": {h: sum(1 for v in flagged.values() if v[0] == h) for h in ("exact", "near")},
              "flagged_keys": {k: list(v) for k, v in sorted(flagged.items())}}
    _write_json(runs / "pools" / "neardup.json", report)
    return {k: v for k, v in report.items() if k != "flagged_keys"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("index", "draw", "read", "docs", "neardup"))
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()
    runs, tree = config.RUNS, data.load_tree()
    if a.step == "index":
        print(json.dumps(step_index(runs, tree, data.HubReader(), a.threads)))
    elif a.step == "draw":
        print(json.dumps(step_draw(runs, pools.fixture_exclusions())))
    elif a.step == "read":
        print(json.dumps(step_read(runs, tree, data.HubReader(), a.threads)))
    elif a.step == "docs":
        print(json.dumps(step_docs(runs)))
    else:
        print(json.dumps(step_neardup(runs)))


if __name__ == "__main__":
    main()
