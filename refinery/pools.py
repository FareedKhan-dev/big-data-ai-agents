"""refinery/pools.py: the shard index and the draw that decides which shard serves which purpose.

A shard is one row group: exactly 1,000 documents, one contiguous byte range. The index lists every row group
of the 579 files with its rows, byte span and extractor, all read from the files' footers (D2), so nothing is
guessed and no document has to be read to plan the work.

The draw (decision D7) is fixed by config.DRAW_SEED and made in one order, so it can be repeated exactly:
  1. the 10M: TEN_M full shards, allocated to files in proportion to their full shards (largest remainder),
     then chosen uniformly within each file, so every document is equally likely to be drawn
  2. a seeded permutation of the 10M: the first EXAM shards are the exam shards, then TRIAL for the 1M trial,
     then BUILDING for the agents; the rest are production-only
  3. OUTSIDE shards, uniformly from the full shards not in the 10M, for the new-documents exam
Shards of the saved test documents (D1) and partial row groups (a file's last, under 1,000 rows) are never
drawn. Each purpose uses its own random stream derived from the seed, so changing one never moves another.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass

import pyarrow.parquet as pq

from . import config, data

TEN_M, EXAM, TRIAL, BUILDING, OUTSIDE = 10_000, 300, 1_000, 1_000, 100


def index_rows(path: str, file_index: int, meta: pq.FileMetaData) -> list[dict]:
    """One index row per row group of one file, from its footer alone."""
    names = [meta.schema.column(c).path for c in range(meta.num_columns)]
    ix, it = names.index("extractor"), names.index("is_truncated")
    out = []
    for i in range(meta.num_row_groups):
        start, end, rows = data.row_group_span(meta, i)
        rg = meta.row_group(i)
        ex, tr = rg.column(ix).statistics, rg.column(it).statistics
        out.append({
            "shard": data.shard_id(path, i), "file": file_index, "path": path, "row_group": i, "rows": rows,
            "start": start, "end": end,
            "extractor_min": ex.min if ex is not None and ex.has_min_max else None,
            "extractor_max": ex.max if ex is not None and ex.has_min_max else None,
            "any_truncated": bool(tr.max) if tr is not None and tr.has_min_max else None,
        })
    return out


def check_index(rows: list[dict], tree: list[dict], expected_rows: int = config.N_ROWS) -> dict:
    """The index must cover every file and every row once; returns the totals it checked."""
    by_file = defaultdict(list)
    for r in rows:
        by_file[r["file"]].append(r)
    if sorted(by_file) != list(range(len(tree))):
        raise AssertionError(f"the index covers {len(by_file)} of {len(tree)} files")
    for f, rs in by_file.items():
        rs.sort(key=lambda r: r["row_group"])
        if [r["row_group"] for r in rs] != list(range(len(rs))):
            raise AssertionError(f"file {f}: row groups are missing")
        if any(r["rows"] != config.SHARD_ROWS for r in rs[:-1]):
            raise AssertionError(f"file {f}: a row group other than the last is not {config.SHARD_ROWS} rows")
        if any(a["end"] > b["start"] for a, b in zip(rs, rs[1:])) or rs[-1]["end"] > tree[f]["size"]:
            raise AssertionError(f"file {f}: byte spans overlap or pass the file's end")
    total = sum(r["rows"] for r in rows)
    if total != expected_rows:
        raise AssertionError(f"the index holds {total:,} rows, the dataset {expected_rows:,}")
    return {"files": len(by_file), "row_groups": len(rows), "rows": total,
            "full": sum(r["rows"] == config.SHARD_ROWS for r in rows)}


def _stream(seed: int, purpose: str) -> random.Random:
    """A random stream of its own for each purpose, derived from the seed."""
    return random.Random(int(hashlib.sha256(f"{seed}:{purpose}".encode()).hexdigest()[:16], 16))


def allocate(per_file: dict[int, int], total: int) -> dict[int, int]:
    """Shards per file in proportion to its eligible shards, rounded by largest remainder (ties: lower file)."""
    n = sum(per_file.values())
    if total > n:
        raise ValueError(f"{total} shards asked for, {n} eligible")
    quota = {f: total * k / n for f, k in per_file.items()}
    base = {f: int(q) for f, q in quota.items()}
    left = total - sum(base.values())
    for f in sorted(quota, key=lambda f: (-(quota[f] - base[f]), f))[:left]:
        base[f] += 1
    return base


@dataclass
class Draw:
    ten_m: list[str]
    exam: list[str]
    trial: list[str]
    building: list[str]
    outside: list[str]
    production_only: list[str]
    excluded: list[str]
    seed: int

    def check(self) -> None:
        """Every rule of D7 that can be checked on the lists themselves."""
        t = set(self.ten_m)
        parts = [set(self.exam), set(self.trial), set(self.building), set(self.production_only)]
        if len(t) != len(self.ten_m) or sum(map(len, parts)) != len(t) or set().union(*parts) != t:
            raise AssertionError("exam, trial, building and production-only must split the 10M exactly")
        if any(a & b for i, a in enumerate(parts) for b in parts[i + 1:]):
            raise AssertionError("the 10M's parts overlap")
        if set(self.outside) & t or len(set(self.outside)) != len(self.outside):
            raise AssertionError("an outside shard is inside the 10M, or repeated")
        if set(self.excluded) & (t | set(self.outside)):
            raise AssertionError("an excluded shard was drawn")

    def manifest(self) -> dict:
        lists = {k: getattr(self, k) for k in ("ten_m", "exam", "trial", "building", "outside", "production_only")}
        return {"seed": self.seed, "counts": {k: len(v) for k, v in lists.items()}, "excluded": self.excluded,
                "sha256": {k: hashlib.sha256("\n".join(v).encode()).hexdigest() for k, v in lists.items()}}


def draw(rows: list[dict], excluded: set[str], seed: int = config.DRAW_SEED, ten_m: int = TEN_M, exam: int = EXAM,
         trial: int = TRIAL, building: int = BUILDING, outside: int = OUTSIDE) -> Draw:
    """The D7 draw from an index (all files, or a smaller one in tests)."""
    eligible = sorted((r for r in rows if r["rows"] == config.SHARD_ROWS and r["shard"] not in excluded),
                      key=lambda r: r["shard"])
    by_file: dict[int, list[str]] = defaultdict(list)
    for r in eligible:
        by_file[r["file"]].append(r["shard"])
    alloc = allocate({f: len(v) for f, v in by_file.items()}, ten_m)
    pick = _stream(seed, "ten_m")
    chosen = sorted(s for f in sorted(by_file) for s in pick.sample(by_file[f], alloc[f]))
    order = _stream(seed, "purposes").sample(chosen, len(chosen))
    a, b, c = exam, exam + trial, exam + trial + building
    rest = sorted(set(r["shard"] for r in eligible) - set(chosen))
    out = _stream(seed, "outside").sample(rest, outside)
    d = Draw(ten_m=chosen, exam=sorted(order[:a]), trial=sorted(order[a:b]), building=sorted(order[b:c]),
             outside=sorted(out), production_only=sorted(order[c:]), excluded=sorted(excluded), seed=seed)
    d.check()
    return d


OUTSIDE_FULL = 500  # the plan: the full pipeline on 500,000 rows from outside the 10M, in session C


def outside_full(rows: list[dict], d: Draw, n: int = OUTSIDE_FULL, seed: int | None = None) -> list[str]:
    """Shards outside the 10M that get the full pipeline in session C (D29): full row groups, never one of the
    new-documents exam's OUTSIDE shards and never an excluded one, from a random stream of their own so no earlier
    list moves."""
    taken = set(d.ten_m) | set(d.outside) | set(d.excluded)
    pool = sorted(r["shard"] for r in rows if r["rows"] == config.SHARD_ROWS and r["shard"] not in taken)
    return sorted(_stream(d.seed if seed is None else seed, "outside_full").sample(pool, n))


def fixture_exclusions() -> set[str]:
    """The shards of the saved test documents (D1), never drawn."""
    return set(json.loads((config.FIXTURES / "manifest.json").read_text(encoding="utf-8"))["excluded_from_pools"])
