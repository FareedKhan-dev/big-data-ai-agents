"""vm/tierfill.py: the cheap tier on every row group session C and C2's pass did not read (Dec 18), on CPU machines.

The pass stopped at its deadline (D43): some files were never opened, and in the opened ones the even share left
row groups out (D56). The laptop lists exactly those row groups from the tier files at home (scripts/tier_fill.py
plan) and splits them between machines. This step reads its machine's list with the pass's own reader, workers and
tier programs (refinery/passrun.py, with partial plans as the exam prelude used, D60) and writes
runs/tier_fill/tier/NNN.parquet in the tier's format, with each file's coverage beside it. No card, no full stage and
no exam documents: the tier alone, which needs only the CPU, so a CPU machine runs it and no card hour is spent.

    PR_ON_VM=1 python -m vm.tierfill run [--workers N]
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from refinery import config, data, passplan, passrun  # noqa: E402

HOME = config.RUNS / "home"  # what the laptop sent: the index, this machine's plan, the classifier, the programs
FILL = config.RUNS / "tier_fill"
MIN_FREE_GB = 1.0  # passrun's D63 guard waits while under 8 GB is free, more than a small machine has in all
FILES_OPEN = 4
IN_FLIGHT_PER_WORKER = 3


def wanted(plan: dict) -> dict[int, set[int]]:
    """file -> its row groups to read, from the plan's JSON (keys are strings there)."""
    return {int(f): {int(g) for g in rgs} for f, rgs in plan["files"].items()}


def plans_for(index_rows: list[dict], want: dict[int, set[int]]) -> list[passplan.FilePlan]:
    """Each listed file's plan with its listed row groups only: no full shards and no exam shards, so the tier is the
    only thing that reads them."""
    out = []
    for fp in passplan.plan(index_rows, set(), set()):
        rgs = want.get(fp.file)
        if not rgs:
            continue
        out.append(dataclasses.replace(fp, groups=[g for g in fp.groups if g[0] in rgs]))
    missing = sum(len(rgs) for rgs in want.values()) - sum(len(fp.groups) for fp in out)
    if missing:
        raise ValueError(f"{missing} planned row groups are not in the index")
    return out


def _pid(_):
    return os.getpid()


def run(workers: int | None = None) -> dict:
    if os.environ.get("PR_ON_VM") != "1":
        raise SystemExit("the tier fill runs on a rented machine only (PR_ON_VM=1)")
    plan = json.loads((HOME / "fill_plan.json").read_text("utf-8"))
    index = pq.read_table(HOME / "index" / "shards.parquet",
                          columns=["shard", "file", "path", "row_group", "rows"]).to_pylist()
    plans = plans_for(index, wanted(plan))
    sizes = {f["path"]: f["size"] for f in data.load_tree()}
    FILL.mkdir(parents=True, exist_ok=True)
    passrun.MIN_AVAILABLE_GB = MIN_FREE_GB
    passrun.init_worker(str(FILL), str(HOME / "kind.bin"), str(HOME / "tier_programs.json"),
                        str(HOME / "tier_drop.json"))
    gc.collect()
    gc.freeze()  # D63: the workers fork from this heap and share the classifier's pages
    n = workers or max(1, (os.cpu_count() or 2) - 1)
    pool = ProcessPoolExecutor(n, mp_context=mp.get_context("fork"))
    list(pool.map(_pid, range(n)))
    ps = passrun.Pass(plans, data.HubReader(), sizes, FILL, pool, lambda *a: None, files_open=FILES_OPEN,
                      in_flight=n * IN_FLIGHT_PER_WORKER, tier_root=FILL / "tier", partial=True, tier_share=1.0)
    t0 = time.time()
    rep = ps.run()
    pool.shutdown()
    out = {"machine": plan.get("machine"), "files": len(plans), "row_groups_planned": sum(len(fp.groups) for fp in plans),
           "rows_planned": sum(r for fp in plans for _, _, r in fp.groups), "workers": n,
           "seconds": round(time.time() - t0, 1), "pass": rep}
    tmp = FILL / "fill.json.tmp"
    tmp.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    tmp.replace(FILL / "fill.json")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("run",))
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    print(json.dumps(run(a.workers), indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
