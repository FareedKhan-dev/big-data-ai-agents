"""vm/bench_patterns.py: each tier pattern of the slowest kinds, timed on its own kind's documents, with RE2's
memory budget at its default (8 MB) and larger (D39). A larger budget changes only the speed: RE2 gives the same
matches whether its automaton fits in memory or it falls back to its slower engine.

    python vm/bench_patterns.py [--docs 3000] [--kinds "policy document,research article,technical manual"]

One process, on session B's staged building documents, the regions tier200 reads. For every pattern: the time to
find all its matches in each region (as Compiled.run does), its hits, and the same with 64 MB and 256 MB.
Then each whole kind's program, run as the tier runs it, at each budget, its values checked equal. Writes
runs/gates/bench_patterns.json. Runs only on the VM (PR_ON_VM=1).
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import re2  # noqa: E402

from refinery import config, kindclf, programs, tier200  # noqa: E402

BUDGETS = (8, 64, 256)


def compiled(pattern: str, mb: int):
    o = re2.Options()
    o.log_errors = False
    o.max_mem = mb << 20
    return re2.compile(pattern, options=o)


def with_budget(p: programs.Program, mb: int) -> programs.Compiled:
    cp = programs.Compiled(p)
    cp.rx = {n: compiled(x, mb) for n, x in p.patterns.items()}
    cp.prefilter = None  # D39 measures the programs without the Set
    return cp


def tier_values(cp: programs.Compiled, text: str) -> dict:
    out: dict = {}
    for a, b, where in tier200.regions(len(text)):
        if where == "tail" and all(f in out for f in cp.program.fields):
            break
        res, _ = cp.run(text, region=(a, b))
        for f, x in res.items():
            if x is not None and f not in out:
                out[f] = (x.value, x.start, x.end)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=3000)
    ap.add_argument("--kinds", default="policy document,research article,technical manual")
    a = ap.parse_args()
    if not config.on_vm():
        raise config.TooBigForThisPC("vm/bench_patterns.py times the tier: it runs only on the VM (PR_ON_VM=1)")
    import fasttext
    import pyarrow.parquet as pq

    art = json.loads((config.RUNS / "home" / "labels" / "programs.json").read_text("utf-8"))
    progs = tier200.tier_programs(art)
    texts = pq.read_table(config.RUNS / "home" / "building.parquet", columns=["text"])["text"].to_pylist()[:a.docs]
    clf = fasttext.load_model(str(config.RUNS / "trial" / "kind.bin"))
    kinds = [k[0] for k in kindclf.predict(clf, texts)]
    report = {}
    for kind in [k.strip() for k in a.kinds.split(",")]:
        docs = [t for t, k in zip(texts, kinds) if k == kind]
        regions = [t[x:y].encode("utf-8") for t in docs for x, y, _ in tier200.regions(len(t))]
        p = progs[kind]
        pats = []
        for name, pat in p.patterns.items():
            row = {"pattern": name, "hits": 0}
            for mb in BUDGETS:
                rx = compiled(pat, mb)
                t0, hits = time.perf_counter(), 0
                for raw in regions:
                    for _ in zip(range(programs.MAX_CANDIDATES), rx.finditer(raw)):
                        hits += 1
                row[f"ms_per_doc_{mb}mb"] = round(1000 * (time.perf_counter() - t0) / max(1, len(docs)), 4)
                row["hits"] = hits
            pats.append(row)
        whole = {}
        values = {}
        for mb in BUDGETS:
            cp = with_budget(p, mb)
            t0 = time.perf_counter()
            values[mb] = [tier_values(cp, t) for t in docs]
            whole[f"ms_per_doc_{mb}mb"] = round(1000 * (time.perf_counter() - t0) / max(1, len(docs)), 4)
        report[kind] = {"documents": len(docs), "regions": len(regions),
                        "program": whole, "same_values": all(values[mb] == values[8] for mb in BUDGETS),
                        "patterns": sorted(pats, key=lambda r: -r["ms_per_doc_8mb"])}
    report["max_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    out = config.RUNS / "gates" / "bench_patterns.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report)[:4000])


if __name__ == "__main__":
    main()
