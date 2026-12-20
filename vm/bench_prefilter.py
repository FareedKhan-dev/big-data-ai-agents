"""vm/bench_prefilter.py: the 200M tier's programs with the RE2 Set prefilter as it is, without it, and with a larger
memory budget for the Set (D39). Session B's profile found the Set's match took 63% of the tier's time.

    python vm/bench_prefilter.py [--docs 3000]

One process, on session B's staged building documents, each document run through its own kind's tier program
(the kind classifier vm/trial.py kindclf trained), head then tail as tier200.batch_rows reads it. Each variant has
its own compiled programs, so no variant warms another's automata, and the variants take turns going first. Every
variant must give the same values (the prefilter only skips patterns that cannot match). Writes
runs/gates/bench_prefilter.json. Runs only on the VM (PR_ON_VM=1).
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

VARIANTS = ("set", "none", "set64", "set256")


def with_set_memory(cp: programs.Compiled, mb: int) -> programs.Compiled:
    """The same program with its prefilter rebuilt under a larger memory budget."""
    opts = re2.Options()
    opts.log_errors = False
    opts.max_mem = mb << 20
    s = re2.Set.SearchSet(opts)
    for pat in cp.program.patterns.values():
        s.Add(pat)
    s.Compile()
    cp.prefilter = s
    return cp


def variant(p: programs.Program, name: str) -> programs.Compiled:
    cp = programs.Compiled(p)
    if name == "none":
        cp.prefilter = None
    elif name.startswith("set") and name != "set":
        cp = with_set_memory(cp, int(name[3:]))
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
    a = ap.parse_args()
    if not config.on_vm():
        raise config.TooBigForThisPC("vm/bench_prefilter.py times the tier: it runs only on the VM (PR_ON_VM=1)")
    import fasttext
    import pyarrow.parquet as pq

    art = json.loads((config.RUNS / "home" / "labels" / "programs.json").read_text("utf-8"))
    progs = tier200.tier_programs(art)
    comp = {v: {k: variant(p, v) for k, p in progs.items()} for v in VARIANTS}
    texts = pq.read_table(config.RUNS / "home" / "building.parquet", columns=["text"])["text"].to_pylist()[:a.docs]
    clf = fasttext.load_model(str(config.RUNS / "trial" / "kind.bin"))
    kinds = [k[0] for k in kindclf.predict(clf, texts)]
    secs = {v: 0.0 for v in VARIANTS}
    by_kind: dict[str, dict] = {}
    differ = 0
    for i, (text, kind) in enumerate(zip(texts, kinds)):
        if kind not in progs:
            continue
        d = by_kind.setdefault(kind, {"documents": 0, **{v: 0.0 for v in VARIANTS}})
        d["documents"] += 1
        values = {}
        order = VARIANTS[i % len(VARIANTS):] + VARIANTS[:i % len(VARIANTS)]
        for v in order:
            t0 = time.perf_counter()
            values[v] = tier_values(comp[v][kind], text)
            s = time.perf_counter() - t0
            secs[v] += s
            d[v] += s
        differ += any(values[v] != values["set"] for v in VARIANTS)
    n = sum(d["documents"] for d in by_kind.values())
    r = {"documents": n, "differ": differ,
         "ms_per_doc": {v: round(1000 * secs[v] / max(1, n), 4) for v in VARIANTS},
         "by_kind": sorted(({"kind": k, "documents": d["documents"],
                             **{v: round(1000 * d[v] / d["documents"], 4) for v in VARIANTS}}
                            for k, d in by_kind.items()), key=lambda x: -x["set"]),
         "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
    out = config.RUNS / "gates" / "bench_prefilter.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r)[:3000])


if __name__ == "__main__":
    main()
