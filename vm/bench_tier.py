"""vm/bench_tier.py: the 200M tier's programs under one prefilter and one RE2 memory budget per run (D39).

    python vm/bench_tier.py VARIANT [--docs 3000]

  set8       the RE2 Set prefilter and RE2's default 8 MB per pattern (the code session B timed first)
  filter8    RE2's literal prefilter (FilteredRE2: a pattern is searched only when its required words are present)
  filter64   the same, 64 MB per pattern
  filter256  the same, 256 MB per pattern
  none256    no prefilter, 256 MB per pattern

One process per variant, so its memory is its own; each document runs through its own kind's tier program (the
kind classifier vm/trial.py kindclf trained) on the regions tier200 reads, in the steady state of one pass. The
values' hash must be the same for every variant: a prefilter only skips patterns that cannot match, and RE2's
memory budget changes only its speed. Appends to runs/gates/bench_tier.jsonl. Runs only on the VM (PR_ON_VM=1).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import re2  # noqa: E402

from refinery import config, kindclf, programs, tier200  # noqa: E402

VARIANTS = {"set8": ("set", 8), "filter8": ("filter", 8), "filter64": ("filter", 64), "filter256": ("filter", 256),
            "none256": ("none", 256)}


class Potential:
    """FilteredRE2 asked for the patterns that could match (Compiled.run calls prefilter.Match(raw))."""

    def __init__(self, f):
        self.f = f

    def Match(self, raw):  # noqa: N802  (the name Compiled.run calls)
        return self.f.Match(raw, True)


def options(mb: int):
    o = re2.Options()
    o.log_errors = False
    o.max_mem = mb << 20
    return o


def build(p: programs.Program, kind: str, mb: int) -> programs.Compiled:
    cp = programs.Compiled(p)
    o = options(mb)
    cp.rx = {n: re2.compile(x, options=o) for n, x in p.patterns.items()}
    if kind == "none":
        cp.prefilter = None
    elif kind == "filter":
        f = re2.Filter()
        for x in p.patterns.values():
            f.Add(x, o)
        f.Compile()
        cp.prefilter = Potential(f)
    return cp


def tier_values(cp: programs.Compiled, text: str) -> dict:
    out: dict = {}
    for a, b, where in tier200.regions(len(text)):
        if where == "tail" and all(f in out for f in cp.program.fields):
            break
        res, _ = cp.run(text, region=(a, b))
        for f, x in res.items():
            if x is not None and f not in out:
                out[f] = [x.value, x.start, x.end]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=sorted(VARIANTS))
    ap.add_argument("--docs", type=int, default=3000)
    a = ap.parse_args()
    if not config.on_vm():
        raise config.TooBigForThisPC("vm/bench_tier.py times the tier: it runs only on the VM (PR_ON_VM=1)")
    import fasttext
    import pyarrow.parquet as pq

    kind_of, mb = VARIANTS[a.variant]
    re2.purge()  # no compiled pattern shared with anything built before
    art = json.loads((config.RUNS / "home" / "labels" / "programs.json").read_text("utf-8"))
    progs = {k: build(p, kind_of, mb) for k, p in tier200.tier_programs(art).items()}
    texts = pq.read_table(config.RUNS / "home" / "building.parquet", columns=["text"])["text"].to_pylist()[:a.docs]
    clf = fasttext.load_model(str(config.RUNS / "trial" / "kind.bin"))
    kinds = [k[0] for k in kindclf.predict(clf, texts)]
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    secs: dict[str, list] = {}
    values = []
    t_all = time.perf_counter()
    for text, kind in zip(texts, kinds):
        if kind not in progs:
            continue
        t0 = time.perf_counter()
        values.append(tier_values(progs[kind], text))
        s = secs.setdefault(kind, [0, 0.0])
        s[0] += 1
        s[1] += time.perf_counter() - t0
    total = time.perf_counter() - t_all
    n = sum(v[0] for v in secs.values())
    r = {"variant": a.variant, "documents": n, "ms_per_doc": round(1000 * total / max(1, n), 4),
         "by_kind": sorted(({"kind": k, "documents": v[0], "ms_per_doc": round(1000 * v[1] / v[0], 4)}
                            for k, v in secs.items()), key=lambda x: -x["ms_per_doc"])[:6],
         "rss_before_mb": round(rss0 / 1024), "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
         "values_sha256": hashlib.sha256(json.dumps(values, sort_keys=True).encode("utf-8")).hexdigest()[:16]}
    out = config.RUNS / "gates" / "bench_tier.jsonl"
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(r) + "\n")
    print(json.dumps(r))


if __name__ == "__main__":
    main()
