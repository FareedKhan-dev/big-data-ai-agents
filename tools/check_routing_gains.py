"""tools/check_routing_gains.py: a light check of D45 on session B's development votes and the reader's answers
(1,500 documents, seconds of CPU).

Reads only files that are home; opens no Conductor (loop 3 is running). Prints the routing table per field, its
measure, and the best-value and accepted-and-right rates with and without the reader on the choices half."""
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from refinery import calibrate, labelling  # noqa: E402

B = ROOT / "runs" / "session_b" / "runs"
A = ROOT / "runs" / "session_a" / "runs" / "home"
spec = importlib.util.spec_from_file_location("readers_vm_check", ROOT / "vm" / "readers.py")
rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)


def lines(p):
    return [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()]


votes = lines(B / "trial" / "dev_votes.jsonl")
answers = {r["key"]: r for r in lines(B / "reader" / "dev_answers.jsonl")}
v1 = json.loads((B / "trial" / "release_v1.json").read_text("utf-8"))
v1 = {**v1, "record": {(a, b, c): (r, g) for a, b, c, r, g in v1["record"]}}
labels = {r["key"]: r for r in json.loads((ROOT / "runs/artifacts/core_development/v2.json").read_text("utf-8"))}
truth = json.loads((ROOT / "runs/review/truth.json").read_text("utf-8"))
schemas = {s["kind"]: s for s in json.loads((ROOT / "runs/artifacts/schemas/v4.json").read_text("utf-8"))}
keys = sorted({v["key"] for v in votes})
t = pq.read_table(A / "building.parquet", columns=["key", "text", "page_ends", "date"])
t = t.filter(pc.is_in(t["key"], value_set=pa.array(keys)))
texts = {r["key"]: r for r in t.to_pylist()}
docs = [{**texts[v["key"]], "kind": v["kind"]} for v in votes]
print(f"votes {len(votes)}, answers {len(answers)}, texts {len(texts)}, labels {len(labels)}")

fitted_with, table = rd.fit_with_reader(votes, docs, answers, schemas, v1, labels, truth)
print("thresholds with the reader (D44 features):", fitted_with["threshold_values"])
for f, cells in table.items():
    print(f"  {f:10s} measure={cells.get('measure')}",
          {s: (None if g is None else round(g, 3)) for s, g in sorted(cells.items()) if s != "measure"})

# the best-value rates, choices half, with and without the reader's candidates
choose, _ = labelling.dev_halves(list(labels))
kp = {v["key"]: v["kind_p"] for v in votes}
by_key = {d["key"]: d for d in docs}
with_reader = []
for v in votes:
    extra = rd.reader_cands(by_key[v["key"]], (answers.get(v["key"]) or {}).get("answer"), schemas)
    cands = {f: list(v["candidates"].get(f, [])) for f in set(v["candidates"]) | set(extra)}
    for f, cs in extra.items():
        cands[f] += [vars(c) for c in cs]
    with_reader.append({**v, "candidates": cands})
pick = lambda vs: [v for v in vs if v["key"] in set(choose)]  # noqa: E731
wo = calibrate.outcomes(calibrate.items_of(pick(votes), labels, kp), v1)
wi = calibrate.outcomes(calibrate.items_of(pick(with_reader), labels, kp), fitted_with)
n = Counter(r["field"] for r in wo)
bw, bi = Counter(r["field"] for r in wo if r["best"]), Counter(r["field"] for r in wi if r["best"])
print("best value right on the choices half, without and with the reader:")
for f in n:
    print(f"  {f:10s} {bw[f]:4d} -> {bi[f]:4d} of {n[f]}")
