"""scripts/exam_score.py: the exams' scores and the sealed verdicts (notes/hypotheses.md), after Stage 3's labels.

    python scripts/exam_score.py gold         exam 2 on the gold set, H1, H2, H3 and the kinds
    python scripts/exam_score.py population   exams 6 and 7: the judge corrected by the gold (PPI), and H5
    python scripts/exam_score.py card         every exam's result and the verdicts H1 to H7, with the seal checked

Systems on the gold documents (every value is the stored one, whatever its status, D43's follow-up):
  v2      the production record: session C and C2's pass, then the reader's overlay where the routing read
  v2pass  the pass alone, before the reader (version 2's programs, tagger and vote)
  v1      session B's exam pass with version 1 (runs/session_b/runs/lake/v1_exams)
  b4      Qwen3.5-4B reading each document's first 14,000 characters with the reader's prompt (session B)
  tier    the cheap tier's record (positions, the date and identifier normalized)

Outcomes follow refinery/exams.outcome: a value of ours outside what the gold saw, or a 'not stated' the gold saw only
part of, is unscorable and counted. A gold field the review could not settle (skipped) or has not read yet is unscorable.
Intervals: two-stage bootstrap by shard then document (10,000 resamples, seed 0), the design effect printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from refinery import config, examdata, exams, lake, population, readers, stats  # noqa: E402
from refinery.matching import CORE_FIELDS  # noqa: E402

DOCS = config.RUNS / "session_a" / "runs" / "pools" / "docs.json"
EX = config.RUNS / "exams"
GOLD = EX / "gold" / "gold.json"
B_HOME = config.RUNS / "session_b" / "runs"
V1_LAKE = B_HOME / "lake" / "v1_exams"
B4 = B_HOME / "reader" / "baseline_4b.jsonl"
N_BOOT = 10_000


def lists() -> dict:
    return json.loads(DOCS.read_text("utf-8"))


def in_spans(start, spans) -> bool:
    return start is None or any(a <= start < b for a, b in spans)


def outcomes_for(values: dict[str, tuple], g: dict) -> dict[str, str]:
    """field -> outcome of our (value, start) against the gold record g."""
    out = {}
    for f in CORE_FIELDS:
        gf = g["fields"][f]
        if gf["status"] in ("skip", "unread"):
            out[f] = "unscorable"
            continue
        ours, start = values.get(f, (None, None))
        out[f] = exams.outcome(f, ours, gf["truth"] if gf["status"] == "found" else None,
                               in_view=in_spans(start, g["spans"]), saw_whole=g["whole"])
    return out


def stored_system(keys, roots) -> dict[str, dict[str, tuple]]:
    st = examdata.stored_values(keys, roots)
    return {k: {f: (examdata.value_of(r), r.get("start")) for f, r in st.get(k, {}).items()} for k in keys}


def b4_system(keys) -> dict[str, dict[str, tuple]]:
    """The 4B's answers: a JSON object per document, each field {value, quote} or null (vm/readers.py baseline)."""
    want, out = set(keys), {}
    for line in B4.read_text("utf-8").splitlines():
        r = json.loads(line)
        if r["key"] not in want:
            continue
        try:
            a = json.loads(r["answer"]) if isinstance(r["answer"], str) else (r["answer"] or {})
        except ValueError:
            a = {}
        vals = {}
        for f in CORE_FIELDS:
            x = a.get(f) if isinstance(a, dict) else None
            v = x.get("value") if isinstance(x, dict) else (x if isinstance(x, (str, list)) else None)
            vals[f] = (v if v not in ("", [], None) else None, None)  # it read only the first 14,000 characters
        out[r["key"]] = vals
    return out


def tier_system(keys, rows) -> dict[str, dict[str, tuple]]:
    tier = examdata.tier_rows(keys)
    out = {}
    for k in keys:
        if k in tier and k in rows:
            vals = examdata.tier_values(tier[k], rows[k]["text"])
            out[k] = {f: (vals[f], tier[k].get(f"{f}_start")) for f in CORE_FIELDS}
    return out


def f1_interval(keys, outs: dict[str, dict[str, str]]) -> dict:
    ks = [k for k in keys if k in outs]
    if not ks:
        return {"n": 0}
    b = stats.cluster_bootstrap([examdata.shard_of(k) for k in ks], [exams.doc_counts(outs[k].values()) for k in ks],
                                exams.f1_of, n=N_BOOT)
    c = exams.tally(o for k in ks for o in outs[k].values())
    return {**exams.prf(c), "documents": len(ks), "f1_low": b["low"], "f1_high": b["high"],
            "design_effect": b["design_effect"],
            "by_field": {f: exams.prf(exams.tally(outs[k][f] for k in ks)) for f in CORE_FIELDS}}


def paired(keys, a: dict, b: dict, fn) -> dict:
    ks = [k for k in keys if k in a and k in b]
    rows = [exams.doc_counts(a[k].values()) + exams.doc_counts(b[k].values()) for k in ks]
    out = stats.cluster_bootstrap([examdata.shard_of(k) for k in ks], rows, fn, n=N_BOOT)
    out["documents"] = len(ks)
    return out


def kinds_report(keys, gold: dict) -> dict:
    """Our kind (the 10M lake's documents table) against the gold kind, with the classifier's stated chance."""
    by_shard = defaultdict(set)
    for k in keys:
        by_shard[examdata.shard_of(k)].add(k)
    ours = {}
    import pyarrow.parquet as pq
    for shard, ks in by_shard.items():
        for root in examdata.lakes()[:2]:
            p = lake.path_for(root, "documents", shard)
            if p.exists():
                for r in pq.read_table(p, columns=["key", "kind", "kind_p"]).to_pylist():
                    if r["key"] in ks:
                        ours[r["key"]] = (r["kind"], r["kind_p"])
    pairs = [(gold[k]["fields"]["kind"]["truth"], ours[k][0], ours[k][1]) for k in keys
             if k in ours and gold[k]["fields"]["kind"]["status"] == "found"]
    if not pairs:
        return {"n": 0}
    from sklearn.metrics import cohen_kappa_score, f1_score
    g, o, p = zip(*pairs)
    right = [a == b for a, b in zip(g, o)]
    return {"n": len(pairs), "accuracy": sum(right) / len(pairs), "macro_f1": f1_score(g, o, average="macro"),
            "kappa": cohen_kappa_score(g, o), "ece": stats.ece(list(p), right),
            "confusions": Counter(f"{a} -> {b}" for a, b in zip(g, o) if a != b).most_common(12)}


def step_gold() -> dict:
    gold = json.loads(GOLD.read_text("utf-8"))
    d = lists()
    gr = [k for k in d["gold_random"] if k in gold]
    gs = [k for k in json.loads((EX / "gold" / "spread.json").read_text("utf-8"))["keys"] if k in gold] \
        if (EX / "gold" / "spread.json").exists() else []
    gn = [k for k in d["new_gold"] if k in gold]
    tenm = gr + gs
    rows = examdata.exam_rows(list(gold))
    systems = {"v2": stored_system(tenm, examdata.lakes()), "v2pass": stored_system(tenm, examdata.lakes()[:2]),
               "v1": stored_system(tenm, [V1_LAKE]), "b4": b4_system(gr),
               "tier": tier_system(gr + gn, rows)}
    outs = {s: {k: outcomes_for(v, gold[k]) for k, v in vals.items() if k in gold} for s, vals in systems.items()}
    rep: dict = {"gold_documents": {"random": len(gr), "spread": len(gs), "new": len(gn)}}
    rep["systems"] = {s: {"random_400": f1_interval(gr, outs[s]), "gold_640": f1_interval(tenm, outs[s])}
                      for s in ("v2", "v2pass", "v1")}
    rep["systems"]["b4"] = {"random_400": f1_interval(gr, outs["b4"])}
    rep["systems"]["tier"] = {"random_400": f1_interval(gr, outs["tier"]), "new_200": f1_interval(gn, outs["tier"])}
    # H1: our F1 over the 4B's on the 400 random, paired by document; and the GPU seconds per document
    h1 = paired(gr, outs["v2"], outs["b4"], exams.ratio_of_f1)
    rep["h1"] = {"ratio": h1["point"], "low": h1["low"], "high": h1["high"], "design_effect": h1["design_effect"],
                 "documents": h1["documents"], "f1_verdict": stats.verdict(h1["low"], h1["high"], 0.95, "at_least")}
    # H2: version 2 against version 1 on the 640, the pass alone (the release's own change), the overlay beside it
    h2 = paired(tenm, outs["v2pass"], outs["v1"], exams.diff_of_f1)
    h2o = paired(tenm, outs["v2"], outs["v1"], exams.diff_of_f1)
    rep["h2"] = {"difference": h2["point"], "low_one_sided": h2["low_one"], "low": h2["low"], "high": h2["high"],
                 "design_effect": h2["design_effect"], "documents": h2["documents"],
                 "verdict": stats.verdict(h2["low_one"], h2["high_one"], 0.0, "above"),
                 "with_the_reader_overlay": {"difference": h2o["point"], "low_one_sided": h2o["low_one"]}}
    # H3: the accepted core values of version 2 on the 400 random
    st = examdata.stored_values(gr)
    acc = [(k, f) for k in gr for f in CORE_FIELDS if (st.get(k, {}).get(f) or {}).get("status") == "accepted"]
    rep["h3"] = {"accepted_values": len(acc), "verdict": "not testable: no core value was accepted (D42)"
                 if not acc else None}
    # the chance the vote gives each value against its outcome (risk-coverage), v2 on the 400 random
    ch, ok = [], []
    for k in gr:
        for f in CORE_FIELDS:
            r = st.get(k, {}).get(f)
            o = outs["v2"].get(k, {}).get(f)
            if r and r.get("prob") is not None and examdata.value_of(r) is not None and o in ("right", "wrong", "invented"):
                ch.append(float(r["prob"]))
                ok.append(o == "right")
    rep["risk_coverage_v2"] = exams.risk_coverage(ch, ok)
    rep["kinds"] = {"random_400": kinds_report(gr, gold), "gold_640": kinds_report(tenm, gold)}
    EX.mkdir(parents=True, exist_ok=True)
    (EX / "outcomes.json").write_text(json.dumps(outs), encoding="utf-8")
    (EX / "gold_scores.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return rep


JUDGE = EX / "judge"
GOOD = ("right", "absent")  # core-field accuracy: a value right, or a 'not stated' that is true


def judged(side: str) -> dict[str, dict]:
    p = JUDGE / f"{side}.jsonl"
    return {r["key"]: r for r in (json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip())}


def views(keys) -> dict[str, tuple[bool, list]]:
    """The view the gold labellers and the judge read (the first 8,000 tokens and the last page), per document."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from exam_gold import view_spans

    out = {}
    for k, r in examdata.exam_rows(list(keys)).items():
        out[k] = view_spans(readers.Doc(key=k, text=r["text"], page_ends=r["page_ends"]))
    return out


def start_of(rec: dict, f: str):
    p = (rec.get("places") or {}).get(f)
    return p[0] if isinstance(p, (list, tuple)) and p else None


def judge_outcomes(rec: dict, whole: bool, spans: list) -> dict[str, str]:
    """The judge's reading scored under the sealed rules: its document value of each field against our value, a
    field outside its view set aside as the gold's scoring does. A field the judge gave no ruling for is left out."""
    out = {}
    for f in CORE_FIELDS:
        v = (rec.get("verdicts") or {}).get(f)
        if not isinstance(v, dict) or "document_value" not in v:
            continue
        dv = v.get("document_value")
        if dv in ("", []):
            dv = None
        if dv is not None and not isinstance(dv, (str, list)):
            dv = str(dv)
        out[f] = exams.outcome(f, rec["values"].get(f), dv, in_view=in_spans(start_of(rec, f), spans),
                               saw_whole=whole)
    return out


def gold_outcomes(rec: dict, g: dict) -> dict[str, str]:
    """The gold's outcome of the very values the judge saw."""
    return outcomes_for({f: (rec["values"].get(f), start_of(rec, f)) for f in CORE_FIELDS}, g)


def side_rows(keys, jo: dict, go: dict, field: str | None = None):
    """Per document [y, f on the gold, items on the gold, f elsewhere, items elsewhere] for PPI and the bootstrap, and
    the item lists for PPI++'s weight. On a gold document only the fields both the gold and the judge can score."""
    groups, rows, y_i, fg_i, fr_i = [], [], [], [], []
    fields = [field] if field else list(CORE_FIELDS)
    for k in keys:
        if k not in jo:
            continue
        j = jo[k]
        if k in go:
            items = [f for f in fields if j.get(f, "unscorable") != "unscorable"
                     and go[k].get(f, "unscorable") != "unscorable"]
            y = [go[k][f] in GOOD for f in items]
            fv = [j[f] in GOOD for f in items]
            rows.append([sum(y), sum(fv), len(items), 0.0, 0.0])
            y_i += y
            fg_i += fv
        else:
            items = [f for f in fields if j.get(f, "unscorable") != "unscorable"]
            fv = [j[f] in GOOD for f in items]
            rows.append([0.0, 0.0, 0.0, sum(fv), len(items)])
            fr_i += fv
        groups.append(examdata.shard_of(k))
    return groups, rows, y_i, fg_i, fr_i


def _ratio(a: int, b: int):
    return (lambda s: s[a] / s[b] if s[b] else float("nan"))


def _judge_all(s) -> float:
    n = s[2] + s[4]
    return (s[1] + s[3]) / n if n else float("nan")


def accuracy(keys, jo: dict, go: dict, field: str | None = None) -> dict:
    """The judge alone, the gold alone and the judge corrected by the gold (PPI++), each with its two-stage interval."""
    groups, rows, y_i, fg_i, fr_i = side_rows(keys, jo, go, field)
    if not y_i or not fr_i:
        return {"documents": len(rows), "gold_items": len(y_i), "note": "too few items"}
    lam = population.ppi_lambda(y_i, fg_i, fr_i)
    gold_rows = [(g, r) for g, r in zip(groups, rows) if r[2]]
    ppi = stats.cluster_bootstrap(groups, rows, population.statistic(lam), n=N_BOOT)
    gold_only = stats.cluster_bootstrap([g for g, _ in gold_rows], [r for _, r in gold_rows], _ratio(0, 2), n=N_BOOT)
    judge_only = stats.cluster_bootstrap(groups, rows, _judge_all, n=N_BOOT)
    keep = ("point", "low", "high", "low_one", "high_one", "design_effect")
    return {"documents": len(rows), "gold_documents": len(gold_rows), "gold_items": len(y_i),
            "other_items": len(fr_i), "lam": lam, "ppi": {k: ppi[k] for k in keep},
            "gold_only": {k: gold_only[k] for k in keep}, "judge_only": {k: judge_only[k] for k in keep},
            "judge_on_gold_documents": sum(fg_i) / len(fg_i), "gold_on_gold_documents": sum(y_i) / len(y_i),
            "ppi_classical": population.ppi_mean(y_i, fg_i, fr_i, lam=lam)}


def two_sample(ga, va, gb, vb, fn, n: int = N_BOOT, seed: int = config.SEED) -> dict:
    """The exams' two-stage bootstrap (shards, then documents within them) drawn within each of two disjoint
    samples, and fn(summed rows of A, summed rows of B) on each resample (H5's drop, the judge's error on each side)."""
    import numpy as np

    def prep(groups, values):
        v = np.asarray(values, dtype=np.float64)
        by: dict = {}
        for i, g in enumerate(groups):
            by.setdefault(g, []).append(i)
        keys = sorted(by, key=str)
        sizes = np.array([len(by[k]) for k in keys])
        flat = np.array([i for k in keys for i in by[k]])
        return v, sizes, flat, np.concatenate([[0], np.cumsum(sizes)[:-1]])

    a, b = prep(ga, va), prep(gb, vb)
    rng = np.random.default_rng(seed)

    def draw(p):
        v, sizes, flat, offsets = p
        s = rng.integers(0, len(sizes), len(sizes))
        m = sizes[s]
        within = (rng.random(int(m.sum())) * np.repeat(m, m)).astype(np.int64)
        return v[flat[np.repeat(offsets[s], m) + within]].sum(axis=0)

    out = np.array([fn(draw(a), draw(b)) for _ in range(n)])
    ok = out[~np.isnan(out)]
    lo, hi, lo1, hi1 = (float(x) for x in np.percentile(ok, [2.5, 97.5, 5.0, 95.0]))
    return {"point": float(fn(a[0].sum(axis=0), b[0].sum(axis=0))), "low": lo, "high": hi, "low_one": lo1,
            "high_one": hi1, "resamples": n, "undefined": int(n - len(ok))}


def step_population() -> dict:
    """Exam 6 (the 10M's production record over the 3,400 random exam documents, corrected by the 400 random gold
    documents), exam 7 and H5 (the cheap tier on the 3,400 against the 1,700 new documents, scored by the same
    judge; the 200 new gold documents check that the judge errs alike on both sides)."""
    gold = json.loads(GOLD.read_text("utf-8"))
    d = lists()
    gr, gn = set(d["gold_random"]), set(d["new_gold"])
    sides = {s: judged(s) for s in ("c10m", "tier10m", "tiernew")}
    keys = {"c10m": [k for k in d["exam_random"] if k in sides["c10m"]],
            "tier10m": [k for k in d["exam_random"] if k in sides["tier10m"]],
            "tiernew": [k for k in d["new_docs"] if k in sides["tiernew"]]}
    vw = views(set().union(*keys.values()))
    jo, go = {}, {}
    for s, ks in keys.items():
        g_set = gr if s != "tiernew" else gn
        jo[s] = {k: judge_outcomes(sides[s][k], *vw[k]) for k in ks if k in vw}
        go[s] = {k: gold_outcomes(sides[s][k], gold[k]) for k in ks if k in g_set and k in gold}
    raw = {s: Counter((v or {}).get("verdict") for r in sides[s].values() for v in (r.get("verdicts") or {}).values()
                      if isinstance(v, dict)) for s in sides}
    rep: dict = {"judged_documents": {s: len(v) for s, v in jo.items()},
                 "judge_raw_verdicts": {s: dict(c) for s, c in raw.items()},
                 "judge_scored_outcomes": {s: dict(Counter(o for x in jo[s].values() for o in x.values()))
                                           for s in jo}}
    rep["exam6_c10m"] = accuracy(keys["c10m"], jo["c10m"], go["c10m"])
    rep["exam6_c10m"]["by_field"] = {f: {k: v for k, v in accuracy(keys["c10m"], jo["c10m"], go["c10m"], f).items()
                                         if k in ("ppi", "gold_only", "judge_only", "lam")} for f in CORE_FIELDS}
    rep["tier_10m"] = accuracy(keys["tier10m"], jo["tier10m"], go["tier10m"])
    rep["tier_new"] = accuracy(keys["tiernew"], jo["tiernew"], go["tiernew"])
    # H5: the judge's accuracy on the 10M minus on the new documents, each side resampled within itself
    ga, ra, *_ = side_rows(keys["tier10m"], jo["tier10m"], {})
    gb, rb, *_ = side_rows(keys["tiernew"], jo["tiernew"], {})
    drop = two_sample(ga, ra, gb, rb, lambda a, b: a[3] / a[4] - b[3] / b[4] if a[4] and b[4] else float("nan"))
    lam_a, lam_b = rep["tier_10m"]["lam"], rep["tier_new"]["lam"]
    ga2, ra2, *_ = side_rows(keys["tier10m"], jo["tier10m"], go["tier10m"])
    gb2, rb2, *_ = side_rows(keys["tiernew"], jo["tiernew"], go["tiernew"])
    drop_ppi = two_sample(ga2, ra2, gb2, rb2,
                          lambda a, b: population.statistic(lam_a)(a) - population.statistic(lam_b)(b))
    # the judge's error (its accuracy minus the gold's) on the 400 random 10M gold documents and the 200 new ones
    ea = [(g, r) for g, r in zip(ga2, ra2) if r[2]]
    eb = [(g, r) for g, r in zip(gb2, rb2) if r[2]]
    err = two_sample([g for g, _ in ea], [r for _, r in ea], [g for g, _ in eb], [r for _, r in eb],
                     lambda a, b: (a[1] - a[0]) / a[2] - (b[1] - b[0]) / b[2] if a[2] and b[2] else float("nan"))
    rep["h5"] = {"drop": drop, "verdict": stats.verdict(drop["low_one"], drop["high_one"], 0.05, "at_most"),
                 "drop_corrected_by_the_gold": drop_ppi,
                 "judge_error_10m_gold": (sum(r[1] - r[0] for _, r in ea) / sum(r[2] for _, r in ea)) if ea else None,
                 "judge_error_new_gold": (sum(r[1] - r[0] for _, r in eb) / sum(r[2] for _, r in eb)) if eb else None,
                 "judge_error_difference": err}
    (EX / "population.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return rep


CUAD_GOLD = config.ROOT / "data" / "cuad" / "gold.json"
CUAD_LAKE = B_HOME / "lake" / "v1_cuad"
C_HOMES = (config.RUNS / "session_c" / "runs", config.RUNS / "session_c2" / "runs")
B4_SECONDS = 0.381  # the 4B baseline's card seconds per document (session B, vm/readers.py baseline)


def cuad_score() -> dict:
    """Exam 3 under the sealed mapping (refinery/cuad.py): any of the lawyers' spans counts as the answer; issuer is
    right when it names one of the parties; a date that did not parse is unscorable; governing law only where our
    kind has a field named for it."""
    from refinery import cuad, matching
    from refinery.conductor import Conductor

    g = json.loads(CUAD_GOLD.read_text("utf-8"))
    keys = sorted(g)
    gov = {k: v for k, v in cuad.governing_fields(Conductor().artifact("schemas")[1]).items() if v}
    gov_fields = sorted({f for v in gov.values() for f in v})
    st = examdata.stored_values(keys, [CUAD_LAKE], fields=("title", "date", "issuer", *gov_fields))
    import pyarrow.parquet as pq
    kinds = {r["key"]: r["kind"] for r in pq.read_table(lake.path_for(CUAD_LAKE, "documents", cuad.SHARD),
                                                        columns=["key", "kind"]).to_pylist()}
    out = {"contracts": len(keys), "read": len(kinds)}
    for f in ("title", "date", "issuer"):
        c = Counter()
        for k in keys:
            if f not in g[k]:
                c["unscorable"] += 1
                continue
            ours, ans = examdata.value_of(st.get(k, {}).get(f)), g[k][f]
            if ans is None:
                c["absent" if ours is None else "invented"] += 1
            elif ours is None:
                c["missed"] += 1
            else:
                c["right" if any(matching.outcome(f, ours, a) == "right" for a in ans) else "wrong"] += 1
        out[f] = exams.prf(c)
    meas = [k for k in keys if kinds.get(k) in gov and g[k].get("governing_law")]
    right = sum(1 for k in meas for f in gov[kinds[k]]
                if any(matching.outcome("title", examdata.value_of(st.get(k, {}).get(f)), a) == "right"
                       for a in g[k]["governing_law"]))
    out["governing_law"] = {"kinds_with_a_field": gov, "measurable_contracts": len(meas), "right": right,
                            "kinds_of_the_contracts": dict(Counter(kinds.values()).most_common())}
    return out


def code_checks(sample: int = 100) -> dict:
    """Exam 5: the pass asserts each document's split (every character placed, every table number in a cell); a
    document that fails goes to the failures table. Here, a seeded sample of the 10M lake's shards home is checked
    again whole (lake.check_shard: tables present, spans inside, ledger sums)."""
    import random

    fails, docs = [], 0
    for h in C_HOMES:
        p = h / "pass" / "failures.jsonl"
        if p.exists():
            fails += [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()]
    shards = sorted({f"{p.parent.name}/{p.stem}" for h in C_HOMES
                     for p in (h / "lake" / "c" / "documents").glob("*/*.parquet")})
    rng = random.Random(config.SEED)
    pick = rng.sample(shards, min(sample, len(shards)))
    problems = []
    for s in pick:
        root = next(h / "lake" / "c" for h in C_HOMES if lake.path_for(h / "lake" / "c", "documents", s).exists())
        problems += lake.check_shard(root, s)
        docs += lake.read(root, "documents", s).num_rows
    return {"pass_failures": len(fails), "failure_kinds": dict(Counter(str(f.get("error", ""))[:60] for f in fails)
                                                               .most_common(8)),
            "shards_home": len(shards), "shards_checked": len(pick), "documents_checked": docs,
            "problems": len(problems), "first_problems": problems[:10]}


def weak_spots() -> dict:
    """Exam 8: exam 2 (version 2's F1 on the 640 gold documents) and the judge's accuracy on the 3,400 (exam 6) and
    the 1,700 new (the tier, exam 7), split by scans, cut-off files, long files, websites no builder saw and the
    crawl's year."""
    from urllib.parse import urlparse

    import pyarrow.parquet as pq

    d = lists()
    outs = json.loads((EX / "outcomes.json").read_text("utf-8"))
    gold = json.loads(GOLD.read_text("utf-8"))
    ten = [k for k in d["gold_random"] if k in gold] + \
        [k for k in json.loads((EX / "gold" / "spread.json").read_text("utf-8"))["keys"] if k in gold]
    seen = {urlparse(u).hostname for u in pq.read_table(config.RUNS / "session_a" / "runs" / "home" / "building.parquet",
                                                         columns=["url"]).column("url").to_pylist() if u}
    every = set(ten) | set(d["exam_random"]) | set(d["new_docs"])
    rows = examdata.exam_rows(list(every))

    def slices(k):
        r = rows.get(k)
        if r is None:
            return []
        year = (r.get("dump") or "")[8:12]
        return [f"extractor={r.get('extractor')}", f"cut_off={bool(r.get('is_truncated'))}",
                f"long={'yes' if (r.get('token_count') or 0) > 8_000 else 'no'}",
                f"website_seen={urlparse(r.get('url') or '').hostname in seen}", f"crawl_year={year}"]

    out: dict = {"exam2_v2_f1": {}, "exam6_judge": {}, "exam7_tier_new_judge": {}}
    by = defaultdict(list)
    for k in ten:
        for s in slices(k):
            by[s].append(k)
    for s, ks in sorted(by.items()):
        x = f1_interval(ks, outs["v2"])
        out["exam2_v2_f1"][s] = {"documents": x.get("documents"), "f1": x.get("f1"), "low": x.get("f1_low"),
                                 "high": x.get("f1_high")}
    pop_vw = views(every)
    for side, key, name in (("c10m", "exam_random", "exam6_judge"), ("tiernew", "new_docs", "exam7_tier_new_judge")):
        jd = judged(side)
        by = defaultdict(list)
        for k in d[key]:
            if k in jd and k in pop_vw:
                for s in slices(k):
                    by[s].append(k)
        for s, ks in sorted(by.items()):
            jo = {k: judge_outcomes(jd[k], *pop_vw[k]) for k in ks}
            g, r, *_ = side_rows(ks, jo, {})
            b = stats.cluster_bootstrap(g, r, _judge_all, n=2_000)
            out[name][s] = {"documents": len(ks), "accuracy": b["point"], "low": b["low"], "high": b["high"]}
    return out


GPU_LEDGER = config.RUNS / "gpu" / "ledger.jsonl"
PROD_VMS = (5, 6)  # sessions C (Dec 17) and C2 (Dec 18), the production pass, as runs/gpu/ledger.jsonl numbers them
SUMMARY = config.RUNS / "pass_summary.json"  # scripts/pass_summary.py


def vm_hours() -> dict[int, float]:
    """Every rented card's running hours, create to delete (a card not deleted yet counts to now)."""
    import time

    ev = [json.loads(x) for x in GPU_LEDGER.read_text("utf-8").splitlines() if x.strip()]
    made = {e["vm"]: e["t"] for e in ev if e.get("event") == "create"}
    gone = {e["vm"]: e["t"] for e in ev if e.get("event") == "delete"}
    return {v: ((gone.get(v) or time.time()) - t) / 3600 for v, t in made.items()}


def h1_time() -> dict:
    """H1's time condition: the production sessions' card seconds (every billed hour of C and C2) per document of the
    full stage, against the 4B's 0.381 GPU seconds a document (session B's baseline); the all-in figure counts every
    card hour of the project. Sealed bar: under 1/100 of the 4B's time."""
    if not SUMMARY.exists():
        return {"note": "pending: scripts/pass_summary.py"}
    docs = json.loads(SUMMARY.read_text("utf-8"))["full"]["documents"]
    hours = vm_hours()
    prod, every = sum(hours.get(v, 0.0) for v in PROD_VMS), sum(hours.values())
    per, per_all = prod * 3600 / docs, every * 3600 / docs
    return {"documents": docs, "production_hours": round(prod, 3), "all_hours": round(every, 3),
            "seconds_per_document": per, "all_in_seconds_per_document": per_all,
            "b4_seconds_per_document": B4_SECONDS, "ratio": per / B4_SECONDS, "all_in_ratio": per_all / B4_SECONDS,
            "under_one_hundredth": per / B4_SECONDS < 0.01}


def h7_explore(fracs=(0.05, 0.10, 0.25), n: int = 2_000) -> dict:
    """H7 cannot be tested as sealed: nothing is accepted (D42), so no field can end 'right and accepted'. Exploratory
    instead: a field is fixed when the pass's stored value is not right on the gold and the text reader's value, kept
    by the readers' own checks, is right. On the gold documents the reader read in full after the pass, the hard
    documents are routed within each budget (a share of their summed reader cost, route's own unit) by expected gain
    with the gains table session C2 used, and by lowest chance; the paired difference in fields fixed is bootstrapped
    by shard, then document."""
    from refinery import route, textreader

    answers = {}
    for h in C_HOMES:
        p = h / "production" / "exam_reader_answers.jsonl"
        if p.exists():
            for line in p.read_text("utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    answers[r["key"]] = r["answer"]
    gold = json.loads(GOLD.read_text("utf-8"))
    d = lists()
    sp = EX / "gold" / "spread.json"
    keys = [k for k in d["gold_random"] if k in gold]
    keys += [k for k in json.loads(sp.read_text("utf-8"))["keys"] if k in gold] if sp.exists() else []
    keys = [k for k in keys if answers.get(k)]
    if not keys:
        done = (C_HOMES[-1] / "production" / "pass.json").exists()
        return {"note": "not measured: session C2's pass wrote no exam reads (D72)" if done
                else "pending: the exam reader's answers come home with the pass"}
    rows = examdata.exam_rows(keys)
    st = examdata.stored_values(keys, examdata.lakes()[:2])  # the pass alone, before any overlay
    table = json.loads((C_HOMES[-1] / "production" / "gains_v2.json").read_text("utf-8"))
    docs, fixed = [], {}
    for k in keys:
        r = rows[k]
        doc = readers.Doc(key=k, text=r["text"], page_ends=r["page_ends"])
        vals = textreader.check(doc, answers[k])
        before = outcomes_for({f: (examdata.value_of(x), x.get("start")) for f, x in st.get(k, {}).items()},
                              gold[k])
        after = outcomes_for({f: (v.value, v.start) for f, v in vals.items() if v.status == "found"}, gold[k])
        fixed[k] = sum(1 for f in CORE_FIELDS if before[f] != "right" and after[f] == "right")
        docs.append({"key": k, "chars": len(r["text"]),
                     "fields": {f: (x.get("status"), x.get("prob")) for f, x in st.get(k, {}).items()
                                if f in CORE_FIELDS}})
    hard = [x for x in docs if any(s not in lake.SETTLED for s, _ in x["fields"].values())]
    total_cost = sum(route.cost(x["chars"]) for x in hard)
    # route.select's own order: gain per cost (documents with a gain only), or the lowest chance first
    order = {"gain": [x["key"] for x in sorted(hard, key=lambda x: (-route.doc_gain(table, x["fields"]) /
                                                                    route.cost(x["chars"]), x["key"]))
                      if route.doc_gain(table, x["fields"]) > 0],
             "lowest": [x["key"] for x in sorted(hard, key=lambda x: (route.lowest(x["fields"]), x["key"]))]}
    rep: dict = {"documents": len(keys), "hard": len(hard), "fields_fixed_if_all_read": sum(fixed.values()),
                 "documents_with_a_fix": sum(1 for v in fixed.values() if v)}

    def compare(pick: dict) -> dict:
        rows_b = [[fixed[x["key"]] * (x["key"] in pick["gain"]), fixed[x["key"]] * (x["key"] in pick["lowest"])]
                  for x in docs]
        b = stats.cluster_bootstrap([examdata.shard_of(x["key"]) for x in docs], rows_b, lambda s: s[0] - s[1], n=n)
        return {"routed_gain": len(pick["gain"]), "routed_lowest": len(pick["lowest"]),
                "fixed_gain": sum(r_[0] for r_ in rows_b), "fixed_lowest": sum(r_[1] for r_ in rows_b),
                "difference": b["point"], "low_one": b["low_one"], "high_one": b["high_one"],
                "design_effect": b["design_effect"],
                "verdict_exploratory": stats.verdict(b["low_one"], b["high_one"], 0.0, "above")}

    for frac in fracs:
        k_docs = round(frac * len(docs))  # the sealed wording: a share of the documents, each rule's first k_docs
        rep[f"documents_{frac:.2f}"] = compare({rule: set(order[rule][:k_docs]) for rule in order})
        # route's own unit: the same share of the hard documents' summed reader cost
        rep[f"cost_{frac:.2f}"] = compare({rule: set(route.select(hard, frac * total_cost, table, rule))
                                           for rule in order})
    return rep


WIDEN_FIELDS = ("title", "issuer", "place", "identifier")  # a value that is its own span (dates and authors are not)


def widen(text: str, s: int, e: int) -> tuple[int, int]:
    """A span grown to whole words: its start moves back while the characters on both sides of it are letters or
    digits, and its end moves forward the same way."""
    while 0 < s < len(text) and text[s - 1].isalnum() and text[s].isalnum():
        s -= 1
    while 0 < e < len(text) and text[e - 1].isalnum() and text[e].isalnum():
        e += 1
    return s, e


def widen_explore() -> dict:
    """Exploratory, after exams 1 and 6 found stored titles cut inside a word ('SERVATION', 'PARTMENT OF ENERGY'): the
    tagger's decoder starts a span at its first tagged word piece (tagger.decode). Every stored title, issuer, place
    and identifier whose value is its own span is grown to whole words and scored again under the sealed rules, on the
    400 random gold documents (paired with the stored values) and on the registry documents (H6's titles, the point
    only). No stored value changes: the 10M's texts are on no machine now, so this measures what the fix would give."""
    from refinery import registries

    def grown(keys, rows, st):
        out, changed = {}, Counter()
        for k in keys:
            t = (rows.get(k) or {}).get("text") or ""
            vals = {}
            for f, r in st.get(k, {}).items():
                v, s, e = examdata.value_of(r), r.get("start"), r.get("end")
                vals[f] = (v, s)
                if (f in WIDEN_FIELDS and isinstance(v, str) and s is not None and e is not None
                        and t[s:e].strip() == v.strip()):
                    s2, e2 = widen(t, s, e)
                    if (s2, e2) != (s, e):
                        vals[f] = (t[s2:e2].strip(), s2)
                        changed[f] += 1
            out[k] = vals
        return out, changed

    gold = json.loads(GOLD.read_text("utf-8"))
    gr = [k for k in lists()["gold_random"] if k in gold]
    rows = examdata.exam_rows(gr)
    st = examdata.stored_values(gr, examdata.lakes())
    wide_vals, changed = grown(gr, rows, st)
    base = {k: outcomes_for({f: (examdata.value_of(r), r.get("start")) for f, r in st.get(k, {}).items()}, gold[k])
            for k in gr}
    wide = {k: outcomes_for(wide_vals[k], gold[k]) for k in gr}
    fb, fw = f1_interval(gr, base), f1_interval(gr, wide)
    pair = paired(gr, wide, base, exams.diff_of_f1)
    rep = {"gold_400": {"values_grown": dict(changed), "f1_stored": fb["f1"], "f1_grown": fw["f1"],
                        "difference": pair["point"], "low_one": pair["low_one"], "high_one": pair["high_one"],
                        "by_field": {f: (fb["by_field"][f]["f1"], fw["by_field"][f]["f1"]) for f in CORE_FIELDS}}}
    # H6's titles, grown the same way (exam 1's comparison and condition, the point only)
    import exam_registries as er

    reg = er.registry_docs()
    rrows = examdata.exam_rows(reg)
    ids = er.identify(reg, rrows)
    rst = examdata.stored_values(list(reg), er.lakes(), ("title",))
    rwide, rchanged = grown(list(reg), rrows, rst)
    look = registries.Lookup()
    hits = {"stored": [], "grown": []}
    for k, v in ids.items():
        hit = look.cached(v["source"], v["id"]) if v["id"] else None
        if not hit or hit.get("status") != "answered":
            continue
        rec = hit["record"]
        if not (rec.get("title") and registries.title_in_text(rec["title"], rrows[k].get("text") or "")):
            continue
        before = examdata.value_of((rst.get(k) or {}).get("title"))
        after = (rwide.get(k) or {}).get("title", (None, None))[0]
        hits["stored"].append(registries.compare({"title": before}, rec).get("title") == "right")
        hits["grown"].append(registries.compare({"title": after}, rec).get("title") == "right")
    rep["h6_titles"] = {"documents": len(hits["stored"]), "titles_grown": rchanged.get("title", 0),
                        "share_stored": sum(hits["stored"]) / max(1, len(hits["stored"])),
                        "share_grown": sum(hits["grown"]) / max(1, len(hits["grown"]))}
    return rep


def gpu_seconds() -> dict:
    """H1's time condition: the production card seconds per 10M document against the 4B's 0.381."""
    rep = {}
    for h in C_HOMES:
        p = h / "production" / "pass.json"
        if p.exists():
            rep[h.parent.name] = json.loads(p.read_text("utf-8"))
    return rep


def step_card() -> dict:
    import subprocess

    card: dict = {}
    gs = json.loads((EX / "gold_scores.json").read_text("utf-8"))
    pop = json.loads((EX / "population.json").read_text("utf-8")) if (EX / "population.json").exists() else {}
    q = json.loads((EX / "questions" / "grades.json").read_text("utf-8"))
    reg = json.loads((EX / "registries.json").read_text("utf-8")) if (EX / "registries.json").exists() else None
    card["exam1_registries"] = reg or "pending: scored after the pass"
    card["exam2_gold"] = {s: {k: v.get("f1") for k, v in x.items()} for s, x in gs["systems"].items()}
    card["exam3_cuad"] = cuad_score()
    card["exam4_questions"] = {"share_right": q["share_right"], "h4": q["h4"]}
    card["exam5_code_checks"] = code_checks()
    card["exam6_population"] = pop.get("exam6_c10m", "pending")
    card["exam7_tier"] = {"tier_10m": pop.get("tier_10m"), "tier_new": pop.get("tier_new")}
    card["exam8_weak_spots"] = weak_spots()
    card["h1_gpu"] = gpu_seconds()
    card["h1_time"] = h1_time()
    card["h7_exploratory"] = h7_explore()
    card["exploratory_word_spans"] = widen_explore()
    t1 = card["h1_time"].get("under_one_hundredth")
    card["verdicts"] = {
        "H1": "not met" if gs["h1"]["f1_verdict"] == "not met" or t1 is False else
              ("met" if gs["h1"]["f1_verdict"] == "met" and t1 else "pending"),
        "H2": gs["h2"]["verdict"], "H3": gs["h3"]["verdict"] or "computed", "H4": q["h4"]["verdict"],
        "H5": (pop.get("h5") or {}).get("verdict", "pending"),
        "H6": ((reg or {}).get("h6", {}).get("pooled") or {}).get("verdict", "pending"),
        "H7": "not testable as sealed: no value is accepted, so no field can be fixed (D42), and the exploratory version is below"}
    seal = subprocess.run([sys.executable, str(ROOT / "tools" / "check_seal.py"), "check"], capture_output=True,
                          text=True, cwd=ROOT)
    card["seal"] = (seal.stdout or seal.stderr).strip()
    (EX / "card.json").write_text(json.dumps(card, indent=1, default=str), encoding="utf-8")
    return card


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("gold", "population", "card"))
    a = ap.parse_args()
    if a.step == "gold":
        rep = step_gold()
    elif a.step == "population":
        rep = step_population()
    else:
        rep = step_card()
    print(json.dumps(rep, indent=1, default=str)[:8000])


if __name__ == "__main__":
    main()
