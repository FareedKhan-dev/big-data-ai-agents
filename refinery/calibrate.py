"""refinery/calibrate.py: from a development pass to the vote's records, the calibration and the accept thresholds.

The development pass runs the pipeline on the 1,500 development documents with keep_votes, so every candidate of
every field is kept (pipeline.process). Nothing is extracted again here: the vote is re-run on those candidates.

  first half (choices)   the sources' records (vote.record_of), then each core field's calibration (threshold.fit)
                         from the vote's evidence on the same documents against their labels
  reviewed documents     the 190 of the review (R000 to R189, all in the first half), read by a Claude model and no
                         person: among the values where our vote agrees with the development label, how often the
                         label is right by the review's verdict, pooled
                         over the fields, and its one-sided lower bound (LABEL_BOUND)
  second half            each core field's threshold (threshold.choose), aiming the agreement at TARGET divided by
                         that lower bound, so the promise is about truth, not about agreement with the readers; and
                         each core field's absence rule (absences): whether a field no source gave a value for may be
                         stored as not stated, aimed above the readers' own error on absence the same way (D25)

A label the readers left unresolved or unclear is unknown and counts nowhere. Every function takes plain records,
so the same code serves v1 (session B) and v2 (session C).
"""

from __future__ import annotations

from . import threshold, vote
from .matching import CORE_FIELDS, agree, outcome

LABEL_BOUND = 0.05  # the labels' precision enters through its one-sided 95% lower bound


def label_value(row: dict | None, f: str) -> tuple[bool, object]:
    """(known, value) of a label: found is its value, not stated is None, anything else is unknown."""
    v = (row or {}).get(f)
    if not isinstance(v, dict):
        return False, None
    if v.get("status") == "found":
        return True, v.get("value")
    if v.get("status") == "not_stated":
        return True, None
    return False, None


def items_of(votes: list[dict], labels: dict[str, dict], kind_p: dict[str, float]) -> list[dict]:
    """One item per (document, core field) of a development pass's kept votes, with its label."""
    out = []
    for d in votes:
        row = labels.get(d["key"])
        for f in CORE_FIELDS:
            known, gold = label_value(row, f)
            out.append({"key": d["key"], "kind": d["kind"] or "*", "field": f, "kind_p": kind_p.get(d["key"], 1.0),
                        "cands": [vote.Cand(c["source"], c["value"], c.get("start"), c.get("end"), c.get("conf", 1.0))
                                  for c in d["candidates"].get(f, [])],
                        "known": known, "label": gold})
    return out


def record(items: list[dict]) -> dict:
    """Each source's record: how often its value was right under the sealed rules, by kind and over all kinds."""
    return vote.record_of([(it["kind"], it["field"], c.source, vote.normalize(it["field"], c.value), it["label"])
                           for it in items if it["known"] for c in it["cands"]])


def voted(items: list[dict], rec: dict) -> list[tuple[dict, dict | None]]:
    return [(it, vote.vote(it["kind"], it["field"], it["cands"], rec)) for it in items]


def calibration(items: list[dict], rec: dict) -> dict[str, dict]:
    """Each core field's model: the vote's evidence against whether its value matched the label."""
    data: dict[str, tuple[list, list]] = {f: ([], []) for f in CORE_FIELDS}
    for it, v in voted(items, rec):
        if v is None or not it["known"]:
            continue
        xs, ys = data[it["field"]]
        xs.append(threshold.features(v, it["kind_p"], it["cands"], it["field"]))
        ys.append(outcome(it["field"], v["value"], it["label"]) == "right")
    return {f: threshold.fit(xs, ys) for f, (xs, ys) in data.items()}


def label_precision(items: list[dict], rec: dict, truth: dict[str, dict], delta: float = LABEL_BOUND) -> dict:
    """Among reviewed values where our vote agrees with the label, how often the label is right by the review's verdict.
    `truth` maps a document key to {field: the right value or None}, for the fields the review did not skip."""
    per = {f: [0, 0] for f in CORE_FIELDS}
    for it, v in voted(items, rec):
        t = truth.get(it["key"])
        if v is None or not it["known"] or t is None or it["field"] not in t or it["label"] is None:
            continue
        if not agree(it["field"], v["value"], it["label"]):
            continue
        per[it["field"]][1] += 1
        per[it["field"]][0] += outcome(it["field"], it["label"], t[it["field"]]) == "right"
    k, n = sum(x[0] for x in per.values()), sum(x[1] for x in per.values())
    return {"right": k, "agreeing": n, "rate": round(k / n, 4) if n else None,
            "lower": round(threshold.lower_bound(k, n, delta), 4) if n else None,
            "by_field": {f: {"right": a, "agreeing": b} for f, (a, b) in per.items()}}


def thresholds(items: list[dict], rec: dict, calib: dict[str, dict], label_prec: float) -> dict[str, dict]:
    """Each core field's threshold from the second half: its chances and whether each value matched its label."""
    data: dict[str, tuple[list, list]] = {f: ([], []) for f in CORE_FIELDS}
    for it, v in voted(items, rec):
        if v is None or not it["known"]:
            continue
        ps, rs = data[it["field"]]
        ps.append(threshold.prob(calib[it["field"]], threshold.features(v, it["kind_p"], it["cands"], it["field"])))
        rs.append(outcome(it["field"], v["value"], it["label"]) == "right")
    return {f: threshold.choose(ps, rs, label_prec) for f, (ps, rs) in data.items()}


def absence_label_precision(items: list[dict], truth: dict[str, dict], delta: float = LABEL_BOUND) -> dict:
    """Among reviewed fields the label calls not stated, how often the review agrees that the document does not
    state it, pooled over the fields, with its one-sided lower bound (the readers' own error on absence)."""
    k = n = 0
    for it in items:
        t = truth.get(it["key"])
        if not it["known"] or it["label"] is not None or t is None or it["field"] not in t:
            continue
        n += 1
        k += t[it["field"]] is None
    return {"right": k, "labelled_absent": n, "rate": round(k / n, 4) if n else None,
            "lower": round(threshold.lower_bound(k, n, delta), 4) if n else None}


def absences(items: list[dict], rec: dict, label_prec: float | None, target: float = threshold.TARGET,
             delta: float = threshold.DELTA, min_items: int = threshold.MIN_ACCEPTED) -> dict[str, dict]:
    """Each core field: whether a field no source gave a value for may be stored as not stated (D25). Counted on
    the second half: among the known items the vote leaves empty, how many labels say not stated. Trusted when the
    one-sided lower bound reaches TARGET divided by the absence labels' own precision bound, the thresholds' rule
    applied to absence; the six absence promises form their own family at the thresholds' level."""
    need = min(1.0, target / label_prec) if label_prec else None
    per = {f: [0, 0] for f in CORE_FIELDS}
    for it, v in voted(items, rec):
        if v is not None or not it["known"]:
            continue
        per[it["field"]][1] += 1
        per[it["field"]][0] += it["label"] is None
    out = {}
    for f, (k, n) in per.items():
        lb = threshold.lower_bound(k, n, delta) if n else 0.0
        out[f] = {"absent": k, "empty": n, "lower": round(lb, 4), "need": round(need, 4) if need else None,
                  "trusted": bool(need is not None and n >= min_items and lb >= need)}
    return out


def fit(choices: list[dict], second: list[dict], truth: dict[str, dict]) -> dict:
    """Everything a release needs from the development pass: records, calibration, thresholds, the absence rule,
    and their basis."""
    rec = record(choices)
    calib = calibration(choices, rec)
    lp = label_precision(choices, rec, truth)
    if not lp["lower"]:
        raise ValueError("no reviewed value agrees with its label: the labels' precision is unknown")
    th = thresholds(second, rec, calib, lp["lower"])
    alp = absence_label_precision(choices, truth)
    ab = absences(second, rec, alp["lower"])
    return {"record": rec, "calib": calib, "label_precision": lp, "thresholds": th,
            "threshold_values": {f: t["threshold"] for f, t in th.items()},
            "absence_label_precision": alp, "absences": ab, "absent_ok": {f: a["trusted"] for f, a in ab.items()}}


def outcomes(items: list[dict], fitted: dict) -> list[dict]:
    """Each item under a fitted release: its status (accepted, unresolved, not stated or not found), its chance, and
    whether it ends accepted and matching its label ('right'), and whether the vote's value matches its label
    whatever its status ('best', D45). The guard is left out here (it holds few values); the routing gains
    (refinery/route.py) are read from these, with and without the reader's candidates."""
    rec, calib, ths = fitted["record"], fitted["calib"], fitted["threshold_values"]
    absent_ok = fitted.get("absent_ok") or {}
    out = []
    for it, v in voted(items, rec):
        empty = "not_stated" if v is None and absent_ok.get(it["field"]) else "not_found"
        row = {"key": it["key"], "field": it["field"], "status": empty, "prob": None, "right": False, "best": False}
        if v is not None:
            row["best"] = bool(it["known"] and outcome(it["field"], v["value"], it["label"]) == "right")
        if v is not None and it["field"] in calib:
            p = threshold.prob(calib[it["field"]], threshold.features(v, it["kind_p"], it["cands"], it["field"]))
            t = ths.get(it["field"])
            accepted = t is not None and p >= t
            row.update(status="accepted" if accepted else "unresolved", prob=p,
                       right=bool(accepted and row["best"]))
        out.append(row)
    return out
