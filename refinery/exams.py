"""refinery/exams.py: the exams' scoring under the sealed rules (notes/hypotheses.md, refinery/matching.py).

Every exam scores every stored value, accepted or not (D43's follow-up): a field's value is what the lake keeps,
with its status beside it, so the accepted share (H3), the straight-through rate and the risk-coverage curve all read
the same rows. A value read back from the lake goes through `lake.decode_value` first (D49: authors are stored as
JSON text). Skipping counts as missing, never as right.

  outcome          one value against its answer: right, wrong, missed, invented, absent, or unscorable when the gold
                   could not see it (a value of ours outside its view, or a 'not stated' it saw only part of)
  tally, prf       counts of outcomes, and precision right / (right + wrong + invented), recall right / (right +
                   wrong + missed), F1 and the shares missed and invented (the sealed micro F1)
  doc_counts       one document's counts as a row for stats.cluster_bootstrap, with f1_of turning summed rows back
                   into F1, so the interval resamples the ratio whole
  risk_coverage    values ranked by their chance: accuracy at every coverage, and the area under the risk curve
  straight_through the share of documents with every core field settled, and how often that group is right
"""

from __future__ import annotations

from collections import Counter

from . import matching
from .matching import CORE_FIELDS

OUTCOMES = ("right", "wrong", "missed", "invented", "absent", "unscorable")
SETTLED = ("accepted", "not_stated")


def outcome(field: str, ours, gold, *, in_view: bool = True, saw_whole: bool = True, kind_type: str | None = None,
            date_precision: str | None = None) -> str:
    """One value against the gold's answer under the sealed rules. A 'not stated' answer from a gold that saw only
    part of the document confirms nothing outside its view: our value there, or our own 'not stated', is set aside
    as unscorable and counted."""
    if gold is None and not saw_whole and (ours is None or not in_view):
        return "unscorable"
    kw = {}
    if kind_type is not None:
        kw["kind_type"] = kind_type
    if date_precision is not None:
        kw["date_precision"] = date_precision
    return matching.outcome(field, ours, gold, **kw)


def tally(outcomes) -> Counter:
    c = Counter(outcomes)
    bad = set(c) - set(OUTCOMES)
    if bad:
        raise ValueError(f"unknown outcomes {sorted(bad)}")
    return c


def prf(c: Counter) -> dict:
    """Micro precision, recall and F1 from counts; the shares missed and invented; 'not stated' right."""
    r, w, m, i, a = (c.get(k, 0) for k in ("right", "wrong", "missed", "invented", "absent"))
    p = r / (r + w + i) if r + w + i else None
    rec = r / (r + w + m) if r + w + m else None
    f1 = 2 * r / (2 * r + 2 * w + m + i) if r + w + m + i else None
    scored = r + w + m + i + a
    return {"precision": p, "recall": rec, "f1": f1, "right": r, "wrong": w, "missed": m, "invented": i,
            "absent": a, "unscorable": c.get("unscorable", 0), "scored": scored,
            "missed_share": m / scored if scored else None, "invented_share": i / scored if scored else None,
            "not_stated_right": a / (a + i) if a + i else None}


COUNT_COLUMNS = ("right", "wrong", "missed", "invented")


def doc_counts(outcomes) -> list[float]:
    """A document's [right, wrong, missed, invented], a row for the two-stage bootstrap."""
    c = Counter(outcomes)
    return [float(c.get(k, 0)) for k in COUNT_COLUMNS]


def f1_of(s) -> float:
    """Micro F1 from summed rows [right, wrong, missed, invented]: 2R / (2R + 2W + M + I); nan when empty."""
    r, w, m, i = (float(x) for x in s[:4])
    den = 2 * r + 2 * w + m + i
    return 2 * r / den if den else float("nan")


def ratio_of_f1(s) -> float:
    """Paired rows [ours four counts, theirs four counts]: our F1 over theirs (H1); nan when theirs is zero."""
    a, b = f1_of(s[:4]), f1_of(s[4:8])
    return a / b if b else float("nan")


def diff_of_f1(s) -> float:
    """Paired rows [first system's four counts, second's]: F1 difference, first minus second (H2)."""
    return f1_of(s[:4]) - f1_of(s[4:8])


def risk_coverage(chances: list[float], right: list[bool], points: int = 20) -> dict:
    """Values ranked by their chance, highest first: accuracy at each coverage, at `points` even steps, and the
    area under the risk (one minus accuracy) curve over every coverage, lower is better."""
    if not chances:
        return {"n": 0, "aurc": None, "curve": []}
    order = sorted(range(len(chances)), key=lambda i: (-chances[i], i))
    hits, acc = 0, []
    for k, i in enumerate(order, start=1):
        hits += bool(right[i])
        acc.append(hits / k)
    n = len(order)
    curve = []
    for j in range(1, points + 1):
        k = max(1, round(j * n / points))
        curve.append({"coverage": k / n, "accuracy": acc[k - 1], "chance_at": chances[order[k - 1]]})
    return {"n": n, "aurc": sum(1 - x for x in acc) / n, "curve": curve, "accuracy_all": acc[-1]}


def straight_through(docs: list[dict]) -> dict:
    """docs: {'fields': {core field: (status, outcome)}}. The share of documents with every core field settled
    (accepted or trusted absent), and among those, the share of settled values that are right (absent counts as
    right) and the share of documents with every field right."""
    n = len(docs)
    st = [d for d in docs if all(d["fields"].get(f, ("missing", None))[0] in SETTLED for f in CORE_FIELDS)]
    vals = [o for d in st for f in CORE_FIELDS for o in [d["fields"][f][1]] if o != "unscorable"]
    ok = sum(1 for o in vals if o in ("right", "absent"))
    whole = sum(1 for d in st if all(d["fields"][f][1] in ("right", "absent") for f in CORE_FIELDS))
    return {"documents": n, "straight_through": len(st), "rate": len(st) / n if n else None,
            "values_right": ok / len(vals) if vals else None, "documents_all_right": whole}
