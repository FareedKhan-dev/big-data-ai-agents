"""refinery/vote.py: the vote (the plan's step 7), every source's value for a field weighed by its record.

Each document's kind has three programs; the tagger reads its window; tables may hold a kind's numbers. Every source
that gives a field a value is a candidate. Candidates whose values agree under the sealed matching rules form a
group, and a group's support is the sum of its sources' weights, each the log-odds of how often that source was right
for this kind and field on the development labels (a Beta prior keeps a source with little record near even). A
source right less than half the time gets no say. The winning group's value comes from its most trusted source.

The vote does not decide whether to keep the value: it reports the winner's support, the opposition (the weight of
every source that gave another value) and how many sources agreed, and the calibration (refinery/threshold.py) turns
those into the chance the value is right, fitted on development documents the choices were not made on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .matching import agree
from .toolbox import parse_date, squash

PRIOR_RIGHT, PRIOR_WRONG = 1.0, 1.0
P_FLOOR, P_CEIL = 0.02, 0.98


@dataclass
class Cand:
    source: str  # 'program:<name>', 'tagger' or 'table'
    value: object  # text, or a list of names for authors
    start: int | None = None
    end: int | None = None
    conf: float = 1.0  # the source's own confidence: the tagger's span probability, 1.0 for a program


def normalize(field: str, value, kind_type: str | None = None):
    """A candidate's value in the form the field is stored in: dates parsed, text squashed, authors a list."""
    if value is None:
        return None
    t = kind_type or field
    if field == "authors":
        names = value if isinstance(value, list) else str(value).split(";")
        names = [squash(str(n)) for n in names if squash(str(n))]
        return names or None
    if t == "date":
        return parse_date(str(value))
    v = squash(str(value))
    return v or None


def reliability(right: int, given: int) -> float:
    """A source's chance of being right, pulled toward even by a prior."""
    p = (right + PRIOR_RIGHT) / (given + PRIOR_RIGHT + PRIOR_WRONG)
    return min(P_CEIL, max(P_FLOOR, p))


def weight(record: dict, kind: str, field: str, source: str) -> float:
    """The log-odds that this source is right for this kind and field."""
    # Its record on this kind, or its record over every kind
    r = (record.get((kind, field, source))
         or record.get(("*", field, source)) or (0, 0))
    p = reliability(*r)
    # Below even odds the logarithm is negative, so it counts as zero
    return max(0.0, math.log(p / (1.0 - p)))


def vote(kind: str, field: str, cands: list[Cand], record: dict, kind_type: str | None = None) -> dict | None:
    """The winning value with its evidence, or None when no source gave one."""
    kw = {"kind_type": kind_type} if kind_type else {}
    groups: list[list[tuple[Cand, object, float]]] = []
    for c in cands:
        v = normalize(field, c.value, kind_type)
        if v is None:
            continue
        w = weight(record, kind, field, c.source) * max(0.0, min(1.0, c.conf))
        for g in groups:
            if agree(field, g[0][1], v, **kw):
                g.append((c, v, w))
                break
        else:
            groups.append([(c, v, w)])
    if not groups:
        return None
    support = [sum(w for _, _, w in g) for g in groups]
    best = max(range(len(groups)), key=lambda i: (support[i], len(groups[i])))
    lead = max(groups[best], key=lambda x: x[2])
    total = sum(support)
    return {"value": lead[1], "start": lead[0].start, "end": lead[0].end, "source": lead[0].source,
            "sources": sorted(c.source for c, _, _ in groups[best]), "support": round(support[best], 4),
            "opposition": round(total - support[best], 4), "n_agree": len(groups[best]),
            "n_values": len(groups)}


def record_of(results: list[tuple[str, str, str, object, object]], kind_type_of=None) -> dict:
    """Each source's record from development documents: (kind, field, source, its value, the label's value)
    tuples become {(kind, field, source): (right, given)}, and the same pooled over kinds under '*'."""
    from .matching import outcome

    rec: dict[tuple[str, str, str], list[int]] = {}
    for kind, field, source, ours, label in results:
        if ours is None:
            continue
        kt = kind_type_of(field) if kind_type_of else None
        kw = {"kind_type": kt} if kt else {}
        ok = outcome(field, ours, label, **kw) == "right"
        for k in ((kind, field, source), ("*", field, source)):
            r = rec.setdefault(k, [0, 0])
            r[0] += ok
            r[1] += 1
    return {k: tuple(v) for k, v in rec.items()}
