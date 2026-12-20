"""refinery/threshold.py: calibration and the accept threshold (the plan's step 8).

Calibration. For each field, a logistic model turns the vote's evidence (refinery/vote.py: the winner's support, the
opposition, how many sources agreed, how many values were offered, the kind's probability) into the chance that
the value is right, fitted on the first half of the development documents against their labels.

The threshold. On the second half, which the choices were not made on, a value is accepted when its calibrated
chance is at least t. The promise is that accepted values are at least TARGET right. The development labels are
the readers' (two readers and the Adjudicator), so an accepted value that matches its label is right only as often
as that label is. Right given accepted is at least agreement given accepted times the labels' precision among
accepted values that agree with them (measured on the reviewed documents, D22), so the run asks the agreement
rate to reach TARGET / that precision, which aims at truth rather than at agreement.

The test is fixed-sequence (learn then test): thresholds from strict to loose, each tested by the one-sided
Clopper-Pearson bound at level DELTA, and the run stops at the first that fails, so no correction for the number of
thresholds is needed. The sequence starts at the threshold the calibrated chances predict most likely to pass
and steps by about a fiftieth of the values: a schedule read from the chances and the counts, never from the
labels. With DELTA 0.008 each core field's promise holds at 99.2%, so all six hold together at 95% (the plan).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta, binom, norm

FEATURES = ("support", "opposition", "n_agree", "n_values", "kind_p", "has_tagger", "has_program", "both",
            "tagger_conf")  # D44: the winning group's source types and the tagger's own chance
TARGET, DELTA, MIN_ACCEPTED, STEPS = 0.90, 0.008, 30, 50


def features(v: dict, kind_p: float = 1.0, cands: list | None = None, field: str | None = None) -> list[float]:
    """The vote's evidence for its value (D44 adds the first four of the last: whether the winning group holds the
    tagger, a program, or both, and the tagger's own chance for that value, from `cands` when they are given)."""
    srcs = v.get("sources") or []
    has_t = any(s == "tagger" for s in srcs)
    has_p = any(str(s).startswith("program") for s in srcs)
    tconf = 0.0
    if has_t and cands and field:
        from . import vote

        nv = vote.normalize(field, v["value"])
        tconf = max((float(c.conf) for c in cands if c.source == "tagger" and vote.normalize(field, c.value) == nv),
                    default=0.0)
    return [float(v.get("support", 0.0)), float(v.get("opposition", 0.0)), float(v.get("n_agree", 0)),
            float(v.get("n_values", 0)), float(kind_p), float(has_t), float(has_p), float(has_t and has_p), tconf]


def fit(xs: list[list[float]], ys: list[bool], epochs: int = 2_000, rate: float = 0.5, l2: float = 0.01) -> dict:
    """A logistic model by full-batch gradient descent on standardized features; a field with one class only gets
    the constant model of its rate."""
    y = np.asarray(ys, dtype=np.float64)
    if len(y) == 0:
        return {"mean": [0.0] * len(FEATURES), "scale": [1.0] * len(FEATURES), "w": [0.0] * len(FEATURES), "b": 0.0}
    x = np.asarray(xs, dtype=np.float64)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd == 0] = 1.0
    z = (x - mu) / sd
    rate_pos = min(max(y.mean(), 1e-3), 1 - 1e-3)
    w, b = np.zeros(z.shape[1]), float(np.log(rate_pos / (1 - rate_pos)))
    if 0.0 < y.mean() < 1.0:
        for _ in range(epochs):
            p = 1.0 / (1.0 + np.exp(-np.clip(z @ w + b, -30.0, 30.0)))
            g = (p - y) / len(y)
            w -= rate * (z.T @ g + l2 * w)
            b -= rate * g.sum()
    return {"mean": mu.tolist(), "scale": sd.tolist(), "w": w.tolist(), "b": float(b)}


def prob(model: dict, x: list[float]) -> float:
    """The model's chance; a model fitted on fewer features (release v1, before D44) reads the first ones only."""
    x = list(x)[:len(model["w"])]
    z = (np.asarray(x, dtype=np.float64) - np.asarray(model["mean"])) / np.asarray(model["scale"])
    return float(1.0 / (1.0 + np.exp(-np.clip(z @ np.asarray(model["w"]) + model["b"], -30.0, 30.0))))


def lower_bound(k: int, n: int, delta: float = DELTA) -> float:
    """The lowest accuracy that k right of n still supports."""
    return 0.0 if k == 0 else float(beta.ppf(delta, k, n - k + 1))


def fewest_right(n: np.ndarray, need: float,
                 delta: float = DELTA) -> np.ndarray:
    """The fewest right values of n whose lower bound reaches need."""
    return binom.ppf(1.0 - delta, n, need).astype(int) + 1


def predicted_start(probs_sorted: np.ndarray, bounds: np.ndarray, need: float, delta: float = DELTA,
                    min_accepted: int = MIN_ACCEPTED) -> int | None:
    """The tie boundary most likely to pass, by the calibrated chances themselves: the number wrong among the first
    n has mean sum(1 - p) and variance sum(p (1 - p)), and the test passes when it stays within n - fewest_right.
    It reads the chances and the counts only, never the labels."""
    ns = bounds[bounds >= min_accepted]
    if len(ns) == 0:
        return None
    mean = np.cumsum(1.0 - probs_sorted)[ns - 1]
    var = np.cumsum(probs_sorted * (1.0 - probs_sorted))[ns - 1]
    allowed = ns - fewest_right(ns, need, delta)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (allowed + 0.5 - mean) / np.sqrt(var)
    chance = np.where(var > 0, norm.cdf(z), (mean <= allowed).astype(float))
    chance[allowed < 0] = 0.0
    return int(ns[int(np.argmax(chance))])


def choose(probs: list[float], right: list[bool], label_precision: float, target: float = TARGET,
           delta: float = DELTA, min_accepted: int = MIN_ACCEPTED, steps: int = STEPS) -> dict:
    """The lowest threshold the fixed-sequence test reaches; None accepts nothing for this field.

    A threshold accepts every value whose chance is at least it, so thresholds sit at the boundaries between tied
    chances. The first one tested is the boundary most likely to pass (predicted_start), and each next
    one accepts about 1/steps of the values more, until a test fails. The start, the step and the order read the
    chances and the counts only, so given the features the labels cannot have shaped the sequence, and the
    fixed-sequence test keeps its level. label_precision should be the labels' precision among accepted values
    that agree with them, measured on the reviewed documents (a lower estimate keeps the promise safe)."""
    need = min(0.999, target / max(label_precision, 1e-9))
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    p = np.asarray([probs[i] for i in order], dtype=np.float64)
    last = np.append(p[1:] != p[:-1], True) if len(p) else np.zeros(0, dtype=bool)
    bounds = np.flatnonzero(last) + 1
    start = predicted_start(p, bounds, need, delta, min_accepted)
    out = {"threshold": None, "accepted": 0, "agreement": None, "lower": None, "need": round(need, 4),
           "start": start, "tested": 0}
    if start is None:
        return out
    hits = np.cumsum([bool(right[i]) for i in order])
    stride = max(1, len(probs) // steps)
    n_next = start
    for n in bounds[bounds >= start]:
        if n < n_next:
            continue
        k = int(hits[n - 1])
        lb = lower_bound(k, int(n), delta)
        out["tested"] += 1
        if lb < need:
            break
        out.update(threshold=float(p[n - 1]), accepted=int(n), agreement=round(k / int(n), 4), lower=round(lb, 4))
        n_next = int(n) + stride
    return out
