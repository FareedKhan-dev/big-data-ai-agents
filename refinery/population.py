"""refinery/population.py: a whole collection's accuracy from a few trusted answers and many judged ones (exams 6, 7).

Prediction-powered inference (PPI++, Angelopoulos, Duchi and Zrnic 2023; the reference code is ppi_py, MIT): the
judge's mean over the unlabelled documents, corrected by the judge's mean error on the gold documents. A weight lam on
the judge is tuned for power, as PPI++ does (lam 0 is the gold set alone, lam 1 classic PPI):

    theta = lam * mean(f over the unlabelled) + mean(y - lam * f over the gold)

The gold documents are the judged list's first 400, so the unlabelled side is the rest of the list: the two sides
never share a document. The classical interval (independent documents, as ppi_py gives it) is computed here for
the comparison with ppi_py; the exams print the two-stage interval (stats.cluster_bootstrap, by shard then
document) with lam held at its full-sample value, and the gold-only interval beside both.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def ppi_lambda(y, f_gold, f_rest) -> float:
    """PPI++'s power-tuned weight for a mean, as ppi_py computes it: the gold's covariance of y with f (divided by
    n), over (1 + n/N) times the variance of f over both sides (unbiased), clipped to [0, 1]."""
    y, fl, fu = (np.asarray(a, dtype=np.float64) for a in (y, f_gold, f_rest))
    n, big_n = len(y), len(fu)
    cov = float(((y - y.mean()) * (fl - fl.mean())).sum() / n)
    var = float(np.var(np.concatenate([fl, fu]), ddof=1))
    if var == 0:
        return 0.0
    return float(np.clip(cov / ((1 + n / big_n) * var), 0.0, 1.0))


def ppi_mean(y, f_gold, f_rest, lam: float | None = None,
             alpha: float = 0.05) -> dict:
    """The judge's mean on the other documents, corrected by its mean error
    on the gold ones, with the interval around it."""
    y = np.asarray(y, dtype=np.float64)
    fl = np.asarray(f_gold, dtype=np.float64)
    fu = np.asarray(f_rest, dtype=np.float64)

    # How far to trust the judge, tuned on the gold documents
    lam = ppi_lambda(y, fl, fu) if lam is None else float(lam)
    point = float(lam * fu.mean() + (y - lam * fl).mean())

    # Both sides add their own sampling error
    se = float(np.sqrt((lam * fu).std() ** 2 / len(fu)
                       + (y - lam * fl).std() ** 2 / len(y)))
    z = float(norm.ppf(1 - alpha / 2))
    return {"point": point, "low": point - z * se, "high": point + z * se,
            "lam": lam, "n_gold": len(y), "n_rest": len(fu)}


def rows(y_or_none: list, f: list) -> list[list[float]]:
    """One row per judged document for stats.cluster_bootstrap: [gold y, gold f, gold count, rest f, rest count];
    y_or_none holds the gold answer (0 or 1) or None for a document outside the gold set."""
    out = []
    for y, fx in zip(y_or_none, f):
        out.append([float(y), float(fx), 1.0, 0.0, 0.0] if y is not None else [0.0, 0.0, 0.0, float(fx), 1.0])
    return out


def statistic(lam: float):
    """theta from the summed rows of a resample, with lam held fixed; nan when either side is empty."""
    def fn(s) -> float:
        yl, fl, nl, fu, nu = s
        if nl == 0 or nu == 0:
            return float("nan")
        return float(lam * fu / nu + (yl - lam * fl) / nl)
    return fn
