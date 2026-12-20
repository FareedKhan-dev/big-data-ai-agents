"""refinery/stats.py: the paired statistics the sealed predictions use, plus calibration measures.

Everything here is plain Python on lists of outcomes, so each test can be checked on paper. A pass is a score of 1; the new system is `a` and the old one `b` throughout.
The two-stage bootstrap the exams need (by shard, then by document) is added in Stage 3.
"""

from __future__ import annotations

import math
import random

from . import config


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson interval for k successes out of n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(a: list[float], b: list[float]) -> dict:
    """Exact McNemar test on paired pass/fail outcomes.

    Only the questions the two systems disagree on carry information. With no effect, each of them is a
    fair coin, so the count won by `a` is Binomial(discordant, 0.5). The one-sided p asks how often `a`
    would win at least this many by chance; the two-sided p doubles the smaller tail.
    """
    assert len(a) == len(b), "paired outcomes need the same questions"
    a_only = sum(1 for x, y in zip(a, b) if x >= 1 and y < 1)
    b_only = sum(1 for x, y in zip(a, b) if y >= 1 and x < 1)
    m = a_only + b_only
    if m == 0:
        return {"a_only": 0, "b_only": 0, "discordant": 0, "p_one_sided": 1.0, "p_two_sided": 1.0, "n": len(a)}
    upper = sum(math.comb(m, i) for i in range(a_only, m + 1)) / 2 ** m
    lower_tail = sum(math.comb(m, i) for i in range(0, min(a_only, b_only) + 1)) / 2 ** m
    return {"a_only": a_only, "b_only": b_only, "discordant": m, "p_one_sided": min(1.0, upper),
            "p_two_sided": min(1.0, 2 * lower_tail), "n": len(a)}


def mcnemar_power(n: int, gain: float, discordant_share: float, alpha: float = 0.05,
                  one_sided: bool = True) -> float:
    """Chance that the exact McNemar test detects a true gain, by exact sums over the binomials.

    With n paired questions, a share `discordant_share` of them disagree and the true gain is `gain`
    (accuracy of a minus accuracy of b). Among m discordant pairs, `a` wins each with probability
    q = (1 + gain / discordant_share) / 2.
    """
    d = discordant_share
    q = min(1.0, max(0.0, 0.5 * (1 + gain / d)))
    power = 0.0
    for m in range(0, n + 1):
        pm = math.comb(n, m) * d ** m * (1 - d) ** (n - m)
        if pm < 1e-12 or m == 0:
            continue
        # the smallest a-win count whose exact p is at most alpha
        need, tail = None, 0.0
        for k in range(m, -1, -1):
            tail += math.comb(m, k) / 2 ** m
            p = tail if one_sided else 2 * tail
            if p > alpha:
                need = k + 1
                break
        if need is None:
            need = 0
        power += pm * sum(math.comb(m, k) * q ** k * (1 - q) ** (m - k) for k in range(need, m + 1))
    return power


def detectable_gain(n: int, discordant_share: float, power: float = 0.8, alpha: float = 0.05,
                    one_sided: bool = True) -> float | None:
    """The smallest true gain detected with the given power, found by bisection on mcnemar_power.

    None when no gain is detected that often, because too few questions differ even if all of them are won.
    """
    lo, hi = 0.0, discordant_share
    if mcnemar_power(n, hi, discordant_share, alpha, one_sided) < power:
        return None
    for _ in range(40):
        mid = (lo + hi) / 2
        if mcnemar_power(n, mid, discordant_share, alpha, one_sided) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def fisher_exact_greater(k_a: int, n_a: int, k_b: int, n_b: int) -> float:
    """One-sided Fisher exact test that group a's share of passes is larger than group b's (amendment 8, H8).

    The two groups are different questions, so nothing is paired. With the margins fixed and no difference, the
    passes group a gets follow the hypergeometric law: the p value is the chance of k_a or more of them."""
    total, passes = n_a + n_b, k_a + k_b
    tail = sum(math.comb(passes, i) * math.comb(total - passes, n_a - i) for i in range(k_a, min(passes, n_a) + 1))
    return min(1.0, tail / math.comb(total, n_a))


def paired_bootstrap(a: list[float], b: list[float], n: int = 10000, seed: int = config.SEED) -> dict:
    """Mean of a - b over the same questions, with a 95% interval from resampling questions."""
    assert len(a) == len(b) and a, "paired outcomes need the same, non-empty questions"
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    m = len(d)
    means = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return {"diff": sum(d) / m, "low": means[int(0.025 * n)], "high": means[int(0.975 * n) - 1], "n": m}


def wilcoxon_signed_rank(a: list[float], b: list[float]) -> dict:
    """Two-sided Wilcoxon signed-rank test on paired values (normal approximation with tie and zero handling).

    Zero differences are dropped (Wilcoxon's rule); tied absolute differences share their average rank.
    """
    d = [x - y for x, y in zip(a, b) if x != y]
    n = len(d)
    if n == 0:
        return {"w_plus": 0.0, "n": 0, "z": 0.0, "p": 1.0}
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    tie_term = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    mean = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - tie_term / 48
    z = (w_plus - mean) / math.sqrt(var) if var > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    return {"w_plus": w_plus, "n": n, "z": z, "p": p}


def cohen_kappa(x: list[bool], y: list[bool]) -> float:
    """Agreement of two binary raters beyond chance."""
    assert len(x) == len(y) and x
    n = len(x)
    agree = sum(1 for a, b in zip(x, y) if a == b) / n
    px, py = sum(x) / n, sum(y) / n
    chance = px * py + (1 - px) * (1 - py)
    return 1.0 if chance == 1 else (agree - chance) / (1 - chance)


def reliability_bins(confidence: list[float], correct: list[bool], bins: int = 10) -> list[dict]:
    """Stated confidence against accuracy, in equal-width bins of confidence (0 to 1)."""
    out = []
    for k in range(bins):
        lo, hi = k / bins, (k + 1) / bins
        idx = [i for i, c in enumerate(confidence) if lo <= c < hi or (k == bins - 1 and c == 1.0)]
        if idx:
            out.append({"low": lo, "high": hi, "n": len(idx),
                         "confidence": sum(confidence[i] for i in idx) / len(idx),
                         "accuracy": sum(correct[i] for i in idx) / len(idx)})
    return out


def ece(confidence: list[float], correct: list[bool], bins: int = 10) -> float:
    """Expected calibration error: the bin-weighted gap between stated confidence and accuracy."""
    n = len(confidence)
    return sum(b["n"] / n * abs(b["confidence"] - b["accuracy"]) for b in reliability_bins(confidence, correct, bins))


# ---- Stage 3: the sealed predictions' interval and verdict (notes/hypotheses.md)
def cluster_bootstrap(groups: list, values, fn, n: int = 10_000, seed: int = config.SEED) -> dict:
    """The exams' interval: shards drawn with replacement, then documents with replacement within each drawn shard,
    and `fn` computed on the summed rows of each resample, so a ratio of sums (micro F1, a precision) is resampled
    whole. values: one row of numbers per document; groups: each document's shard. Gives the point, the two-sided
    95% interval, the one-sided 95% bounds and the design effect (the variance against a bootstrap that draws the
    documents alone). A resample whose statistic is undefined (nan) is left out and counted."""
    import numpy as np

    v = np.asarray(values, dtype=np.float64)
    v = v[:, None] if v.ndim == 1 else v
    assert len(v) == len(groups) and len(v) > 0, "one row per document"
    by: dict = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)
    keys = sorted(by, key=str)
    sizes = np.array([len(by[k]) for k in keys])
    flat = np.array([i for k in keys for i in by[k]])
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    rng = np.random.default_rng(seed)
    n_docs, n_groups = len(v), len(keys)
    c, d = np.empty(n), np.empty(n)
    for b in range(n):
        s = rng.integers(0, n_groups, n_groups)
        m = sizes[s]
        within = (rng.random(int(m.sum())) * np.repeat(m, m)).astype(np.int64)
        c[b] = fn(v[flat[np.repeat(offsets[s], m) + within]].sum(axis=0))
        d[b] = fn(v[rng.integers(0, n_docs, n_docs)].sum(axis=0))
    ok_c, ok_d = c[~np.isnan(c)], d[~np.isnan(d)]
    lo, hi, lo1, hi1 = (float(x) for x in np.percentile(ok_c, [2.5, 97.5, 5.0, 95.0]))
    var_d = float(ok_d.var()) if len(ok_d) > 1 else 0.0
    return {"point": float(fn(v.sum(axis=0))), "low": lo, "high": hi, "low_one": lo1, "high_one": hi1,
            "design_effect": float(ok_c.var()) / var_d if var_d > 0 else None, "documents": n_docs,
            "shards": n_groups, "resamples": n, "undefined": int(n - len(ok_c))}


def verdict(low: float, high: float, threshold: float, rule: str) -> str:
    """met when the decisive bound clears the threshold in the predicted direction, not met when the opposite bound
    clears it the other way, unresolved otherwise. rule: 'above' (low > t), 'at_least' (low >= t) or 'at_most'
    (high <= t); the caller passes the two-sided or the one-sided bounds the prediction names."""
    if rule == "above":
        return "met" if low > threshold else ("not met" if high <= threshold else "unresolved")
    if rule == "at_least":
        return "met" if low >= threshold else ("not met" if high < threshold else "unresolved")
    if rule == "at_most":
        return "met" if high <= threshold else ("not met" if low > threshold else "unresolved")
    raise ValueError(f"unknown rule {rule!r}")
