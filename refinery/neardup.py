"""refinery/neardup.py: no document that trains a model or reaches an agent may duplicate an exam document.

One PDF can appear up to 72 times in FinePDFs, so an exam could leak into training through a copy. Two checks
run on every building document against every exam document:
  exact      the same text after case and whitespace are made equal (sha256)
  near       MinHash over word 5-grams of the first 20,000 characters, banded LSH for candidates, then the
             estimated Jaccard similarity; at or above THRESHOLD the building document is dropped
The hash family is fixed by a seed, so the same documents always give the same answer.
"""

from __future__ import annotations

import hashlib
import re
import zlib
from collections import defaultdict

import numpy as np

N_HASH, BANDS, SHINGLE, HEAD, THRESHOLD = 128, 32, 5, 20_000, 0.8
# hashes (a * x + b) mod p with the Mersenne prime 2**31 - 1: a, b and x are all below p, so every product stays
# under 2**62 and nothing overflows in 64 bits (a 61-bit prime would overflow silently)
_P = np.uint64((1 << 31) - 1)
_rng = np.random.default_rng(20261216)
_A = _rng.integers(1, (1 << 31) - 1, size=N_HASH, dtype=np.uint64)
_B = _rng.integers(0, (1 << 31) - 1, size=N_HASH, dtype=np.uint64)
WORD = re.compile(r"\w+")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def exact_key(text: str) -> str:
    return hashlib.sha256(norm(text).encode("utf-8")).hexdigest()


def shingles(text: str) -> np.ndarray:
    """crc32 of every word 5-gram of the text's head, as unique unsigned integers."""
    words = WORD.findall(norm(text[:HEAD]))
    if len(words) < SHINGLE:
        words = words + [""] * (SHINGLE - len(words))
    grams = {zlib.crc32(" ".join(words[i:i + SHINGLE]).encode("utf-8")) for i in range(len(words) - SHINGLE + 1)}
    return np.fromiter(grams, dtype=np.uint64, count=len(grams))


def signature(text: str) -> np.ndarray:
    """N_HASH minimum hashes; two documents agree on each with probability equal to their Jaccard similarity."""
    x = shingles(text) % _P
    v = (_A[:, None] * x[None, :] + _B[:, None]) % _P
    return v.min(axis=1)


def similarity(s1: np.ndarray, s2: np.ndarray) -> float:
    return float(np.mean(s1 == s2))


def flag(exam: dict[str, str], other: dict[str, str], threshold: float = THRESHOLD) -> dict[str, tuple[str, str, float]]:
    """Documents of `other` that copy an exam document: key -> (how, the exam key, similarity)."""
    flagged: dict[str, tuple[str, str, float]] = {}
    exact = {exact_key(t): k for k, t in exam.items()}
    for k, t in other.items():
        e = exact.get(exact_key(t))
        if e is not None:
            flagged[k] = ("exact", e, 1.0)
    sigs = {k: signature(t) for k, t in exam.items()}
    rows = N_HASH // BANDS
    buckets: dict[tuple[int, bytes], list[str]] = defaultdict(list)
    for k, s in sigs.items():
        for b in range(BANDS):
            buckets[(b, s[b * rows:(b + 1) * rows].tobytes())].append(k)
    for k, t in other.items():
        if k in flagged:
            continue
        s = signature(t)
        cands = {e for b in range(BANDS) for e in buckets.get((b, s[b * rows:(b + 1) * rows].tobytes()), ())}
        best = max(((similarity(s, sigs[e]), e) for e in cands), default=(0.0, ""))
        if best[0] >= threshold:
            flagged[k] = ("near", best[1], best[0])
    return flagged
