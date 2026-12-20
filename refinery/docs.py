"""refinery/docs.py: which documents inside the drawn shards serve which purpose (decision D8).

A document is named by its shard and row: `000_00000/0194:123`. Every list is drawn with its own random stream
derived from config.DRAW_SEED, from candidates in a sorted order, so a list can be rebuilt exactly and changing
one never moves another. The lists follow the plan's data table:

  exam shards      exam_random 3,400 (its first 400 are the random gold set), questions 500, spare 3,000, all
                   disjoint; registry about 2,000, found by website or by a DOI on the first page
  outside shards   new_docs 1,700 (its first 200 are the new gold set)
  building shards  dev shards (100, apart from training): development 1,500; training shards: embed_pool 20,000
                   (the Surveyor's groups are made from it), kind_tests 900, training 16,000, all disjoint
"""

from __future__ import annotations

import hashlib
import random
import re
import urllib.parse

from . import config

EXAM_RANDOM, GOLD_RANDOM, QUESTIONS, SPARE = 3_400, 400, 500, 3_000
NEW_DOCS, NEW_GOLD = 1_700, 200
DEV_SHARDS, DEVELOPMENT, EMBED_POOL, KIND_TESTS, TRAINING = 100, 1_500, 20_000, 900, 16_000
REGISTRY_TOTAL = 2_000
REGISTRY_CAPS = (("arxiv", 600), ("govinfo", 450), ("eric", None))  # None: every one found; Crossref fills the rest
DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"<>]+")


def stream(seed: int, purpose: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{seed}:{purpose}".encode()).hexdigest()[:16], 16))


def doc_key(shard: str, row: int) -> str:
    return f"{shard}:{row:03d}"


def keys_of(shards: dict[str, int]) -> list[str]:
    """Every document key in the given shards (shard -> rows), in sorted order."""
    return [doc_key(s, r) for s in sorted(shards) for r in range(shards[s])]


def _draw(seed: int, purpose: str, pool: list[str], k: int) -> list[str]:
    if k > len(pool):
        raise ValueError(f"{purpose}: {k} documents asked for, {len(pool)} available")
    return stream(seed, purpose).sample(sorted(pool), k)


def draw_exam(shards: dict[str, int], seed: int = config.DRAW_SEED) -> dict[str, list[str]]:
    keys = keys_of(shards)
    exam_random = _draw(seed, "exam_random", keys, EXAM_RANDOM)
    left = sorted(set(keys) - set(exam_random))
    questions = _draw(seed, "questions", left, QUESTIONS)
    left = sorted(set(left) - set(questions))
    spare = _draw(seed, "spare", left, SPARE)
    return {"exam_random": exam_random, "gold_random": exam_random[:GOLD_RANDOM], "questions": questions,
            "spare": spare}


def draw_outside(shards: dict[str, int], seed: int = config.DRAW_SEED) -> dict[str, list[str]]:
    new_docs = _draw(seed, "new_docs", keys_of(shards), NEW_DOCS)
    return {"new_docs": new_docs, "new_gold": new_docs[:NEW_GOLD]}


def draw_building(shards: dict[str, int], seed: int = config.DRAW_SEED) -> dict[str, list[str]]:
    order = stream(seed, "dev_shards").sample(sorted(shards), len(shards))
    dev_shards, train_shards = sorted(order[:DEV_SHARDS]), sorted(order[DEV_SHARDS:])
    development = _draw(seed, "development", keys_of({s: shards[s] for s in dev_shards}), DEVELOPMENT)
    pool = keys_of({s: shards[s] for s in train_shards})
    embed_pool = _draw(seed, "embed_pool", pool, EMBED_POOL)
    left = sorted(set(pool) - set(embed_pool))
    kind_tests = _draw(seed, "kind_tests", left, KIND_TESTS)
    left = sorted(set(left) - set(kind_tests))
    training = _draw(seed, "training", left, TRAINING)
    return {"dev_shards": dev_shards, "development": development, "embed_pool": embed_pool,
            "kind_tests": kind_tests, "training": training}


def registry_source(url: str, first_page: str) -> str | None:
    """Which outside registry can say this document's official title and date: the website first, then a DOI."""
    host = urllib.parse.urlsplit(url or "").netloc.lower().split(":")[0]
    if host == "arxiv.org" or host.endswith(".arxiv.org"):
        return "arxiv"
    if host == "govinfo.gov" or host.endswith(".govinfo.gov"):
        return "govinfo"
    if host == "eric.ed.gov" or host.endswith(".eric.ed.gov"):
        return "eric"
    if DOI.search(first_page or ""):
        return "crossref"
    return None


def draw_registry(found: dict[str, str], seed: int = config.DRAW_SEED, total: int | None = None) -> dict[str, str]:
    """Up to 600 arXiv, 450 GovInfo and every ERIC document, then Crossref documents to fill `total`
    (REGISTRY_TOTAL, read when called)."""
    total = REGISTRY_TOTAL if total is None else total
    out: dict[str, str] = {}
    for source, cap in REGISTRY_CAPS:
        cands = sorted(k for k, s in found.items() if s == source)
        take = cands if cap is None or cap >= len(cands) else stream(seed, f"registry_{source}").sample(cands, cap)
        out.update({k: source for k in take})
    cands = sorted(k for k, s in found.items() if s == "crossref")
    room = max(0, total - len(out))
    take = cands if room >= len(cands) else stream(seed, "registry_crossref").sample(cands, room)
    out.update({k: "crossref" for k in take})
    return out


def check_disjoint(lists: dict[str, list[str]], groups: list[list[str]]) -> None:
    """Each named group of lists must not share a document."""
    for names in groups:
        seen: dict[str, str] = {}
        for n in names:
            for k in lists[n]:
                if k in seen:
                    raise AssertionError(f"{k} is in both {seen[k]} and {n}")
                seen[k] = n
