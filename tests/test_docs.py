"""tests/test_docs.py: the document-level draws (D8) and the near-duplicate check, on inputs of known shape."""

import random

import numpy as np
import pytest

from refinery import docs, neardup


def shards(n, rows=1000, prefix="000"):
    return {f"{prefix}_00000/{i:04d}": rows for i in range(n)}


def test_the_exam_lists_are_disjoint_ordered_and_exact():
    d = docs.draw_exam(shards(300), seed=1)
    assert (len(d["exam_random"]), len(d["questions"]), len(d["spare"])) == (3400, 500, 3000)
    assert d["gold_random"] == d["exam_random"][:400], "the gold set is the first 400 of the random list"
    docs.check_disjoint(d, [["exam_random", "questions", "spare"]])
    assert d == docs.draw_exam(shards(300), seed=1)


def test_the_building_pools_never_share_a_document_and_development_has_its_own_shards():
    d = docs.draw_building(shards(1000, prefix="123"), seed=1)
    assert len(d["dev_shards"]) == 100
    docs.check_disjoint(d, [["development", "embed_pool", "kind_tests", "training"]])
    dev = set(d["dev_shards"])
    assert all(k.split(":")[0] in dev for k in d["development"])
    assert not any(k.split(":")[0] in dev for n in ("embed_pool", "kind_tests", "training") for k in d[n])
    assert (len(d["embed_pool"]), len(d["kind_tests"]), len(d["training"])) == (20000, 900, 16000)


def test_registries_are_found_by_website_then_by_a_doi():
    assert docs.registry_source("https://arxiv.org/pdf/2401.00001", "") == "arxiv"
    assert docs.registry_source("https://www.govinfo.gov/content/pkg/X/pdf/X.pdf", "") == "govinfo"
    assert docs.registry_source("https://files.eric.ed.gov/fulltext/ED500000.pdf", "") == "eric"
    assert docs.registry_source("https://example.org/a.pdf", "see doi:10.1000/xyz123 here") == "crossref"
    assert docs.registry_source("https://notarxiv.org/a.pdf", "no identifier") is None


def test_the_registry_list_keeps_its_caps_and_fills_with_crossref():
    found = {f"k{i:05d}": s for i, s in enumerate(["arxiv"] * 900 + ["govinfo"] * 100 + ["eric"] * 120
                                                   + ["crossref"] * 5000)}
    got = docs.draw_registry(found, seed=1)
    counts = {s: sum(1 for v in got.values() if v == s) for s in ("arxiv", "govinfo", "eric", "crossref")}
    assert counts == {"arxiv": 600, "govinfo": 100, "eric": 120, "crossref": 2000 - 820}


def test_asking_for_more_than_exists_fails_loudly():
    with pytest.raises(ValueError):
        docs.draw_outside(shards(1), seed=1)  # 1,000 documents cannot give 1,700


# ---- near-duplicates ----------------------------------------------------------------------------------------

def text(seed, n=600):
    r = random.Random(seed)
    words = ["budget", "council", "road", "river", "permit", "school", "water", "report", "zoning", "hearing",
             "grant", "audit", "bridge", "transit", "park", "library", "tax", "levy", "district", "plan"]
    return " ".join(r.choice(words) + str(r.randrange(50)) for _ in range(n))


def test_copies_and_near_copies_are_flagged_and_unrelated_text_is_not():
    exam = {"e1": text(1), "e2": text(2)}
    edited = text(1).split()
    edited[100:105] = ["changed", "words", "in", "the", "middle"]
    other = {"same": "  " + text(1).upper() + "\n", "near": " ".join(edited), "far": text(3)}
    got = neardup.flag(exam, other)
    assert got["same"][0] == "exact" and got["same"][1] == "e1"
    assert got["near"][0] == "near" and got["near"][1] == "e1" and got["near"][2] >= 0.8
    assert "far" not in got


def test_signatures_estimate_jaccard_and_never_overflow():
    s = neardup.signature(text(1))
    assert s.dtype == np.uint64 and (s < (1 << 31)).all()
    assert neardup.similarity(s, neardup.signature(text(1))) == 1.0
    assert neardup.similarity(s, neardup.signature(text(5))) < 0.2
