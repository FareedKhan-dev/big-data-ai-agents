"""tests/test_vote.py: candidates grouped under the matching rules and weighed by their sources' records."""

import math

from refinery import vote
from refinery.vote import Cand


def test_values_that_agree_under_the_rules_vote_together_and_the_trusted_source_speaks_for_them():
    rec = {("minutes", "date", "program:a"): (9, 10), ("minutes", "date", "program:b"): (6, 10),
           ("minutes", "date", "tagger"): (8, 10)}
    cands = [Cand("program:a", "2021-03-03", 10, 20), Cand("tagger", "March 3, 2021", 10, 23, conf=0.9),
             Cand("program:b", "2021-04-01", 40, 50)]
    out = vote.vote("minutes", "date", cands, rec)
    assert out["value"] == "2021-03-03" and out["source"] == "program:a" and out["n_agree"] == 2
    assert out["sources"] == ["program:a", "tagger"] and out["n_values"] == 2
    w_a, w_t = math.log((10 / 12) / (2 / 12)), 0.9 * math.log((9 / 12) / (3 / 12))  # 9 of 10 and 8 of 10, prior 1, 1
    assert abs(out["support"] - (w_a + w_t)) < 1e-3 and out["opposition"] > 0


def test_a_source_right_less_than_half_the_time_has_no_say_and_an_unknown_one_falls_back_to_its_pooled_record():
    rec = {("memo", "title", "program:bad"): (1, 10), ("*", "title", "tagger"): (40, 50)}
    assert vote.weight(rec, "memo", "title", "program:bad") == 0.0
    assert vote.weight(rec, "memo", "title", "tagger") > 1.0, "no record for memos: its record over every kind"
    assert vote.weight({}, "memo", "title", "tagger") == 0.0, "no record at all: an even chance, no weight"
    assert vote.vote("memo", "title", [Cand("program:x", "   ")], rec) is None


def test_authors_compare_as_name_sets_and_records_are_counted_per_kind_and_pooled():
    out = vote.vote("letter", "authors", [Cand("program:a", "J. Smith; M. Doe"),
                                          Cand("tagger", ["Mary Doe", "John Smith"], conf=0.8)], {})
    assert out["n_agree"] == 2 and out["value"] == ["J. Smith", "M. Doe"]
    rec = vote.record_of([("letter", "title", "tagger", "A Letter", "A Letter"),
                          ("memo", "title", "tagger", "Wrong", "A Memo"),
                          ("memo", "title", "tagger", None, "A Memo")])
    assert rec[("letter", "title", "tagger")] == (1, 1) and rec[("*", "title", "tagger")] == (1, 2)
