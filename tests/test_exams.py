"""tests/test_exams.py: Stage 3's scoring (refinery/exams.py), the two-stage bootstrap and verdicts
(refinery/stats.py) and the prediction-powered estimate (refinery/population.py) against ppi_py."""

import numpy as np
import pytest

from refinery import exams, population, stats


def test_outcomes_follow_the_sealed_rules_and_set_aside_what_the_gold_could_not_see():
    assert exams.outcome("title", "Annual Water Quality Report", "ANNUAL WATER QUALITY REPORT") == "right"
    assert exams.outcome("title", None, "Annual Report") == "missed"
    assert exams.outcome("date", "2021-03-03", None) == "invented"
    assert exams.outcome("date", None, None) == "absent"
    # the gold saw only part of the document and found nothing: our value outside its view, or our own silence
    assert exams.outcome("date", "2021-03-03", None, in_view=False, saw_whole=False) == "unscorable"
    assert exams.outcome("date", None, None, saw_whole=False) == "unscorable"
    assert exams.outcome("date", "2021-03-03", None, in_view=True, saw_whole=False) == "invented"
    assert exams.outcome("date", "2021-03-03", "2021-03-03", in_view=False, saw_whole=False) == "right"


def test_micro_scores_count_skips_as_misses_and_match_the_bootstrap_form():
    outs = ["right"] * 6 + ["wrong"] * 2 + ["missed"] * 3 + ["invented"] + ["absent"] * 2 + ["unscorable"]
    s = exams.prf(exams.tally(outs))
    assert s["precision"] == pytest.approx(6 / 9) and s["recall"] == pytest.approx(6 / 11)
    assert s["f1"] == pytest.approx(2 * (6 / 9) * (6 / 11) / (6 / 9 + 6 / 11))
    assert s["f1"] == pytest.approx(exams.f1_of(exams.doc_counts(outs)))
    assert s["not_stated_right"] == pytest.approx(2 / 3) and s["unscorable"] == 1 and s["scored"] == 14
    both = exams.doc_counts(outs) + exams.doc_counts(["right"] * 9 + ["missed"] * 3)
    assert exams.ratio_of_f1(both) == pytest.approx(s["f1"] / exams.f1_of([9, 0, 3, 0]))
    assert exams.diff_of_f1(both) == pytest.approx(s["f1"] - exams.f1_of([9, 0, 3, 0]))
    with pytest.raises(ValueError):
        exams.tally(["right", "maybe"])


def test_risk_coverage_ranks_by_chance_and_measures_the_area():
    r = exams.risk_coverage([0.9, 0.8, 0.3, 0.6], [True, True, False, False], points=4)
    # ranked: 0.9 right, 0.8 right, 0.6 wrong, 0.3 wrong -> accuracy 1, 1, 2/3, 1/2
    assert [c["accuracy"] for c in r["curve"]] == pytest.approx([1.0, 1.0, 2 / 3, 0.5])
    assert r["aurc"] == pytest.approx((0 + 0 + 1 / 3 + 1 / 2) / 4) and r["accuracy_all"] == 0.5
    assert exams.risk_coverage([], [])["aurc"] is None


def test_straight_through_counts_documents_with_every_core_field_settled():
    settled = {f: ("accepted", "right") for f in exams.CORE_FIELDS}
    docs = [{"fields": settled},
            {"fields": {**settled, "place": ("not_stated", "absent"), "date": ("accepted", "wrong")}},
            {"fields": {**settled, "title": ("unresolved", "right")}}]
    s = exams.straight_through(docs)
    assert s["straight_through"] == 2 and s["rate"] == pytest.approx(2 / 3)
    assert s["values_right"] == pytest.approx(11 / 12) and s["documents_all_right"] == 1


def _two_stage(rng, shards=60, per=8, spread=0.25, base=0.7):
    """Documents in shards that share an effect: each shard's rate is base plus a shard draw, so documents of one
    shard are alike, the case the sealed intervals are built for."""
    rates = np.clip(base + rng.normal(0, spread, shards), 0.02, 0.98)
    groups, vals = [], []
    for s in range(shards):
        for _ in range(per):
            groups.append(f"s{s}")
            vals.append([float(rng.random() < rates[s]), 1.0])
    return groups, vals, float(np.clip(base + rng.normal(0, spread, 200_000), 0.02, 0.98).mean())


def test_the_two_stage_bootstrap_widens_for_alike_shards_and_covers_the_truth():
    rng = np.random.default_rng(7)
    mean = lambda s: s[0] / s[1]  # noqa: E731
    covered, effects, runs = 0, [], 80
    for k in range(runs):
        g, v, truth = _two_stage(rng)
        b = stats.cluster_bootstrap(g, v, mean, n=300, seed=k)
        assert b["point"] == pytest.approx(np.mean([x[0] for x in v]))
        covered += b["low"] <= truth <= b["high"]
        effects.append(b["design_effect"])
    assert covered / runs >= 0.85, f"the interval covers the truth {covered} of {runs} times"
    assert np.mean(effects) > 1.5, "documents of a shard are alike, so drawing documents alone is too narrow"
    g = [f"s{i}" for i in range(200)]
    v = [[float(i % 3 == 0), 1.0] for i in range(200)]
    flat = stats.cluster_bootstrap(g, v, mean, n=4_000, seed=1)
    assert flat["design_effect"] == pytest.approx(1.0, abs=0.12), "one document a shard: no clustering"


def test_verdicts_follow_the_sealed_three_way_rule():
    assert stats.verdict(0.93, 0.97, 0.90, "at_least") == "met"
    assert stats.verdict(0.85, 0.89, 0.90, "at_least") == "not met"
    assert stats.verdict(0.88, 0.94, 0.90, "at_least") == "unresolved"
    assert stats.verdict(0.001, 0.03, 0.0, "above") == "met" and stats.verdict(-0.02, 0.0, 0.0, "above") == "not met"
    assert stats.verdict(1.0, 4.0, 5.0, "at_most") == "met" and stats.verdict(5.5, 9.0, 5.0, "at_most") == "not met"
    with pytest.raises(ValueError):
        stats.verdict(0, 1, 0, "near")


def test_the_prediction_powered_mean_matches_ppi_py():
    ppi = pytest.importorskip("ppi_py")
    rng = np.random.default_rng(3)
    truth = rng.random(3_400) < 0.72
    judge = np.where(rng.random(3_400) < 0.9, truth, ~truth).astype(float)
    y, fl, fu = truth[:400].astype(float), judge[:400], judge[400:]
    for lam in (None, 1.0, 0.0):
        ours = population.ppi_mean(y, fl, fu, lam=lam)
        lo, hi = ppi.ppi_mean_ci(y, fl, fu, alpha=0.05, lam=lam)
        assert ours["low"] == pytest.approx(float(np.ravel(lo)[0]), abs=1e-9)
        assert ours["high"] == pytest.approx(float(np.ravel(hi)[0]), abs=1e-9)
    tuned = population.ppi_mean(y, fl, fu)
    assert 0 < tuned["lam"] <= 1 and tuned["high"] - tuned["low"] < population.ppi_mean(y, fl, fu, 0.0)["high"] \
        - population.ppi_mean(y, fl, fu, 0.0)["low"], "the judge narrows the gold-only interval"
    rows = population.rows(list(y) + [None] * len(fu), list(fl) + list(fu))
    assert population.statistic(tuned["lam"])(np.sum(rows, axis=0)) == pytest.approx(tuned["point"])
    groups = [f"s{i // 11}" for i in range(len(rows))]
    b = stats.cluster_bootstrap(groups, rows, population.statistic(tuned["lam"]), n=400, seed=0)
    assert b["low"] < tuned["point"] < b["high"] and b["undefined"] == 0
