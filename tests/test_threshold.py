"""tests/test_threshold.py: the calibration recovers a known chance, and the fixed-sequence test keeps its promise."""

import random

import numpy as np

from refinery import threshold

NEED = round(0.90 / 0.95, 4)


def _high_chances(n: int, seed: int) -> list[float]:
    """Chances spread evenly over 0.8 to 1, closer to what the vote gives than an even spread over 0 to 1."""
    rng = random.Random(seed)
    return [0.8 + 0.2 * rng.random() for _ in range(n)]


def test_the_calibration_ranks_by_support_and_recovers_the_rate():
    rng = random.Random(0)
    xs, ys = [], []
    for _ in range(4_000):
        s = rng.uniform(0, 6)
        xs.append([s, 0.0, 1.0, 1.0, 1.0])
        ys.append(rng.random() < 1 / (1 + 2.718281828 ** -(s - 3)))
    m = threshold.fit(xs, ys)
    assert threshold.prob(m, [5.0, 0, 1, 1, 1]) > 0.8 > 0.2 > threshold.prob(m, [1.0, 0, 1, 1, 1])
    assert abs(threshold.prob(m, [3.0, 0, 1, 1, 1]) - 0.5) < 0.08
    flat = threshold.fit([[1, 0, 1, 1, 1]] * 10, [True] * 10)
    assert threshold.prob(flat, [9, 9, 9, 9, 9]) > 0.99, "one class only: its rate, whatever the features"


def test_fewest_right_matches_the_bound_at_every_size():
    for n in (30, 89, 90, 91, 250, 1_000):
        k = int(threshold.fewest_right(np.array([n]), NEED)[0])
        assert k > n or threshold.lower_bound(k, n) >= NEED
        assert threshold.lower_bound(k - 1, n) < NEED, n
    assert int(threshold.fewest_right(np.array([30]), NEED)[0]) == 31, "30 of 30 cannot reach 0.947 at 99.2%"


def test_the_threshold_keeps_its_promise_above_the_labels_error():
    probs = _high_chances(3_000, 1)
    rng = random.Random(2)
    right = [rng.random() < p for p in probs]  # a calibrated score: right as often as it says
    out = threshold.choose(probs, right, label_precision=0.95)
    assert out["need"] == NEED and out["lower"] >= out["need"] and out["agreement"] >= out["lower"]
    accepted = [p for p in probs if p >= out["threshold"]]
    assert len(accepted) == out["accepted"] and sum(accepted) / len(accepted) >= NEED, "true rate of the accepted"
    assert 0.9 < out["threshold"] < 1.0 and out["tested"] >= 2


def test_the_start_reads_the_chances_never_the_labels():
    probs = _high_chances(2_000, 3)
    starts = set()
    for seed in range(4):
        rng = random.Random(seed)
        starts.add(threshold.choose(probs, [rng.random() < p for p in probs], 0.95)["start"])
    starts.add(threshold.choose(probs, [True] * len(probs), 0.95)["start"])
    starts.add(threshold.choose(probs, [False] * len(probs), 0.95)["start"])
    assert len(starts) == 1


def test_an_overconfident_model_rarely_breaks_the_promise():
    """True chances 0.02 below what the model says: the promise may break in at most about DELTA of the runs."""
    probs = _high_chances(1_500, 7)
    truth = [p - 0.02 for p in probs]
    broken = accepted = 0
    for run in range(100):
        rng = random.Random(1_000 + run)
        out = threshold.choose(probs, [rng.random() < q for q in truth], 0.95)
        if out["threshold"] is None:
            continue
        accepted += 1
        kept = [q for p, q in zip(probs, truth) if p >= out["threshold"]]
        broken += sum(kept) / len(kept) < out["need"]
    assert accepted > 0 and broken <= 3


def test_nothing_is_accepted_when_the_test_fails_at_once_and_the_bound_is_exact():
    assert threshold.choose([0.9] * 100, [True] * 80 + [False] * 20, 0.95)["threshold"] is None
    assert threshold.choose([0.99] * 10, [True] * 10, 0.95)["tested"] == 0, "fewer than 30 values: never tested"
    assert threshold.choose([], [], 0.95)["start"] is None
    assert abs(threshold.lower_bound(95, 100, 0.025) - 0.8872) < 1e-3 and threshold.lower_bound(0, 10) == 0.0


def test_the_features_read_the_winning_sources_and_the_taggers_own_chance_d44():
    from refinery import vote

    cands = [vote.Cand("tagger", "Annual Report", 0, 13, 0.83), vote.Cand("program:k/p", "Annual Report", 0, 13),
             vote.Cand("tagger", "Other Title", 20, 31, 0.97)]
    v = {"value": "Annual Report", "sources": ["program:k/p", "tagger"], "support": 2.0, "opposition": 1.0,
         "n_agree": 2, "n_values": 2}
    x = threshold.features(v, 0.9, cands, "title")
    assert len(x) == len(threshold.FEATURES) and x[:5] == [2.0, 1.0, 2.0, 2.0, 0.9]
    assert x[5:] == [1.0, 1.0, 1.0, 0.83], "the tagger's chance for the winning value, not for the other one"
    assert threshold.features({**v, "sources": ["program:k/p"]}, 0.9, cands, "title")[5:] == [0.0, 1.0, 0.0, 0.0]
    assert threshold.features(v)[5:] == [1.0, 1.0, 1.0, 0.0], "no candidates given: no tagger chance"


def test_a_model_fitted_on_five_features_reads_only_those_d44():
    rng = random.Random(3)
    xs = [[rng.random() for _ in range(5)] for _ in range(300)]
    model = threshold.fit(xs, [x[0] > 0.5 for x in xs])
    assert len(model["w"]) == 5
    assert threshold.prob(model, xs[0] + [1.0, 0.0, 0.0, 0.7]) == threshold.prob(model, xs[0])
    nine = threshold.fit([x + [1.0, 0.0, 0.0, 0.5] for x in xs], [x[0] > 0.5 for x in xs])
    assert len(nine["w"]) == len(threshold.FEATURES)
