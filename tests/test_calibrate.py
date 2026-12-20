"""tests/test_calibrate.py: records, calibration, the labels' precision and thresholds on a synthetic development
pass where every source's reliability and every label's truth is known."""

import random

import pytest

from refinery import calibrate
from refinery.matching import CORE_FIELDS


def _pass(n: int, seed: int, label_right: float = 0.97):
    """Two sources per field: a program right 95% of the time and a tagger right 85%; labels right label_right.
    A wrong value is the same string whichever source or label gives it, so a wrong source matches a wrong label."""
    rng = random.Random(seed)
    votes, labels, truth = [], {}, {}
    for i in range(n):
        key, cands, row, t = f"d{i:04d}", {}, {}, {}
        for f in CORE_FIELDS:
            right = f"Value {f} {i}" if f != "date" else f"20{10 + i % 10}-0{1 + i % 9}-1{i % 10}"
            wrong = f"Other {f} {i}" if f != "date" else "1999-01-01"
            prog = right if rng.random() < 0.95 else wrong
            tag = right if rng.random() < 0.85 else wrong
            cands[f] = [{"source": "program:k/p", "value": prog, "start": 0, "end": 1},
                        {"source": "tagger", "value": tag, "start": 0, "end": 1, "conf": 0.8}]
            if f == "authors":
                cands[f] = [{**c, "value": [c["value"]]} for c in cands[f]]
                right = [right]
            label = right if rng.random() < label_right else (wrong if f != "authors" else [wrong])
            row[f] = {"status": "found", "value": label}
            t[f] = right
        votes.append({"key": key, "kind": "k", "candidates": cands})
        labels[key], truth[key] = row, t
    return votes, labels, truth


def test_records_calibration_label_precision_and_thresholds():
    va, la, ta = _pass(1_000, 1)
    vb, lb, _ = _pass(1_000, 2)
    a = calibrate.items_of(va, la, {})
    b = calibrate.items_of(vb, lb, {})
    rec = calibrate.record(a)
    prog, tag = rec[("k", "title", "program:k/p")], rec[("k", "title", "tagger")]
    agreement = lambda p: p * 0.97 + (1 - p) * 0.03  # noqa: E731  right with a right label, or wrong with a wrong one
    assert abs(prog[0] / prog[1] - agreement(0.95)) < 0.03 and abs(tag[0] / tag[1] - agreement(0.85)) < 0.03
    truth = {k: v for k, v in list(ta.items())[:190]}  # the reviewed documents
    out = calibrate.fit(a, b, truth)
    lp = out["label_precision"]
    assert lp["agreeing"] > 500 and 0.93 < lp["rate"] <= 1.0 and lp["lower"] < lp["rate"]
    for f in CORE_FIELDS:  # the promise: what each threshold accepts matches its labels often enough
        th = out["thresholds"][f]
        assert th["threshold"] is not None and th["lower"] >= th["need"] == round(0.9 / lp["lower"], 4)


def test_unknown_labels_count_nowhere_and_no_review_is_refused():
    votes, labels, _ = _pass(50, 3)
    labels["d0000"]["title"] = {"status": "unclear"}
    items = calibrate.items_of(votes, labels, {})
    assert sum(1 for it in items if not it["known"]) == 1
    assert calibrate.label_value({"date": {"status": "not_stated"}}, "date") == (True, None)
    with pytest.raises(ValueError):
        calibrate.fit(items, items, truth={})


def test_outcomes_give_each_items_status_and_whether_it_ends_right():
    va, la, ta = _pass(1_000, 1)
    vb, lb, _ = _pass(1_000, 2)
    a, b = calibrate.items_of(va, la, {}), calibrate.items_of(vb, lb, {})
    fitted = calibrate.fit(a, b, dict(list(ta.items())[:190]))
    rows = calibrate.outcomes(b, fitted)
    assert len(rows) == len(b) and {r["status"] for r in rows} <= {"accepted", "unresolved", "not_found"}
    acc = [r for r in rows if r["status"] == "accepted"]
    assert acc and sum(r["right"] for r in acc) / len(acc) > 0.9
    assert not any(r["right"] for r in rows if r["status"] != "accepted")


def _empty_pass(n: int, seed: int, absent_share: dict[str, float]):
    """Documents where no source finds the field: the label says not stated with the given share, else a value."""
    rng = random.Random(seed)
    votes, labels = [], {}
    for i in range(n):
        key, row = f"e{seed}_{i:04d}", {}
        for f in CORE_FIELDS:
            absent = rng.random() < absent_share.get(f, 0.0)
            row[f] = {"status": "not_stated"} if absent else {"status": "found", "value": f"Value {f} {i}"}
        votes.append({"key": key, "kind": "k", "candidates": {}})
        labels[key] = row
    return calibrate.items_of(votes, labels, {})


def test_an_absence_is_trusted_only_where_empty_fields_are_reliably_not_stated():
    items = _empty_pass(800, 7, {"identifier": 0.99, "place": 0.80, "title": 0.10})
    out = calibrate.absences(items, {}, label_prec=0.98)
    need = round(0.9 / 0.98, 4)
    assert out["identifier"]["trusted"] and out["identifier"]["lower"] >= need == out["identifier"]["need"]
    assert not out["place"]["trusted"] and not out["title"]["trusted"]
    assert out["identifier"]["empty"] == 800
    assert not calibrate.absences(items[:6 * 20], {}, 0.98)["identifier"]["trusted"], "too few empty items"
    assert not any(a["trusted"] for a in calibrate.absences(items, {}, None).values()), "no review, no trust"


def test_the_absence_labels_own_precision_comes_from_the_review():
    items = _empty_pass(50, 8, {"identifier": 1.0})
    truth = {it["key"]: {"identifier": None} for it in items[:30] if it["field"] == "identifier"}
    keys = list(truth)
    for k in keys[:3]:
        truth[k] = {"identifier": "doi:10.1/x"}  # the review found an identifier the readers missed
    alp = calibrate.absence_label_precision(items, truth)
    assert (alp["right"], alp["labelled_absent"]) == (len(keys) - 3, len(keys)) and alp["lower"] < alp["rate"]


def test_outcomes_store_a_trusted_absence_as_not_stated():
    items = _empty_pass(10, 9, {"identifier": 1.0})
    fitted = {"record": {}, "calib": {}, "threshold_values": {}, "absent_ok": {"identifier": True}}
    st = {(r["field"]) for r in calibrate.outcomes(items, fitted) if r["status"] == "not_stated"}
    assert st == {"identifier"}


def test_outcomes_say_whether_the_best_value_is_right_whatever_its_status_d45():
    va, la, ta = _pass(1_000, 1)
    vb, lb, _ = _pass(1_000, 2)
    a, b = calibrate.items_of(va, la, {}), calibrate.items_of(vb, lb, {})
    fitted = calibrate.fit(a, b, dict(list(ta.items())[:190]))
    rows = calibrate.outcomes(b, fitted)
    assert all(r["best"] for r in rows if r["right"]), "accepted and right is a right best value"
    none = {**fitted, "threshold_values": {f: None for f in fitted["threshold_values"]}}
    rows = calibrate.outcomes(b, none)
    assert not any(r["right"] for r in rows), "nothing accepted, nothing accepted and right"
    assert sum(r["best"] for r in rows) / len(rows) > 0.8, "the best values are still mostly right"


def test_the_routing_rows_carry_both_measures_d45(monkeypatch):
    import importlib.util

    from refinery import config, labelling

    spec = importlib.util.spec_from_file_location("readers_vm_d45", config.ROOT / "vm" / "readers.py")
    rd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rd)
    monkeypatch.setattr(rd, "reader_cands", lambda d, answer, schemas: {})
    votes, labels, truth = _pass(600, 5)
    votes = [{**v, "kind_p": 0.9} for v in votes]
    truth = dict(list(truth.items())[:190])
    choose, second = labelling.dev_halves(list(labels))
    kp = {v["key"]: 0.9 for v in votes}
    half = lambda keys: calibrate.items_of([v for v in votes if v["key"] in set(keys)], labels, kp)  # noqa: E731
    fitted = calibrate.fit(half(choose), half(second), truth)
    _, table = rd.fit_with_reader(votes, [{"key": v["key"]} for v in votes], {}, {}, fitted, labels, truth)
    assert set(table) == set(CORE_FIELDS) and all(table[f]["measure"] in ("accepted", "best") for f in table)
    assert all(g in (0.0, None) for f in table for s, g in table[f].items() if s != "measure"), \
        "a reader that adds nothing gains nothing"
