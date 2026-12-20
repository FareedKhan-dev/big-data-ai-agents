"""tests/test_adjudicate.py: review items, scores and the packing test on made-up reader rows."""

import importlib.util
import sys

import pytest

from refinery import config
from refinery.matching import CORE_FIELDS

TEXT = "ANNUAL WATER QUALITY REPORT\nJune 5, 2018\n" + "body " * 100


@pytest.fixture(scope="module")
def adj():
    sys.path.insert(0, str(config.ROOT / "tools"))
    spec = importlib.util.spec_from_file_location("adjudicate", config.ROOT / "tools" / "adjudicate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(key, title=None, date=None, place_status="not_stated"):
    r = {"key": key}
    for f in CORE_FIELDS:
        r[f] = {"status": "not_stated", "value": None}
    if title:
        r["title"] = {"status": "found", "value": title, "quote": "ANNUAL WATER QUALITY REPORT", "start": 0, "end": 27}
    if date:
        r["date"] = {"status": "found", "value": date, "quote": "June 5, 2018", "start": 28, "end": 40}
    r["place"]["status"] = place_status
    return r


def _rows(single_title="Annual Water Quality Report"):
    return {"A": {"k1": _row("k1", "Annual Water Quality Report", "2018-06-05"), "k2": _row("k2")},
            "B": {"k1": _row("k1", "ANNUAL WATER QUALITY REPORT", "2018"), "k2": _row("k2")},
            "S": {"k1": _row("k1", single_title, "2018-06-05", place_status="unclear")}}


def test_agreeing_readers_share_an_entry_and_differing_ones_each_get_evidence(adj):
    its = {it["id"]: it for it in adj.items(_rows(), {"k1": TEXT, "k2": TEXT})}
    assert its["R000.title"]["agree"] and its["R000.title"]["entries"][0]["readers"] == ["A", "B", "S"]
    assert ">>ANNUAL WATER QUALITY REPORT<<" in its["R000.title"]["entries"][0]["evidence"]
    date = its["R000.date"]
    assert not date["agree"] and [e["readers"] for e in date["entries"]] == [["A", "S"], ["B"]]
    assert [e["status"] for e in its["R000.place"]["entries"]] == ["not_stated", "unclear"]
    assert its["R001.title"]["opening"].startswith("ANNUAL WATER"), "nothing found: the opening is shown"
    assert "DIFFER" in adj.render([date]) and "agree" in adj.render([its["R000.title"]])


def test_scores_count_right_absent_missed_and_wrong_against_my_verdicts(adj):
    verdicts = {"R000.title": {"truth": "Annual Water Quality Report"}, "R000.date": {"truth": "2018-06-05"},
                "R000.place": {"truth": None}, "R001.title": {"truth": None}, "R001.date": {"skip": True}}
    rep = adj.score(_rows(), verdicts)
    assert rep["A"]["total"] == {"right": 2, "wrong": 0, "missed": 0, "invented": 0, "absent": 2}
    assert rep["B"]["total"]["wrong"] == 1 and rep["B"]["accuracy"] == 3 / 4, "a year where the day was printed"
    assert rep["S"]["items"] == 3, "S only read the first documents"


def test_the_packing_test_keeps_packs_unless_single_documents_are_clearly_better(adj):
    v = {f"R000.{f}": {"truth": None} for f in CORE_FIELDS}
    v["R000.title"] = {"truth": "Annual Water Quality Report"}
    assert adj.packing_test(_rows(), v)["packs_stay"] is True
    worse = _rows()
    worse["A"]["k1"]["title"] = {"status": "not_stated", "value": None}
    res = adj.packing_test(worse, v)
    assert res["single_minus_packed"] == pytest.approx(1 / 6) and res["packs_stay"] is False
