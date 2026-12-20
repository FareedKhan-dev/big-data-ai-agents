"""tests/test_adjudicator.py: disputes, checked decisions and the merged development labels."""

import json

import httpx

from refinery import adjudicator, clients
from refinery.matching import CORE_FIELDS
from refinery.readers import Doc

TEXT = "ANNUAL WATER QUALITY REPORT\nIssued by the Department of Energy\nJune 5, 2018\n" + "body " * 60
KINDS = [{"name": "minutes", "definition": "records of a meeting", "includes": "", "excludes": ""},
         {"name": "other", "definition": "anything else", "includes": "", "excludes": ""}]


def _row(key, kind="minutes", **found):
    r = {"key": key, "kind": kind}
    for f in CORE_FIELDS:
        r[f] = {"status": "not_stated", "value": None}
    for f, (v, q) in found.items():
        r[f] = {"status": "found", "value": v, "quote": q, "start": TEXT.find(q), "end": TEXT.find(q) + len(q)}
    return r


A = {"k1": _row("k1", title=("Annual Water Quality Report", "ANNUAL WATER QUALITY REPORT"),
                date=("2018-06-05", "June 5, 2018")),
     "k2": _row("k2", issuer=("Department of Energy", "Department of Energy"))}
B = {"k1": _row("k1", kind="other", title=("Water Report", "WATER"), date=("2018", "2018")),
     "k2": _row("k2")}


def test_disputes_follow_the_sealed_rules_and_include_unresolved_and_kind():
    assert adjudicator.disputes(A["k1"], B["k1"], with_kind=True) == ["title", "date", "kind"]
    assert adjudicator.disputes(A["k1"], B["k1"], with_kind=False) == ["title", "date"]
    assert adjudicator.disputes(A["k2"], B["k2"], with_kind=True) == ["issuer"]
    same_case = _row("k1", title=("annual water quality report", "ANNUAL WATER QUALITY REPORT"))
    assert "title" not in adjudicator.disputes(_row("k1", title=("Annual Water Quality Report",
                                                                 "ANNUAL WATER QUALITY REPORT")), same_case, False)
    gone = dict(A["k2"], place={"status": "unresolved", "value": "x", "reason": "quote not in the document"})
    assert "place" in adjudicator.disputes(gone, dict(A["k2"]), False), "a value code refused is disputed"


def test_decisions_are_checked_like_a_readers_and_unanswered_disputes_stay_unresolved(tmp_path):
    sent_all = []

    def host(request):
        sent = json.loads(request.content)
        sent_all.append(sent["messages"][1]["content"])
        assert "Disputed fields of D01:" in sent["messages"][1]["content"] and "minutes" in sent["messages"][1]["content"]
        decisions = [  # a one-item list where a text value is wanted is unwrapped (D22)
            {"id": "D01", "field": "title", "status": "found", "value": ["Annual Water Quality Report"],
             "quote": "ANNUAL WATER QUALITY REPORT"},
            {"id": "D01", "field": "date", "status": "found", "value": "2018-06-05", "quote": "June 6, 2018"},
            {"id": "D01", "field": "kind", "status": "found", "value": None, "quote": None, "kind_name": "other"},
            {"id": "D09", "field": "title", "status": "found", "value": "x", "quote": "x"}]
        call = {"index": 0, "id": "c", "function": {"name": "settle_fields",
                                                    "arguments": json.dumps({"decisions": decisions})}}
        chunk = {"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())

    qwen = clients.QwenClient(clients.Store(tmp_path / "m.sqlite"), transport=httpx.MockTransport(host))
    docs = [Doc("k1", TEXT), Doc("k2", TEXT)]
    decided = adjudicator.settle(qwen, docs, A, B, kinds=KINDS)
    assert decided[("k1", "title")]["status"] == "found"
    assert decided[("k1", "date")] ["reason"] == "quote not in the document"
    assert decided[("k1", "kind")] == {"status": "found", "value": "other"}
    assert decided[("k2", "issuer")] == {"status": "unresolved", "reason": "no decision"}
    # both documents went in one pack (packed by tokens); the one left unanswered was asked once more, alone (D22)
    assert len(sent_all) == 2 and "Disputed fields of D02:" in sent_all[0] and "Disputed fields of D02:" not in sent_all[1]
    assert "- issuer:" in sent_all[1]
    rows = {r["key"]: r for r in adjudicator.merge(docs, A, B, decided)}
    assert rows["k1"]["kind"] == "other" and rows["k1"]["date"]["status"] == "unresolved"
    assert sorted(rows["k1"]["settled"]) == ["date", "kind", "title"] and rows["k2"]["settled"] == ["issuer"]
    assert rows["k2"]["title"] == A["k2"]["title"], "an agreed field keeps Reader A's form"


def test_the_kind_is_read_wherever_the_adjudicator_wrote_it():
    names = ["other", "financial report", "brochure"]
    k = adjudicator.kind_decision
    assert k({"kind_name": "brochure"}, names) == {"status": "found", "value": "brochure"}
    assert k({"kind_name": None, "value": None, "status": "other"}, names)["value"] == "other"
    assert k({"value": ["brochure"], "status": "found"}, names)["value"] == "brochure"
    assert k({"value": "financial_report", "status": "financial_report"}, names)["value"] == "financial report"
    assert k({"value": "technical report", "status": "other"}, names)["value"] == "other"
    assert k({"value": "poem", "status": "found"}, names) == {"status": "unresolved"}
    assert k({"status": "found"}, None) == {"status": "unresolved"}
