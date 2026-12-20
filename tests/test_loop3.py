"""tests/test_loop3.py: loop 3's comparison, groups, tickets and repairs on small data and a fake model host. The
repaired programs run for real in the sandbox, so the keep decision is the real one."""

import json

import httpx

from refinery import clients, loop2, loop3
from refinery.readers import Doc

from test_loop2 import FIXED_DATE, GOOD_NUMBER, KIND, SCHEMA, WRONG_DATE, _doc


def F(status, value=None, **kw):
    return {"status": status, "value": value, **kw}


def test_every_outcome_of_version_1_against_a_new_label():
    c = loop3.compare
    assert c("date", F("accepted", "2019-06-01"), F("found", "2019-06-01")) == "right"
    assert c("date", F("accepted", "2019-06-02"), F("found", "2019-06-01")) == "wrong"
    assert c("date", F("accepted", "2019-06-02"), F("not_stated")) == "invented"
    assert c("date", F("not_stated"), F("not_stated")) == "right"
    assert c("date", F("not_stated"), F("found", "2019-06-01")) == "missed_absent"
    assert c("date", F("unresolved", "2019-06-01"), F("found", "2019-06-01")) == "held_back"
    assert c("date", F("unresolved", "1999"), F("found", "2019-06-01")) == "unresolved_wrong"
    assert c("date", F("unresolved", "1999"), F("not_stated")) == "unresolved_extra"
    assert c("date", F("not_found"), F("found", "2019-06-01")) == "missed"
    assert c("date", None, F("not_stated")) == "absent_ok"
    assert c("date", F("accepted", "2019"), F("unclear")) == "unknown"
    assert c("fee", F("accepted", "$40.00"), F("found", "EUR 40"), kind_type="money") == "wrong"   # currency named
    assert c("fee", F("accepted", "$40.00"), F("found", "$40"), kind_type="money") == "right"


def _hard(i, kind, v1, scan=False):
    return {"key": f"h{i:03d}", "kind": kind, "kind_p": 0.5 + i / 1000, "extractor": "rolmocr" if scan else "docling",
            "is_truncated": i % 5 == 0, "v1": json.dumps(v1)}


def test_failures_are_grouped_and_only_large_groups_get_a_ticket():
    hard, core = [], {}
    for i in range(40):
        if i < 25:
            hard.append(_hard(i, "permit", {"date": F("not_found")}, scan=i < 20))
            core[f"h{i:03d}"] = {"kind": "permit", "date": F("found", "2019-06-01")}
        else:
            hard.append(_hard(i, "permit", {"title": F("accepted", "Wrong")}))
            core[f"h{i:03d}"] = {"kind": "flyer", "title": F("found", "Permit"), "date": F("not_stated")}
    for i in range(40, 45):
        hard.append(_hard(i, "flyer", {"date": F("not_found")}))
        core[f"h{i:03d}"] = {"kind": "flyer", "date": F("found", "2019-06-01")}
    per = loop3.outcomes(hard, core, {}, {})
    assert per[0]["fields"]["date"] == "missed" and per[0]["scan"] and per[0]["cut_off"]
    assert per[30]["fields"]["title"] == "wrong" and per[30]["fields"]["date"] == "absent_ok"
    assert per[0]["fields"]["kind"] == "right" and per[30]["fields"]["kind"] == "wrong"
    groups, total = loop3.clusters(per)
    assert total == 60 and [(g["kind"], g["field"], g["outcome"], g["n"]) for g in groups] == [
        ("permit", "date", "missed", 25)]   # 15 title, 15 kind and 5 flyer date failures are under TICKET_MIN
    g = groups[0]
    assert g["id"] == "C001" and g["traits"]["scan"] == 0.8 and g["traits"]["other_kind"] == 0.0
    # a kind's own fields count only where Reader A agrees on the kind
    per2 = loop3.outcomes([_hard(1, "permit", {"fee": F("not_found")}), _hard(2, "permit", {"fee": F("not_found")})],
                          {"h001": {"kind": "permit"}, "h002": {"kind": "flyer"}},
                          {"h001": {"fee": F("found", "$40")}, "h002": {"fee": F("found", "$40")}},
                          {"permit": {"fee": "money"}})
    assert per2[0]["fields"]["fee"] == "missed" and "fee" not in per2[1]["fields"]
    assert sorted(g["keys"]) == [f"h{i:03d}" for i in range(25)] and g["keys"] != sorted(g["keys"])


def _ticket_host(answers, seen):
    def handler(request):
        sent = json.loads(request.content)
        seen.append(sent)
        tool = sent["tools"][0]["function"]["name"]
        args = answers[tool] if isinstance(answers[tool], dict) else answers[tool](seen)
        call = {"index": 0, "id": "c", "function": {"name": tool, "arguments": json.dumps(args)}}
        chunks = [{"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}]
        body = "".join(f"data: {json.dumps(x)}\n\n" for x in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
    return handler


def test_a_ticket_is_kept_only_when_it_cites_two_of_the_documents_it_was_shown(tmp_path):
    docs = {f"h{i:03d}": Doc(key=f"h{i:03d}", text=f"PERMIT\nIssued on the {i}th day of June 2019\n") for i in range(10)}
    cluster = {"id": "C001", "kind": "permit", "field": "date", "outcome": "missed", "n": 25, "share": 0.5,
               "keys": sorted(docs), "traits": {"scan": 0.8}}
    labels = {k: {"date": F("found", "2019-06", start=7, end=37)} for k in docs}
    v1 = {k: {"date": F("not_found")} for k in docs}
    for answer, want, cited in [
            ({"type": "program_gap", "cause": "ordinal days", "documents": ["F01", "F03", "F99"],
              "action": "add a pattern for 'the Nth day of Month YYYY'"}, "program_gap", ["h000", "h002"]),
            ({"type": "program_gap", "cause": "c", "documents": ["F02"], "action": "a"}, "unclear", ["h001"]),
            ({"type": "made_up", "cause": "c", "documents": ["F01", "F02"], "action": "a"}, "unclear",
             ["h000", "h001"])]:
        seen = []
        qwen = clients.QwenClient(clients.Store(tmp_path / f"{want}{len(answer['documents'])}.sqlite"),
                                  transport=httpx.MockTransport(_ticket_host({"record_ticket": answer}, seen)))
        t = loop3.analyse(qwen, cluster, docs, v1, labels, run="t")
        assert t["type"] == want and t["documents"] == cited and len(t["shown"]) == loop3.SAMPLE
        user = seen[0]["messages"][1]["content"]
        assert "Failure: missed in 25 documents" in user and '<document id="F08">' in user
        assert "Words around the label: PERMIT\nIssued on the" in user


def test_a_ticket_for_the_kind_itself_shows_both_kinds_d50(tmp_path):
    docs = {f"h{i:03d}": Doc(key=f"h{i:03d}", text=f"NEWSLETTER {i}\nSpring issue\n") for i in range(10)}
    cluster = {"id": "C002", "kind": "policy document", "field": "kind", "outcome": "wrong", "n": 30, "share": 0.1,
               "keys": sorted(docs), "traits": {"other_kind": 1.0}}
    labels = {k: {"kind": "newsletter", "title": F("found", "Spring issue")} for k in docs}
    seen = []
    answer = {"type": "wrong_label", "cause": "c", "documents": ["F01", "F02"], "action": "a"}
    qwen = clients.QwenClient(clients.Store(tmp_path / "k.sqlite"),
                              transport=httpx.MockTransport(_ticket_host({"record_ticket": answer}, seen)))
    t = loop3.analyse(qwen, cluster, docs, {k: {} for k in docs}, labels, run="t")
    user = seen[0]["messages"][1]["content"]
    assert '"value": "policy document"' in user and 'The reader\'s label: "newsletter" (found)' in user
    assert t["field"] == "kind" and t["documents"] == ["h000", "h001"]


def test_a_kind_is_repaired_from_version_1_with_its_tickets_in_front_of_the_agents(tmp_path):
    seen = []
    answers = {"record_review": {"programs": [{"name": "dates", "cause": "a fixed year", "changes": "parse it"}]},
               "write_programs": {"programs": [GOOD_NUMBER, FIXED_DATE]}}
    qwen = clients.QwenClient(clients.Store(tmp_path / "m.sqlite"),
                              transport=httpx.MockTransport(_ticket_host(answers, seen)))
    data = [_doc(i) for i in range(12)]
    names = [f.name for f in loop2.fields_for(SCHEMA)]
    progs, refused = loop2.to_programs({"programs": [GOOD_NUMBER, WRONG_DATE]}, KIND["name"], names, set(), 1)
    assert not refused
    v1 = [{"program": json.loads(p.to_json())} for p in progs]
    tickets = [{"cluster": "C001", "field": "date", "outcome": "wrong", "n": 40, "cause": "a fixed year",
                "action": "parse the printed date"}]
    res = loop3.repair_kind(qwen, KIND, SCHEMA, v1, tickets, data[:8], data[8:], run="t")
    assert res["before"]["dates"] < res["after"]["dates"] and res["tickets"] == ["C001"]
    dates = next(p for p in res["programs"] if p["program"]["name"] == "dates")
    assert dates["val"]["fields"]["date"]["f1"] == 1.0
    kept = {p["program"]["name"]: p["program"]["version"] for p in res["programs"]}
    assert kept == {"numbers": 1, "dates": 2}
    review_msg = next(m for m in seen if m["tools"][0]["function"]["name"] == "record_review")
    assert "Tickets from the trial" in review_msg["messages"][1]["content"]
    assert "a fixed year" in review_msg["messages"][1]["content"]


def test_stored_author_lists_are_compared_as_lists_d49():
    """The lake keeps authors as JSON text (lake.field_row); read back as text, two names became one."""
    import json

    from refinery import lake

    lab = {"status": "found", "value": ["John Smith", "Jane Doe"]}
    stored = {"status": "unresolved", "value": json.dumps(["John Smith", "Jane Doe"])}
    assert loop3.compare("authors", stored, lab) == "held_back"
    assert loop3.compare("authors", {**stored, "value": json.dumps(["John Smith"])}, lab) == "unresolved_wrong"
    assert lake.decode_value("title", "[Draft] Annual Report") == "[Draft] Annual Report"
    assert lake.decode_value("authors", "[not json") == "[not json"

