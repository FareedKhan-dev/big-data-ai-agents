"""tests/test_loop2.py: the Engineer, the Tester and the Reviewer on small documents and a fake model host. The
programs run for real in the sandbox (a fresh subprocess each), so the keep and revert decisions are the real ones."""

import json

import httpx

from refinery import clients, loop2
from refinery.readers import Doc

SCHEMA = {"kind": "building permit", "fields": [
    {"name": "permit_number", "type": "identifier", "description": "the permit's number", "cleaning": "as printed",
     "evidence": "Permit No.", "not_stated": "none"}]}
KIND = {"name": "building permit", "definition": "a permit a city issues."}


def _doc(i: int) -> tuple:
    text = f"CITY BUILDING PERMIT\nPermit No. B-{1000 + i}\nIssued June {i + 1}, 2019\nWork: new\n"
    core = {"date": {"status": "found", "value": f"2019-06-{i + 1:02d}",
                     "start": text.index("June"), "end": text.index("2019") + 4}}
    kind = {"permit_number": {"status": "found", "value": f"B-{1000 + i}",
                              "start": text.index("B-"), "end": text.index("B-") + 6}}
    return Doc(key=f"p{i}", text=text), core, kind


GOOD_NUMBER = {"name": "numbers", "approach": "the labelled line",
               "patterns": [{"name": "no", "pattern": r"Permit No\. ([A-Z]-\d+)"}],
               "fields": [{"field": "permit_number", "patterns": ["no"]}],
               "chooser": "def choose(field, cands):\n    return {'cand': 0, 'value': squash(cands[0]['value'])}"}
WRONG_DATE = {"name": "dates", "approach": "any year",
              "patterns": [{"name": "yr", "pattern": r"(\d{4})"}],
              "fields": [{"field": "date", "patterns": ["yr"]}],
              "chooser": "def choose(field, cands):\n    return {'cand': 0, 'value': '1999'}"}
FIXED_DATE = {**WRONG_DATE, "patterns": [{"name": "yr", "pattern": r"(June \d+, \d{4})"}],
              "chooser": "def choose(field, cands):\n    return {'cand': 0, 'value': parse_date(cands[0]['value'])}"}
LOOKBEHIND = {"name": "lookbehind", "approach": "a pattern RE2 refuses",
              "patterns": [{"name": "lb", "pattern": r"(?<=No\. )\S+"}],
              "fields": [{"field": "permit_number", "patterns": ["lb"]}],
              "chooser": "def choose(field, cands):\n    return {'cand': 0, 'value': cands[0]['value']}"}


def _host(seen):
    def handler(request):
        sent = json.loads(request.content)
        tool = sent["tools"][0]["function"]["name"]
        seen.append(tool)
        if tool == "record_review":
            args = {"programs": [{"name": "dates", "cause": "it returns a fixed year", "changes": "parse the date"},
                                 {"name": "numbers", "cause": "none", "changes": "keep it"}]}
        elif seen.count("write_programs") == 1:
            args = {"programs": [GOOD_NUMBER, WRONG_DATE, LOOKBEHIND]}
        else:
            args = {"programs": [GOOD_NUMBER, FIXED_DATE]}
        call = {"index": 0, "id": "c", "function": {"name": tool, "arguments": json.dumps(args)}}
        chunks = [{"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
    return handler


def test_score_and_keep_follow_the_sealed_rules():
    fields = loop2.fields_for(SCHEMA)
    labels = [{"permit_number": {"status": "found", "value": "B-1"}}, {"permit_number": {"status": "not_stated"}},
              {"permit_number": {"status": "unclear"}}]
    results = [{"fields": {"permit_number": {"value": "b-1"}}}, {"fields": {"permit_number": {"value": "X"}}},
               {"fields": {}}]
    sc = score = loop2.score(results, labels, fields)
    assert score["fields"]["permit_number"] == {"right": 1, "wrong": 0, "missed": 0, "invented": 1, "absent": 0,
                                                 "f1": 0.6667, "found": 1}
    assert sc["mean_f1"] == 0.6667  # fields with no found label (title, date ...) are left out of the mean
    better = {"mean_f1": 0.8, "fields": {"permit_number": {"f1": 0.8, "found": 1}}}
    worse_field = {"mean_f1": 0.9, "fields": {"permit_number": {"f1": 0.6, "found": 1}}}
    assert loop2.keep(sc, better) and not loop2.keep(sc, worse_field) and not loop2.keep(sc, sc)
    assert loop2.keep(None, sc) and not loop2.keep(sc, None)


def test_programs_with_answers_inside_them_are_refused():
    args = {"programs": [{**GOOD_NUMBER, "patterns": [{"name": "no", "pattern": r"(B-1000 City Permit)"}]}, LOOKBEHIND,
                         {**GOOD_NUMBER, "name": "extra", "fields": [{"field": "nonsense", "patterns": ["no"]}]}]}
    progs, problems = loop2.to_programs(args, "building permit", ["permit_number"], {"B-1000 City Permit"})
    assert progs == [] and len(problems) == 3
    assert "memorized label" in problems[0] and "does not compile" in problems[1] and "unknown fields" in problems[2]


def test_a_repair_is_kept_only_when_the_held_out_score_rises(tmp_path):
    seen = []
    qwen = clients.QwenClient(clients.Store(tmp_path / "m.sqlite"), transport=httpx.MockTransport(_host(seen)))
    data = [_doc(i) for i in range(12)]
    res = loop2.improve(qwen, KIND, SCHEMA, data[:8], data[8:], run="t", max_rounds=4)
    names = [p["program"]["name"] for p in res["programs"]]
    assert names == ["numbers", "dates"]
    assert any("lookbehind" in r and "does not compile" in r for r in res["log"][0]["refused"])
    first = res["log"][1]
    assert first["kept"] == ["dates"] and first["reverted"] == ["numbers"]  # same score: not kept
    dates = next(p for p in res["programs"] if p["program"]["name"] == "dates")
    assert dates["val"]["fields"]["date"]["f1"] == 1.0 and dates["program"]["version"] == 2
    # round 2 changes nothing, round 3 neither: two rounds without a gain stop the loop. Round 3 asks exactly
    # what round 2 asked, so the cache answers it and the host sees no new request
    assert [line["round"] for line in res["log"]] == [0, 1, 2, 3]
    assert seen.count("record_review") == 2 and seen.count("write_programs") == 4


def test_a_pattern_that_does_not_compile_is_dropped_and_the_rest_is_judged():
    good_and_bad = {**GOOD_NUMBER, "patterns": [*GOOD_NUMBER["patterns"], {"name": "ahead", "pattern": r"No(?=\.)"}],
                    "fields": [{"field": "permit_number", "patterns": ["no", "ahead"]}]}
    only_bad = {**GOOD_NUMBER, "name": "only_bad", "patterns": [{"name": "ahead", "pattern": r"No(?=\.)"}],
                "fields": [{"field": "permit_number", "patterns": ["ahead"]}]}
    names = [f.name for f in loop2.fields_for(SCHEMA)]
    progs, problems = loop2.to_programs({"programs": [good_and_bad, only_bad]}, KIND["name"], names, set())
    assert [p.name for p in progs] == ["numbers"] and progs[0].patterns == {"no": r"Permit No\. ([A-Z]-\d+)"}
    assert progs[0].fields == {"permit_number": ["no"]}
    assert any("kept without patterns ['ahead']" in x for x in problems)
    assert any(x.startswith("only_bad:") and "does not compile" in x for x in problems)


IMPORTING = {**GOOD_NUMBER, "name": "importer",
             "chooser": "import re\ndef choose(field, cands):\n    return {'cand': 0, 'value': cands[0]['value']}"}
NEW_DATES = {**FIXED_DATE, "name": "new_dates"}


def _recording_host(sent_users):
    """Round 0 writes one good program and one that imports (twice, so the retry gains nothing); every later
    request is answered with the good program and a new one."""
    def handler(request):
        sent = json.loads(request.content)
        tool = sent["tools"][0]["function"]["name"]
        user = sent["messages"][-1]["content"]
        sent_users.append((tool, user))
        if tool == "record_review":
            args = {"programs": [{"name": "numbers", "cause": "none", "changes": "keep it"}]}
        elif sum(1 for t, _ in sent_users if t == "write_programs") <= 2:
            args = {"programs": [GOOD_NUMBER, IMPORTING]}
        else:
            args = {"programs": [GOOD_NUMBER, NEW_DATES]}
        call = {"index": 0, "id": "c", "function": {"name": tool, "arguments": json.dumps(args)}}
        chunks = [{"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
    return handler


def test_refusals_go_back_to_the_engineer_and_a_missing_program_is_written(tmp_path):
    sent = []
    qwen = clients.QwenClient(clients.Store(tmp_path / "m.sqlite"), transport=httpx.MockTransport(_recording_host(sent)))
    data = [_doc(i) for i in range(12)]
    res = loop2.improve(qwen, KIND, SCHEMA, data[:8], data[8:], run="t", max_rounds=2)
    assert res["log"][0]["written"] == ["numbers"] and "Import is not allowed" in res["log"][0]["refused"][0]
    first_repair = [u for t, u in sent if t == "write_programs"][2]
    assert "Problems with the programs you wrote last time" in first_repair and "Import is not allowed" in first_repair
    assert "Also write 2 new programs" in first_repair and "Documents of this kind with their labels" in first_repair
    assert "trying first the fields no program tries yet: title" in first_repair
    assert res["log"][1]["added"] == ["new_dates"]
    assert sorted(p["program"]["name"] for p in res["programs"]) == ["new_dates", "numbers"]


def test_undefined_pattern_names_are_dropped_from_the_field_map():
    loose = {**GOOD_NUMBER, "fields": [{"field": "permit_number", "patterns": ["no", "gone"]},
                                       {"field": "date", "patterns": ["also_gone"]}]}
    names = [f.name for f in loop2.fields_for(SCHEMA)]
    progs, problems = loop2.to_programs({"programs": [loose]}, KIND["name"], names, set())
    assert [p.fields for p in progs] == [{"permit_number": ["no"]}]
    assert any("named patterns it does not define, ['also_gone', 'gone']" in x for x in problems)


def test_a_label_found_in_three_training_documents_is_vocabulary():
    fields = loop2.fields_for({"fields": [{"name": "court", "type": "text", "description": "d", "cleaning": "c"}]})
    labs = [{"court": {"status": "found", "value": v}} for v in
            ("Supreme Court of Ohio", "supreme  court of ohio", "Supreme Court of Ohio", "Court of Claims of Ohio")]
    assert loop2._labels_of(labs, fields) == {"Court of Claims of Ohio"}
    one = [{"court": {"status": "found", "value": "Supreme Court"}}, {}, {}]
    texts = ["Before the Supreme Court", "the SUPREME\n COURT held", "in the supreme court of"]
    assert loop2._labels_of(one, fields) == {"Supreme Court"}  # one document's label ...
    assert loop2._labels_of(one, fields, texts) == set()  # ... but words in three documents' text: vocabulary
    assert loop2._labels_of(one, fields, texts[:2]) == {"Supreme Court"}


def test_a_program_right_on_no_repair_document_is_dropped(tmp_path):
    seen = []
    qwen = clients.QwenClient(clients.Store(tmp_path / "m.sqlite"), transport=httpx.MockTransport(_host(seen)))
    data = [_doc(i) for i in range(12)]
    res = loop2.improve(qwen, KIND, SCHEMA, data[:8], data[8:], run="t", max_rounds=0)
    assert [p["program"]["name"] for p in res["programs"]] == ["numbers"]
    assert res["log"][-1] == {"round": "final", "dropped": ["dates: nothing right on the repair documents"]}


def test_enum_values_and_state_names_are_not_memorized_answers():
    fields = loop2.fields_for({"fields": [
        {"name": "doc_type", "type": "enum", "description": "d", "cleaning": "c", "values": ["certificate_of_service"]},
        {"name": "note", "type": "text", "description": "d", "cleaning": "c"}]})
    labs = [{"doc_type": {"status": "found", "value": "certificate_of_service"},
             "place": {"status": "found", "value": "Massachusetts"},
             "note": {"status": "found", "value": "a sentence long enough to count"}}]
    assert loop2._labels_of(labs, fields) == {"a sentence long enough to count"}


def test_the_tester_runs_a_large_set_in_batches_it_allows_d51(monkeypatch):
    """Loop 3's repair sets add the hard documents to a kind's pool and pass the Tester's 160 at a time."""
    from refinery import config, programs, readers

    calls = []

    def fake(p, texts, timeout=120.0):
        assert len(texts) <= config.TESTER_DOC_LIMIT
        calls.append(len(texts))
        return [{"fields": {}, "n": t} for t in texts]

    monkeypatch.setattr(programs, "run_sandboxed", fake)
    docs = [readers.Doc(key=f"d{i}", text=f"t{i}") for i in range(2 * config.TESTER_DOC_LIMIT + 5)]
    res, why = loop2.run_program(object(), docs)
    assert why == "" and calls == [config.TESTER_DOC_LIMIT, config.TESTER_DOC_LIMIT, 5]
    assert [r["n"] for r in res] == [d.text for d in docs], "results stay in document order"

