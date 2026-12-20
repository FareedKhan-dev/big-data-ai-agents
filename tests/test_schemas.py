"""tests/test_schemas.py: the Schema Architect and the Loss Auditor against a fake model host."""

import json
import re

import httpx

from refinery import clients, schemas
from refinery.readers import Doc

KIND = {"name": "building permit", "definition": "a permit a city issues for construction work",
        "includes": "permits, renewals", "excludes": "inspection reports"}


def _field(name, typ="text", **extra):
    return {"name": name, "type": typ, "description": f"the {name}", "cleaning": "as printed",
            "evidence": f"the words {name}", "not_stated": "not printed", **extra}


def _host(architect=None, gaps=None, additions=None, stringify=False):
    """Answers whichever tool the request offers. `gaps` maps a document's first word to its gaps."""
    def handler(request):
        sent = json.loads(request.content)
        tool = sent["tools"][0]["function"]["name"]
        user = sent["messages"][1]["content"]
        if tool == "record_schema":
            args = {"fields": architect}
        elif tool == "record_gaps":
            docs = re.findall(r'<document id="(D\d+)">\n(.*?)\n</document>', user, flags=re.S)
            args = {"documents": [{"id": i, "gaps": (gaps or {}).get(t.split()[0], [])} for i, t in docs]}
        else:
            args = {"fields": additions}
        if stringify:  # the way Qwen3.8-27B answered in the probe (D19)
            args = {k: json.dumps(v) for k, v in args.items()}
        call = {"index": 0, "id": "c", "function": {"name": tool, "arguments": json.dumps(args)}}
        chunks = [{"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
    return handler


def _qwen(tmp_path, handler):
    return clients.QwenClient(clients.Store(tmp_path / "m.sqlite"), transport=httpx.MockTransport(handler))


def test_fields_are_vetted_for_names_types_enums_repeats_and_privacy():
    proposed = [_field("permit_number", "identifier"), _field("title"), _field("Bad Name"),
                _field("fee", "currency"), _field("work_class", "enum", values=[]),
                _field("work_type", "enum", values=["new", "repair", "new", " "]),
                _field("owner_phone"), _field("contractor", evidence="the contractor's e-mail address"),
                _field("birth_date", "date"), _field("permit_number", "identifier")]
    kept, refused = schemas.keep_fields(proposed)
    assert [f["name"] for f in kept] == ["permit_number", "work_type"]
    assert kept[1]["values"] == ["new", "repair"]
    assert len(refused) == 8
    assert any("repeats" in r and "title" in r for r in refused)
    assert sum("private" in r for r in refused) == 3
    # the cap on fields
    many = [_field(f"field_{i}") for i in range(14)]
    kept, refused = schemas.keep_fields(many)
    assert len(kept) == schemas.MAX_FIELDS and len(refused) == 14 - schemas.MAX_FIELDS


def test_the_architect_keeps_good_fields_and_reports_too_few(tmp_path):
    good = [_field("permit_number", "identifier"), _field("issue_date", "date"), _field("valuation", "money"),
            _field("work_type", "enum", values=["new", "repair"])]
    docs = [Doc(key=f"k{i}", text=f"PERMIT {i}\nbody") for i in range(4)]
    out = schemas.architect(_qwen(tmp_path, _host(architect=good + [_field("owner_email")])), KIND, ["fee"], docs)
    assert out["kind"] == "building permit" and [f["name"] for f in out["fields"]] == [f["name"] for f in good]
    assert out["problems"] == ["owner_email: a private person's contact details or identity are never a field"]
    few = schemas.architect(_qwen(tmp_path / "b", _host(architect=good[:2])), KIND, [], docs)
    assert few["problems"] == [f"2 fields, fewer than {schemas.MIN_FIELDS}"]


def test_the_auditor_keeps_only_gaps_whose_words_are_in_the_document(tmp_path):
    docs = [Doc(key="a", text="ALPHA permit\nContractor license 7731 issued to the builder."),
            Doc(key="b", text="BETA permit\nNothing more.")]
    gaps = {"ALPHA": [{"fact": "contractor license", "quote": "Contractor   license 7731"},
                      {"fact": "made up", "quote": "a sentence that is not there"}],
            "BETA": [{"fact": "", "quote": "Nothing more."}]}
    schema = {"kind": "building permit", "fields": [_field("permit_number", "identifier")]}
    got = schemas.audit(_qwen(tmp_path, _host(gaps=gaps, stringify=True)), schema, docs, run="t")
    assert got == [{"key": "a", "fact": "contractor license", "quote": "Contractor   license 7731", "start": 13}]


def test_a_field_is_added_only_when_enough_audited_documents_need_it(tmp_path):
    assert schemas.needed(30) == 3 and schemas.needed(16) == 2 and schemas.needed(3) == 1
    gaps = [{"key": k, "fact": "contractor license", "quote": "license 77"} for k in ("a", "b")] + \
           [{"key": "c", "fact": "zoning", "quote": "zone R1"}]
    additions = [_field("contractor_license", "identifier", documents=["G001", "G002"]),
                 _field("zoning_district", documents=["G003"]),
                 _field("owner_ssn", "identifier", documents=["G001", "G002", "G003"])]
    schema = {"kind": "building permit", "fields": [_field("permit_number", "identifier")]}
    audited = [f"k{i}" for i in range(16)]
    out, notes = schemas.revise(_qwen(tmp_path, _host(additions=additions)), schema, gaps, audited, run="t")
    assert [f["name"] for f in out["fields"]] == ["permit_number", "contractor_license"]
    assert "zoning_district: 1 documents, under 2" in notes and "added contractor_license" in notes
    assert any(n.startswith("owner_ssn") and "private" in n for n in notes)
    # no gaps: nothing is asked and nothing changes
    same, none = schemas.revise(None, schema, [], audited, run="t")
    assert same is schema and none == []


def test_the_survey_facts_of_a_kind_come_from_its_note_ids():
    notes = [{"facts": ["permit number", "fee"]}, {"facts": ["meeting date"]}, {"facts": [3, "valuation"]}]
    assert schemas.facts_of(notes, ["N0001", "N0003", "N0009", "bad"]) == ["permit number", "fee", "valuation"]


def test_the_contract_finds_defaults_summaries_items_privacy_quoted_evidence_and_core_repeats():
    find = schemas.contract_findings
    assert find(_field("adjournment_time", cleaning="24-hour HH:MM", not_stated="no adjournment time is recorded")) == []
    # not stated must never be a value to fill in
    assert find(_field("meeting_type", "enum", values=["regular_meeting", "special_meeting"],
                       not_stated="regular_meeting")) == ["not_stated"]
    assert find(_field("issue_number", not_stated="null")) == ["not_stated"]
    assert find(_field("headline", not_stated="use the document title field value")) == ["not_stated", "core"]
    assert find(_field("currency", not_stated="Default to USD if unspecified")) == ["not_stated"]
    # catch-all and assumed values
    f = _field("quorum", "enum", values=["present", "absent", "assumed_present", "Other"])
    assert find(f) == ["enum_values"] and schemas.catch_alls(f) == ["assumed_present", "Other"]
    # summaries, long passages and converted units, but a standard date form is fine
    assert find(_field("subject_matter", cleaning="a concise phrase summarizing the topic")) == ["own_words"]
    assert find(_field("notice", cleaning="Capture the full disclaimer text")) == ["own_words"]
    assert find(_field("storage", cleaning="Standardize temperature units to Celsius")) == ["own_words"]
    assert find(_field("abstract", cleaning="single paragraph")) == ["own_words"]
    assert find(_field("deadline", "date", cleaning="Convert to YYYY-MM-DD format")) == []
    # one of many repeated items, but not the one meeting a set of minutes records
    assert find(_field("start_time", description="The start time of a specific session or race")) == ["one_value"]
    assert find(_field("item_price", "money")) == ["one_value"]
    assert find(_field("price", "money", description="The cost of the specific item or listing")) == ["one_value"]
    assert find(_field("meeting_type", description="The classification of the meeting session recorded")) == []
    # private people, but not an organization that happens to be religious
    assert find(_field("nationality")) == ["private"]
    assert find(_field("memorials", description="individuals noted as having died")) == ["private"]
    assert find(_field("level", description="the category selected by the registrant")) == ["private"]
    assert find(_field("organization", description="the club or religious body issuing it")) == []
    # evidence quoting particular documents, and core repeats
    assert find(_field("deadline", "date", evidence="G004: 'by the 31 st October'")) == ["evidence"]
    assert find(_field("deadline", "date", evidence="Deadline, Due date, Submit by")) == []
    assert find(_field("doi", "identifier")) == ["core"]


def test_a_repair_keeps_clean_fields_as_they_were_and_checks_every_rewrite(tmp_path):
    clean = _field("permit_number", "identifier", not_stated="no permit number is printed")
    schema = {"kind": "building permit", "fields": [
        clean,
        _field("work_type", "enum", values=["new", "repair", "other"], not_stated="new"),
        _field("valuation", "money", cleaning="a concise summary of the costs"),
        _field("contractor"),
    ]}
    reply = [
        dict(clean, description="rewritten although it had no finding"),     # a taken name: refused
        _field("work_type", "enum", values=["new", "repair", "unknown"], not_stated="no work type is ticked"),
        _field("valuation", "money", cleaning="a summary again"),               # still breaks the contract
        _field("inspection_date", "date", not_stated="no inspection date"),    # a new field that meets it
    ]
    out = schemas.repair(_qwen(tmp_path, _host(architect=reply)), KIND, schema, [Doc(key="k", text="PERMIT")],
                         run="t", extra={"contractor": ["one_value"]})
    assert out["findings"] == {"work_type": ["not_stated", "enum_values"], "valuation": ["own_words"],
                               "contractor": ["one_value"]}
    names = [f["name"] for f in out["fields"]]
    assert names == ["permit_number", "work_type", "inspection_date"]
    assert out["fields"][0] == clean                                       # kept exactly
    assert out["fields"][1]["values"] == ["new", "repair"]                 # the catch-all removed by code
    assert out["dropped"] == {"valuation": "still breaks own_words", "contractor": "left out for one_value"}
    assert any("permit_number repeats a field" in n for n in out["notes"])
    assert "kept inspection_date (new)" in out["notes"] and "kept work_type" in out["notes"]
    import pytest
    with pytest.raises(ValueError):
        schemas.repair(None, KIND, schema, [], run="t", extra={"no_such_field": ["private"]})
