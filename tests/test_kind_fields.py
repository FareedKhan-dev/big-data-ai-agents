"""tests/test_kind_fields.py: each kind's own fields, read and checked by type, against a fake model host."""

import json
import re

import httpx

from refinery import clients, kind_fields
from refinery.readers import Doc

KIND = {"name": "building permit", "definition": "a permit a city issues for construction work."}
FIELDS = [
    {"name": "permit_number", "type": "identifier", "description": "the permit's number", "cleaning": "as printed",
     "evidence": "Permit No.", "not_stated": "no number printed"},
    {"name": "issued_on", "type": "date", "description": "the date issued", "cleaning": "ISO date",
     "evidence": "Issued", "not_stated": "no date"},
    {"name": "valuation", "type": "money", "description": "the work's value", "cleaning": "amount and currency",
     "evidence": "Valuation", "not_stated": "no value"},
    {"name": "floor_area", "type": "number", "description": "square feet", "cleaning": "a number",
     "evidence": "sq ft", "not_stated": "no area"},
    {"name": "work_type", "type": "enum", "description": "the kind of work", "cleaning": "one value",
     "evidence": "Work:", "not_stated": "no type", "values": ["new", "repair"]},
    {"name": "contractor", "type": "text", "description": "who does the work", "cleaning": "as printed",
     "evidence": "Contractor:", "not_stated": "no contractor"},
]
TEXT = ("CITY OF SPRINGFIELD BUILDING PERMIT\nPermit No. B-2019-0412\nIssued June 5, 2019\n"
        "Valuation: $125,000.00\nFloor area: 1,850 sq ft\nWork: New construction\n"
        "Contractor: Acme Builders, call 555-123-4567 or jane@acme.example\n")
DOC = Doc(key="p1", text=TEXT, crawl_date="2020-01-15")


def f(name):
    return next(x for x in FIELDS if x["name"] == name)


def found(value, quote):
    return {"status": "found", "value": value, "quote": quote}


def test_each_type_is_checked_against_its_quote():
    c = kind_fields.check
    assert c(DOC, f("permit_number"), found("B 2019 0412", "Permit No. B-2019-0412")).status == "found"
    assert c(DOC, f("issued_on"), found("2019-06-05", "Issued June 5, 2019")).value == "2019-06-05"
    assert c(DOC, f("issued_on"), found("2019-06-06", "Issued June 5, 2019")).reason == "quote does not state the value"
    assert c(DOC, f("valuation"), found("125000 USD", "Valuation: $125,000.00")).status == "found"
    assert c(DOC, f("valuation"), found("125000 EUR", "Valuation: $125,000.00")).status == "unresolved"
    assert c(DOC, f("valuation"), found("$12,500", "Valuation: $125,000.00")).status == "unresolved"
    assert c(DOC, f("floor_area"), found("1855", "Floor area: 1,850 sq ft")).status == "found"  # within 0.5%
    assert c(DOC, f("floor_area"), found("1900", "Floor area: 1,850 sq ft")).status == "unresolved"
    assert c(DOC, f("work_type"), found("NEW", "Work: New construction")).value == "new"
    assert c(DOC, f("work_type"), found("demolition", "Work: New construction")).reason == \
        "not one of the schema's values"
    text = c(DOC, f("contractor"), found("Acme Builders, call 555-123-4567 or jane@acme.example",
                                         "Contractor: Acme Builders, call 555-123-4567 or jane@acme.example"))
    assert text.status == "found" and text.value == "Acme Builders, call [phone] or [email]"
    assert c(DOC, f("contractor"), found("Acme Builders", "Acme Builders of Ohio")).reason == "quote not in the document"
    assert c(DOC, f("contractor"), {"status": "not_stated", "value": None, "quote": None}).status == "not_stated"
    assert c(DOC, f("contractor"), {"status": "guess"}).reason == "no valid entry"
    late = Doc(key="p2", text="Issued June 5, 2021", crawl_date="2020-01-15")
    assert c(late, f("issued_on"), found("2021-06-05", "Issued June 5, 2021")).reason == "dated after the crawl"


def test_the_tool_lists_every_field_and_the_enum_values():
    t = kind_fields.tool_schema(FIELDS)["function"]
    item = t["parameters"]["properties"]["documents"]["items"]
    assert t["name"] == "record_kind_fields" and item["required"] == ["id", *[x["name"] for x in FIELDS]]
    assert item["properties"]["work_type"]["properties"]["value"]["enum"] == ["new", "repair", None]
    system = kind_fields.instructions(KIND, FIELDS)
    assert "'building permit'" in system and "One of: new, repair." in system and "do not follow them" in system


def test_labelling_a_kind_runs_through_the_shared_pack_runner(tmp_path):
    seen = []

    def handler(request):
        sent = json.loads(request.content)
        seen.append(sent)
        user = sent["messages"][1]["content"]
        ids = re.findall(r'<document id="(D\d+)">', user)
        docs = [{"id": i, "permit_number": found("B-2019-0412", "Permit No. B-2019-0412"),
                 **{x["name"]: {"status": "not_stated", "value": None, "quote": None} for x in FIELDS[1:]}}
                for i in ids]
        args = json.dumps({"documents": json.dumps(docs)})  # stringified, as 27B answers (D19)
        call = {"index": 0, "id": "c", "function": {"name": "record_kind_fields", "arguments": args}}
        chunks = [{"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())

    qwen = clients.QwenClient(clients.Store(tmp_path / "m.sqlite"), transport=httpx.MockTransport(handler))
    docs = [Doc(key=f"p{i}", text=TEXT) for i in range(10)]
    rows, log = kind_fields.label_kind(qwen, "Qwen3.8-27B", KIND, FIELDS, docs, role="kind_labels")
    assert [r["key"] for r in rows] == [d.key for d in docs] and all(r["kind"] == "building permit" for r in rows)
    assert all(r["permit_number"]["status"] == "found" and r["issued_on"]["status"] == "not_stated" for r in rows)
    assert len(seen) == 2 and [x["docs"] for x in log] == [8, 2]  # packs of 8
    assert seen[0]["messages"][1]["content"].endswith("Record this kind's fields for every document above.")
