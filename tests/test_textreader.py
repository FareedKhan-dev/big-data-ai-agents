"""tests/test_textreader.py: the text reader's view, its training targets and the checks on its answers."""

import json

from refinery import readers, textreader

DOC = ("ANNUAL WATER QUALITY REPORT\nCity of Springfield Water Department\nIssued March 3, 2021\n"
       "Prepared by Jane Roe\nReport No. SWD-2021-04\n")


def _lab(text: str, quote: str, value) -> dict:
    i = text.index(quote)
    return {"status": "found", "value": value, "quote": quote, "start": i, "end": i + len(quote)}


def row_for(text: str) -> dict:
    return {"title": _lab(text, "ANNUAL WATER QUALITY REPORT", "Annual Water Quality Report"),
            "authors": _lab(text, "Prepared by Jane Roe", ["Jane Roe"]),
            "date": _lab(text, "Issued March 3, 2021", "2021-03-03"),
            "issuer": _lab(text, "City of Springfield Water Department", "City of Springfield Water Department"),
            "identifier": _lab(text, "Report No. SWD-2021-04", "SWD-2021-04"),
            "place": {"status": "not_stated"}}


def test_the_view_keeps_the_head_and_the_last_page_and_maps_back():
    assert textreader.view(DOC, None) == (DOC, [(0, 0, len(DOC))])
    long = "A" * 10_000 + "\nLAST PAGE: signed by the Clerk\n"
    v, pieces = textreader.view(long, [5_000, len(long)])
    assert v.startswith("A" * textreader.HEAD_CHARS) and v.endswith("signed by the Clerk\n")
    assert textreader.GAP in v and len(v) <= textreader.HEAD_CHARS + textreader.TAIL_CHARS + len(textreader.GAP)
    (vs, ds, n) = pieces[1]
    assert long[ds:ds + n] == v[vs:vs + n], "each piece of the view is the document's own text"
    head_only, pieces = textreader.view(long, None, head=4_000, tail=0)
    assert head_only == long[:4_000] and pieces == [(0, 0, 4_000)]


def test_targets_hold_quotes_in_view_and_refuse_what_cannot_be_taught():
    t = json.loads(textreader.target(DOC, None, row_for(DOC)))
    assert t["date"] == {"value": "2021-03-03", "quote": "Issued March 3, 2021"} and t["place"] is None
    unknown = {**row_for(DOC), "place": {"status": "unclear"}}
    assert textreader.target(DOC, None, unknown) is None, "an unknown label teaches nothing"
    long = "B" * 9_000 + "\nThe title is MIDDLE THING\n" + "C" * 9_000
    row = {**row_for(DOC), "title": _lab(long, "MIDDLE THING", "Middle Thing")}
    assert textreader.target(long, None, row) is None, "a quote the reader cannot see is never taught"


def test_answers_are_parsed_leniently_and_checked_like_any_reader():
    doc = readers.Doc("k", DOC)
    ans = ('Here it is:\n```json\n{"title": {"value": "Annual Water Quality Report", "quote": "ANNUAL WATER QUALITY '
           'REPORT"}, "date": {"value": "2021-03-03", "quote": "Issued March 3, 2021"}, "authors": null, '
           '"issuer": {"value": "Acme", "quote": "Acme Corporation"}, "identifier": "SWD", "place": null}\n```')
    got = textreader.check(doc, ans)
    assert got["title"].status == "found" and got["title"].start == 0
    assert got["date"].status == "found" and got["authors"].status == "not_stated"
    assert got["issuer"].reason == "quote not in the document"
    assert got["identifier"].reason == "not a value with a quote"
    assert textreader.check(doc, "no json here")["title"].reason == "no JSON answer"
    cands = textreader.candidates(got)
    assert set(cands) == {"title", "date"} and cands["date"][0].source == "text_reader"


def test_kind_fields_are_asked_and_checked_by_their_type():
    kf = [{"name": "status", "type": "enum", "values": ["Final", "Draft"], "description": "the report's status"}]
    msgs = textreader.messages(DOC, None, kf)
    assert msgs[0]["role"] == "system" and "status (enum)" in msgs[1]["content"] and "Final, Draft" in msgs[1]["content"]
    doc = readers.Doc("k", DOC + "Status: final\n")
    got = textreader.check(doc, json.dumps({"status": {"value": "final", "quote": "Status: final"}}), kf)
    assert got["status"].status == "found" and got["status"].value == "Final"
