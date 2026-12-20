"""tests/test_tagger.py: from a reader's labels to the tagger's spans and token tags, and from tags back to values."""

from refinery import lines, tagger
from refinery.readers import Doc


def _label(text: str, quote: str, value) -> dict:
    a = text.index(quote)
    return {"status": "found", "value": value, "quote": quote, "start": a, "end": a + len(quote)}


TEXT = ("ANNUAL WATER QUALITY REPORT\nCity of Example Water Department\nApproved March 3, 2021\n"
        "By John A. Smith and Mary Doe\nDocket No. AB-1734\n")


def test_the_value_is_found_inside_its_quote_or_the_quote_is_kept():
    q = _label(TEXT, "Approved March 3, 2021", "2021-03-03")
    (a, b), = tagger.value_spans(TEXT, "date", q["value"], q["start"], q["end"])
    assert TEXT[a:b] == "March 3, 2021"
    q = _label(TEXT, "Docket No. AB-1734", "AB-1734")
    (a, b), = tagger.value_spans(TEXT, "identifier", q["value"], q["start"], q["end"])
    assert TEXT[a:b] == "AB-1734"
    q = _label(TEXT, "By John A. Smith and Mary Doe", ["Smith, John A.", "Mary Doe"])
    spans = tagger.value_spans(TEXT, "authors", q["value"], q["start"], q["end"])
    assert [TEXT[a:b] for a, b in spans] == ["Smith", "Mary Doe"], "a name printed in another order: its surname"
    q = _label(TEXT, "City of Example Water Department", "the Water Department of Example")
    assert tagger.value_spans(TEXT, "issuer", q["value"], q["start"], q["end"]) == [(q["start"], q["end"])]


def test_an_example_places_every_value_it_can_and_records_the_rest_as_not_in_view():
    filler = "".join(f"Routine line {i} about the plant's pumps and valves.\n" for i in range(200))
    text = TEXT + filler + "Prepared for the archive in Salem, OR 97301\n"
    row = {"key": "k", "kind": "report",
           "title": _label(text, "ANNUAL WATER QUALITY REPORT", "Annual Water Quality Report"),
           "date": _label(text, "Approved March 3, 2021", "2021-03-03"),
           "authors": _label(text, "By John A. Smith and Mary Doe", ["John A. Smith", "Mary Doe"]),
           "place": {"status": "found", "value": "Nowhere", "quote": "x", "start": len(text) - 10,
                     "end": len(text) - 5},
           "issuer": {"status": "not_stated"}}
    ex = tagger.example(Doc("k", text, [len(text)]), row)
    got = {(ex.text[a:b], f) for a, b, f in ex.spans}
    assert ("March 3, 2021", "date") in got and ("John A. Smith", "authors") in got and ("Mary Doe", "authors") in got
    assert ("ANNUAL WATER QUALITY REPORT", "title") in got and ex.kind == "report"
    assert ex.not_in_view == [] or ex.not_in_view == ["place"]


def test_tags_align_to_tokens_and_decode_back_to_the_documents_text():
    text = "Report\nBy John Smith\n"
    w = lines.Window(text, [(0, 0, len(text))])
    spans = [(10, 20, "authors"), (0, 6, "title")]
    offsets = [(0, 0), (0, 6), (7, 9), (10, 14), (15, 20), (0, 0)]  # [CLS] Report By John Smith [SEP]
    ids = tagger.align(offsets, sorted(spans))
    assert [tagger.LABELS[i] for i in ids] == ["O", "B-title", "O", "B-authors", "I-authors", "O"]
    out = tagger.decode(w, text, offsets, ids, [1.0, 0.9, 0.5, 0.8, 0.6, 1.0])
    assert out["title"] == [{"value": "Report", "start": 0, "end": 6, "score": 0.9}]
    assert out["authors"][0]["value"] == "John Smith" and abs(out["authors"][0]["score"] - 0.7) < 1e-9
    # an I with no span of its field open still starts one
    orphan = [tagger.LABEL_ID[x] for x in ("O", "I-title", "O", "O", "O", "O")]
    assert tagger.decode(w, text, offsets, orphan, [1.0] * 6)["title"][0]["value"] == "Report"
