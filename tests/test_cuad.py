"""tests/test_cuad.py: exam 3's loader and the sealed mapping from CUAD's categories to our fields, on a small file
written here in CUAD's own format (no download needed)."""

import json

from refinery import cuad


def _cuad_file(tmp_path):
    def qa(title, cat, answers):
        return {"id": f"{title}__{cat}", "question": f'... "{cat}" ...', "is_impossible": not answers,
                "answers": [{"text": a, "answer_start": 0} for a in answers]}

    contracts = [
        ("Acme_Supply", "SUPPLY AGREEMENT between Acme Widgets, Inc. and the Buyer, dated as of March 3, 2010.",
         {"Document Name": ["SUPPLY AGREEMENT"], "Parties": ["Acme Widgets, Inc.", "the Buyer", "Buyer"],
          "Agreement Date": ["March 3, 2010"], "Effective Date": [], "Governing Law": ["laws of the State of Ohio"]}),
        ("Short_Date", "HOSTING AGREEMENT ... ebix.com, Inc. ... 3/4/11",
         {"Document Name": ["HOSTING AGREEMENT"], "Parties": ["ebix.com, Inc.", "ebix", "eGain"],
          "Agreement Date": [], "Effective Date": ["3/4/11"], "Governing Law": []}),
        ("No_Date", "LICENSE AGREEMENT ... the date in Exhibit B ...",
         {"Document Name": ["LICENSE AGREEMENT"], "Parties": ["Licensor", "Party A"],
          "Agreement Date": [], "Effective Date": ["the date specified in Exhibit B"], "Governing Law": []}),
        ("Undated", "SERVICES AGREEMENT", {"Document Name": ["SERVICES AGREEMENT"], "Parties": ["Zeta LLC"],
                                          "Agreement Date": [], "Effective Date": [], "Governing Law": []}),
    ]
    data = [{"title": t, "paragraphs": [{"context": text, "qas": [qa(t, c, a) for c, a in ans.items()]
                                         + [qa(t, "Non-Compete", ["x"])]}]} for t, text, ans in contracts]
    p = tmp_path / "test.json"
    p.write_text(json.dumps({"version": "aok_v1.0", "data": data}), encoding="utf-8")
    return p


def test_load_keys_texts_and_only_the_mapped_categories(tmp_path):
    rows = cuad.load(_cuad_file(tmp_path))
    assert [r["key"] for r in rows] == ["cuad/0000:000", "cuad/0000:001", "cuad/0000:002", "cuad/0000:003"]
    assert set(rows[0]["answers"]) == set(cuad.CATEGORIES) and rows[0]["title"] == "Acme_Supply"
    t = cuad.contracts_table(rows)
    assert t.num_rows == 4 and "answers" not in t.column_names, "the VM gets the texts, never the labels"


def test_names_dates_and_not_stated_follow_the_sealed_rule(tmp_path):
    g = cuad.gold(cuad.load(_cuad_file(tmp_path)))
    a, b, c, d = (g[f"cuad/0000:{i:03d}"] for i in range(4))
    assert a["issuer"] == ["Acme Widgets, Inc."], "defined terms are not names"
    assert b["issuer"] == ["ebix.com, Inc.", "eGain"], "a company suffix or a capital anywhere names a party"
    assert c["issuer"] is None and d["issuer"] == ["Zeta LLC"]
    assert a["date"] == ["2010-03-03"] and b["date"] == ["2011-03-04"], "the effective date when no agreement date"
    assert "date" not in c and c["_unparsed"] == ["the date specified in Exhibit B"], "unknown, never guessed"
    assert d["date"] is None, "neither date labelled: not stated"
    assert a["title"] == ["SUPPLY AGREEMENT"] and a["governing_law"] == ["laws of the State of Ohio"]


def test_gold_dates_read_two_digit_years_only_in_labels():
    from refinery.toolbox import parse_date

    assert cuad.gold_date("3/4/11") == "2011-03-04" and cuad.gold_date("12-31-95") == "1995-12-31"
    assert cuad.gold_date("13/40/11") is None and cuad.gold_date("as of March 3, 2010") == "2010-03-03"
    assert parse_date("3/4/11") is None, "the pipeline's parser keeps refusing two-digit years"


def test_governing_law_is_scored_only_against_a_kind_field_that_names_it():
    schemas = [{"kind": "legal filing", "fields": [{"name": "governing_law"}, {"name": "court"}]},
               {"kind": "memo", "fields": [{"name": "subject"}]}]
    assert cuad.governing_fields(schemas) == {"legal filing": ["governing_law"], "memo": []}
