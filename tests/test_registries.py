"""tests/test_registries.py: exam 1's lookups (refinery/registries.py) against fake registries: the identifiers, the
four parsers, the cache, arXiv in batches, an unanswered document counted, and the sealed comparison."""

import json

import httpx

from refinery import config, registries

ATOM_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2103.06268v2</id>
    <updated>2021-11-08T18:00:00Z</updated>
    <published>2021-03-10T17:00:00Z</published>
    <title>CUAD: An Expert-Annotated NLP
      Dataset for Legal Contract Review</title>
    <author><name>Dan Hendrycks</name></author>
    <author><name>Collin Burns</name></author>
    <author><name>The CUAD Collaboration</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format_for_9999.99999</id>
    <title>Error</title>
  </entry>
</feed>"""

MODS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<mods xmlns="http://www.loc.gov/mods/v3">
  <titleInfo><title>Annual Report of the Federal Reserve Board</title></titleInfo>
  <name type="personal"><namePart>Jerome H. Powell</namePart><role><roleTerm>author</roleTerm></role></name>
  <name type="corporate"><namePart>Board of Governors</namePart><role><roleTerm>publisher</roleTerm></role></name>
  <name type="corporate"><namePart>United States</namePart><namePart>Congress</namePart>
    <role><roleTerm>author</roleTerm><roleTerm>aut</roleTerm></role></name>
  <name type="personal"><namePart type="family">Brainard</namePart><namePart type="given">Lael</namePart>
    <namePart type="date">1962-</namePart><role><roleTerm>author</roleTerm></role></name>
  <originInfo><dateIssued>2019-06-30</dateIssued></originInfo>
</mods>"""


def test_record_ids_follow_the_sealed_rule():
    assert registries.record_id("arxiv", "https://arxiv.org/pdf/2103.06268v2.pdf") == "2103.06268"
    assert registries.record_id("arxiv", "http://arxiv.org/abs/math.GT/0309136v1") == "math.GT/0309136"
    assert registries.record_id("govinfo", "https://www.govinfo.gov/content/pkg/FR-2019-03-21/pdf/2019-05350.pdf") \
        == "FR-2019-03-21"
    assert registries.record_id("eric", "https://files.eric.ed.gov/fulltext/ED598251.pdf") == "ED598251"
    assert registries.record_id("crossref", "https://x.org/a.pdf", "Journal\ndoi: 10.1016/j.cell.2020.01.001.\n") \
        == "10.1016/j.cell.2020.01.001"
    assert registries.record_id("crossref", "https://x.org/a.pdf", "no identifier here") is None


def fake_registries(seen):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, dict(request.url.params), request.headers.get("user-agent")))
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, text=ATOM_FEED)
        if request.url.host == "api.crossref.org":
            if request.url.path.endswith("missing"):
                return httpx.Response(404)
            return httpx.Response(200, json={"message": {
                "title": ["A  Study of\nCells"], "author": [{"given": "Ana", "family": "Lopez"}, {"name": "A Consortium"}],
                "issued": {"date-parts": [[2020, 3, 5]]}}})
        if request.url.host == "www.govinfo.gov":
            return httpx.Response(200, text=MODS_XML)
        if request.url.host == "api.ies.ed.gov":
            return httpx.Response(200, json={"response": {"docs": [
                {"id": "ED598251", "title": "Reading in Grade 3", "author": ["Smith, Jane", "And Others"],
                 "publicationdateyear": 2018}]}})
        return httpx.Response(500)
    return handler


def test_each_registry_is_asked_once_and_cached_with_the_generic_agent(tmp_path):
    seen, naps = [], []
    lk = registries.Lookup(tmp_path, transport=httpx.MockTransport(fake_registries(seen)), sleep=naps.append)
    arx = lk.arxiv(["2103.06268", "9999.99999"])
    assert arx["2103.06268"]["record"]["title"] == "CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review"
    assert arx["2103.06268"]["record"]["dates"] == ["2021-03-10", "2021-11-08"]
    assert arx["2103.06268"]["record"]["authors"] == ["Dan Hendrycks", "Collin Burns"], "a collaboration is no person"
    assert arx["9999.99999"]["status"] == "no record", "not answered: counted, never dropped"
    cr = lk.one("crossref", "10.1016/j.cell.2020.01.001")["record"]
    assert cr == {"title": "A Study of Cells", "authors": ["Ana Lopez"], "dates": ["2020-03-05"]}
    assert lk.one("crossref", "10.1/missing")["status"] == "http 404"
    gi = lk.one("govinfo", "FR-2019-03-21")["record"]
    assert gi == {"title": "Annual Report of the Federal Reserve Board",
                  "authors": ["Jerome H. Powell", "Brainard, Lael"], "dates": ["2019-06-30"]}, \
        "person authors only (D34): the corporate author dropped, typed name parts read family first"
    er = lk.one("eric", "ED598251")["record"]
    assert er["authors"] == ["Smith, Jane"] and er["dates"] == ["2018"], "ERIC's 'And Others' is no person"
    asked = len(seen)
    lk2 = registries.Lookup(tmp_path, transport=httpx.MockTransport(fake_registries(seen)), sleep=naps.append)
    lk2.arxiv(["2103.06268"])
    lk2.one("crossref", "10.1016/j.cell.2020.01.001")
    assert len(seen) == asked, "a second run reads the cache"
    assert {ua for _, _, ua in seen} == {config.USER_AGENT} and all("mailto" not in p for _, p, _ in seen)
    assert seen[0][1]["id_list"] == "2103.06268,9999.99999", "arXiv in one batch"
    assert naps and min(naps) >= 1.0, "a pause between requests"


def test_the_sealed_comparison_scores_title_authors_and_the_year():
    rec = {"title": "CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review",
           "authors": ["Dan Hendrycks", "Collin Burns"], "dates": ["2021-03-10", "2021-11-08"]}
    ours = {"title": "CUAD An Expert Annotated NLP Dataset for Legal Contract Review",
            "authors": ["D. Hendrycks", "C. Burns"], "date": "2021-11"}
    out = registries.compare(ours, rec)
    assert out["title"] == "right" and out["authors"] == "right" and out["date"] == "right"
    assert out["date_month"] == "right" and "date_day" not in out, "our date has no day: day not reported"
    out = registries.compare({"title": "CUAD", "authors": ["D. Hendrycks"], "date": "2020-01-01"}, rec)
    assert out == {"title": "wrong", "authors": "wrong", "date": "wrong"}
    assert registries.compare({}, rec)["date"] == "missed" and registries.compare({}, rec)["title"] == "missed"


def test_the_official_title_counts_as_in_the_text_across_a_hyphen_at_a_line_break():
    text = "CUAD: An Expert-Annotated NLP Data-\nset for Legal Contract Review\nDan Hendrycks"
    assert registries.title_in_text("CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review", text)
    assert not registries.title_in_text("A Different Paper", text)
    assert not registries.title_in_text("", text)
    json.dumps(registries.SOURCES)
