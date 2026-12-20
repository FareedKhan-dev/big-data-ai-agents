"""tests/test_exam_registries.py: exam 1's driver on a tiny session C (exam texts, a lake and its reader overlay)
and a fake registry: identifiers from the address, nothing dropped in silence, the sealed comparison and H6."""

import importlib.util
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from refinery import config, examdata, lake

K1, K2, K3 = "001_00051/0180:893", "002_00074/0308:872", "003_00001/0001:001"
TITLE1 = "Deep Learning for Messy Documents"
TITLE2 = "Water Quality Act Amendments"


@pytest.fixture()
def driver(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("exam_registries", config.ROOT / "scripts" / "exam_registries.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    home = tmp_path / "c"
    docs = tmp_path / "docs.json"
    docs.write_text(json.dumps({"registry": {K1: "arxiv", K2: "govinfo", K3: "crossref"}}), encoding="utf-8")
    texts = home / "pass" / "exam_texts"
    texts.mkdir(parents=True)
    rows = {K1: {"key": K1, "text": f"{TITLE1}\nJane Roe\nMarch 2021\nbody", "page_ends": [40],
                 "url": "https://arxiv.org/abs/2101.00001v2"},
            K2: {"key": K2, "text": f"{TITLE2}\nU.S. Congress\nbody", "page_ends": [30],
                 "url": "https://www.govinfo.gov/content/pkg/BILLS-117hr1ih/pdf/BILLS-117hr1ih.pdf"}}
    for k, r in rows.items():
        pq.write_table(pa.Table.from_pylist([r]), texts / f"{examdata.shard_of(k).replace('/', '_')}.parquet")
    c, cr = home / "lake" / "c", home / "lake" / "c_reader"
    lake.write_table(c, "fields", examdata.shard_of(K1), [
        lake.field_row(K1, "title", "unresolved", value="Deep learning for messy documents"),
        lake.field_row(K1, "authors", "unresolved", value=["Jane Roe"]),
        lake.field_row(K1, "date", "not_found")])
    lake.write_table(cr, "fields", examdata.shard_of(K1), [lake.field_row(K1, "date", "unresolved", value="2021-03")])
    lake.write_table(c, "fields", examdata.shard_of(K2), [lake.field_row(K2, "title", "unresolved", value="U.S. Congress")])
    monkeypatch.setattr(examdata, "HOMES", [home])
    monkeypatch.setattr(mod, "DOCS", docs)
    monkeypatch.setattr(mod, "OUT", tmp_path / "out")
    return mod


class FakeLookup:
    def __init__(self):
        self.asked, self.requests = [], 0
        self.records = {("arxiv", "2101.00001"): {"title": TITLE1, "authors": ["Roe, Jane"], "dates": ["2021-03-05"]},
                        ("govinfo", "BILLS-117hr1ih"): {"title": TITLE2, "authors": [], "dates": ["2021-01-04"]}}
        self.cache = {}

    def arxiv(self, ids):
        self.asked.append(("arxiv", tuple(ids)))
        for i in ids:
            self._keep("arxiv", i)

    def one(self, source, rid):
        self.asked.append((source, rid))
        self._keep(source, rid)

    def _keep(self, source, rid):
        self.requests += 1
        rec = self.records.get((source, rid))
        self.cache[(source, rid)] = {"status": "answered" if rec else "no record", "record": rec}

    def cached(self, source, rid):
        return self.cache.get((source, rid))


def test_lookup_asks_each_record_once_and_counts_what_it_could_not_ask(driver):
    look = FakeLookup()
    rep = driver.step_lookup(look)
    assert look.asked == [("arxiv", ("2101.00001",)), ("govinfo", "BILLS-117hr1ih")]
    assert rep["documents"] == 3 and rep["by_source"]["crossref: text not home"] == 1
    assert rep["by_source"]["arxiv: answered"] == 1 and rep["by_source"]["govinfo: answered"] == 1


def test_score_uses_the_stored_values_and_the_sealed_rules(driver):
    look = FakeLookup()
    driver.step_lookup(look)
    res = driver.step_score(look, n=200)
    arx = res["fields"]["arxiv"]
    assert arx["title"] == {"right": 1} and arx["authors"] == {"right": 1}, "folded title; Roe, Jane is Jane Roe"
    assert arx["date"] == {"right": 1} and arx["date_month"] == {"right": 1}, "the reader's overlay gave the date"
    assert res["fields"]["govinfo"]["title"] == {"wrong": 1}
    assert res["answered"] == 2 and res["h6"]["pooled"]["n"] == 2 and res["h6"]["pooled"]["share"] == 0.5
    assert res["h6"]["pooled"]["verdict"] in ("not met", "unresolved")
    assert (driver.OUT / "registries.json").exists()
