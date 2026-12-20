"""tests/test_vm_readers.py: the readers driver's plain parts (no GPU, no server): its guards, the training examples,
the page reader's checks, and the hard documents read from a lake."""

import importlib.util
import json

import pytest

from refinery import config, lake
from refinery.matching import CORE_FIELDS

DOC = ("ANNUAL WATER QUALITY REPORT\nCity of Springfield Water Department\nIssued March 3, 2021\n"
       "Prepared by Jane Roe\nReport No. SWD-2021-04\nStatus: final\n")


@pytest.fixture()
def rd():
    spec = importlib.util.spec_from_file_location("readers_vm", config.ROOT / "vm" / "readers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lab(quote, value):
    i = DOC.index(quote)
    return {"status": "found", "value": value, "quote": quote, "start": i, "end": i + len(quote)}


ROW = {"title": _lab("ANNUAL WATER QUALITY REPORT", "Annual Water Quality Report"),
       "authors": _lab("Prepared by Jane Roe", ["Jane Roe"]), "date": _lab("Issued March 3, 2021", "2021-03-03"),
       "issuer": _lab("City of Springfield Water Department", "City of Springfield Water Department"),
       "identifier": _lab("Report No. SWD-2021-04", "SWD-2021-04"), "place": {"status": "not_stated"}}


def test_every_step_refuses_off_the_vm(rd, monkeypatch):
    monkeypatch.delenv("PR_ON_VM", raising=False)
    for name in ("step_prep", "step_tune", "step_dev", "step_route", "step_pages", "step_baseline"):
        with pytest.raises(config.TooBigForThisPC):
            getattr(rd, name)()


def test_examples_leave_out_held_back_documents_and_add_kind_fields_for_the_engineers(rd):
    kf = [{"name": "status", "type": "enum", "values": ["Final", "Draft"], "description": "the status"}]
    i = DOC.index("Status: final")
    kind_row = {"status": {"status": "found", "value": "Final", "start": i, "end": i + 13}}
    rows = [{"key": k, **ROW} for k in ("eng", "rep", "plain")]
    docs = {k: {"text": DOC, "page_ends": None} for k in ("eng", "rep", "plain")}
    pools = {"report": {"engineer": ["eng"], "repairs": ["rep"], "sealed": []}}
    out, why = rd.examples(rows, docs, pools, {"report": {"fields": kf}}, {"report": {"eng": kind_row}})
    assert len(out) == 2 and why["held_back"] == 1 and why["with_kind_fields"] == 1
    eng = json.loads(out[0][1])
    assert eng["status"] == {"value": "Final", "quote": "Status: final"} and "status" not in json.loads(out[1][1])


def test_page_values_must_be_stated_by_the_copied_line(rd):
    ans = json.dumps({"date": {"value": "2001-03-03", "line": "Date: 3 March 2001"},
                      "title": {"value": "Minutes", "line": "illegible"}, "issuer": None})
    got = {g.field: g for g in rd.page_values("k", ans, [], crawl_date="2024-01-01")}
    assert got["date"].status == "kept" and got["date"].where == "image" and got["date"].page == 0
    assert got["title"].reason == "not stated by its page's line" and "issuer" not in got


def test_hard_documents_are_read_from_the_lake_with_their_kind(rd, tmp_path):
    shard = "000_00000/0001"
    fields, docs = [], []
    for k, st in (("000_00000/0001:000", "accepted"), ("000_00000/0001:001", "unresolved")):
        fs = [lake.field_row(k, f, st if f == "date" else "accepted", value="x", start=0, end=1, prob=0.5)
              for f in CORE_FIELDS]
        fields += fs
        docs.append(lake.document_row(k, 10, 1, fs, kind="report", kind_p=0.7, kind2="memo", kind2_p=0.2))
    tables = {"fields": fields, "documents": docs, "ledger": [{"key": d["key"], "block_kind": "paragraph",
                                                                "chars": 10} for d in docs]}
    lake.write_shard(tmp_path, shard, tables)
    hard = rd.hard_docs(tmp_path)
    assert [d["key"] for d in hard] == ["000_00000/0001:001"]
    assert hard[0]["kind"] == "report" and hard[0]["kind_p"] == pytest.approx(0.7)
    assert hard[0]["fields"]["date"] == ("unresolved", pytest.approx(0.5))


def test_a_routed_document_is_voted_again_with_the_tagger_and_the_reader_both(rd, monkeypatch):
    """The re-vote keeps every source the release was fitted with: the classifier's kinds and the tagger's spans from
    the trial's models, plus the reader's values (a re-vote without the tagger applied a fit to missing inputs)."""
    seen = {}

    def fake_process(key, text, page_ends, rel, **kw):
        seen[key] = kw
        return {"documents": [{"key": key}], "fields": [{"key": key, "field": "date"}]}

    monkeypatch.setattr(rd.pipeline, "process", fake_process)
    monkeypatch.setattr(rd, "reader_cands", lambda d, answer, schemas: {"date": ["from the reader"]})
    rows = [{"key": "000_00001/0002:003", "text": DOC, "page_ends": None, "date": "2022-01-01", "extractor": "docling",
             "is_truncated": False, "kind": "report"}]
    tag = lambda rs: [{"key": r["key"], "kind_pred": ["report", 0.9, "letter", 0.05], "spans": {"date": ["span"]},  # noqa: E731
                       "tag_kind": "report"} for r in rs]
    out = rd.revote(rows, {"000_00001/0002:003": {"answer": "{}"}}, {}, rel=None, tag=tag)
    kw = seen["000_00001/0002:003"]
    assert kw["tag_spans"] == {"date": ["span"]} and kw["tag_kind"] == "report"
    assert kw["kind_pred"] == ("report", 0.9, "letter", 0.05) and kw["extra"] == {"date": ["from the reader"]}
    assert out["000_00001/0002"]["documents"] == [{"key": "000_00001/0002:003"}]
