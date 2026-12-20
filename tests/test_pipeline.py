"""tests/test_pipeline.py: the saved documents through the pipeline's plain-code steps into a lake shard that passes
its checks, and each rule of the per-document flow on a hand-built document."""

import json

import pyarrow.parquet as pq
import pytest

from refinery import config, lake, pipeline, programs, standins
from refinery.matching import CORE_FIELDS

SHARD = "000_00000/0194"
SURE = {"mean": [0.0] * 5, "scale": [1.0] * 5, "w": [3.0, 0.0, 0.0, 0.0, 0.0], "b": 0.0}  # chance = sigmoid(3 x support)


def release(**kw) -> pipeline.Release:
    rel = pipeline.Release("v1", {"standin": [programs.Compiled(standins.STANDIN)]}, tagger="ettin-encoder-17m",
                           schema_version="kinds-v1")
    rel.record = {("*", f, s): (90, 100) for f in CORE_FIELDS for s in ("program:standin/budget-16", "tagger")}
    rel.calib = {f: SURE for f in (*CORE_FIELDS, pipeline.KIND_FIELDS)}
    rel.thresholds = {f: 0.9 for f in (*CORE_FIELDS, pipeline.KIND_FIELDS)}
    for k, v in kw.items():
        setattr(rel, k, v)
    return rel


@pytest.fixture(scope="module")
def fixtures():
    return pq.read_table(config.FIXTURES / "fixtures.parquet").to_pylist()


def test_the_saved_documents_reach_a_lake_shard_that_passes_its_checks(tmp_path, fixtures):
    rel = release()
    tables: dict[str, list] = {t: [] for t in lake.SCHEMAS}
    for i, r in enumerate(fixtures):
        out = pipeline.process(f"{SHARD}:{i:03d}", r["text"], r["page_ends"], rel,
                               kind_pred=("standin", 0.9, "other", 0.05), crawl_date=r.get("date"),
                               extractor=r.get("extractor"), truncated=r.get("is_truncated"))
        for t, rows in out.items():
            if t in tables:
                tables[t] += rows
        assert {row["field"] for row in out["fields"]} == set(CORE_FIELDS)
    lake.write_shard(tmp_path, SHARD, tables)
    assert lake.check_shard(tmp_path, SHARD) == []
    fields = lake.read(tmp_path, "fields", SHARD).to_pylist()
    accepted = [f for f in fields if f["status"] == "accepted"]
    assert accepted, "the stand-in program finds dates and identifiers in the saved documents"
    by_key = {f"{SHARD}:{i:03d}": r["text"] for i, r in enumerate(fixtures)}
    for f in accepted:  # an accepted value is stated at or near its place, and its lineage is recorded
        assert f["where"] in ("place", "near") and f["program_version"] == "v1"
        assert 0 <= f["start"] <= f["end"] <= len(by_key[f["key"]])


DOC = ("ANNUAL WATER REPORT\nIssued March 3, 2021\nReport No. EPA-905-R-21-002\n\n| Item | Total cost |\n|---|---|\n"
       "| Pumps | $12,500 |\n")


def test_second_kind_and_tagger_kind_programs_add_core_candidates_only():
    memo = programs.Program(kind="memo", name="m1", patterns={"dt": r"(?i)issued\s+([A-Z][a-z]+ \d{1,2}, \d{4})"},
                            fields={"date": ["dt"], "memo_number": ["dt"]},
                            chooser='def choose(field, cands):\n    return {"cand": 0, "value": cands[0]["value"]}\n')
    rel = release(programs={"standin": [programs.Compiled(standins.STANDIN)], "memo": [programs.Compiled(memo)]})
    sure = pipeline.process("k", DOC, None, rel, kind_pred=("standin", 0.95, "memo", 0.03), keep_votes=True)
    unsure = pipeline.process("k", DOC, None, rel, kind_pred=("standin", 0.55, "memo", 0.40), keep_votes=True)
    told = pipeline.process("k", DOC, None, rel, kind_pred=("standin", 0.95, "other", 0.03), tag_kind="memo",
                            keep_votes=True)
    src = lambda out: {c["source"] for c in out["votes"]["candidates"]["date"]}  # noqa: E731
    assert "program:memo/m1" not in src(sure)
    assert "program:memo/m1" in src(unsure) and "program:memo/m1" in src(told)
    assert "memo_number" not in unsure["votes"]["candidates"], "the second kind's own fields are not this document's"


def test_statuses_threshold_guard_and_the_table_candidate():
    kf = [{"name": "total_cost", "type": "money"}]
    rel = release(kind_fields={"standin": kf})
    out = pipeline.process("k", DOC, None, rel, kind_pred=("standin", 0.95, None, 0.0))
    by = {r["field"]: r for r in out["fields"]}
    assert by["date"]["status"] == "accepted" and by["date"]["value"] == "2021-03-03"
    assert by["total_cost"]["source"] == "table" and by["total_cost"]["kind_field"]
    assert by["title"]["status"] == "not_found"
    strict = pipeline.process("k", DOC, None, release(thresholds={"date": 0.9999999}), kind_pred=("standin", 0.95, None, 0))
    assert {r["field"]: r for r in strict["fields"]}["date"]["reason"] == "below the threshold"
    none = pipeline.process("k", DOC, None, release(thresholds={}), kind_pred=("standin", 0.95, None, 0))
    assert {r["field"]: r for r in none["fields"]}["date"]["reason"] == "no threshold for this field"
    late = pipeline.process("k", DOC, None, rel, kind_pred=("standin", 0.95, None, 0), crawl_date="2020-12-31")
    assert {r["field"]: r for r in late["fields"]}["date"]["reason"] == "dated after the crawl"


def test_the_tagger_authors_become_one_list_and_release_loads_from_artifacts():
    spans = {"authors": [{"value": "Jane Roe", "start": 0, "end": 8, "score": 0.9},
                         {"value": "Ali Khan", "start": 13, "end": 21, "score": 0.7}]}
    c = pipeline.tagger_cands(spans)["authors"][0]
    assert c.value == ["Jane Roe", "Ali Khan"] and (c.start, c.end) == (0, 21) and abs(c.conf - 0.8) < 1e-9
    art = {"standin": {"programs": [{"program": json.loads(standins.STANDIN.to_json()), "train": {}, "val": {}}]}}
    rel = pipeline.Release.from_artifacts("v1", art, {"standin": {"fields": [{"name": "x", "type": "text"}]}})
    assert len(rel.programs["standin"]) == 1 and rel.kind_fields["standin"][0]["name"] == "x"
    as_list = pipeline.Release.from_artifacts("v1", art, [{"kind": "standin", "fields": [{"name": "x", "type": "text"}]}])
    assert as_list.kind_fields == rel.kind_fields, "the schemas artifact is stored as a list"


def test_a_core_field_no_source_found_is_not_stated_only_where_the_release_trusts_its_absence():
    kf = [{"name": "total_cost", "type": "money"}]
    trusting = release(kind_fields={"standin": kf}, absent_ok={"title": True, "total_cost": True})
    by = {r["field"]: r for r in pipeline.process("k", DOC, None, trusting,
                                                  kind_pred=("standin", 0.95, None, 0.0))["fields"]}
    assert by["title"]["status"] == "not_stated" and by["title"]["value"] is None
    assert by["date"]["status"] == "accepted", "a field with a value is untouched by the absence rule"
    plain = {r["field"]: r for r in pipeline.process("k", DOC, None, release(),
                                                     kind_pred=("standin", 0.95, None, 0.0))["fields"]}
    assert plain["title"]["status"] == "not_found"
    rel = pipeline.Release.from_artifacts("v1", {}, [], absent_ok={"place": True})
    assert rel.absent_ok == {"place": True} and pipeline.Release.from_artifacts("v1", {}, []).absent_ok == {}


def test_capped_programs_read_the_head_then_the_tail_for_empty_fields():
    """D43: with a cap, a long text's programs read its head, and its tail only for the fields the head left empty;
    a short text is read whole, and no cap reads everything as before."""
    from refinery import programs, standins

    cp = programs.Compiled(standins.STANDIN)
    filler = "\n".join("plain line of body text with nothing in it" for _ in range(400))
    text = ("Report issued March 3, 2021.\n" + filler + "\nDocket No. AB-17 issued June 9, 2022.\n"
            + filler + "\nPrepared by The Office of Planning\nCopyright 2019\n")
    whole = pipeline.run_capped(cp, text, None)
    assert whole == cp.run(text)[0]
    capped = pipeline.run_capped(cp, text, (2_000, 200))
    assert capped["date"].value == "March 3, 2021" and capped["date"].start == text.index("March 3, 2021")
    assert capped["identifier"] is None, "the docket sits in the middle: neither in the head nor in the tail"
    assert capped["issuer"].value == "The Office of Planning"
    assert text[capped["issuer"].start:capped["issuer"].end] == "The Office of Planning", "the document's own places"
    assert whole["identifier"].value == "AB-17"
    short = "Report issued March 3, 2021. Docket No. AB-17."
    assert pipeline.run_capped(cp, short, (2_000, 200)) == cp.run(short)[0]


def test_the_cap_is_read_from_the_module_setting(monkeypatch):
    from refinery import programs, standins

    cp = programs.Compiled(standins.STANDIN)
    filler = "\n".join("plain line of body text with nothing in it" for _ in range(400))
    text = "Report issued March 3, 2021.\n" + filler + "\nDocket No. AB-17\n" + filler
    monkeypatch.setattr(pipeline, "PROGRAM_CHARS", (2_000, 200))
    assert pipeline.run_capped(cp, text)["identifier"] is None
    monkeypatch.setattr(pipeline, "PROGRAM_CHARS", None)
    assert pipeline.run_capped(cp, text)["identifier"].value == "AB-17"
