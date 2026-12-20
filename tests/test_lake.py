"""tests/test_lake.py: a shard of the 20 saved documents written to the lake, read back and checked."""

import json

import pyarrow.parquet as pq
import pytest

from refinery import config, guards, lake, split

SHARD = "000_00000/0194"


@pytest.fixture(scope="module")
def fixtures():
    return pq.read_table(config.FIXTURES / "fixtures.parquet").to_pylist()


def _shard_tables(fixtures) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {t: [] for t in lake.SCHEMAS}
    for i, r in enumerate(fixtures):
        key = f"{SHARD}:{i:03d}"
        text = r["text"]
        sp = split.split_document(text, r["page_ends"])
        for t, rows in lake.split_rows(key, sp).items():
            out[t] += rows
        g = guards.guard(text, "title", text[:40].strip() or "x", 0, min(40, len(text)))
        fields = [lake.field_row(key, "title", "accepted" if g.status == "kept" else "unresolved", value=g.value,
                                 start=g.start, end=g.end, where=g.where, source="program:p1", prob=0.97,
                                 threshold=0.93, reason=g.reason, masked=g.masked, program_version="v1"),
                  lake.field_row(key, "authors", "accepted", value=["Jane Roe"], start=0, end=1, source="tagger",
                                 vote={"sources": ["tagger", "program:p1"], "support": 2.1, "opposition": 0.0,
                                       "n_agree": 2, "n_values": 1}, prob=0.95, threshold=0.92)]
        fields += [lake.field_row(key, f, "not_found") for f in ("date", "issuer", "identifier", "place")]
        out["fields"] += fields
        out["documents"].append(lake.document_row(key, len(text), len(sp.pages), fields, extractor="docling",
                                                  truncated=False, kind="report", kind_p=0.8,
                                                  schema_version="kinds-v1", pipeline_version="v1"))
    out["failures"].append({"key": f"{SHARD}:999", "step": "split", "error": "a planted failure", "attempt": 2})
    return out


def test_a_written_shard_reads_back_and_passes_its_checks(tmp_path, fixtures):
    tables = _shard_tables(fixtures)
    assert not lake.shard_done(tmp_path, SHARD)
    paths = lake.write_shard(tmp_path, SHARD, tables)
    assert paths[-1] == lake.path_for(tmp_path, "documents", SHARD), "documents last: the done marker"
    assert lake.shard_done(tmp_path, SHARD) and lake.check_shard(tmp_path, SHARD) == []
    docs = lake.read(tmp_path, "documents", SHARD).to_pylist()
    assert len(docs) == 20 and not any(d["straight_through"] for d in docs)
    authors = [r for r in lake.read(tmp_path, "fields", SHARD).to_pylist() if r["field"] == "authors"]
    assert json.loads(authors[0]["value"]) == ["Jane Roe"] and authors[0]["sources"] == ["tagger", "program:p1"]
    cells = lake.read(tmp_path, "cells", SHARD).to_pylist()
    by_key = {f"{SHARD}:{i:03d}": r["text"] for i, r in enumerate(fixtures)}
    assert cells, "some saved documents hold tables"
    for c in cells:  # a cell is a forward span in the pinned text; a numeric one holds its digits
        assert 0 <= c["start"] <= c["end"] <= len(by_key[c["key"]])
        if c["value"] is not None:
            assert any(ch.isdigit() for ch in by_key[c["key"]][c["start"]:c["end"]])
    assert lake.read(tmp_path, "failures", SHARD).num_rows == 1
    assert set(lake.sizes(tmp_path)) == set(lake.SCHEMAS)


def test_the_checker_finds_a_broken_ledger_a_stray_span_and_a_placeless_value(tmp_path, fixtures):
    tables = _shard_tables(fixtures)
    tables["ledger"] = tables["ledger"][1:]
    tables["cells"][0]["end"] = 10 ** 9
    tables["fields"][0].update(status="accepted", start=None, end=None, page=None)
    lake.write_shard(tmp_path, SHARD, tables)
    problems = lake.check_shard(tmp_path, SHARD)
    assert any(p.startswith("ledger:") for p in problems)
    assert any(p.startswith("cells:") and "outside" in p for p in problems)
    assert any("accepted with no place" in p for p in problems)


def test_unknown_tables_and_statuses_are_refused_and_tier_rows_flatten():
    with pytest.raises(ValueError):
        lake.write_shard(".", SHARD, {"nonsense": []})
    with pytest.raises(ValueError):
        lake.field_row("k", "title", "maybe")
    row = {"key": "k", "chars": 900, "pages": 2, "table_lines": 0, "heading_lines": 3, "kind": "report",
           "kind_p": 0.9, "kind2": "memo", "kind2_p": 0.05,
           "fields": {"date": {"value": "March 3, 2021", "start": 10, "end": 23, "region": "head"},
                      "identifier": {"value": "DOI: 10.1000/ABC.1", "start": 30, "end": 48, "region": "head"}}}
    t = lake.tier_row(row)
    assert t["date"] == "2021-03-03" and t["date_start"] == 10 and t["title_start"] is None
    assert t["identifier"] == "doi:10.1000/abc.1", "the sealed matching rule's canonical form"
    assert set(t) == set(lake.SCHEMAS["tier"].names)


def test_straight_through_counts_a_trusted_absence_as_settled():
    from refinery import lake
    from refinery.matching import CORE_FIELDS

    def doc(last: str):
        rows = [lake.field_row("k", f, "accepted", value="x", start=0, end=1) for f in CORE_FIELDS[:-1]]
        rows.append(lake.field_row("k", CORE_FIELDS[-1], last))
        return lake.document_row("k", 10, 1, rows)

    assert doc("not_stated")["straight_through"] and not doc("not_found")["straight_through"]
    assert not doc("unresolved")["straight_through"]


def test_a_long_document_s_counts_past_32767_are_written(tmp_path):
    """D40: a document in session B's trial had more than 32,767 sections or tables, and its shard failed to write."""
    import pyarrow.parquet as pq

    lake.write_shard(tmp_path, "000_00000/0001", {
        "sections": [{"key": "k", "section": 40_000, "level": 1, "start": 0, "end": 1, "heading_end": 1}],
        "cells": [{"key": "k", "table": 33_000, "row": 1, "col": 40_000, "start": 0, "end": 1, "value": 1.0,
                   "unit": None}],
        "tables": [{"key": "k", "table": 33_000, "start": 0, "end": 1, "n_rows": 1, "n_cols": 40_000, "header": []}]})
    got = pq.read_table(lake.path_for(tmp_path, "sections", "000_00000/0001")).to_pylist()
    assert got[0]["section"] == 40_000
