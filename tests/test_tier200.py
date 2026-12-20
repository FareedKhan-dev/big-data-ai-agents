"""tests/test_tier200.py: the cheaper tier's rows: character positions, head before tail, counts from Arrow."""

import pyarrow as pa
import pyarrow.parquet as pq

from refinery import config, programs, split, tier200

PROGRAM = programs.Program(
    kind="report", name="core-v0",
    patterns={"date": r"(?i)\b((?:january|february|march|april|may|june|july|august|september|october|november|"
                      r"december)\s+\d{1,2},\s+\d{4})\b",
              "doi": r"\b(10\.\d{4,9}/[^\s\"<>]+)"},
    fields={"date": ["date"], "doi": ["doi"]},
    chooser='def choose(field, cands):\n    return {"cand": 0, "value": parse_date(cands[0]["value"]) '
            'if field == "date" else cands[0]["value"]}\n')


def stub(heads):
    return [("report", 0.9, "notice", 0.05) for _ in heads]


def run(texts, page_ends=None):
    t = pa.table({"text": texts, "page_ends": page_ends or [[len(x)] for x in texts]})
    cp = programs.Compiled(PROGRAM)
    return tier200.run_batch(t, [f"k{i}" for i in range(len(texts))], stub, lambda kind: cp).to_pylist()


def test_positions_are_characters_even_after_accents():
    text = "é" * 50 + " Issued March 3, 2021 here."
    (row,) = run([text])
    f = row["fields"]["date"]
    assert text[f["start"]:f["end"]] == "March 3, 2021" and f["value"] == "2021-03-03" and row["chars"] == len(text)


def test_a_long_document_is_read_at_its_head_then_its_tail():
    middle = "x " * 10_000
    text = "Title page\n" + middle + "Signed on June 9, 2020 with doi 10.1234/end.5\n"
    (row,) = run([text])
    assert row["fields"]["date"]["region"] == "tail" and row["fields"]["date"]["value"] == "2020-06-09"
    d = row["fields"]["doi"]
    assert text[d["start"]:d["end"]] == "10.1234/end.5" and d["start"] > tier200.HEAD
    text2 = "Dated May 1, 2019.\n" + middle + "Signed on June 9, 2020\n"
    (row2,) = run([text2])
    assert row2["fields"]["date"]["value"] == "2019-05-01" and row2["fields"]["date"]["region"] == "head"


def test_counts_agree_with_the_splitter_on_the_saved_documents():
    rows = pq.read_table(config.FIXTURES / "fixtures.parquet").to_pylist()
    out = run([r["text"] for r in rows], [r["page_ends"] for r in rows])
    for r, o in zip(rows, out):
        assert o["chars"] == len(r["text"]) and o["pages"] == len(r["page_ends"])
        sp = split.split_document(r["text"], r["page_ends"])
        table_lines = sum(r["text"][b.start:b.end].count("\n") + (0 if r["text"][b.start:b.end].endswith("\n") else 1)
                          for b in sp.blocks if b.kind == "table")
        assert o["table_lines"] == table_lines, (o["key"], o["table_lines"], table_lines)


def test_the_tier_takes_each_kinds_best_program_on_the_core_fields():
    from refinery import tier200

    def prog(name, title_f1, kind_f1):
        return {"program": {"kind": "memo", "patterns": {"t": r"(?m)^Title: (.+)$"}, "fields": {"title": ["t"]},
                            "chooser": "def choose(field, cands):\n    return cands[0] if cands else None\n",
                            "name": name},
                "val": {"fields": {"title": {"f1": title_f1, "found": 10}, "date": {"f1": 0.0, "found": 0},
                                   "budget_total": {"f1": kind_f1, "found": 10}}}}

    art = {"memo": {"programs": [prog("a", 0.6, 0.9), prog("b", 0.8, 0.1), prog("c", 0.8, 0.5)]},
           "other": {"programs": []}}
    picked = tier200.tier_programs(art)
    assert set(picked) == {"memo"} and picked["memo"].name == "b", "core fields decide; a tie keeps the first"


def test_the_tier_runs_only_the_core_fields_and_gets_the_same_values_for_them():
    whole = {"kind": "memo", "name": "w", "patterns": {"t": r"(?m)^Title: (.+)$", "d": r"(?i)dated (\w+ \d+, \d{4})",
                                                       "budget": r"(?i)budget[: ]+\$?([\d,]+)"},
             "fields": {"title": ["t"], "date": ["d"], "budget_total": ["budget"]},
             "chooser": "def choose(field, cands):\n    return {'cand': len(cands) - 1, 'value': cands[-1]['value']}\n"}
    cut = tier200.core_only(whole)
    assert set(cut.fields) == {"title", "date"} and set(cut.patterns) == {"t", "d"}, "the kind's own field is gone"
    text = "Title: Annual Plan\nDated March 3, 2021\nBudget: $12,000\nTitle: Second Heading\n"
    full, _ = programs.Compiled(programs.Program(**whole)).run(text)
    core, _ = programs.Compiled(cut).run(text)
    assert core["title"].value == "Second Heading" and core["date"].value == "March 3, 2021", "the last hit, as chosen"
    assert {f: (x.value, x.start) for f, x in core.items()} == {f: (full[f].value, full[f].start) for f in core}
    assert tier200.core_only({**whole, "fields": {"budget_total": ["budget"]}}) is None


def test_the_tail_is_not_read_when_the_head_has_every_field():
    calls = []
    cp = programs.Compiled(PROGRAM)

    class Counting:
        program = cp.program

        def run(self, text, region=None):
            calls.append(region)
            return cp.run(text, region=region)

    middle = "x " * 10_000
    full_head = "Dated May 1, 2019, doi 10.1234/head.1\n" + middle + "Signed on June 9, 2020 doi 10.1/tail\n"
    t = pa.table({"text": [full_head], "page_ends": [[len(full_head)]]})
    (row,) = tier200.run_batch(t, ["k0"], stub, lambda kind: Counting()).to_pylist()
    assert len(calls) == 1 and row["fields"]["doi"]["region"] == "head" and row["fields"]["date"]["value"] == "2019-05-01"


def test_a_slow_pattern_is_left_out_and_the_other_fields_keep_their_values():
    """D39: without() drops a pattern, keeps each field's other patterns, and drops a field left with none."""
    p = programs.Program(kind="report", name="core-v1",
                         patterns={**PROGRAM.patterns, "year": r"\b(20\d\d)\b"},
                         fields={"date": ["date", "year"], "doi": ["doi"]}, chooser=PROGRAM.chooser)
    cut = tier200.without(p, {"date"})
    assert cut.fields == {"date": ["year"], "doi": ["doi"]} and set(cut.patterns) == {"year", "doi"}
    assert tier200.without(p, {"date", "year", "doi"}) is None
    text = "Issued March 3, 2021 with doi 10.1234/ab.5 in 2020"
    full, _ = programs.Compiled(p).run(text)
    less, _ = programs.Compiled(tier200.without(p, {"date"})).run(text)
    assert less["doi"].__dict__ == full["doi"].__dict__  # a field that did not use the pattern is unchanged
    assert full["date"].value == "2021-03-03" and less["date"].start == text.index("2021")


def test_the_tier_drops_only_the_patterns_named_for_its_kind():
    art = {"report": {"programs": [{"program": {**PROGRAM.__dict__, "fields": {"date": ["date"], "identifier": ["doi"]}},
                                    "val": {"fields": {"date": {"f1": 0.5, "found": True}}}}]},
           "notice": {"programs": [{"program": {**PROGRAM.__dict__, "kind": "notice",
                                                "fields": {"date": ["date"], "identifier": ["doi"]}},
                                    "val": {"fields": {"date": {"f1": 0.4, "found": True}}}}]}}
    tp = tier200.tier_programs(art, drop={"report": ["date"]})
    assert set(tp["report"].patterns) == {"doi"} and set(tp["notice"].patterns) == {"date", "doi"}
    assert tier200.tier_programs(art, drop={"report": ["date", "doi"]}).keys() == {"notice"}


def test_pattern_costs_count_every_pattern_of_each_kind_and_slow_patterns_reads_them():
    cp = programs.Compiled(PROGRAM)
    texts = ["Issued March 3, 2021 doi 10.1234/x", "x " * 5000 + "June 9, 2020", "no kind here"]
    costs = tier200.pattern_costs({"report": cp}, texts, ["report", "report", "other"])
    assert costs.keys() == {"report"} and costs["report"]["documents"] == 2
    assert set(costs["report"]["ms"]) == {"date", "doi"} and all(v >= 0 for v in costs["report"]["ms"].values())
    fake = {"report": {"documents": 2, "ms": {"date": 5.0, "doi": 0.1}}, "notice": {"documents": 1, "ms": {"x": 1.0}}}
    assert tier200.slow_patterns(fake) == {"report": ["date"]}
    assert tier200.slow_patterns(fake, limit_ms=0.5) == {"report": ["date"], "notice": ["x"]}
