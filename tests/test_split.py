"""tests/test_split.py: the splitter's ledger on the 20 saved documents, and hand-built cases with known answers."""

import pyarrow.parquet as pq
import pytest

from refinery import config, split


@pytest.fixture(scope="module")
def fixtures():
    return pq.read_table(config.FIXTURES / "fixtures.parquet").to_pylist()


def test_every_character_of_every_saved_document_has_one_place(fixtures):
    assert len(fixtures) == 20
    for r in fixtures:
        sp = split.split_document(r["text"], r["page_ends"])
        sp.check()  # blocks tile the text, and every table number reached a cell
        assert sum(sp.totals().values()) == len(r["text"])
        assert sp.pages[-1][1] == len(r["text"]) and all(a < b for a, b in sp.pages)


def test_tables_and_sections_are_found_where_the_text_has_them(fixtures):
    with_tables = [r for r in fixtures if any(ln.lstrip().startswith("|") and ln.count("|") >= 3
                                              for ln in r["text"].splitlines())]
    assert with_tables
    for r in with_tables:
        sp = split.split_document(r["text"], r["page_ends"])
        assert sp.tables and any(c.value is not None for t in sp.tables for c in t.cells)
        for t in sp.tables:  # every cell is a position in the source, holding exactly its text
            for c in t.cells:
                assert r["text"][c.start:c.end] == c.text


def test_page_ends_that_drift_are_moved_to_line_breaks():
    text = "".join(f"line {i}\n" for i in range(30))  # 30 lines of 7 or 8 characters
    true_ends = [text.index("line 10"), text.index("line 20"), len(text)]
    drifted = [true_ends[0] + 3, true_ends[1] - 3, len(text) + 7]  # lines are 8 long here: no ties
    spans, shifts = split.snap_pages(text, drifted)
    assert [b for _, b in spans] == true_ends and shifts[-1] == -7


def test_repeated_headers_footers_and_page_numbers_are_set_aside():
    bodies = ["The council met on Monday.", "Budget lines were approved.", "Roads need repair funds.",
              "A vote was taken at noon.", "The meeting closed early."]
    pages = [f"ANNUAL REPORT 2024\n{b}\nNotes follow below.\nConfidential draft\n{p}\n"
             for p, b in enumerate(bodies, start=1)]
    text = "".join(pages)
    ends, pos = [], 0
    for pg in pages:
        pos += len(pg)
        ends.append(pos)
    sp = split.split_document(text, ends)
    sp.check()
    aside = [(text[b.start:b.end].strip(), b.reason, b.page) for b in sp.blocks if b.kind == "set_aside"]
    assert ("ANNUAL REPORT 2024", "repeated_header", 1) in aside
    assert ("ANNUAL REPORT 2024", "repeated_header", 0) not in aside, "the first copy stays as content"
    assert ("Confidential draft", "repeated_footer", 4) in aside and ("3", "page_number", 2) in aside
    assert not any(b in s for s, _, _ in aside for b in bodies)
    totals = sp.totals()
    assert totals["set_aside:page_number"] == 5 * 2 and totals["set_aside:repeated_header"] == 4 * 19
    assert totals["set_aside:repeated_footer"] == 4 * 19


def test_a_table_becomes_typed_cells_with_labels_and_units():
    text = ("Revenue by region\n\n| Region | 2023 | Share |\n|---|---:|---|\n| North | 1,234.5 | 12% |\n"
            "| South | (300) | 3 kg |\n\nAfter the table.\n")
    sp = split.split_document(text)
    sp.check()
    (t,) = sp.tables
    assert t.header == ["Region", "2023", "Share"] and (t.n_rows, t.n_cols) == (2, 3)
    cell = {(c.row, c.col): c for c in t.cells}
    assert cell[(0, 1)].value == 1234.5 and cell[(0, 1)].column == "2023" and cell[(0, 1)].row_label == "North"
    assert (cell[(0, 2)].value, cell[(0, 2)].unit) == (12.0, "%")
    assert cell[(1, 1)].value == -300.0 and (cell[(1, 2)].value, cell[(1, 2)].unit) == (3.0, "kg")
    assert t.numbers_in_text == t.numbers_in_cells == 5  # 2023 in the header row, then four numbers below


def test_roman_page_numbers_but_not_words_made_of_their_letters():
    assert split.PAGE_NUMBER.fullmatch("iv") and split.PAGE_NUMBER.fullmatch("XII")
    assert not split.PAGE_NUMBER.fullmatch("civil") and not split.PAGE_NUMBER.fullmatch("vivid")


def test_this_pc_refuses_to_split_more_than_its_limit(monkeypatch):
    monkeypatch.delenv("PR_ON_VM", raising=False)
    with pytest.raises(config.TooBigForThisPC):
        split.split_many([("x", None)] * 501)


def test_a_blank_cell_is_an_empty_forward_span():
    text = "| a |    | 3 |\n|---|---|---|\n| x |     | 4 kg |\n"
    sp = split.split_document(text, None)
    cells = sp.tables[0].cells
    assert all(c.start <= c.end for c in cells)
    blank = [c for c in cells if not c.text]
    assert blank and all(c.start == c.end for c in blank)
    assert [text[c.start:c.end] for c in cells] == [c.text for c in cells]
