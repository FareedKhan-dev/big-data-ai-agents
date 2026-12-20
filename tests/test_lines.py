"""tests/test_lines.py: the tagger's window, its pieces mapped back to the document, and the line weights' fit."""

import pyarrow.parquet as pq

from refinery import config, lines


def _doc(pages: list[str]) -> tuple[str, list[int]]:
    text, ends = "", []
    for p in pages:
        text += p
        ends.append(len(text))
    return text, ends


FILLER = "".join(f"The committee discussed item {i} of the routine business at some length today.\n" for i in range(60))


def test_every_piece_of_the_window_is_the_documents_own_text_and_the_window_fits_its_budget():
    for r in pq.read_table(config.FIXTURES / "fixtures.parquet").to_pylist():
        text, pe = r["text"], r["page_ends"]
        w = lines.pick(text, pe)
        assert len(w.text) <= int(lines.TOKEN_BUDGET * lines.CHARS_PER_TOKEN)
        for ws, ds, n in w.pieces:
            assert w.text[ws:ws + n] == text[ds:ds + n]
            assert w.to_doc(ws, ws + n) == (ds, ds + n) and w.to_window(ds, ds + n) == (ws, ws + n)


def test_a_signed_and_dated_line_deep_in_the_first_pages_is_picked_and_the_opening_alone_misses_it():
    page1 = "CITY OF EXAMPLE\nPLANNING COMMISSION MINUTES\n" + FILLER
    page2 = FILLER + "Respectfully submitted, Jane Q. Clerk, Recording Secretary\nApproved March 3, 2021\n" + FILLER
    text, ends = _doc([page1, page2, FILLER, FILLER, "Last page.\nDocket No. PC-2021-17\n"])
    signed = text.index("Respectfully submitted")
    span = (signed, signed + len("Respectfully submitted, Jane Q. Clerk"))
    w = lines.pick(text, ends)
    assert w.to_window(*span) is not None, "the signer's line is in the window"
    assert w.to_window(text.index("Docket No."), text.index("Docket No.") + 20) is not None, "the last page is read"
    assert lines.pick(text, ends, opening_only=True).to_window(*span) is None
    assert lines.coverage([(text, ends, [span])]) == 1.0
    assert lines.coverage([(text, ends, [span])], opening_only=True) == 0.0


def test_fitted_weights_follow_where_the_labels_are():
    docs = []
    for i in range(6):
        page = FILLER + f"Issued on June {i + 3}, 2020 by the Office of Testing\n" + FILLER
        text, ends = _doc([page, page])
        a = text.index("Issued on")
        docs.append((text, ends, [(a, a + 30)]))
    w = lines.fit(docs)
    # the filler's "committee" is an organization's word on every negative line, so only the date pulls up
    assert w["date"] > 0 > w["organization"] and w["bias"] < 0
    assert lines.coverage(docs, w) == 1.0
    assert lines.fit([]) == lines.WEIGHTS, "nothing to learn from keeps the starting weights"
