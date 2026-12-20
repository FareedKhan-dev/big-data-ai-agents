"""tests/test_programs.py: extraction programs vetted, budgeted and run, here and in the sandbox."""

import json

import pyarrow.parquet as pq
import pytest

from refinery import config, programs, toolbox

CHOOSE_FIRST = '''
def choose(field, cands):
    """The first candidate, its value normalized for dates."""
    c = cands[0]
    if field == "date":
        return {"cand": 0, "value": parse_date(c["value"])}
    return {"cand": 0, "value": squash(c["value"])}
'''


def date_program(**kw) -> programs.Program:
    base = dict(kind="report", name="dates-v1",
                patterns={"long_date": r"(?i)\b((?:january|february|march|april|may|june|july|august|september|"
                                       r"october|november|december)\s+\d{1,2},\s+\d{4})\b",
                          "iso_date": r"\b(\d{4}-\d{2}-\d{2})\b",
                          "docket": r"(?i)\bdocket\s+(?:no\.?|number)\s*:?\s*([A-Z0-9-]{3,})"},
                fields={"date": ["long_date", "iso_date"], "docket": ["docket"]},
                chooser=CHOOSE_FIRST)
    base.update(kw)
    return programs.Program(**base)


def test_a_good_program_passes_and_runs_with_positions():
    text = "Notice\nDocket No. AB-1234 was filed on March 3, 2021 and heard 2021-04-09.\n"
    (res, st), = programs.run(date_program(), [text])
    assert res["date"].value == "2021-03-03" and text[res["date"].start:res["date"].end] == "March 3, 2021"
    assert res["docket"].value == "AB-1234" and res["date"].n_candidates == 2
    assert st.char_scans == 3 * len(text) and st.hits == 3 and not st.errors


@pytest.mark.parametrize("change, why", [
    (dict(patterns={"p": r"(?<=a)b"}, fields={"x": ["p"]}), "does not compile under RE2"),
    (dict(patterns={f"p{i}": "x" for i in range(17)}, fields={}), "more than the budget"),
    (dict(fields={"date": ["nowhere"]}), "unknown patterns"),
    (dict(chooser="import os\ndef choose(field, cands):\n    return None\n"), "Import is not allowed"),
    (dict(chooser="def choose(field, cands):\n    while True:\n        pass\n"), "While is not allowed"),
    (dict(chooser="def choose(field, cands):\n    return open('x')\n"), "the name open is not allowed"),
    (dict(chooser="def choose(field, cands):\n    return cands.__class__\n"), "attribute __class__"),
    (dict(chooser="def pick(a):\n    return None\n"), "choose(field, cands) once"),
    (dict(chooser="def choose(field, cands):\n    return search('(?<=a)b', cands[0]['value'])\n"),
     "does not compile under RE2"),
])
def test_unsafe_or_over_budget_programs_are_refused(change, why):
    problems = programs.vet(date_program(**change))
    assert any(why in p for p in problems), problems


def test_helper_functions_and_the_re2_helpers_are_allowed_in_a_chooser():
    chooser = ("def clean(v):\n    return squash(sub(r'(?i)^(dr|mr)\\.?\\s+', '', v))\n\n"
               "def choose(field, cands):\n    def first_with(word):\n        for i, c in enumerate(cands):\n"
               "            if search(word, c['before']) is not None:\n                return i\n        return 0\n"
               "    i = first_with(r'(?i)filed')\n    return {'cand': i, 'value': clean(cands[i]['value'])}\n")
    p = date_program(patterns={"who": r"(?:Dr|Mr)\.? [A-Z][a-z]+"}, fields={"who": ["who"]}, chooser=chooser)
    assert programs.vet(p) == []
    (res, st), = programs.run(p, ["Seen by Mr. Brown; filed by Dr. Green."])
    assert res["who"].value == "Green" and not st.errors


def test_the_re2_helpers_give_group_values_and_insert_replacements_as_written():
    assert toolbox.search(r"No\. (\d+)-(\d+)?", "Order No. 12- end") == "12"
    assert toolbox.search(r"(\d{4})", "no year") is None and toolbox.search("x", "") is None
    assert toolbox.sub(r"\s+", " ", "a \n  b") == "a b" and toolbox.sub("x", "\\", "axb") == "a\\b"


def test_a_program_that_contains_its_answers_is_refused():
    labels = {"Office of the Inspector General", "2021", "short"}
    p = date_program(patterns={"title": r"(Office of the Inspector General)"}, fields={"t": ["title"]})
    assert programs.memorized(p, labels) == ["Office of the Inspector General"]
    assert programs.memorized(date_program(), labels) == [], "labels under 12 characters are ordinary words"


def test_a_chooser_error_costs_only_its_field():
    bad = "def choose(field, cands):\n    if field == 'date':\n        return cands[99]\n    return {'cand': 0}\n"
    (res, st), = programs.run(date_program(chooser=bad), ["Docket No. X-99 on March 3, 2021"])
    assert res["date"] is None and res["docket"].value == "X-99" and "IndexError" in st.errors[0]


def test_the_sandboxed_run_equals_the_in_process_run_on_saved_documents():
    texts = [r["text"] for r in pq.read_table(config.FIXTURES / "fixtures.parquet").to_pylist()][:8]
    here = programs.run(date_program(), texts)
    there = programs.run_sandboxed(date_program(), texts, timeout=120)
    for (res, st), out in zip(here, there):
        assert out["char_scans"] == st.char_scans and out["hits"] == st.hits
        assert {f: (x.value if x else None) for f, x in res.items()} == \
               {f: (x["value"] if x else None) for f, x in out["fields"].items()}
    with pytest.raises(config.TooBigForThisPC):
        programs.run_sandboxed(date_program(), ["x"] * (config.TESTER_DOC_LIMIT + 1))


def test_the_set_prefilter_changes_no_hit():
    """D18: one RE2 Set pass picks the patterns that match at all; searching only those must give exactly the hits
    that searching every pattern gives, on real documents and on patterns that match the empty string."""
    texts = [r["text"] for r in pq.read_table(config.FIXTURES / "fixtures.parquet").to_pylist()][:20]
    texts += ["Docket No. AB-1234 was filed on March 3, 2021 and heard 2021-04-09.", "", "nothing to find here"]
    p = date_program(patterns={**date_program().patterns, "maybe": r"x*", "never": r"qqqzzzqqq(\d+)"},
                     fields={"date": ["long_date", "iso_date"], "docket": ["docket"], "m": ["maybe", "never"]})
    with_set, without = programs.Compiled(p), programs.Compiled(p)
    without.prefilter = None
    assert with_set.prefilter is not None
    for t in texts:
        (a, sa), (b, sb) = with_set.run(t), without.run(t)
        assert {f: x and vars(x) for f, x in a.items()} == {f: x and vars(x) for f, x in b.items()}
        assert (sa.hits, sa.char_scans, sa.errors) == (sb.hits, sb.char_scans, sb.errors)


def test_a_pattern_that_hangs_backtracking_engines_finishes_under_re2():
    p = date_program(patterns={"evil": r"(a+)+$"}, fields={"x": ["evil"]})
    out = programs.run_sandboxed(p, ["a" * 200_000 + "!"], timeout=30)  # Python's re would not finish
    assert out[0]["fields"]["x"] is None


@pytest.mark.parametrize("s, iso", [
    ("Signed March 3rd, 2021.", "2021-03-03"), ("on 3 March 2021", "2021-03-03"), ("dated 03/04/2021", "2021-03-04"),
    ("am 04.03.2021", "2021-03-04"), ("Sept. 2019 issue", "2019-09"), ("(c) 1998", "1998"), ("no date", None),
    ("2021-13-40 then 2020-01-31", "2020-01-31"),
])
def test_dates_are_read_at_the_precision_given(s, iso):
    assert toolbox.parse_date(s) == iso


def test_numbers_keep_their_sign():
    assert toolbox.to_number("Total (1,234.50)") == -1234.5 and toolbox.to_number("12%") == 12.0
    assert toolbox.to_number("none") is None


def test_the_sandboxed_results_of_a_full_pool_are_never_cut():
    """100 documents' results run past the sandbox's 20,000-character cap for untrusted output; the Tester's runner
    has its own limit, so they parse (before D31 every such run read as 'does not run')."""
    texts = [f"Docket No. LONG-{i:05d}-{'X' * 40} filed on March {i % 28 + 1}, 2021. " * 3 for i in range(100)]
    out = programs.run_sandboxed(date_program(), texts, timeout=120)
    assert len(out) == 100 and len(json.dumps(out)) > 20_000
    assert out[99]["fields"]["docket"]["value"].startswith("LONG-00099")


def test_capture_groups_mark_the_value_from_the_first_group_to_the_last():
    """Before D31 a pattern with two groups was refused; now its value runs from the first group that took part to
    the end of the last, and a pattern without groups gives its whole match."""
    p = date_program(patterns={"d": r"(?i)(june|july) (\d+)(?:, (\d{4}))?", "v": r"(\w+) v\. (\w+)",
                               "w": r"Docket No\. [A-Z]-\d+"},
                     fields={"date": ["d"], "caption": ["v"], "docket": ["w"]})
    assert programs.vet(p) == []
    texts = ["Smith v. Jones, filed June 5, 2019. Docket No. X-99", "filed July 9 only"]
    (res, _), (res2, _) = programs.run(p, texts)
    where = lambda r, t: t[r.start:r.end]  # noqa: E731  the chooser may write the value in a standard form
    assert where(res["date"], texts[0]) == "June 5, 2019" and res["date"].value == "2019-06-05"
    assert where(res["caption"], texts[0]) == "Smith v. Jones"
    assert where(res["docket"], texts[0]) == "Docket No. X-99"
    assert where(res2["date"], texts[1]) == "July 9"  # the year's group did not take part

