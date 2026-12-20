"""tests/test_programs_bytes.py: D38's byte path gives exactly what the wrapper's str path gave.

Compiled.run matches each region's UTF-8 bytes, encoded once for all patterns; Compiled.run_reference is the
code that ran before (the wrapper's str path). Every value, position, candidate count and error must be equal:
on ASCII and non-ASCII text, 2, 3 and 4 byte characters, patterns that can match the empty string, groups that do
not take part, a byte pattern that can split a character, the candidate cap, and regions inside a text.
"""

import json

import pyarrow.parquet as pq
import pytest

from refinery import config, programs, tier200

CHOOSER = (
    "def choose(field, cands):\n"
    "    best = 0\n"
    "    for i, c in enumerate(cands):\n"
    "        if len(c['before']) > len(cands[best]['before']):\n"
    "            best = i\n"
    "    return {'cand': best, 'value': cands[best]['value'] + '|' + str(len(cands)) + '|' + cands[best]['after'][:5]}\n"
)

PATTERNS = {
    "date": r"(?i)\b(may|june)\s+(\d{1,2}),\s+(\d{4})",
    "empty_star": r"x*",
    "boundary": r"\b",
    "alt": r"(a)|(b)",
    "accent": r"é+",
    "words": r"[^\s]+",
    "short": r"(?s).{0,3}",
    "cjk": r"(\d{4})年",
    "opt": r"(?:(\d+)-)?(\d+)",
}

TEXTS = [
    "",
    "Issued May 3, 2021 and June 9, 2020 ab ba xx 12-34 56",
    "Ünïcödé May 3, 2021 — “quoted” 東京 2024年5月 😀 June 9, 2020 éé ab 7-8",
    "😀😀 x 😀 May 1, 2019 é xxé ba",
    "é" * 30 + " x " * 40 + "😀" * 5,
    "word " * 200,
    "á bé c\U0001f600 d x\nx\tx  May 12, 2012\n",
]


def compiled(patterns: dict) -> programs.Compiled:
    return programs.Compiled(programs.Program(kind="test", name="bytes", patterns=patterns,
                                              fields={n: [n] for n in patterns}, chooser=CHOOSER))


def same(cp: programs.Compiled, text: str, region=None):
    new, st_new = cp.run(text, region)
    old, st_old = cp.run_reference(text, region)
    assert {f: x and x.__dict__ for f, x in new.items()} == {f: x and x.__dict__ for f, x in old.items()}, text[:40]
    assert (st_new.hits, st_new.char_scans, st_new.errors) == (st_old.hits, st_old.char_scans, st_old.errors)


@pytest.mark.parametrize("text", TEXTS)
def test_every_pattern_alone_gives_the_same_values(text):
    for name, pat in PATTERNS.items():
        same(compiled({name: pat}), text)  # one pattern: no prefilter


@pytest.mark.parametrize("text", TEXTS)
def test_all_patterns_together_give_the_same_values_in_any_region(text):
    cp = compiled(PATTERNS)  # several patterns: the prefilter decides which are searched
    n = len(text)
    for region in (None, (0, min(n, 10)), (min(n, 3), max(min(n, 3), n - 2)), (n, n)):
        same(cp, text, region)


def test_a_byte_pattern_that_splits_a_character_goes_back_to_the_str_path():
    try:
        cp = compiled({"byte": r"\C", "date": PATTERNS["date"]})
    except ValueError:
        pytest.skip("this RE2 build refuses \\C")
    for text in TEXTS:
        same(cp, text)


def test_the_candidate_cap_is_the_same():
    cp = compiled({"words": PATTERNS["words"]})
    res, st = cp.run("é " * 300)
    assert st.hits == programs.MAX_CANDIDATES and f"|{programs.MAX_CANDIDATES}|" in res["words"].value
    same(cp, "é " * 300)


def test_the_real_programs_give_the_same_values_on_the_saved_documents():
    """Every program loop 2 kept, whole and cut to the core fields, on the 20 test documents, as the 200M tier reads
    them (head, then tail) and on the full text."""
    path = config.RUNS / "artifacts" / "programs" / "v1.json"
    if not path.exists():
        pytest.skip("loop 2's programs are not on this machine")
    art = json.loads(path.read_text("utf-8"))
    texts = [r["text"] for r in pq.read_table(config.FIXTURES / "fixtures.parquet").to_pylist()]
    progs = [programs.Program(**p["program"]) for r in art.values() for p in r.get("programs", [])]
    progs += list(tier200.tier_programs(art).values())
    assert len(progs) > 40
    for p in progs:
        cp = programs.Compiled(p)
        for t in texts:
            same(cp, t)
            for a, b, _ in tier200.regions(len(t)):
                same(cp, t, (a, b))


def without_prefilter(p: programs.Program) -> programs.Compiled:
    cp = programs.Compiled(p)
    cp.prefilter = None
    return cp


def same_values(a: programs.Compiled, b: programs.Compiled, text: str, region=None):
    x, sx = a.run(text, region)
    y, sy = b.run(text, region)
    assert {f: v and v.__dict__ for f, v in x.items()} == {f: v and v.__dict__ for f, v in y.items()}, text[:40]
    assert sx.hits == sy.hits


def test_the_literal_prefilter_skips_only_patterns_that_cannot_match():
    """D39: a pattern is skipped only when the words it requires are missing, so the values are those of searching
    every pattern; case-insensitive words, words in alternatives, and patterns that require no word at all."""
    pats = {**PATTERNS, "journal": r"(?i)\b((?:The\s+)?[A-Z][A-Za-z0-9&' ]{3,50}\s+(?:Journal|Review|Letters))\b",
            "signed": r"Signed\s+by\s+(\w+)", "zip": r"(?i)([A-Z][A-Za-z .'-]{2,30}),?\s+([A-Z]{2})\s+\d{5}"}
    p = programs.Program(kind="test", name="filter", patterns=pats, fields={n: [n] for n in pats}, chooser=CHOOSER)
    cp, plain = programs.Compiled(p), without_prefilter(p)
    assert cp.prefilter is not None
    for text in TEXTS + ["The Lancet JOURNAL of things", "In the Physical review letters", "signed by bob",
                         "Signed  by Bob", "Springfield, IL 62701", "nothing here at all"]:
        same_values(cp, plain, text)


def test_the_real_programs_give_the_same_values_with_and_without_the_prefilter():
    path = config.RUNS / "artifacts" / "programs" / "v1.json"
    if not path.exists():
        pytest.skip("loop 2's programs are not on this machine")
    art = json.loads(path.read_text("utf-8"))
    texts = [r["text"] for r in pq.read_table(config.FIXTURES / "fixtures.parquet").to_pylist()]
    progs = [programs.Program(**p["program"]) for r in art.values() for p in r.get("programs", [])]
    progs += list(tier200.tier_programs(art).values())
    for p in progs:
        cp, plain = programs.Compiled(p), without_prefilter(p)
        for t in texts:
            same_values(cp, plain, t)
            for a, b, _ in tier200.regions(len(t)):
                same_values(cp, plain, t, (a, b))
