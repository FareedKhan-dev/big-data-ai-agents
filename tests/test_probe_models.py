"""tests/test_probe_models.py: the probe's own helpers, with no model call."""

import importlib.util
import sys

import pytest

from refinery import config


@pytest.fixture(scope="module")
def probe():
    sys.path.insert(0, str(config.ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("probe_models", config.ROOT / "scripts" / "probe_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_long_prompt_has_a_code_word_at_each_end(probe):
    for n_chars in probe.PROMPT_CHARS.values():
        text, n_docs = probe.long_prompt_text(n_chars)
        assert text.startswith(f"Code word before the documents: {probe.FIRST_CODE}")
        assert text.endswith(f"Code word after the documents: {probe.LAST_CODE}")
        assert text.count("=== DOC ") == n_docs and n_docs >= 7, "several real documents, not one long one"
        assert n_chars <= len(text) <= n_chars + 2_000, "the size asked for, plus markers"


def test_the_checks_need_both_codes_and_read_the_last_number(probe):
    assert probe.both_codes(f"{probe.FIRST_CODE} {probe.LAST_CODE}")
    assert not probe.both_codes(probe.LAST_CODE)
    assert probe.last_number("1 2 3 ... 1999 2000") == 2000 and probe.last_number("none") is None


def test_every_probe_call_is_charged_to_the_probe_sub_caps(probe):
    assert config.QWEN_SUBCAPS["probe"] == 55.0  # 35 + 20 moved (D20)
    assert config.CLAUDE_SUBCAPS["probe"] == 0.1  # 0.5, then 0.4 moved to the judge (D62); 0.0001 was spent
    assert all(m in config.QWEN_PRICE for m in probe.QWEN_ALL)


def test_the_tool_probe_document_states_every_answer(probe):
    from refinery import readers

    d = readers.Doc(key="probe", text=probe.TOOL_DOC)
    quotes = {"title": "ANNUAL WATER QUALITY REPORT", "issuer": "Department of Energy",
              "authors": "Prepared by John A. Smith and Mary Doe", "date": "June 5, 2018",
              "identifier": "Report No. DOE-EA-2041", "place": "Washington, D.C."}
    for f, a in probe.TOOL_ANSWERS.items():
        v = readers.check(d, f, {"status": "found", "value": a, "quote": quotes[f]})
        assert v.status == "found", (f, v.reason)
