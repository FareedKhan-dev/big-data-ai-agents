"""tests/test_train_tagger.py: the tagger trainer's plain-code parts: its guards, batching, scoring and the pick rule
(no GPU, no model: a stand-in "perfect model" gives each token the tag its labels hold)."""

import importlib.util
import json
import re

import pytest

from refinery import config, tagger


@pytest.fixture()
def tt():
    spec = importlib.util.spec_from_file_location("train_tagger_vm", config.ROOT / "vm" / "train_tagger.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _words(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _example(window: str, fields: dict[str, list[str]], kind="report", not_in_view=()) -> dict:
    spans = []
    for f, values in fields.items():
        for v in values:
            i = window.index(v)
            spans.append((i, i + len(v), f))
    return {"split": "choose", "key": "k", "window": window, "pieces": [(0, 0, len(window))], "spans": sorted(spans),
            "kind": kind, "not_in_view": list(not_in_view)}


def _perfect(e: dict, kinds: list[str]) -> dict:
    offs = [(0, 0), *_words(e["window"])]
    tags = tagger.align(offs, [tuple(s) for s in e["spans"]])
    return {"offsets": offs, "tags": tags, "probs": [0.99] * len(tags),
            "kind_probs": [1.0 if k == e["kind"] else 0.0 for k in kinds]}


def test_every_step_refuses_off_the_vm(tt, monkeypatch):
    monkeypatch.delenv("PR_ON_VM", raising=False)
    for fn in (tt.prepare, lambda: tt.train(tt.ENCODERS[0])):
        with pytest.raises(config.TooBigForThisPC):
            fn()


def test_batches_group_by_length_and_keep_every_document(tt):
    lengths = [5, 500, 7, 480, 6, 510]
    b = tt.batches(list(range(6)), 3, lengths, shuffle=True, seed=3)
    assert sorted(i for x in b for i in x) == list(range(6))
    assert all(abs(lengths[x[0]] - lengths[x[-1]]) < 100 for x in b)


def test_a_perfect_model_scores_one_and_a_field_out_of_view_is_skipped(tt):
    kinds = ["report", "memo"]
    ex = [_example("WATER QUALITY REPORT 2016\nIssued April 9, 2016 by Jane Roe and Ali Khan\nEPA Region 5",
                   {"title": ["WATER QUALITY REPORT 2016"], "date": ["April 9, 2016"],
                    "authors": ["Jane Roe", "Ali Khan"], "issuer": ["EPA Region 5"]}, not_in_view=["place"]),
          _example("MEMO\nDate: March 3, 2021", {"title": ["MEMO"], "date": ["March 3, 2021"]}, kind="memo")]
    s = tt.score_preds(ex, [_perfect(e, kinds) for e in ex], kinds)
    assert s["field_f1"] == 1.0 and "identifier" not in s["per_field"], "a field nobody labelled has no score"
    assert s["per_field"]["date"] == 1.0 and s["per_field"]["authors"] == 1.0 and s["kind_accuracy"] == 1.0
    assert s["counts"]["place"] == {"right": 0, "wrong": 0, "missed": 0, "invented": 0}
    silent = [{**_perfect(e, kinds), "tags": [0] * len(_perfect(e, kinds)["tags"])} for e in ex]
    s0 = tt.score_preds(ex, silent, kinds)
    assert s0["counts"]["date"]["missed"] == 2 and s0["per_field"]["date"] == 0.0


def test_the_pick_takes_the_best_score_among_the_fast_enough(tt, tmp_path):
    for name, f1, tps in (("ettin17", 0.80, 1_300_000), ("ettin32", 0.83, 380_000), ("minilm", 0.79, 900_000)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "report.json").write_text(json.dumps({
            "base": name, "choose": {"field_f1": f1}, "speed": {"tokens_per_s": tps},
            "fast_enough": tps >= tt.GATE_TAGGER_TPS}), encoding="utf-8")
    r = tt.pick(tmp_path)
    assert r["pick"] == "ettin17", "the 32M scores higher but is too slow for the 10M"
    assert json.loads((tmp_path / "pick.json").read_text(encoding="utf-8"))["pick"] == "ettin17"


def test_the_speed_gate_is_the_rate_that_tags_the_10m_inside_the_pass(tt):
    """D35: 10.5M windows of about 458 real tokens in the 5.1 card hours the network-bound pass leaves, times 1.5."""
    need = tt.TAGGED_DOCS * tt.REAL_TOKENS_PER_WINDOW / ((tt.PASS_HOURS - tt.READER_PASS_HOURS) * 3600)
    assert round(need) == 261_928 and tt.GATE_TAGGER_TPS == 390_000 == round(need * tt.SPEED_MARGIN, -4)


class _Tok:
    """A stand-in for a fast tokenizer: each text encoded on its own, a batch padded on the right to the longest."""
    pad_token_id, padding_side = 0, "right"

    def __init__(self, single_shift: int = 0):
        self.single_shift = single_shift  # a tokenizer whose one-text call differs from its batch call

    def _one(self, t, max_length):
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", t)][:max_length - 2]
        return [101] + [1000 + e - s for s, e in spans] + [102], [(0, 0)] + spans + [(0, 0)]

    def __call__(self, texts, truncation=True, max_length=512, padding=None, return_offsets_mapping=True,
                 return_tensors=None):
        import numpy as np

        if isinstance(texts, str):
            ids, offs = self._one(texts, max_length)
            return {"input_ids": [i + self.single_shift for i in ids], "attention_mask": [1] * len(ids),
                    "offset_mapping": offs}
        encs = [self._one(t, max_length) for t in texts]
        n = max(len(i) for i, _ in encs)
        return {"input_ids": np.array([i + [0] * (n - len(i)) for i, _ in encs]),
                "attention_mask": np.array([[1] * len(i) + [0] * (n - len(i)) for i, _ in encs]),
                "offset_mapping": np.array([o + [(0, 0)] * (n - len(o)) for _, o in encs])}


def test_windows_tokenized_one_at_a_time_pad_to_the_batch_encode_np_makes_d57(tt):
    windows = ["Notice of hearing", "A much longer window of several words here", "", "two words"]
    tok = _Tok()
    pre = [tt.encode_one(tok, w) for w in windows]
    b = [3, 0, 1, 2]
    got, ref = tt.pad_np(tok, [pre[i] for i in b]), tt.encode_np(tok, [windows[i] for i in b])
    for k in ("input_ids", "attention_mask", "offset_mapping"):
        assert got[k].dtype == ref[k].dtype and (got[k] == ref[k]).all(), k
    tt.PRE_CHECK.clear()
    assert tt.pre_ok(tok, windows, pre, b) and tt.PRE_CHECK["ok"] is True
    # a tokenizer whose one-text answer differs: the check falls back to encode_np for the process's life
    tt.PRE_CHECK.clear()
    odd = _Tok(single_shift=1)
    assert tt.pre_ok(odd, windows, [tt.encode_one(odd, w) for w in windows], b) is False
    assert tt.PRE_CHECK["why"] == "the arrays differ"
    assert tt.pre_ok(tok, windows, pre, b) is False, "kept for the process's life"
    tt.PRE_CHECK.clear()
