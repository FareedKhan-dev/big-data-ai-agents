"""tests/test_core_labels.py: the core labels' driver: the review's verdict, and the training set sized to the credits
development leaves (D22)."""

import importlib.util
import json
from pathlib import Path

import pytest

from refinery import clients, config
from refinery.conductor import Conductor

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("core_labels", ROOT / "scripts" / "core_labels.py")
cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)


def _scores(tmp_path, packs_stay=True, c2=True, m2=True):
    p = tmp_path / "scores.json"
    p.write_text(json.dumps({"packing": {"A": {"packs_stay": packs_stay}, "C": {"packs_stay": True}},
                             "reader_gate": {"A2": False, "B2": False, "C2": c2, "M2": m2}}), encoding="utf-8")
    return p


def test_the_run_stops_unless_the_review_backs_its_readers_and_its_packs(tmp_path, monkeypatch):
    monkeypatch.setattr(cl, "SCORES", _scores(tmp_path))
    cl.review_verdict()  # 27B alone and the Adjudicator's merge pass; the other readers failing does not matter
    monkeypatch.setattr(cl, "SCORES", _scores(tmp_path, m2=False))
    with pytest.raises(SystemExit, match="development"):
        cl.review_verdict()
    monkeypatch.setattr(cl, "SCORES", _scores(tmp_path, packs_stay=False))
    with pytest.raises(SystemExit, match="packing"):
        cl.review_verdict()


def test_training_is_sized_once_from_what_reader_a_really_cost_on_development(tmp_path):
    c = Conductor(tmp_path / "c.sqlite", stop_file=tmp_path / "STOP")
    store = clients.Store(tmp_path / "m.sqlite")
    c.add("core/dev_a/000", "core", {"model": cl.READER_A, "keys": []})
    c.run("core", lambda p: {"rows": [], "requests": 100, "re_asks": 27})
    # 100 requests at 0.2 for 1,500 documents: 0.0133 credits a document, so the whole sub-cap allows 14,145
    assert cl.training_size(c, store, ["core/dev_a/000"], 1_500, 16_000) == cl.TRAINING_DOCS
    assert cl.training_size(c, store, ["core/dev_a/000"], 1_500, 5_000) == cl.TRAINING_DOCS  # fixed the first time
    c2 = Conductor(tmp_path / "c2.sqlite", stop_file=tmp_path / "STOP")
    c2.add("core/dev_a/000", "core", {"model": cl.READER_A, "keys": []})
    c2.run("core", lambda p: {"rows": [], "requests": 1_000, "re_asks": 0})  # ten times dearer
    n = cl.training_size(c2, store, ["core/dev_a/000"], 1_500, 16_000)
    assert n == int(cl.MARGIN * config.QWEN_SUBCAPS["core_labels"] / (1_000 * 0.2 / 1_500))
    assert c2.artifact("core_training_plan")[1]["documents"] == n
