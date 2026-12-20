"""tests/test_gpu_gates.py: the GPU gates' guards and error recording (no GPU, no model, no timing here)."""

import importlib.util
import json
import sys

import pytest

from refinery import config


@pytest.fixture()
def gg():
    spec = importlib.util.spec_from_file_location("gpu_gates_vm", config.ROOT / "vm" / "gpu_gates.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_gpu_gate_refuses_off_the_vm(gg, monkeypatch):
    monkeypatch.delenv("PR_ON_VM", raising=False)
    for fn in (gg.gate_tagger, gg.gate_reader, gg.gate_page):
        with pytest.raises(config.TooBigForThisPC):
            fn()


def test_a_gate_that_cannot_measure_is_recorded_and_the_step_ends_cleanly(gg, monkeypatch, tmp_path):
    monkeypatch.setenv("PR_ON_VM", "1")
    monkeypatch.setattr(gg, "OUT", tmp_path)

    def broken():
        raise RuntimeError("the reader server ended with code 1")

    monkeypatch.setattr(gg, "gate_tagger", broken)
    monkeypatch.setattr(sys, "argv", ["gpu_gates.py", "tagger"])
    gg.main()  # no exception: the chain goes on to the copy home and the deletion
    rec = json.loads((tmp_path / "gate_tagger.json").read_text("utf-8"))
    assert rec["passed"] is False and "ended with code 1" in rec["error"] and "Traceback" in rec["trace"]


def test_the_thresholds_are_the_plans(gg):
    assert (gg.GATE_TAGGER_TPS, gg.GATE_READER_DPS, gg.GATE_SHARED_KEEP) == (700_000, 20.0, 0.8)
    assert gg.ATTENTION[-1] == "sdpa", "PyTorch's own attention is always the last resort"
