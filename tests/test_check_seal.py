"""tests/test_check_seal.py: the seal of the predictions and exam rules: whole files, single functions, amendments."""

import importlib.util

import pytest

from refinery import config


@pytest.fixture()
def seal(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("check_seal", config.ROOT / "tools" / "check_seal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    (tmp_path / "rules.py").write_text("def a():\n    return 1\n\n\ndef b():\n    return 2\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text("H1 ...\n", encoding="utf-8")
    return mod


def test_a_function_is_sealed_alone_and_a_change_elsewhere_keeps_the_seal(seal, tmp_path):
    p = tmp_path / "seal.sha256"
    seal.write(p, items=("notes.md", "rules.py::a"))
    assert seal.check(p) == []
    (tmp_path / "rules.py").write_text("def a():\n    return 1\n\n\ndef b():\n    return 3\n", encoding="utf-8")
    assert seal.check(p) == [], "b is not sealed"
    (tmp_path / "rules.py").write_text("def a():\n    return 9\n\n\ndef b():\n    return 3\n", encoding="utf-8")
    assert seal.check(p) == ["rules.py::a"]
    with pytest.raises(SystemExit, match="never rewrites"):
        seal.write(p, items=("notes.md",))


def test_an_amendment_line_supersedes_the_old_hash(seal, tmp_path):
    p = tmp_path / "seal.sha256"
    seal.write(p, items=("notes.md",))
    (tmp_path / "notes.md").write_text("H1 ...\nAmendment 1 ...\n", encoding="utf-8")
    assert seal.check(p) == ["notes.md"]
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(f"# amendment 1\n{seal.digest('notes.md')}  notes.md\n")
    assert seal.check(p) == []


def test_every_sealed_item_of_the_project_can_be_read():
    spec = importlib.util.spec_from_file_location("check_seal_real", config.ROOT / "tools" / "check_seal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert all(len(mod.digest(i)) == 64 for i in mod.ITEMS)
