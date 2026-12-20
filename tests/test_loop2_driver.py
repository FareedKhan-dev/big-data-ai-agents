"""tests/test_loop2_driver.py: the loop 2 driver's report, reviewed before any program goes to the VM."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("loop2_driver", ROOT / "scripts" / "loop2.py")
drv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(drv)


def test_the_report_writes_every_kept_program_with_its_patterns_chooser_and_scores(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(drv, "OUT", tmp_path)
    sc = {"fields": {"date": {"f1": 0.75, "found": 8}, "title": {"f1": 0.0, "found": 0}}, "mean_f1": 0.75}
    prog = {"kind": "permit", "name": "header_lines", "version": 2, "patterns": {"issued": r"(?i)issued\s+(\S+)"},
            "fields": {"date": ["issued"]}, "chooser": "def choose(field, cands):\n    return {'cand': 0}\n"}
    out = {"permit": {"kind": "permit", "fields": ["title", "date"],
                      "programs": [{"program": prog, "train": sc, "val": sc}],
                      "log": [{"round": 0, "written": ["header_lines"], "refused": []}]}}
    drv.report(out)
    text = (tmp_path / "permit.md").read_text("utf-8")
    assert "## header_lines (version 2)" in text and r"issued: (?i)issued\s+(\S+)" in text
    assert "date 0.75" in text and "title" not in text.split("repair documents:")[1].split("\n")[0]
    assert "def choose(field, cands):" in text and '"written": ["header_lines"]' in text
    assert "permit: 1 programs kept, best repair-set mean F1 0.750, rounds 0" in capsys.readouterr().out
