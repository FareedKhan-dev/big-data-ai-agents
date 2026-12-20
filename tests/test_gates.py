"""tests/test_gates.py: what can be checked of the speed gates without timing anything on this PC (D5)."""

import importlib.util

import pyarrow.parquet as pq
import pytest

from refinery import config, programs


@pytest.fixture(scope="module")
def gates():
    spec = importlib.util.spec_from_file_location("gates_vm", config.ROOT / "vm" / "gates.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_standin_program_is_at_the_full_budget_and_passes_vetting(gates):
    assert programs.vet(gates.STANDIN) == []
    assert len(gates.STANDIN.patterns) == programs.MAX_PATTERNS


def test_the_standin_program_finds_values_in_real_documents(gates):
    texts = [r["text"] for r in pq.read_table(config.FIXTURES / "fixtures.parquet").to_pylist()][:10]
    found = [res for res, _ in programs.run(gates.STANDIN, texts)]
    assert sum(1 for res in found for x in res.values() if x is not None) >= 10, "the stand-in does real work"


def test_every_gate_refuses_off_the_vm(gates, monkeypatch):
    monkeypatch.delenv("PR_ON_VM", raising=False)
    for fn in (lambda: gates.gate_cpu200(1), lambda: gates.gate_cpu10m(1), gates.gate_readpath):
        with pytest.raises(config.TooBigForThisPC):
            fn()


def test_the_thresholds_are_the_plans(gates):
    assert (gates.GATE_TIER200_MS, gates.GATE_CPU10M_MS, gates.GATE_READ_GBPS) == (1.2, 6.0, 0.2)


def test_the_report_counts_a_gate_that_wrote_nothing_as_failed(gates, monkeypatch, tmp_path):
    import json
    import sys

    monkeypatch.setattr(gates, "OUT", tmp_path)
    for name in ("cpu200", "tagger"):
        (tmp_path / f"gate_{name}.json").write_text(json.dumps({"gate": name, "passed": True}), "utf-8")
    monkeypatch.setattr(sys, "argv", ["gates.py", "report"])
    gates.main()
    rep = json.loads((tmp_path / "gates.json").read_text("utf-8"))
    assert rep["all_passed"] is False
    assert sorted(rep["gates"]) == sorted(f"gate_{n}" for n in gates.EXPECTED)
    assert rep["gates"]["gate_page"]["error"] == "no result was written"


def test_a_cpu_gate_that_cannot_measure_is_recorded_and_the_step_ends_cleanly(gates, monkeypatch, tmp_path):
    import json
    import sys

    monkeypatch.setenv("PR_ON_VM", "1")
    monkeypatch.setattr(gates, "OUT", tmp_path)

    def broken():
        raise OSError("the dataset host refused the read")

    monkeypatch.setattr(gates, "gate_readpath", broken)
    monkeypatch.setattr(sys, "argv", ["gates.py", "readpath"])
    gates.main()
    rec = json.loads((tmp_path / "gate_readpath.json").read_text("utf-8"))
    assert rec["passed"] is False and rec["error"].startswith("OSError") and "Traceback" in rec["trace"]


def test_the_splitter_profile_reports_the_longest_and_random_documents(tmp_path, monkeypatch):
    import importlib.util

    import pyarrow as pa
    import pyarrow.parquet as pq

    from refinery import config

    spec = importlib.util.spec_from_file_location("profile_vm", config.ROOT / "vm" / "profile_cpu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "_need_vm", lambda: None)
    texts = ["Title\n\n| a | b |\n|---|---|\n| 1 | 2 |\n" * k for k in (1, 5, 2)]
    p = tmp_path / "building.parquet"
    pq.write_table(pa.table({"key": ["a", "b", "c"], "text": texts, "page_ends": [None, None, None]}), p)
    r = mod.split_profile(1, building=p)
    assert r["longest"]["documents"] == 1 and r["longest"]["mean_chars"] == len(texts[1])
    assert r["random"]["documents"] == 1 and r["random"]["top_by_own_time"]


def test_the_tier_profile_times_the_parts_and_the_programs_by_kind(tmp_path, monkeypatch):
    """D37: the profile's parts, its kinds and its cProfile summary, on two tiny shards with a stand-in classifier
    (fastText is the VM's) and one real program. Nothing here is timed for its value, only its shape."""
    import json
    import sys
    import types

    import pyarrow as pa

    spec = importlib.util.spec_from_file_location("profile_vm_tier", config.ROOT / "vm" / "profile_cpu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "_need_vm", lambda: None)

    class Model:
        def predict(self, texts, k=2):
            return ([("__label__report", "__label__notice") if "issued" in t else ("__label__notice", "__label__report")
                     for t in texts], [[0.9, 0.1] for _ in texts])

    monkeypatch.setitem(sys.modules, "fasttext", types.SimpleNamespace(load_model=lambda path: Model()))
    filler = "x " * 3000  # past HEAD + TAIL, so a tail exists
    shards = [["Issued March 3, 2021 with doi 10.1234/ab.5\n" + filler + "end", "A notice with no date",
               "Issued May 1, 2019 here"],
              ["Issued June 9, 2020", "plain notice", "Issued with no date", "Issued June 9, 2020\n" + filler + "doi 10.5555/t.1"]]
    paths = []
    for i, texts in enumerate(shards):
        paths.append(tmp_path / f"s{i}.parquet")
        pq.write_table(pa.table({"text": texts, "page_ends": [[len(x)] for x in texts]}), paths[-1])
    monkeypatch.setitem(sys.modules, "gates", types.SimpleNamespace(trial_shards_local=lambda n, dest: paths[:n]))
    prog = {"kind": "report", "name": "core-v0", "version": 1,
            "patterns": {"date": r"(?i)\b((?:march|may|june)\s+\d{1,2},\s+\d{4})\b", "doi": r"\b(10\.\d{4,9}/[^\s]+)"},
            "fields": {"date": ["date"], "identifier": ["doi"]},
            "chooser": 'def choose(field, cands):\n    return {"cand": 0, "value": parse_date(cands[0]["value"]) '
                       'if field == "date" else cands[0]["value"]}\n'}
    runs = tmp_path / "runs"
    (runs / "home" / "labels").mkdir(parents=True)
    (runs / "home" / "labels" / "programs.json").write_text(json.dumps(
        {"report": {"programs": [{"program": prog, "val": {"fields": {"date": {"f1": 0.8, "found": True}}}}]}}),
        encoding="utf-8")
    monkeypatch.setattr(config, "RUNS", runs)
    r = mod.tier_profile(2, profiled_shards=1, top=50)
    assert r["documents"] == 7 and r["shards"] == 2 and r["kinds_with_a_program"] == 1
    assert set(r["ms_per_doc"]) == {"to_python", "arrow_counts", "prepare_heads", "classify", "programs"}
    kinds = {k["kind"]: k for k in r["by_kind"]}
    assert kinds["report"]["documents"] == 5 and kinds["notice"]["documents"] == 2
    assert kinds["report"]["patterns"] == 2 and kinds["report"]["fields"] == 2 and kinds["report"]["hits_per_doc"] > 0
    assert kinds["notice"]["program_ms_per_doc"] == 0 and kinds["notice"]["patterns"] == 0
    # the first long document has both values in its head, so its tail is skipped (D36); the second needs its tail
    assert kinds["report"]["tail_share"] == 0.2 and kinds["report"]["fields_per_doc"] == 1.2
    assert r["profiled"]["documents"] == 3 and r["profiled"]["top_by_own_time"]
    assert any(f["file"].startswith("<chooser report") for f in r["profiled"]["by_file"])


def test_the_real_10m_gate_refuses_off_the_vm_and_reads_its_caps(monkeypatch, tmp_path):
    """D43: cpu10m --real times the pipeline once per program cap; it runs only on the VM."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("gates_vm_caps", config.ROOT / "vm" / "gates.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    monkeypatch.delenv("PR_ON_VM", raising=False)
    with pytest.raises(config.TooBigForThisPC):
        g.gate_cpu10m_real(1, [None])
    seen = {}
    monkeypatch.setattr(g, "gate_cpu10m_real", lambda n, caps: seen.update(n=n, caps=caps) or {"passed": True})
    monkeypatch.setattr(g, "OUT", tmp_path)
    monkeypatch.setattr(g.sys, "argv", ["gates.py", "cpu10m", "--real", "--shards", "3", "--caps", "none,20000:3500"])
    g.main()
    assert (tmp_path / "gate_cpu10m_real.json").exists()
    assert seen == {"n": 3, "caps": [None, (20000, 3500)]}
