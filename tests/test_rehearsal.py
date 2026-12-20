"""tests/test_rehearsal.py: a killed rehearsal resumes to exactly the output of a run never killed."""

import subprocess
import sys
import textwrap

import pyarrow as pa
import pyarrow.parquet as pq

from refinery import conductor, config, rehearsal, standins


def saved_table():
    t = pq.read_table(config.FIXTURES / "fixtures.parquet", columns=["text", "page_ends"])
    return t.append_column("key", pa.array([f"fx:{i:03d}" for i in range(t.num_rows)]))


def test_a_killed_rehearsal_resumes_to_the_same_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(rehearsal, "JOB_DOCS", 5)  # 20 documents, 4 jobs
    table = saved_table()
    clean = tmp_path / "clean"
    c = conductor.Conductor(clean / "c.sqlite", stop_file=tmp_path / "STOP")
    assert rehearsal.run(c, table, clean / "out", standins.STANDIN) == {"done": 4, "retry": 0, "failed": 0}

    killed = tmp_path / "killed"
    child = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(config.ROOT)!r})
        from pathlib import Path
        import pyarrow as pa, pyarrow.parquet as pq
        from refinery import conductor, config, rehearsal, standins
        t = pq.read_table(config.FIXTURES / "fixtures.parquet", columns=["text", "page_ends"])
        t = t.append_column("key", pa.array([f"fx:{{i:03d}}" for i in range(t.num_rows)]))
        rehearsal.JOB_DOCS = 5
        c = conductor.Conductor(Path({str(killed / 'c.sqlite')!r}), stop_file=Path({str(tmp_path / 'STOP')!r}))
        rehearsal.run(c, t, Path({str(killed / 'out')!r}), standins.STANDIN, kill_after=2)
    """)
    r = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, timeout=300)
    assert r.returncode == 9, r.stderr[-800:]
    assert len(list((killed / "out").glob("*.parquet"))) == 2, "two jobs finished before the kill"
    c2 = conductor.Conductor(killed / "c.sqlite", stop_file=tmp_path / "STOP")
    assert c2.recovered == 1
    assert rehearsal.run(c2, table, killed / "out", standins.STANDIN) == {"done": 2, "retry": 0, "failed": 0}
    assert rehearsal.collect(killed / "out").equals(rehearsal.collect(clean / "out"))
    assert not list((killed / "out").glob("*.tmp")), "a killed job leaves no half file"
    rows = rehearsal.collect(clean / "out").to_pylist()
    assert len(rows) == 20 and sum(r["chars"] for r in rows) == sum(len(t) for t in table["text"].to_pylist())
    assert all(sum(x["chars"] for x in r["ledger"]) == r["chars"] for r in rows), "every character has its place"


def _vm_rehearse():
    import importlib.util

    spec = importlib.util.spec_from_file_location("rehearse_vm", config.ROOT / "vm" / "rehearse.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _small_lake(root, shards, prob=0.4123456, value="2021-03-03"):
    from refinery import lake
    from refinery.matching import CORE_FIELDS

    for s in shards:
        k = f"{s}:000"
        fr = [lake.field_row(k, f, "accepted", value=value, start=0, end=4, prob=prob) for f in CORE_FIELDS]
        lake.write_shard(root, s, {"documents": [lake.document_row(k, 10, 1, fr)], "fields": fr,
                                   "ledger": [{"key": k, "block_kind": "text", "chars": 10}]})


def test_the_real_rehearsal_compares_lakes_up_to_float_noise(tmp_path):
    rh = _vm_rehearse()
    _small_lake(tmp_path / "a", ["000_00000/0001"])
    _small_lake(tmp_path / "b", ["000_00000/0001"], prob=0.4123457)  # GPU noise in the 7th decimal
    _small_lake(tmp_path / "c", ["000_00000/0001"], value="2021-03-04")
    assert rh.comparable(tmp_path / "a", "fields") == rh.comparable(tmp_path / "b", "fields")
    assert rh.comparable(tmp_path / "a", "fields") != rh.comparable(tmp_path / "c", "fields")


def test_the_real_rehearsal_passes_only_on_a_kill_after_one_shard_and_a_clean_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace

    rh = _vm_rehearse()
    monkeypatch.setattr(rh, "OUT", tmp_path)
    shards = ["000_00000/0001", "000_00000/0002"]
    runs = []

    def fake_run(cmd, env=None):
        root = __import__("pathlib").Path(cmd[-1])
        if env and env.get("PR_KILL_AFTER_SHARDS") == "1":
            _small_lake(root, shards[:1])
            runs.append("killed")
            return SimpleNamespace(returncode=9)
        _small_lake(root, shards)
        runs.append(root.name)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(rh.subprocess, "run", fake_run)
    monkeypatch.setattr(rh, "run_killed", fake_run)  # D41: the killed run gets a session of its own
    rep = rh.real_parent()
    assert runs == ["clean", "killed", "killed"] and rep["shards_done_at_the_kill"] == 1
    assert rep["passed"] and all(rep["tables_identical"].values()) and rep["every_character_placed"]


def test_a_killed_run_s_leftover_workers_end_with_it(monkeypatch):
    """D41: the killed run starts in a session of its own and its process group is ended after it exits."""
    import subprocess as sp

    rh = _vm_rehearse()
    seen = {}

    class FakePopen:
        def __init__(self, cmd, start_new_session=False, **kw):
            seen.update(cmd=cmd, new_session=start_new_session, kw=kw)
            self.pid = 4242

        def wait(self):
            return 9

    monkeypatch.setattr(rh.subprocess, "Popen", FakePopen)
    killed = []
    monkeypatch.setattr(rh.os, "killpg", lambda pid, sig: killed.append((pid, sig)), raising=False)
    r = rh.run_killed(["python", "x.py"], env={"A": "1"})
    assert isinstance(r, sp.CompletedProcess) and r.returncode == 9
    assert seen["new_session"] and seen["kw"] == {"env": {"A": "1"}}
    assert killed and killed[0][0] == 4242
