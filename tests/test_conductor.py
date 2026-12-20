"""tests/test_conductor.py: the state machine: plans, prerequisites, retries, versions, and a real kill and resume."""

import subprocess
import sys
import textwrap

import pytest

from refinery import config, conductor


def make(tmp_path, **kw):
    return conductor.Conductor(tmp_path / "c.sqlite", stop_file=tmp_path / "STOP", **kw)


def test_jobs_wait_for_their_prerequisites_and_planning_twice_changes_nothing(tmp_path):
    c = make(tmp_path)
    assert c.add("survey/0", "survey", {"group": 0}) and c.add("survey/1", "survey", {"group": 1})
    assert c.add("taxonomy", "taxonomy", {}, needs=["survey/0", "survey/1"])
    assert not c.add("survey/0", "survey", {"group": 99}), "the same id again is a no-op"
    assert c.ready("taxonomy") == []
    assert c.run("survey", lambda p: {"notes": p["group"] * 10}) == {"done": 2, "retry": 0, "failed": 0}
    assert c.ready("taxonomy") == ["taxonomy"] and c.job("survey/1")["result"] == {"notes": 10}
    assert c.status()["survey"]["done"] == 2


def test_a_failing_job_is_retried_once_then_kept_with_its_error(tmp_path):
    c = make(tmp_path, max_attempts=2)
    c.add("j", "s", {})
    calls = []

    def boom(p):
        calls.append(1)
        raise ValueError("the reply was not JSON")

    assert c.run("s", boom) == {"done": 0, "retry": 1, "failed": 1}
    rec = c.job("j")
    assert rec["state"] == "failed" and "not JSON" in rec["error"] and len(calls) == 2


def test_the_stop_file_halts_before_the_next_job(tmp_path):
    c = make(tmp_path)
    c.add("a", "s", {})
    (tmp_path / "STOP").write_text("stop", encoding="utf-8")
    with pytest.raises(conductor.Halted):
        c.run("s", lambda p: 1)
    assert c.job("a")["state"] == "pending"


def test_artifacts_are_versioned_by_content_and_checked_on_read(tmp_path):
    c = make(tmp_path)
    assert c.put_artifact("taxonomy", {"kinds": ["invoice"]}) == 1
    assert c.put_artifact("taxonomy", {"kinds": ["invoice"]}) == 1, "the same content is the same version"
    assert c.put_artifact("taxonomy", {"kinds": ["invoice", "notice"]}) == 2
    assert c.artifact("taxonomy") == (2, {"kinds": ["invoice", "notice"]})
    assert c.artifact("taxonomy", 1) == (1, {"kinds": ["invoice"]})
    (tmp_path / "artifacts" / "taxonomy" / "v1.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError):
        c.artifact("taxonomy", 1)


def test_a_killed_process_resumes_to_the_same_results(tmp_path):
    """A child process plans 6 jobs and dies hard inside the fourth; a new Conductor finishes the rest."""
    child = textwrap.dedent(f"""
        import os, sys
        sys.path.insert(0, {str(config.ROOT)!r})
        from pathlib import Path
        from refinery import conductor
        c = conductor.Conductor(Path({str(tmp_path / 'c.sqlite')!r}), stop_file=Path({str(tmp_path / 'STOP')!r}))
        for i in range(6):
            c.add(f"job/{{i}}", "square", {{"i": i}})
        def work(p):
            if p["i"] == 3:
                os._exit(9)  # a hard kill: no cleanup, the job is left running
            return p["i"] ** 2
        c.run("square", work)
    """)
    r = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, timeout=120)
    assert r.returncode == 9
    c = make(tmp_path)
    assert c.recovered == 1 and c.job("job/3")["state"] == "pending"
    assert c.run("square", lambda p: p["i"] ** 2) == {"done": 3, "retry": 0, "failed": 0}
    assert [c.job(f"job/{i}")["result"] for i in range(6)] == [i * i for i in range(6)]
    events = [e for (e,) in c.db.execute("SELECT event FROM events WHERE job = 'job/3' ORDER BY id")]
    assert events == ["added", "started", "recovered", "started", "done"]


def test_jobs_run_in_parallel_each_exactly_once(tmp_path):
    import threading
    import time

    c = conductor.Conductor(tmp_path / "c.sqlite", stop_file=tmp_path / "STOP")
    for i in range(40):
        c.add(f"j{i}", "survey", {"i": i})
    seen, lock = [], threading.Lock()

    def work(p):
        time.sleep(0.01)
        with lock:
            seen.append(p["i"])
        return p["i"] * 2

    assert c.run_parallel("survey", work, workers=8) == {"done": 40, "retry": 0, "failed": 0}
    assert sorted(seen) == list(range(40)), "every job once, none twice"
    assert c.job("j7")["result"] == 14


def test_opening_the_file_never_takes_a_live_process_jobs(tmp_path):
    """A job claimed by a live process stays running when another Conductor opens the file (D28); a job whose
    process has ended, or that names no process, goes back to pending."""
    import os
    from refinery.conductor import alive, worker_pid
    a = make(tmp_path)
    for j in ("live", "dead", "old"):
        a.add(j, "s", {})
    assert a.claim("live", "w0") and a.job("live")["worker"] == f"{os.getpid()}/w0"
    done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    gone = int(done.stdout.strip())
    a.db.execute("UPDATE jobs SET state = 'running', worker = ? WHERE id = 'dead'", (f"{gone}/w1",))
    a.db.execute("UPDATE jobs SET state = 'running', worker = 'w2' WHERE id = 'old'")
    assert alive(os.getpid()) and not alive(gone) and not alive(0)
    assert worker_pid("123/w4") == 123 and worker_pid("w4") == 0 and worker_pid(None) == 0
    b = make(tmp_path)
    assert b.recovered == 2
    assert [b.job(j)["state"] for j in ("live", "dead", "old")] == ["running", "pending", "pending"]


def test_a_job_made_by_a_bug_is_reset_with_its_reason_and_old_result_on_record(tmp_path):
    c = make(tmp_path)
    c.add("j", "s", {})
    c.run("s", lambda p: {"programs": []})
    c.reset("j", "the Tester's output was cut (D31)")
    assert c.job("j")["state"] == "pending" and c.job("j")["result"] is None
    note = c.db.execute("SELECT note FROM events WHERE job = 'j' AND event = 'reset'").fetchone()[0]
    assert "D31" in note and '"programs": []' in note
    assert c.run("s", lambda p: {"programs": ["p"]}) == {"done": 1, "retry": 0, "failed": 0}
    with pytest.raises(KeyError):
        c.reset("nope", "x")
