"""refinery/conductor.py: the plain-code state machine that runs every agent stage, resumably.

Agents can be talked into things, so nothing an agent says moves the work forward: the Conductor does. It keeps
three tables in one SQLite file:
  jobs       one row per unit of work (a group to survey, a kind to write programs for), with its stage, its
             inputs, the jobs it waits for, its state (pending, running, done, failed) and its result
  artifacts  versioned outputs (the taxonomy, each kind's schema, each program), stored as files with a sha256,
             so every later output can name the version it was made from
  events     an append-only record of every state change

Adding a job twice is a no-op, so a stage can be planned again after a crash. A job left `running` by a process that
has ended goes back to `pending` when the next Conductor opens the file; a job whose process is still alive is left
alone, so opening the file to read it never hands a live run's jobs to a second worker (D28). A job that keeps failing ends in
`failed` with its error (the dead-letter table, retried once by default), never dropped in silence. The STOP
file halts the loop before the next job starts.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path

from . import config

STATES = ("pending", "running", "done", "failed")
SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, stage TEXT NOT NULL, payload TEXT NOT NULL, needs TEXT NOT NULL DEFAULT '[]',
    state TEXT NOT NULL CHECK (state IN ('pending', 'running', 'done', 'failed')), attempts INTEGER NOT NULL DEFAULT 0,
    result TEXT, error TEXT, worker TEXT, created REAL, started REAL, ended REAL);
CREATE INDEX IF NOT EXISTS jobs_stage_state ON jobs (stage, state);
CREATE TABLE IF NOT EXISTS artifacts (
    name TEXT NOT NULL, version INTEGER NOT NULL, sha256 TEXT NOT NULL, path TEXT NOT NULL, created REAL,
    note TEXT, PRIMARY KEY (name, version));
CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL, job TEXT, event TEXT, note TEXT);
"""


def worker_pid(worker: str | None) -> int:
    """The process id a claim recorded ('<pid>/<name>' or '<pid>'), or 0 when there is none."""
    head = (worker or "").split("/", 1)[0]
    return int(head) if head.isdigit() else 0


def alive(pid: int) -> bool:
    """Is that process still running? No signal is sent: on Windows os.kill would end the process."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(k32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class Halted(RuntimeError):
    """The STOP file exists, so no new job was started."""


class Conductor:
    def __init__(self, path: Path = config.RUNS / "conductor.sqlite", artifacts: Path | None = None,
                 max_attempts: int = 2, stop_file: Path | None = None):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.max_attempts = path, max_attempts
        self.artifact_dir = artifacts or path.parent / "artifacts"
        self.stop_file = stop_file or config.STOP_FILE
        self._lock = threading.RLock()  # every use of the shared connection, reads included, goes through it
        self.db = sqlite3.connect(str(path), check_same_thread=False, timeout=60, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.recovered = self._recover()

    # ---- the record
    def _event(self, job: str | None, event: str, note: str = "") -> None:
        self.db.execute("INSERT INTO events (t, job, event, note) VALUES (?, ?, ?, ?)", (time.time(), job, event, note))

    def _recover(self) -> int:
        """Jobs whose process has ended go back to pending; returns how many. A worker names its process as
        '<pid>/<name>'; a job without a process id (written before D28) counts as ended."""
        with self._lock:
            rows = self.db.execute("SELECT id, worker FROM jobs WHERE state = 'running'").fetchall()
            ids = [j for j, worker in rows if not alive(worker_pid(worker))]
            for j in ids:
                self.db.execute("UPDATE jobs SET state = 'pending', worker = NULL WHERE id = ?", (j,))
                self._event(j, "recovered", "left running by a process that ended")
        return len(ids)

    # ---- jobs
    def add(self, job_id: str, stage: str, payload: dict, needs: list[str] | None = None) -> bool:
        """Plan one job; adding the same id again changes nothing. True when the job is new."""
        with self._lock:
            cur = self.db.execute(
                "INSERT OR IGNORE INTO jobs (id, stage, payload, needs, state, created) VALUES (?, ?, ?, ?, 'pending', ?)",
                (job_id, stage, json.dumps(payload, sort_keys=True), json.dumps(needs or []), time.time()))
            if cur.rowcount:
                self._event(job_id, "added", stage)
            return bool(cur.rowcount)

    def ready(self, stage: str | None = None, limit: int = 1000) -> list[str]:
        """Pending jobs whose every prerequisite is done, oldest first."""
        q = "SELECT id, needs FROM jobs WHERE state = 'pending'" + (" AND stage = ?" if stage else "") + " ORDER BY created, id"
        with self._lock:
            rows = self.db.execute(q, (stage,) if stage else ()).fetchall()
            done = {r[0] for r in self.db.execute("SELECT id FROM jobs WHERE state = 'done'").fetchall()}
        return [j for j, needs in rows if set(json.loads(needs)) <= done][:limit]

    def claim(self, job_id: str, worker: str = "") -> bool:
        """Mark a pending job running; False when another worker took it first."""
        with self._lock:
            cur = self.db.execute("UPDATE jobs SET state = 'running', worker = ?, started = ?, attempts = attempts + 1 "
                                  "WHERE id = ? AND state = 'pending'", (f"{os.getpid()}/{worker}" if worker else str(os.getpid()), time.time(), job_id))
            if cur.rowcount:
                self._event(job_id, "started", worker)
            return bool(cur.rowcount)

    def finish(self, job_id: str, result) -> None:
        with self._lock:
            self.db.execute("UPDATE jobs SET state = 'done', result = ?, error = NULL, ended = ? WHERE id = ?",
                            (json.dumps(result, sort_keys=True), time.time(), job_id))
            self._event(job_id, "done")

    def fail(self, job_id: str, error: str) -> str:
        """Back to pending while attempts remain, then failed (kept with its error). Returns the new state."""
        with self._lock:
            attempts = self.db.execute("SELECT attempts FROM jobs WHERE id = ?", (job_id,)).fetchone()[0]
            state = "pending" if attempts < self.max_attempts else "failed"
            self.db.execute("UPDATE jobs SET state = ?, error = ?, ended = ? WHERE id = ?",
                            (state, error[-2000:], time.time(), job_id))
            self._event(job_id, "failed" if state == "failed" else "retry", error[-300:])
            return state

    def reset(self, job_id: str, reason: str) -> None:
        """A finished or failed job back to pending, with the reason in the record (a result made by a bug since
        fixed). Its old result stays in the events, never silently replaced."""
        with self._lock:
            row = self.db.execute("SELECT state, result FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            if row[0] == "running":
                raise RuntimeError(f"{job_id} is running; stop its process first")
            self.db.execute("UPDATE jobs SET state = 'pending', result = NULL, error = NULL, attempts = 0, "
                            "worker = NULL WHERE id = ?", (job_id,))
            self._event(job_id, "reset", f"{reason} | old result: {(row[1] or '')[:1500]}")

    def job(self, job_id: str) -> dict:
        with self._lock:
            cur = self.db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
            row = cur.fetchone()
            cols = [d[0] for d in cur.description]
        if row is None:
            raise KeyError(job_id)
        rec = dict(zip(cols, row))
        rec["payload"], rec["needs"] = json.loads(rec["payload"]), json.loads(rec["needs"])
        rec["result"] = json.loads(rec["result"]) if rec["result"] is not None else None
        return rec

    def status(self) -> dict[str, dict[str, int]]:
        """Job counts by stage and state."""
        out: dict[str, dict[str, int]] = {}
        with self._lock:
            rows = self.db.execute("SELECT stage, state, COUNT(*) FROM jobs GROUP BY stage, state").fetchall()
        for stage, state, n in rows:
            out.setdefault(stage, {s: 0 for s in STATES})[state] = n
        return out

    def run(self, stage: str, work: Callable[[dict], object], worker: str = "") -> dict[str, int]:
        """Run every ready job of `stage`, one at a time, until none is left. Returns this call's counts."""
        counts = {"done": 0, "retry": 0, "failed": 0}
        while True:
            if self.stop_file.exists():
                raise Halted(f"{self.stop_file.name} exists; {counts['done']} jobs finished before it")
            todo = self.ready(stage, limit=1)
            if not todo:
                return counts
            j = todo[0]
            if not self.claim(j, worker):
                continue
            try:
                result = work(self.job(j)["payload"])
            except Exception as exc:  # noqa: BLE001  any failure is recorded on the job, never lost
                state = self.fail(j, f"{type(exc).__name__}: {exc}")
                counts["failed" if state == "failed" else "retry"] += 1
                continue
            self.finish(j, result)
            counts["done"] += 1

    def run_parallel(self, stage: str, work: Callable[[dict], object], workers: int = 8) -> dict[str, int]:
        """`run` in several threads at once, each claiming its own jobs: for stages whose jobs are API requests.
        A STOP file halts every thread before its next job; the first Halted is raised once all have stopped."""
        if workers <= 1:
            return self.run(stage, work)
        from concurrent.futures import ThreadPoolExecutor

        totals = {"done": 0, "retry": 0, "failed": 0}
        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(self.run, stage, work, f"w{i}") for i in range(workers)]
        halted = None
        for f in futs:
            try:
                for k, v in f.result().items():
                    totals[k] += v
            except Halted as exc:
                halted = halted or exc
        if halted:
            raise halted
        return totals

    # ---- versioned artifacts
    def put_artifact(self, name: str, obj, note: str = "") -> int:
        """Store a new version of a named output (JSON) with its sha256; returns the version number."""
        blob = json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False).encode("utf-8")
        digest = hashlib.sha256(blob).hexdigest()
        with self._lock:
            last = self.db.execute("SELECT version, sha256 FROM artifacts WHERE name = ? ORDER BY version DESC LIMIT 1",
                                   (name,)).fetchone()
            if last and last[1] == digest:
                return last[0]  # the same content is the same version
            version = (last[0] + 1) if last else 1
            path = self.artifact_dir / name / f"v{version}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
            self.db.execute("INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?)",
                            (name, version, digest, path.relative_to(self.artifact_dir).as_posix(), time.time(), note))
            self._event(None, "artifact", f"{name} v{version} {digest[:12]}")
            return version

    def artifact(self, name: str, version: int | None = None) -> tuple[int, object]:
        """(version, content) of a named output: the latest unless a version is given. The hash is checked."""
        q = "SELECT version, sha256, path FROM artifacts WHERE name = ?"
        with self._lock:
            row = self.db.execute(q + (" AND version = ?" if version else " ORDER BY version DESC LIMIT 1"),
                                  (name, version) if version else (name,)).fetchone()
        if row is None:
            raise KeyError(f"{name} v{version or 'latest'}")
        blob = (self.artifact_dir / row[2]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != row[1]:
            raise RuntimeError(f"{name} v{row[0]} changed on disk since it was stored")
        return row[0], json.loads(blob)
