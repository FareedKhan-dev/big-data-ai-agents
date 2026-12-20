"""vm/production.py: session C on the VM (the plan's session C; D29, D33). Each step skips what it already finished.

    python vm/production.py kindclf   fastText again, on the training kinds plus the hard documents' (loop 3's Reader A
                                      labels); kept when it scores no worse than session B's on the first development
                                      half (session B's model is sent up for that comparison)
    python vm/production.py topup     the picked tagger trained one more epoch on its training windows plus the hard
                                      documents' (vm/train_tagger.py topup); kept when its choices-half score holds
    python vm/production.py reader    session B's text reader merged again from its adapter (no top-up for it, D33)
    python vm/production.py devpass   the 1,500 development documents tagged once, then the plain-code part under
                                      version 1's programs and under version 2's, each timed
    python vm/production.py fit       each version's records, calibration and thresholds, its fit with the text
                                      reader's development answers (session B's) and its routing gains
    python vm/production.py gate      the release gate (below): which version the pass runs
    python vm/production.py pass      the single pass over all 579 files (refinery/passrun.py): the 200M tier on every
                                      row, the full pipeline on the 10M's shards and the 500 outside, the text reader
                                      on the card's free turns; then, with the card to itself, the reader's next 0.6
                                      hour by the rule and every gold and spare-pool document
    python vm/production.py pages     the page reader on damaged scans the pass found, loop 3's priorities first

The release gate (the plan): version 2 replaces version 1 only when, on the development documents, it ends with more
core values accepted and right, keeps its accepted core values at least GATE_PRECISION right on the half that did not
set the thresholds (the choices half), and keeps at least GATE_SPEED of version 1's speed. When neither version accepts a
core value, the core values whose best value is right decide instead, and accepting nothing breaks no promise (D46).
Both versions run with this session's classifier and tagger and are fitted on this session's development pass, so the
gate compares programs.

The card during the pass (D29): tag batches go first; the text reader's server runs beside the tagger at a fixed
share of memory and is sent a batch only while no shard waits for the tagger. Hard documents join the reader's queue
as their shards finish, when their expected gain per cost clears the cut that the trial's hard documents give for the
reader's whole 1.2 hours (0.6 during the pass, 0.6 after it), so the queue that is left when the tier is done holds
the best hard documents the pass saw, and the 10M is never read twice.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import gc
import heapq
import json
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from refinery import calibrate, config, data, labelling, lake, passplan, passrun, route  # noqa: E402
from refinery.matching import CORE_FIELDS  # noqa: E402

HOME = config.RUNS / "home"
LABELS = HOME / "labels"
OUT = config.RUNS / "production"
PASS = config.RUNS / "pass"
LAKE_C = config.RUNS / "lake" / "c"  # the 10M's lake and the 500 outside shards'
LAKE_CR = config.RUNS / "lake" / "c_reader"  # documents the text reader read, voted again (an overlay on LAKE_C)
VERSIONS = ("v1", "v2")
GATE_PRECISION, GATE_SPEED = 0.90, 0.80
READ_SECONDS_PASS = 0.6 * 3600  # the text reader's fixed time during the pass (the plan)
READ_SECONDS_AFTER = 0.6 * 3600  # the next 0.6 hour, by the rule, once the tier is done
READER_FRAC = 0.55  # the reader server's share of the card's memory beside the tagger
READER_BATCH = 16  # documents a reader turn sends (D43: a short turn keeps the next shard's tagging waiting less)
MAX_WAITING = 12_000  # hard documents held for the reader at once; past it the worst half is dropped
PAGE_CANDIDATES = 2_000  # damaged scans kept for the page reader (it reads at most PAGE_DOCS)
PAGE_DOCS, OCR_LOW = 300, 1.5  # the plan's 300 original PDFs; a first OCR score under OCR_LOW is damaged
TIER_WORKERS = max(1, (os.cpu_count() or 8) - 9)  # the 200M tier (D18: about 65 of the pass's vCPU-hours)
PIPE_WORKERS = 7  # the 10M's plain-code part (D18: about 35 vCPU-hours over the pass)
FILES_OPEN, IN_FLIGHT = 6, 64  # D18: about 0.12 GB a second from 6 files, whatever the connections
FULL_IN_FLIGHT = 6  # D41: shards of the 10M in the worker pool at once (D55: 4, D58: 6, so the card never waits on it)
PREP_AHEAD = 2  # D55: shards whose kinds and windows are ready while the card tags the one before
# D55: the costs session C's pass measured with its pools at work (CPU milliseconds a document): the tier 1.03, and
# 0.27 s of fetch a row group against 1.03 s of CPU, so a tier worker waits on the network about a fifth of the
# time; the 10M's plain-code part 17.4; its window picking 2.7. tiercost's one-process costs (0.62, 8.45, 1.85) gave
# the plain-code part too few workers.
PASS_COSTS = {"tier": 1.03, "full": 17.4, "window": 2.7}
TIER_IO = 1.8  # tier workers per vCPU of tier work (D55, D56): each waits on its fetch most of the time once the
#                network is the limit, and more fetches at once read faster up to it (D18)
NET_BYTES_S = 0.095e9  # D56: what the pass reads a second at the network's limit (0.088 measured with 15 tier
#                        workers); `PASS / "tier_share.json"` can change it, or fix the share, while the pass runs
TIER_SHARE_MIN = 0.5  # D56: the tier reads at least half of each file's row groups outside the full shards
SWITCH_S = 0.001  # D56: the interpreter's switch interval in the pass's process, so the card's thread waits less for it
WINDOW_MIN = 5  # D55, D58: the windows, kinds and tokens run ahead of the card; enough workers to end before it
PIPE_MIN = 13  # D58: the plain-code part's workers, for 0.58 shards a second at the 19.4 s a shard run 4 measured
PROGRAM_CAP = (10_000, 3_500)  # D43: the 10M's programs read a long text's first 10,000 characters, then its last 3,500
RESERVE = 3  # vCPUs left for the pass's own process (reading, the card, the reader stage) and the reader's server
COST_SAMPLE = 800  # building documents the tiercost step times the 10M's plain-code part on, one process
PASS_TAIL_S = 2_700  # the pass opens no new file in the last 45 minutes before the deadline (D43): the exam reads,
#                      the reader's drain, the revote, the page reader and the last copy need them
DRAIN_TAIL_S = 1_500  # the reader's after-pass turns end 25 minutes before the deadline (the revote, pages, copy)
PAGES_TAIL_S = 600  # the page reader fetches no PDF in the last 10 minutes before the deadline
BACKLOG = 4  # full shards waiting for the card before the pass's reading waits


def _need_vm() -> None:
    if not config.on_vm():
        raise config.TooBigForThisPC("session C runs on the VM only (D5)")


def _trial():
    import trial
    return trial


def _readers():
    import readers
    return readers


def art(name: str):
    return json.loads((LABELS / f"{name}.json").read_text("utf-8"))


def _pid(_=None) -> int:
    """A worker's process id: mapped over a pool to start every worker before a clock starts (D54: os.getpid takes
    no argument, so mapping it over a range failed)."""
    return os.getpid()


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def _read(path: Path):
    return json.loads(Path(path).read_text("utf-8"))


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x.strip()]


# ---- the release gate (pure: tested on this PC)
def gate_numbers(outcomes: list[dict], choices: set[str]) -> dict:
    """From calibrate.outcomes on the development documents: core values accepted and right over the whole set, the
    accepted values' precision on the choices half (the half that did not set the thresholds), and the core values
    whose best value is right whatever their status (D46)."""
    core = [o for o in outcomes if o["field"] in CORE_FIELDS]
    acc_ch = [o for o in core if o["key"] in choices and o["status"] == "accepted"]
    right_ch = sum(1 for o in acc_ch if o["right"])
    return {"accepted_right": sum(1 for o in core if o["right"]),
            "accepted": sum(1 for o in core if o["status"] == "accepted"),
            "choices_accepted": len(acc_ch), "choices_right": right_ch,
            "choices_precision": round(right_ch / len(acc_ch), 4) if acc_ch else None,
            "best_right": sum(1 for o in core if o.get("best"))}


def gate_decision(v1: dict, v2: dict, v1_seconds_per_doc: float, v2_seconds_per_doc: float) -> dict:
    """The plan's three conditions; version 2 is used only when all three hold. When neither version ends a core
    value accepted and right, 'wins' compares the core values whose best value is right instead, and a version that
    accepts nothing keeps the precision promise by accepting nothing (D46, the gate's form of D45)."""
    measure = "accepted" if v1["accepted_right"] or v2["accepted_right"] else "best"
    if measure == "accepted":
        wins = v2["accepted_right"] > v1["accepted_right"]
    else:
        wins = v2.get("best_right", 0) > v1.get("best_right", 0)
    precise = v2.get("accepted", 1) == 0 or (v2["choices_precision"] is not None
                                             and v2["choices_precision"] >= GATE_PRECISION)
    speed = v1_seconds_per_doc / max(v2_seconds_per_doc, 1e-9)
    fast = speed >= GATE_SPEED
    return {"use": "v2" if wins and precise and fast else "v1", "measure": measure, "wins": wins,
            "precise": precise, "fast": fast, "speed_ratio": round(speed, 3), "v1": v1, "v2": v2}


# ---- the hard documents of a shard (pure: tested on this PC)
def _rows(t, cols: list[str]) -> list[dict]:
    """A lake table's rows, given as rows or as an Arrow table (D41: the worker pool hands back Arrow)."""
    if t is None:
        return []
    return t.select(cols).to_pylist() if hasattr(t, "select") else t


def hard_of(tables: dict, table: dict) -> list[tuple[str, float, float]]:
    """(key, expected gain, cost) for every document of a shard's lake rows with a core field not settled."""
    chars = {d["key"]: d["chars"] for d in _rows(tables.get("documents"), ["key", "chars"])}
    fields: dict[str, dict[str, tuple[str, float | None]]] = {}
    for r in _rows(tables.get("fields"), ["key", "field", "status", "prob"]):
        if r["field"] in CORE_FIELDS:
            fields.setdefault(r["key"], {})[r["field"]] = (r["status"], r.get("prob"))
    out = []
    for k, fs in fields.items():
        if any(st not in lake.SETTLED for st, _ in fs.values()) and k in chars:
            out.append((k, route.doc_gain(table, fs), route.cost(chars[k])))
    return out


def damaged(row: dict) -> bool:
    """A scan whose original PDF the page reader may read: OCR'd, not cut off, its first page scored low."""
    scores = row.get("ocr_quality_scores") or []
    return (row.get("extractor") == "rolmOCR" and not row.get("is_truncated") and bool(scores)
            and scores[0] < OCR_LOW and row.get("file_path") is not None and row.get("offset") is not None)


def pass_cut(trial_hard: list[dict], table: dict, seconds_per_unit: float, budget_s: float, scale: float) -> float:
    """The gain-per-cost cut for the pass (passplan.cut_for): the trial's hard documents under this session's gains
    table, their costs scaled to the pass, against the reader's whole budget in cost units."""
    rc = []
    for d in trial_hard:
        g = route.doc_gain(table, d["fields"])
        c = route.cost(d["chars"])
        if g > 0 and c > 0:
            rc.append((g / c, c))
    return passplan.cut_for(rc, budget_s / seconds_per_unit, scale)


class ReaderQueue:
    """Hard documents waiting for the text reader: passplan.HardQueue for the order, the cut and the budget, plus
    each waiting document's job (its text and the sources the revote needs), at most `max_waiting` at once."""

    def __init__(self, cut: float, budget: float, max_waiting: int = MAX_WAITING):
        self.q = passplan.HardQueue(cut, budget)
        self.jobs: dict[str, dict] = {}
        self.max_waiting, self.dropped = max_waiting, 0
        self.exams: collections.deque = collections.deque()
        self.lock = threading.Lock()

    def push(self, key: str, gain: float, cost: float, job: dict) -> bool:
        with self.lock:
            if not self.q.push(key, gain, cost):
                return False
            self.jobs[key] = job
            if len(self.jobs) > self.max_waiting:  # keep the best half: the reader could not reach the rest
                keep = heapq.nsmallest(self.max_waiting // 2, self.q.heap)
                kept = {k for _, k, _ in keep}
                for k in [k for k in self.jobs if k not in kept]:
                    del self.jobs[k]
                    self.dropped += 1
                self.q.heap = keep
                heapq.heapify(self.q.heap)
            return True

    def take(self, n: int) -> list[dict]:
        with self.lock:
            out = []
            while len(out) < n:
                got = self.q.take()
                if got is None:
                    break
                out.append(self.jobs.pop(got[0]))
            return out

    def widen(self, budget: float) -> None:
        """More budget (the next 0.6 hour after the pass)."""
        with self.lock:
            self.q.budget += budget

    def push_exam(self, job: dict) -> None:
        """A gold or spare-pool document for the exam reads (D43): read ahead of the hard documents and outside their
        budget, during the pass when the card is free, so a pass stopped by its deadline still has them."""
        with self.lock:
            self.exams.append(job)

    def take_exams(self, n: int) -> list[dict]:
        with self.lock:
            return [self.exams.popleft() for _ in range(min(n, len(self.exams)))]

    def __len__(self) -> int:
        return len(self.jobs) + len(self.exams)


# ---- the full pipeline during the pass (its card and pool parts run on the VM; the bookkeeping is tested here)
class FullStage:
    """The 10M's shards and the 500 outside it, from the pass: kinds and tags on the card, the plain-code part in its
    own process pool, the lake. On the way it offers hard documents to the reader's queue, keeps every gold and
    spare-pool document's job for the exam reads, and keeps damaged scans for the page reader."""

    def __init__(self, models, pool, keep_every: int, card: threading.Lock, rq: ReaderQueue | None, gains: dict,
                 exam_read: set[str], run_docs, lake_root: Path = LAKE_C, out: Path = OUT, wpool=None,
                 in_flight: int = FULL_IN_FLIGHT, prep_ahead: int = PREP_AHEAD, kind_in_pool: bool = False):
        self.models, self.pool, self.keep_every, self.card, self.rq, self.gains = models, pool, keep_every, card, rq, \
            gains
        self.wpool, self.in_flight = wpool, in_flight
        self.prep_kw = {"kind_in_pool": True} if kind_in_pool else {}  # D56: the kinds made in the window pool
        self.exam_read, self.run_docs, self.lake_root, self.out = exam_read, run_docs, Path(lake_root), Path(out)
        self.exam_jobs: dict[str, dict] = {}
        self.page_cands: list[tuple[float, str, dict]] = []  # a heap of the PAGE_CANDIDATES best (gain, key, row)
        self.q: queue.Queue = queue.Queue(maxsize=BACKLOG)
        self.ready: queue.Queue = queue.Queue(maxsize=prep_ahead)  # D55: shards with their kinds and windows
        self.busy = threading.Event()
        self.preparing = threading.Event()
        self.stats = {"shards": 0, "documents": 0, "failures": 0, "hard": 0, "offered": 0, "tag_s": 0.0,
                      "prep_s": 0.0, "cpu_s": 0.0}
        self.error: BaseException | None = None
        self.cpu = ThreadPoolExecutor(in_flight)  # D41: the pool's part of several shards at once
        # D55: one thread prepares the next shard (kinds, windows) while the other tags this one on the card; before,
        # the card's thread waited on the window picking for about half its time
        self.prep_thread = threading.Thread(target=self._prep_loop, daemon=True)
        self.prep_thread.start()
        # D58: a third thread does each shard's bookkeeping, in shard order, once its pool part is done, so the card's
        # thread only tags; at most in_flight shards wait for it, which holds the card's thread back when the pool is full
        self.done_q: queue.Queue = queue.Queue(maxsize=in_flight)
        self.book_thread = threading.Thread(target=self._book_loop, daemon=True)
        self.book_thread.start()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _offer(self, q: queue.Queue, item) -> bool:
        """A put that gives up once the stage has stopped (its error set), so no thread waits on a dead one."""
        while True:
            try:
                q.put(item, timeout=1.0)
                return True
            except queue.Full:
                if self.error is not None:
                    return False

    def submit(self, shard: str, rows: list[dict], exam: bool) -> None:
        # waits while BACKLOG shards wait: the pass's reading slows to match
        if self.error is not None or not self._offer(self.q, (shard, rows, exam)):
            raise RuntimeError("the full pipeline stopped") from self.error

    def idle(self) -> bool:
        return self.q.empty() and self.ready.empty() and not self.preparing.is_set() and not self.busy.is_set()

    def _prep_loop(self) -> None:
        """D55: each shard's kinds and windows (models.prep, the windows in the window pool), in shard order."""
        try:
            while self.error is None and (item := self.q.get()) is not None:
                self.preparing.set()
                shard, rows, exam = item
                t0 = time.time()
                prepped = self.models.prep(rows, self.wpool, **self.prep_kw)
                self.stats["prep_s"] += time.time() - t0
                self._offer(self.ready, (shard, rows, exam, prepped))
                self.preparing.clear()
        except BaseException as exc:  # noqa: BLE001  the pass stops at its next submit
            self.error = exc
        finally:
            self.preparing.clear()
            self._offer(self.ready, None)

    @staticmethod
    def reader_job(j: dict) -> dict:
        return {"key": j["key"], "text": j["text"], "page_ends": j["page_ends"], "date": j["date"],
                "extractor": j["extractor"], "is_truncated": j["truncated"], "kind": (j["kind_pred"] or [None])[0],
                "kind_pred": j["kind_pred"], "spans": j["spans"], "tag_kind": j["tag_kind"]}

    def _docs(self, jobs: list[dict]):
        """The worker pool's part of one shard; several shards run at once (D41)."""
        t0 = time.time()
        tables, votes = self.run_docs(self.pool, jobs)
        return tables, votes, time.time() - t0

    def _cpu(self, shard: str, rows: list[dict], jobs: list[dict], done=None):
        """One shard's bookkeeping after its pool part (run here if not given): votes, lake, the reader's queue, the
        exam reads and the page candidates. Called by one thread, in shard order."""
        t0 = time.time()
        tables, votes, pool_s = done if done is not None else self._docs(jobs)
        if votes:
            p = self.out / "votes" / f"{shard.replace('/', '_')}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("\n".join(json.dumps(v, ensure_ascii=False, default=str) for v in votes) + "\n",
                         encoding="utf-8")
        lake.write_shard(self.lake_root, shard, tables)
        by_key = {j["key"]: j for j in jobs}
        hard = hard_of(tables, self.gains)
        offered = 0
        for k, g, c in hard:
            if self.rq is not None:
                offered += self.rq.push(k, g, c, self.reader_job(by_key[k]))
        gain = {k: g for k, g, _ in hard}
        for r in rows:
            if r["key"] in self.exam_read:
                self.exam_jobs[r["key"]] = self.reader_job(by_key[r["key"]])
                if self.rq is not None:
                    self.rq.push_exam(self.exam_jobs[r["key"]])
            if r["key"] in gain and damaged(r):
                item = (gain[r["key"]], r["key"], {c: r.get(c) for c in ("key", "file_path", "offset", "date")}
                        | {"kind": (by_key[r["key"]]["kind_pred"] or [None])[0]})
                if len(self.page_cands) < PAGE_CANDIDATES:
                    heapq.heappush(self.page_cands, item)
                elif item[0] > self.page_cands[0][0]:
                    heapq.heapreplace(self.page_cands, item)
        return len(jobs), len(tables["failures"]), len(hard), offered, pool_s + time.time() - t0

    def _loop(self) -> None:
        """The card's thread: each prepared shard tagged, its pool part started, its bookkeeping handed on (D58)."""
        try:
            while self.error is None and (item := self.ready.get()) is not None:
                self.busy.set()
                shard, rows, exam, prepped = item
                t0 = time.time()
                with self.card:
                    jobs, _ = self.models.jobs(rows, keep_every=None if exam else self.keep_every, keep_all=exam,
                                               wpool=self.wpool, raw=True, prepped=prepped)
                self.stats["tag_s"] += time.time() - t0
                self.busy.clear()  # D43: the card is free while the pool works; a waiting shard still goes first
                # the pool runs up to in_flight shards while the card tags the next one (D41)
                self._offer(self.done_q, (shard, rows, jobs, self.cpu.submit(self._docs, jobs)))
        except BaseException as exc:  # noqa: BLE001  the pass stops at its next submit
            self.error = exc
        finally:
            self.busy.clear()
            self._offer(self.done_q, None)

    def _book_loop(self) -> None:
        """D58: each shard's bookkeeping (votes, lake, the reader's queue, the exam jobs, the page candidates), in shard
        order, once its pool part is done."""
        try:
            while (item := self.done_q.get()) is not None:
                sh, rw, jb, fut = item
                self._count(self._cpu(sh, rw, jb, fut.result()))
        except BaseException as exc:  # noqa: BLE001  the pass stops at its next submit
            self.error = exc

    def _count(self, r) -> None:
        n, failures, hard, offered, secs = r
        self.stats["shards"] += 1
        self.stats["documents"] += n
        self.stats["failures"] += failures
        self.stats["hard"] += hard
        self.stats["offered"] += offered
        self.stats["cpu_s"] += secs

    def close(self) -> None:
        self._offer(self.q, None)
        self.prep_thread.join()
        self.thread.join()
        self.book_thread.join()
        self.cpu.shutdown()
        if self.error is not None:
            raise RuntimeError("the full pipeline stopped") from self.error

    def add_exam_jobs(self, rows: list[dict], batch: int = 1_000) -> int:
        """D55: the exam documents of shards that an earlier run of a restarted pass finished. The restarted pass skips
        those shards, so their reader jobs are made here from the kept rows (runs/pass/exam_texts): kinds, windows and
        tags on the card again, a batch at a time. The reader reads a job's text, pages and kind, the same as the
        first run's. Returns how many were made."""
        missing = [r for r in rows if r["key"] in self.exam_read and r["key"] not in self.exam_jobs]
        for i in range(0, len(missing), batch):
            with self.card:
                jobs, _ = self.models.jobs(missing[i:i + batch], keep_all=True)
            for j in jobs:
                self.exam_jobs[j["key"]] = self.reader_job(j)
                if self.rq is not None:  # D72: a rebuilt job waits in the exam lane, as a job made during the pass
                    self.rq.push_exam(self.exam_jobs[j["key"]])
        return len(missing)


class ReaderStage:
    """The text reader on the card's free turns: a batch only while the full stage is idle, holding the card for the
    batch, until its card-seconds budget is spent (`widen` adds the after-pass hour's share)."""

    def __init__(self, rq: ReaderQueue, full: FullStage | None, card: threading.Lock, ask,
                 budget_s: float = READ_SECONDS_PASS, batch: int = READER_BATCH, clock=time.perf_counter,
                 sleep=time.sleep, wall=time.time):
        self.rq, self.full, self.card, self.ask, self.budget_s = rq, full, card, ask, budget_s
        self.batch, self.clock, self.sleep, self.wall = batch, clock, sleep, wall
        self.spent, self.answers = 0.0, {}
        self.exam_spent, self.exam_answers = 0.0, {}
        self.stop = threading.Event()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def turn(self) -> bool:
        """One reader turn when the card is free; False when there was nothing to do. The exam reads go first and
        do not count against the hard documents' budget (D43)."""
        if (self.full is not None and not self.full.idle()) or not len(self.rq):
            return False
        docs = self.rq.take_exams(self.batch)
        exam = bool(docs)
        if not exam:
            if self.spent >= self.budget_s:
                return False
            docs = self.rq.take(self.batch)
        if not docs:
            return False
        with self.card:
            t0 = self.clock()
            answers = self.ask(docs)
            secs = self.clock() - t0
        if exam:
            self.exam_spent += secs
            for d in docs:
                self.exam_answers[d["key"]] = answers.get(d["key"]) or {}
            return True
        self.spent += secs
        for d in docs:
            self.answers[d["key"]] = {"doc": d, "answer": (answers.get(d["key"]) or {}).get("answer")}
        return True

    def _loop(self) -> None:
        try:
            while not self.stop.is_set():
                if not self.turn():
                    self.sleep(0.2)
        except BaseException as exc:  # noqa: BLE001  the reader stops; the pass goes on without it
            self.error = exc

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.stop.set()
        self.thread.join()

    def drain(self, extra_s: float, until: float | None = None) -> None:
        """After the pass (the card is the reader's alone): the exam reads left, then the next `extra_s` seconds by
        the rule; no turn starts after `until` (the clock's time, D43)."""
        self.full = None
        self.budget_s = self.spent + extra_s
        while (until is None or self.wall() < until) and self.turn():
            pass


# ---- steps before the pass
def step_kindclf() -> dict:
    """fastText on the training kinds plus the hard documents' (Reader A, loop 3), against session B's model."""
    _need_vm()
    import fasttext

    from refinery import kindclf

    tr = _trial()
    mapping = art("kinds_final")["mapping"]
    train_rows, dev_rows = art("core_training"), art("core_development")
    choose_keys, _ = labelling.dev_halves([r["key"] for r in dev_rows])
    texts = {k: r["text"] for k, r in tr.building().items()}
    htexts = {r["key"]: r["text"] for r in pq.read_table(HOME / "hard" / "hard.parquet", columns=["key", "text"])
              .to_pylist()}
    rows = [(mapping.get(r["kind"], r["kind"]), texts[r["key"]]) for r in train_rows if r.get("kind")]
    hard = [(mapping.get(r["kind"], r["kind"]), htexts[r["key"]]) for r in art("hard_labels")["core"]
            if r.get("kind") and r["key"] in htexts]
    OUT.mkdir(parents=True, exist_ok=True)
    counts = kindclf.write_train_file(OUT / "kind_train.txt", rows + hard)
    model = kindclf.train(OUT / "kind_train.txt")
    model.save_model(str(OUT / "kind.bin"))
    choose = [r for r in dev_rows if r["key"] in set(choose_keys) and r.get("kind")]
    gold = [mapping.get(r["kind"], r["kind"]) for r in choose]
    heads = [texts[r["key"]] for r in choose]
    new = kindclf.score(gold, kindclf.predict(model, heads))
    # session B's model stays on its VM (512 MB): its accuracy on the same choices half is in its report
    old_path = HOME / "trial" / "kind.bin"
    old = kindclf.score(gold, kindclf.predict(fasttext.load_model(str(old_path)), heads)) if old_path.exists() \
        else _read(HOME / "trial" / "kindclf.json")
    keep_new = new["accuracy"] >= old["accuracy"] or not old_path.exists()
    report = {"train_counts": counts, "hard_rows": len(hard), "new": new,
              "session_b": {k: old[k] for k in ("accuracy", "macro_f1") if k in old},
              "use": "new" if keep_new else "session_b",
              "note": None if old_path.exists() or new["accuracy"] >= old["accuracy"] else
              "session B's model scored higher but is not here: the new one is used, and the report says so"}
    _write(OUT / "kindclf.json", report)
    return report


def kind_path() -> Path:
    return OUT / "kind.bin" if _read(OUT / "kindclf.json")["use"] == "new" else HOME / "trial" / "kind.bin"


def step_topup() -> dict:
    _need_vm()
    import train_tagger as tt

    pick = _read(HOME / "tagger" / "pick.json")["pick"]
    pick_dir = HOME / "tagger" / pick.split("/")[-1]
    tt.prepare()  # the training and choices windows again (the same line weights: topup checks)
    extra = tt.hard_examples(art("hard_labels")["core"], _read(pick_dir / "report.json")["weights"])
    rep = tt.topup(pick_dir, extra)
    out = {k: rep[k] for k in ("use", "dir", "extra", "choose", "before", "speed")}
    _write(OUT / "topup.json", out)
    return out


def tagger_dir() -> Path:
    return Path(_read(OUT / "topup.json")["dir"])


def step_reader() -> dict:
    """Session B's text reader again: Qwen3.5-0.8B's text model exported and session B's adapter merged into it
    (its merged weights stayed on session B's VM). No top-up for the reader (D33: the card's minutes go to the pass)."""
    _need_vm()
    rd = _readers()
    adapter = HOME / "reader" / "train" / "main" / "final"
    if not adapter.exists():
        raise FileNotFoundError("session B's reader adapter was not sent up")
    t0 = time.time()
    rd._run([rd.TRAIN_PY, "vm/export.py", "base", "--source", rd.TEXT_READER, "--out", str(rd.BASE)])
    rd._run([rd.TRAIN_PY, "vm/export.py", "merge", "--base", str(rd.BASE), "--adapter", str(adapter), "--out",
             str(rd.MERGED)])
    rep = {"minutes": round((time.time() - t0) / 60, 1), "merged": str(rd.MERGED)}
    _write(OUT / "reader.json", rep)
    return rep


def programs_file(version: str) -> Path:
    p = OUT / f"programs_{version}.json"
    if not p.exists():
        _write(p, art("programs") if version == "v1" else art("programs_v2")["programs"])
    return p


def step_devpass() -> dict:
    """The development documents tagged once (this session's classifier and tagger), then the plain-code part
    under each version's programs, every candidate kept; the pool's seconds are each version's speed."""
    _need_vm()
    tr = _trial()
    dev = tr.building([r["key"] for r in art("core_development")])
    rows = [dev[k] for k in sorted(dev)]
    models = tr.Models(kind_path=kind_path(), tagger_dir=tagger_dir())
    jobs, timing = models.jobs(rows, keep_all=True)
    report = {"documents": len(rows), "tagging": {k: round(v, 2) if isinstance(v, float) else v
                                                  for k, v in timing.items()}}
    for v in VERSIONS:
        with ProcessPoolExecutor(tr.CPU_WORKERS, initializer=tr._init,
                                 initargs=(v, None, str(programs_file(v)), PROGRAM_CAP)) as pool:
            list(pool.map(_pid, range(tr.CPU_WORKERS)))  # started before the clock
            t0 = time.time()
            tables, votes = tr.run_docs(pool, jobs)
            secs = time.time() - t0
        with open(OUT / f"dev_votes_{v}.jsonl", "w", encoding="utf-8") as fh:
            for x in votes:
                fh.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
        report[v] = {"seconds": round(secs, 2), "failures": len(tables["failures"])}
    _write(OUT / "devpass.json", report)
    return report


def step_fit() -> dict:
    """Each version fitted on its development votes, then refitted with the reader's development answers."""
    _need_vm()
    tr, rd = _trial(), _readers()
    labels = {r["key"]: r for r in art("core_development")}
    choose_keys, second_keys = labelling.dev_halves(list(labels))
    truth = art("truth")
    schemas = {s["kind"]: s for s in art("schemas")}
    answers = {a["key"]: a for a in _jsonl(HOME / "reader" / "dev_answers.jsonl")}
    texts = tr.building(list(labels))
    out = {}
    for v in VERSIONS:
        votes = _jsonl(OUT / f"dev_votes_{v}.jsonl")
        kind_p = {x["key"]: x["kind_p"] for x in votes}
        choices = calibrate.items_of([x for x in votes if x["key"] in set(choose_keys)], labels, kind_p)
        second = calibrate.items_of([x for x in votes if x["key"] in set(second_keys)], labels, kind_p)
        fitted = calibrate.fit(choices, second, truth)
        _write(OUT / f"release_{v}.json", {**fitted, "record": tr.record_to_json(fitted["record"])})
        docs = [{**texts[x["key"]], "kind": x["kind"]} for x in votes]
        with_reader, gains = rd.fit_with_reader(votes, docs, answers, schemas, fitted, labels, truth)
        _write(OUT / f"release_{v}_reader.json", {**with_reader, "record": tr.record_to_json(with_reader["record"])})
        _write(OUT / f"gains_{v}.json", gains)
        out[v] = {"thresholds": fitted["threshold_values"], "label_precision": fitted["label_precision"],
                  "thresholds_with_reader": with_reader["threshold_values"]}
    _write(OUT / "fit.json", out)
    return out


def step_gate() -> dict:
    _need_vm()
    tr = _trial()
    labels = {r["key"]: r for r in art("core_development")}
    choices = set(labelling.dev_halves(list(labels))[0])
    nums, dev = {}, _read(OUT / "devpass.json")
    for v in VERSIONS:
        votes = _jsonl(OUT / f"dev_votes_{v}.jsonl")
        fitted = _read(OUT / f"release_{v}.json")
        fitted = {**fitted, "record": tr.record_from_json(fitted["record"])}
        kind_p = {x["key"]: x["kind_p"] for x in votes}
        nums[v] = gate_numbers(calibrate.outcomes(calibrate.items_of(votes, labels, kind_p), fitted), choices)
    n = dev["documents"]
    dec = gate_decision(nums["v1"], nums["v2"], dev["v1"]["seconds"] / n, dev["v2"]["seconds"] / n)
    _write(OUT / "gate.json", dec)
    return dec


def chosen() -> dict:
    v = _read(OUT / "gate.json")["use"]
    return {"version": v, "programs": programs_file(v), "fitted": OUT / f"release_{v}.json",
            "fitted_reader": OUT / f"release_{v}_reader.json", "gains": _read(OUT / f"gains_{v}.json")}


def step_tiercost() -> dict:
    """D39: each tier pattern's cost per document of its kind, in one process on this VM, with the chosen
    version's tier programs and this session's kind classifier, on the staged building documents; the patterns
    dearer than tier200.TIER_PATTERN_MS are left out of the pass (the 10M keeps them). Then the tier itself, with
    them left out, timed on the same documents in one process."""
    _need_vm()
    import fasttext

    from refinery import kindclf, programs, tier200

    art = _read(chosen()["programs"])
    texts = pq.read_table(HOME / "building.parquet", columns=["text", "page_ends"])
    model = fasttext.load_model(str(kind_path()))
    kinds = [k[0] for k in kindclf.predict(model, texts["text"].to_pylist())]
    full = {k: programs.Compiled(p) for k, p in tier200.tier_programs(art).items()}
    costs = tier200.pattern_costs(full, texts["text"].to_pylist(), kinds)
    drop = tier200.slow_patterns(costs)
    kept = {k: programs.Compiled(p) for k, p in tier200.tier_programs(art, drop=drop).items()}
    t0 = time.perf_counter()
    tier200.batch_rows(texts, [str(i) for i in range(texts.num_rows)], lambda heads: kindclf.predict(model, heads),
                       kept.get)
    ms = 1000 * (time.perf_counter() - t0) / max(1, texts.num_rows)
    full_ms, window_ms = full_part_cost(model)
    out = {"limit_ms": tier200.TIER_PATTERN_MS, "documents": texts.num_rows, "drop": drop,
           "tier_ms_per_doc_one_process": round(ms, 4), "full_ms_per_doc_one_process": round(full_ms, 4),
           "window_ms_per_doc_one_process": round(window_ms, 4), "program_cap": list(PROGRAM_CAP),
           "costs": costs}
    _write(OUT / "tier_costs.json", out)
    _write(OUT / "tier_drop.json", drop)
    return {k: v for k, v in out.items() if k != "costs"}


def full_part_cost(model) -> tuple[float, float]:
    """The 10M's plain-code part (the chosen release, programs capped at PROGRAM_CAP) and the window picking, one
    process, milliseconds per document on COST_SAMPLE building documents drawn at random (D43)."""
    import random

    from refinery import kindclf, lines, pipeline

    tr = _trial()
    ch = chosen()
    rows = pq.read_table(HOME / "building.parquet", columns=["key", "text", "page_ends"]).to_pylist()
    rows = random.Random(0).sample([r for r in rows if r["text"]], min(COST_SAMPLE, len(rows)))
    kinds = kindclf.predict(model, [r["text"] for r in rows])
    weights = json.loads((tagger_dir() / "report.json").read_text("utf-8")).get("weights")
    old = pipeline.PROGRAM_CHARS
    pipeline.PROGRAM_CHARS = PROGRAM_CAP
    try:
        rel = tr.release(ch["version"], _read(ch["fitted"]), _read(ch["programs"]))
        t0 = time.perf_counter()
        for r, k in zip(rows, kinds):
            pipeline.process(r["key"], r["text"], r["page_ends"], rel, kind_pred=tuple(k), tag_spans={})
        full = time.perf_counter() - t0
    finally:
        pipeline.PROGRAM_CHARS = old
    t0 = time.perf_counter()
    for r in rows:
        lines.pick(r["text"], r["page_ends"], weights)
    window = time.perf_counter() - t0
    n = max(1, len(rows))
    return 1000 * full / n, 1000 * window / n

def tier_drop_path() -> str | None:
    """The tiercost step's list of patterns left out of the tier, when it ran."""
    p = OUT / "tier_drop.json"
    return str(p) if p.exists() else None


def worker_split(n_cpu: int, tier_ms: float, full_ms: float, window_ms: float, tier_docs: int, full_docs: int,
                 reserve: int = RESERVE) -> dict:
    """The pass's vCPUs shared by the work each part has (D43): the 200M tier on every row, the 10M's plain-code
    part, and its window picking; `reserve` stay for the pass's own process and the reader's server. The costs are
    one process's milliseconds per document; only their ratios matter here."""
    avail = max(3, n_cpu - reserve)
    work = {"tier": tier_docs * tier_ms, "pipe": full_docs * full_ms, "window": full_docs * window_ms}
    total = sum(work.values()) or 1.0
    raw = {k: avail * v / total for k, v in work.items()}
    out = {k: max(1, int(round(x))) for k, x in raw.items()}
    while sum(out.values()) > avail:  # rounding up passed the budget: the part rounded up most gives one back
        k = max((k for k in out if out[k] > 1), key=lambda x: out[x] - raw[x])
        out[k] -= 1
    while sum(out.values()) < avail:  # rounding down left a vCPU: the part furthest under its share takes it
        k = max(out, key=lambda x: raw[x] - out[x])
        out[k] += 1
    return out

# ---- the pass
def exam_read_keys() -> set[str]:
    """The documents the text reader reads in full after the pass (the plan's exam pass): every gold document and
    the spare pool from which the spread gold documents are drawn."""
    lists = _read(HOME / "pools" / "docs.json")
    return set(lists["gold_random"]) | set(lists["spare"])


def tier_share(left: list, sizes: dict[str, int], seconds: float | None, rate: float = NET_BYTES_S,
               floor: float = TIER_SHARE_MIN) -> float:
    """D56: the share of each file's row groups outside the full shards that the tier reads, the same for every file
    still to open, so that the bytes left fit the seconds left at `rate`; the full shards are read whole whatever the
    share. `left` are the pass's files not opened yet (passplan.Todo), their bytes taken in proportion to rows. 1.0
    with no deadline or when everything fits, never under `floor`."""
    if seconds is None:
        return 1.0
    full_b = tier_b = 0.0
    for td in left:
        fp = td.file
        rows = sum(r for _, _, r in fp.groups) or 1
        per_row = sizes[fp.path] / rows
        if td.tier:
            in_full = sum(r for _, s, r in fp.groups if s in fp.full)
            full_b += in_full * per_row
            tier_b += (rows - in_full) * per_row
        else:
            want = set(td.full)
            full_b += sum(r for _, s, r in fp.groups if s in want) * per_row
    if tier_b <= 0:
        return 1.0
    return float(min(1.0, max(floor, (max(0.0, seconds) * rate - full_b) / tier_b)))


def share_dial(path: Path, sizes: dict[str, int]):
    """The tier's share while the pass runs (D56): `path` may hold {"share": s} (fixed) or {"rate": bytes a second};
    otherwise NET_BYTES_S. A dial that cannot be read is left out."""
    def share(seconds: float | None, left: list) -> float:
        d = {}
        if path.exists():
            try:
                d = json.loads(path.read_text("utf-8"))
            except (OSError, ValueError):
                d = {}
        if isinstance(d.get("share"), (int, float)):
            return float(min(1.0, max(TIER_SHARE_MIN, d["share"])))
        rate = d.get("rate") if isinstance(d.get("rate"), (int, float)) and d["rate"] > 0 else NET_BYTES_S
        return tier_share(left, sizes, seconds, rate=rate)
    return share


def earlier_runs(root: Path) -> list[Path]:
    """D55: the progress files of a restarted pass's earlier runs (progress_run<n>.json), in run order."""
    runs = [p for p in root.glob("progress_run*.json") if p.stem[len("progress_run"):].isdigit()]
    return sorted(runs, key=lambda p: int(p.stem[len("progress_run"):]))


def pass_split(full_docs: int, tier_docs: int, n_cpu: int | None = None) -> dict:
    """The pass's pool sizes (D55): the vCPUs shared in proportion to each part's work at the costs the pass measured
    with its pools at work (PASS_COSTS; tiercost's one-process costs gave the plain-code part too few), the tier's
    workers raised by TIER_IO for the time each waits on its fetch, and at least WINDOW_MIN window workers."""
    s = worker_split(n_cpu or os.cpu_count() or 8, PASS_COSTS["tier"], PASS_COSTS["full"], PASS_COSTS["window"],
                     tier_docs, full_docs)
    return {"tier": max(s["tier"], round(s["tier"] * TIER_IO)), "pipe": max(s["pipe"], PIPE_MIN),
            "window": max(s["window"], WINDOW_MIN)}


EXAM_LISTS = ("exam_random", "questions", "spare", "new_docs")  # gold_random and new_gold are their first parts


def exam_keep(docs_lists: dict) -> dict[str, list[str]]:
    """Every exam document by shard (D47): the 3,400 judged (the 400 gold first), the 500 question documents, the
    spare pool, the 1,700 new documents and the registry documents. Stage 3 labels and judges their texts, which
    only the pass reads; the building documents are home already."""
    keys = {k for name in EXAM_LISTS for k in docs_lists.get(name, [])} | set(docs_lists.get("registry", {}))
    out: dict[str, list[str]] = {}
    for k in sorted(keys):
        out.setdefault(k.rsplit(":", 1)[0], []).append(k)
    return out


def exam_files(plans: list, outside: set[str]) -> set[int]:
    """The files the exams need first: every file with an exam shard of the 10M or an outside shard (D43)."""
    return {fp.file for fp in plans if fp.exam or any(s in outside for _, s, _ in fp.groups)}


def step_pass(deadline: float | None = None) -> dict:
    """The single pass (D29, D33): every row group of all 579 files, read once. With a deadline (the session's, as
    epoch seconds), the files the exams need come first and no new file opens in the last PASS_TAIL_S (D43)."""
    _need_vm()
    tr, rd = _trial(), _readers()
    ch = chosen()
    index = pq.read_table(HOME / "index" / "shards.parquet").to_pylist()
    draw = _read(HOME / "pools" / "draw.json")["lists"]
    full = set(draw["ten_m"]) | set(_read(HOME / "pools" / "outside_full.json"))
    exam = set(draw["exam"])
    plans = passplan.plan(index, full, exam)
    sizes = {f["path"]: f["size"] for f in data.load_tree()}
    dev = _read(HOME / "reader" / "dev.json")
    trial_hard = [{**d, "fields": {f: tuple(x) for f, x in d["fields"].items()}}
                  for d in _jsonl(HOME / "reader" / "trial_hard.jsonl")]  # session B's route step wrote it
    trial_docs = _read(HOME / "trial" / "trial.json")["documents"]
    full_docs = sum(r for _, s, r in (g for fp in plans for g in fp.groups) if s in full)
    cut = pass_cut(trial_hard, ch["gains"], dev["seconds_per_cost_unit"], READ_SECONDS_PASS + READ_SECONDS_AFTER,
                   full_docs / max(1, trial_docs))
    PASS.mkdir(parents=True, exist_ok=True)
    # D55: a restarted pass counts from zero, so each earlier run's last progress is kept beside it, in order
    if (PASS / "progress.json").exists():
        (PASS / "progress.json").replace(PASS / f"progress_run{len(earlier_runs(PASS)) + 1}.json")
    earlier = [_read(p) for p in earlier_runs(PASS)]
    # D59: what an earlier session's pass finished (its lake and tier files are home, not on this VM)
    done = _read(HOME / "pass_done.json") if (HOME / "pass_done.json").exists() else {}
    done_shards, done_files = set(done.get("shards", [])), set(done.get("tier_files", []))
    _write(PASS / "tier_programs.json", _read(ch["programs"]))
    # the pools are forked before the card is touched; the tier's classifier is loaded once and shared by its workers
    _write(PASS / "exam_keep.json", exam_keep(_read(HOME / "pools" / "docs.json")))  # D47
    passrun.init_worker(str(PASS), str(kind_path()), str(PASS / "tier_programs.json"), tier_drop_path(),
                        str(PASS / "exam_keep.json"))
    gc.collect()
    gc.freeze()  # D63: the workers are forked from this heap; frozen objects are never walked by the collector again,
    # so the children stop copying the parent's pages (each tier worker had 1.2 GB of private copies after 50 minutes)
    ctx = mp.get_context("fork")
    sys.setswitchinterval(SWITCH_S)  # D56: the card's thread gets the interpreter back sooner
    tier_docs = sum(r for fp in plans for _, _, r in fp.groups)
    split = pass_split(full_docs, tier_docs)
    tier_pool = ProcessPoolExecutor(split["tier"], mp_context=ctx)
    pipe_pool = ProcessPoolExecutor(split["pipe"], mp_context=ctx, initializer=tr._init,
                                    initargs=(ch["version"], str(ch["fitted"]), str(ch["programs"]), PROGRAM_CAP))
    window_pool = ProcessPoolExecutor(split["window"], mp_context=ctx)
    list(tier_pool.map(_pid, range(split["tier"])))
    list(pipe_pool.map(_pid, range(split["pipe"])))
    list(window_pool.map(_pid, range(split["window"])))
    models = tr.Models(kind_path=kind_path(), tagger_dir=tagger_dir())
    card = threading.Lock()
    rq = ReaderQueue(cut, (READ_SECONDS_PASS + READ_SECONDS_AFTER) / dev["seconds_per_cost_unit"])
    full_stage = FullStage(models, pipe_pool, tr.VOTE_SAMPLE, card, rq, ch["gains"], exam_read_keys(), tr.run_docs,
                           wpool=window_pool, kind_in_pool=True)
    outside = set(draw.get("outside", []))
    schemas = {s["kind"]: s for s in art("schemas")}

    def ask(docs: list[dict]) -> dict:
        return rd.ask_all("reader", [(d["key"], rd.textreader.messages(d["text"], d["page_ends"],
                                                                      rd.kind_fields_of(schemas, d.get("kind"))))
                                     for d in docs])

    server = reader_stage = None
    reader_error = None
    try:
        server = rd.serve(str(rd.MERGED), "reader", frac=READER_FRAC, max_len=8_192)
        reader_stage = ReaderStage(rq, full_stage, card, ask)
        reader_stage.start()
    except Exception as exc:  # noqa: BLE001  the pass goes on; the reader then reads after it
        reader_error = f"{type(exc).__name__}: {str(exc)[:300]}"
    t0 = time.time()
    pre_rep = None
    exams_too = exam | outside  # D60: the 300 exam and 100 outside shards
    reader = data.HubReader()
    stop_at = deadline - PASS_TAIL_S if deadline is not None else None
    try:
        # D60: the exam prelude reads the exam and outside shards first, whole: their documents are kept, their tier
        # rows go to runs/pass/prelude_tier, and the full stage takes the exam shards not finished yet, so the exams
        # can start within the first minutes instead of waiting for the files to come round
        pre_plans = [dataclasses.replace(fp, groups=[g for g in fp.groups if g[1] in exams_too])
                     for fp in plans if any(g[1] in exams_too for g in fp.groups)]
        if not (PASS / "prelude.json").exists():
            pre = passrun.Pass(pre_plans, reader, sizes, PASS, tier_pool, full_stage.submit, files_open=FILES_OPEN,
                               in_flight=IN_FLIGHT,
                               shard_done=lambda s: s in done_shards or lake.shard_done(LAKE_C, s),
                               tier_done=lambda f: (PASS / "prelude_tier" / f"{f:03d}.parquet").exists(),
                               stop_at=stop_at, tier_root=PASS / "prelude_tier", partial=True)
            pre_rep = pre.run()
            _write(PASS / "prelude.json", pre_rep)
        ps = passrun.Pass(plans, reader, sizes, PASS, tier_pool, full_stage.submit, files_open=FILES_OPEN,
                          in_flight=IN_FLIGHT, shard_done=lambda s: s in done_shards or lake.shard_done(LAKE_C, s),
                          tier_done=lambda f: f in done_files or (PASS / "tier" / f"{f:03d}.parquet").exists(),
                          first=exam_files(plans, outside), stop_at=stop_at,
                          tier_share=share_dial(PASS / "tier_share.json", sizes), always=exams_too)
        rep = ps.run()
    finally:
        full_stage.close()
        tier_pool.shutdown()
        window_pool.shutdown()
        if reader_stage is not None:
            reader_stage.close()
    pass_s = time.time() - t0
    # D55: a restarted pass skipped the shards an earlier run finished, so their exam documents' reader jobs are made
    # again from the kept rows, before a new reader server could take the card's memory
    kept = []
    for p in sorted((PASS / "exam_texts").glob("*.parquet")):
        kept += [r for r in pq.read_table(p, columns=["key", "text", "page_ends", "date", "extractor",
                                                       "is_truncated"]).to_pylist()
                 if r["key"] in full_stage.exam_read and r["key"] not in full_stage.exam_jobs]
    rebuilt = full_stage.add_exam_jobs(kept)
    del kept
    # the card is the reader's alone now: the next 0.6 hour by the rule, then every gold and spare-pool document
    if server is None:
        server = rd.serve(str(rd.MERGED), "reader", frac=0.85, max_len=8_192)
        reader_stage = ReaderStage(rq, None, card, ask, budget_s=0.0)
    try:
        # the exam reads left first (most were read during the pass, D43), then the hard documents by the rule,
        # each only until the time the page reader and the last copy need
        reader_stage.drain(READ_SECONDS_AFTER + max(0.0, READ_SECONDS_PASS - reader_stage.spent),
                           until=deadline - DRAIN_TAIL_S if deadline is not None else None)
        exam_s = reader_stage.exam_spent
        exam_answers = dict(reader_stage.exam_answers)
        rest = [j for k, j in full_stage.exam_jobs.items() if k not in exam_answers]
        if rest and (deadline is None or time.time() < deadline - DRAIN_TAIL_S):
            t1 = time.time()
            exam_answers.update(ask(rest))
            exam_s += time.time() - t1  # D72: only the reads themselves, not the drain before them
    finally:
        rd._gates().stop_server(server)
    write_answers(OUT / "reader_answers.jsonl", {k: a["answer"] for k, a in reader_stage.answers.items()})
    write_answers(OUT / "exam_reader_answers.jsonl", {k: (a or {}).get("answer") for k, a in exam_answers.items()})
    revoted = revote_read(reader_stage.answers, ch)
    pipe_pool.shutdown()
    pages = [x[2] for x in sorted(full_stage.page_cands, reverse=True)]
    _write(OUT / "page_candidates.json", pages)
    report = {"version": ch["version"], "cut": cut, "split": split, "program_cap": list(PROGRAM_CAP),
              "deadline": deadline, "pass": rep, "full": full_stage.stats,
              "seconds": {"pass": round(pass_s, 1), "exam_reads": round(exam_s, 1)},
              "reader": {"read": len(reader_stage.answers), "card_seconds": round(reader_stage.spent, 1),
                         "waiting_left": len(rq), "dropped": rq.dropped, "error_at_start": reader_error,
                         "error": repr(reader_stage.error) if reader_stage.error else None},
              "exam_reads": len(exam_answers), "exam_jobs_rebuilt": rebuilt, "revoted": revoted,
              "pre_tokens": dict(models.tt.PRE_CHECK),
              "page_candidates": len(pages), "earlier_runs": earlier,
              "done_before": {"shards": len(done_shards), "tier_files": len(done_files)}, "prelude": pre_rep}
    _write(OUT / "pass.json", report)
    return report


def write_answers(path: Path, answers: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for k, a in answers.items():
            fh.write(json.dumps({"key": k, "answer": a}, ensure_ascii=False) + "\n")


def revote_read(answers: dict, ch: dict) -> dict:
    """Documents the reader read, voted again with its values under the chosen version's fit with the reader (the
    overlay lake LAKE_CR): the kinds and tags are the pass's own, kept in each document's job."""
    if not answers:
        return {"documents": 0}
    rd, tr = _readers(), _trial()
    schemas = {s["kind"]: s for s in art("schemas")}
    rel = tr.release(f"{ch['version']}r", _read(ch["fitted_reader"]), _read(ch["programs"]))
    rows = [a["doc"] for a in answers.values()]
    by_shard = rd.revote(rows, {k: {"answer": a["answer"]} for k, a in answers.items()}, schemas, rel,
                         lambda rs: rs)
    for s, tabs in by_shard.items():
        lake.write_table(LAKE_CR, "fields", s, tabs["fields"])
        lake.write_table(LAKE_CR, "documents", s, tabs["documents"])
    return {"documents": len(rows), "shards": len(by_shard)}


def step_pages(deadline: float | None = None) -> dict:
    """The page reader (Qwen3.5-4B on the first page's image) on the damaged scans the pass kept, best expected gain
    first, loop 3's damaged-scan kinds and fields ahead of the rest; one original PDF at a time from the crawl. With
    a deadline, no PDF is fetched in its last PAGES_TAIL_S (D43): the reading and the last copy need them."""
    _need_vm()
    import io

    import pypdfium2 as pdfium

    from refinery import crawl

    rd = _readers()
    cands = _read(OUT / "page_candidates.json")
    prio = {x["kind"] for x in art("programs_v2").get("page_priority", [])}
    cands = sorted(cands, key=lambda c: c.get("kind") not in prio)[:PAGE_DOCS]  # stable: gain order within each
    schemas = {s["kind"]: s for s in art("schemas")}
    images, failed = {}, {}
    for c in cands:
        if deadline is not None and time.time() >= deadline - PAGES_TAIL_S:
            break
        try:
            pdf, _ = crawl.fetch_pdf(c["file_path"], int(c["offset"]))
            buf = io.BytesIO()
            pdfium.PdfDocument(pdf)[0].render(scale=1.5).to_pil().save(buf, format="PNG")
            images[c["key"]] = buf.getvalue()
        except Exception as exc:  # noqa: BLE001  counted, never dropped in silence
            failed[c["key"]] = passrun.scrub(f"{type(exc).__name__}: {str(exc)[:120]}")
    kinds = {c["key"]: c.get("kind") for c in cands}
    server = rd.serve(rd.PAGE_READER, "pages", frac=0.85, max_len=16_384,
                      extra=["--limit-mm-per-prompt", json.dumps({"image": 1})])
    t0 = time.time()
    try:
        answers = rd.ask_all("pages", [(k, rd.page_message(png, rd.kind_fields_of(schemas, kinds.get(k))))
                                       for k, png in images.items()])
    finally:
        rd._gates().stop_server(server)
    dates = {c["key"]: c.get("date") for c in cands}
    kept = []
    for k, a in answers.items():
        for g in rd.page_values(k, a.get("answer"), rd.kind_fields_of(schemas, kinds.get(k)), dates.get(k)):
            kept.append({"key": k, "field": g.field, "status": g.status, "value": g.value, "page": g.page,
                         "reason": g.reason, "masked": g.masked})
    (OUT / "pages.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False, default=str) for x in kept) + "\n",
                                     encoding="utf-8")
    report = {"candidates": len(cands), "priority_kinds": sorted(prio), "rendered": len(images),
              "fetch_failed": len(failed), "seconds": round(time.time() - t0, 1), "values": len(kept),
              "kept": sum(1 for x in kept if x["status"] == "kept"), "failures": dict(list(failed.items())[:20])}
    _write(OUT / "pages.json", report)
    return report


STEPS = {"kindclf": step_kindclf, "topup": step_topup, "reader": step_reader, "devpass": step_devpass,
         "fit": step_fit, "gate": step_gate, "tiercost": step_tiercost, "pass": step_pass, "pages": step_pages}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=sorted(STEPS))
    ap.add_argument("--deadline", type=float, default=None, help="the session's deadline, epoch seconds (D43)")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    fn = STEPS[a.step]
    out = fn(deadline=a.deadline) if a.step in ("pass", "pages") else fn()
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
