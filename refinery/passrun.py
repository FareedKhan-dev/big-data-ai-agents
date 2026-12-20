"""refinery/passrun.py: session C's single pass, its data plane (D29, D33).

The coordinator (the VM's main process) holds everything the host counts: one resolve per file an hour, through
data.HubReader and its governor, and each file's footer, read once and saved to disk. The tier's worker processes
hold the bytes: a task is one row group, which a worker reads with one ranged GET on the signed link the coordinator
gave it, decodes with the footer it loads from disk (once per file), and runs the 200M tier on. Only the full
shards (the 10M's and the 500 outside it, about 5% of the row groups) send their rows back to the coordinator, for
the card and the full pipeline. So the 2.48 TB never pass between processes, and the host still counts one request
per file an hour.

  Task         one row group: file, path, size, row group, shard, its byte span, the signed link, what to do
  fetch_span   one ranged GET on a signed link, retried on the host's busy answers; an expired link raises Expired
  Worker       a worker process's state: its HTTP client, the footers it has parsed, the classifier and programs
  work         one task in a worker: fetch, decode, the tier's rows, the rows themselves for a full shard, and
               the rows of the exam documents it holds, from any shard (D47: Stage 3 needs their texts)
  Pass         the coordinator's loop: files in a window, tasks in flight within a bound, tier files written when
               complete, expired links asked for again, a row group that fails twice recorded and never dropped

Signed links carry the requester's address, so a task is never logged and a worker's error loses its links.
"""

from __future__ import annotations

import collections
import json
import os
import re
import threading
import time
import zlib
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import dataclass
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from . import config, data, docs, lake, passplan, tier200

MIN_AVAILABLE_GB = 8.0  # D63
MIN_IN_FLIGHT = 4  # D71: this many reads always run, so low memory held by idle processes cannot stop the pass for good


def available_gb() -> float | None:
    """The kernel's MemAvailable in GB, or None where /proc/meminfo does not exist (this PC, the tests)."""
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1048576
    except OSError:
        return None
    return None

COLUMNS = ["text", "page_ends", "date", "extractor", "is_truncated", "ocr_quality_scores", "file_path", "offset"]
# an exam document's other columns, decoded for the kept rows only (D47): the address the registries need, and what
# the weak-spot slices read (length, language, duplicates)
KEEP_EXTRA = ["url", "id", "dump", "token_count", "language", "duplicate_count", "minhash_cluster_size"]
TIER_SCHEMA = lake.SCHEMAS["tier"]
FOOTER_CACHE = 8  # footers a worker keeps parsed (a few files are open at once)
MAX_REFUSED = 3  # new links tried for one row group before its read counts as failed
LINK = re.compile(r"https?://\S+")


class Expired(RuntimeError):
    """The signed link was refused: the coordinator asks the host for a new one."""


def scrub(msg: str) -> str:
    """An error message without links (a signed link carries the requester's address)."""
    return LINK.sub("<link>", msg)


@dataclass
class Task:
    file: int
    path: str
    size: int
    row_group: int
    shard: str
    start: int
    end: int
    url: str
    tier: bool  # run the tier on its rows
    full: bool  # send the rows back for the full pipeline
    exam: bool  # an exam shard: every document keeps its votes
    attempt: int = 1
    refused: int = 0  # links refused for this task; past MAX_REFUSED it counts as an error

    def __repr__(self) -> str:  # never the link
        return f"Task({self.shard}, tier={self.tier}, full={self.full}, attempt={self.attempt})"


def footer_path(root: Path, path: str) -> Path:
    return Path(root) / "footers" / f"{data.file_stem(path)}.bin"


def fetch_span(http: httpx.Client, url: str, start: int, end: int, sleep=time.sleep, tries: int = 6) -> bytes:
    """Bytes [start, end) by one ranged GET on a signed link."""
    want = end - start
    for attempt in range(tries):
        try:
            r = http.get(url, headers={"Range": f"bytes={start}-{end - 1}"})
        except httpx.HTTPError as exc:
            err = type(exc).__name__
            sleep(min(60.0, 2.0 * 2 ** attempt))
            continue
        if r.status_code == 206 and len(r.content) == want:
            return r.content
        if r.status_code in (401, 403, 410):
            raise Expired("the signed link was refused")
        err = f"HTTP {r.status_code}"
        if r.status_code in (429, 500, 502, 503, 504) or r.status_code == 206:
            sleep(min(60.0, 2.0 * 2 ** attempt))
            continue
        raise data.HostRefused(f"ranged read answered {err}")
    raise data.HostRefused(f"ranged read kept failing ({err})")


class Worker:
    """A worker process's state. `classify(heads)` and `program_for(kind)` are the tier's (tier200.run_batch)."""

    def __init__(self, root: Path, classify, program_for, transport: httpx.BaseTransport | None = None,
                 sleep=time.sleep, keep: dict | None = None):
        self.root, self.classify, self.program_for, self.sleep = Path(root), classify, program_for, sleep
        self.keep = {s: set(ks) for s, ks in (keep or {}).items()}  # shard -> the exam document keys it holds
        self.transport, self._http, self._pid = transport, None, None
        self._meta: collections.OrderedDict[str, pq.FileMetaData] = collections.OrderedDict()

    @property
    def http(self) -> httpx.Client:
        """One client per process: a Worker made before the pool forks gets a fresh client in each child."""
        if self._http is None or self._pid != os.getpid():
            self._http = httpx.Client(transport=self.transport, follow_redirects=False,
                                      headers={"User-Agent": config.USER_AGENT},
                                      timeout=httpx.Timeout(connect=30, read=180, write=60, pool=600))
            self._pid = os.getpid()
        return self._http

    def meta(self, path: str) -> pq.FileMetaData:
        m = self._meta.pop(path, None)
        if m is None:
            m = pq.read_metadata(pa.BufferReader(footer_path(self.root, path).read_bytes()))
        self._meta[path] = m
        while len(self._meta) > FOOTER_CACHE:
            self._meta.popitem(last=False)
        return m

    def work(self, task: Task) -> dict:
        """One row group: its tier rows (an Arrow table in the tier's schema) and, for a full shard, its rows."""
        t0 = time.perf_counter()
        try:
            blob = fetch_span(self.http, task.url, task.start, task.end, sleep=self.sleep)
        except Expired:
            return {"shard": task.shard, "expired": True}
        except Exception as exc:  # noqa: BLE001  the coordinator retries once, then records it
            return {"shard": task.shard, "error": scrub(f"{type(exc).__name__}: {str(exc)[:300]}")}
        t1 = time.perf_counter()
        try:
            table = data.decode_row_group(self.meta(task.path), task.size, task.row_group, task.start, blob, COLUMNS)
            keys = [docs.doc_key(task.shard, i) for i in range(table.num_rows)]
            out = {"shard": task.shard, "file": task.file, "row_group": task.row_group, "n": table.num_rows,
                   "bytes": len(blob), "fetch_s": t1 - t0}
            if task.tier:
                rows = tier200.batch_rows(table, keys, self.classify, self.program_for)
                out["tier"] = pa.Table.from_pylist([lake.tier_row(r) for r in rows], schema=TIER_SCHEMA)
            if task.full:
                rows = table.to_pylist()
                for k, r in zip(keys, rows):
                    r["key"] = k
                    r["extractor"] = str(r["extractor"]) if r.get("extractor") is not None else None
                out["rows"] = rows
            want = self.keep.get(task.shard)
            if want:
                idx = [i for i, k in enumerate(keys) if k in want]
                kept = table.take(idx).to_pylist() if idx else []
                if idx:
                    meta = self.meta(task.path)
                    have = set(meta.schema.to_arrow_schema().names)
                    extra = data.decode_row_group(meta, task.size, task.row_group, task.start, blob,
                                                  [c for c in KEEP_EXTRA if c in have])
                    for r, e in zip(kept, extra.take(idx).to_pylist()):
                        r.update(e)
                for i, r in zip(idx, kept):
                    r["key"] = keys[i]
                    r["extractor"] = str(r["extractor"]) if r.get("extractor") is not None else None
                out["keep"] = kept
            out["cpu_s"] = time.perf_counter() - t1
            return out
        except Exception as exc:  # noqa: BLE001
            return {"shard": task.shard, "error": scrub(f"{type(exc).__name__}: {str(exc)[:300]}")}


# One Worker per process, set by init_worker (a pool's initializer) or by a test.
_W: Worker | None = None


def set_worker(w: Worker) -> None:
    global _W
    _W = w


def init_worker(root: str, kind_path: str, programs_path: str, drop_path: str | None = None,
                keep_path: str | None = None) -> None:
    """The VM's Worker: the kind classifier (fastText) and each kind's tier program (tier200.tier_programs), without
    the patterns `drop_path` names for each kind (vm/production.py tiercost, D39), and the exam documents to keep
    (`keep_path`: shard -> keys, D47). Called in the coordinator before the pool forks, so the children share the
    classifier's 512 MB instead of loading it each (D33)."""
    import fasttext

    from . import kindclf, programs

    model = fasttext.load_model(kind_path)
    drop = json.loads(Path(drop_path).read_text("utf-8")) if drop_path else None
    progs = tier200.tier_programs(json.loads(Path(programs_path).read_text("utf-8")), drop=drop)
    compiled = {k: programs.Compiled(p) for k, p in progs.items()}
    keep = json.loads(Path(keep_path).read_text("utf-8")) if keep_path else None
    set_worker(Worker(Path(root), lambda heads: kindclf.predict(model, heads), compiled.get, keep=keep))


def work(task: Task) -> dict:
    return _W.work(task)


class Pass:
    """The single pass over every file of the dataset."""

    def __init__(self, plans: list[passplan.FilePlan], reader: data.HubReader, sizes: dict[str, int], root: Path,
                 pool, on_full, *, files_open: int = 6, in_flight: int = 48, tier_done=None, shard_done=None,
                 progress_every: float = 60.0, clock=time.time, first: set[int] | None = None,
                 stop_at: float | None = None, seed: int = 0, tier_share=1.0, always: set[str] | None = None,
                 tier_root: Path | None = None, partial: bool = False):
        """`first` (files the exams need) are read before the rest, each group in a seeded order; from `stop_at` on
        (the session's deadline less the work after the pass) no new file is opened, and the open ones finish (D43).
        `tier_share` (D56) is the share of a file's row groups outside the full shards that the tier reads, a number
        or a function of (seconds to stop_at or None, the files not opened yet) asked at each file's opening; the
        row groups are a seeded choice in each file, and every full shard is read with its tier rows. `always` (D60)
        are shards the tier reads whatever the share (the exam and outside shards); `tier_root` puts the tier files
        elsewhere than root/tier; `partial` plans hold only some of a file's row groups (the exam prelude, D60)."""
        self.plans, self.reader, self.sizes, self.root = plans, reader, sizes, Path(root)
        self.first, self.stop_at, self.seed, self.tier_share = first, stop_at, seed, tier_share
        self.always, self.tier_root, self.partial = set(always or ()), tier_root, partial
        self.cover: dict[int, dict] = {}  # an open file's tier coverage (D56), written beside its tier rows
        self._left: collections.deque = collections.deque()  # the files not opened yet, for tier_share
        self.pool, self.on_full = pool, on_full
        self.files_open, self.in_flight, self.progress_every, self.clock = files_open, in_flight, progress_every, clock
        self.tier_done = tier_done or (lambda f: self.tier_path(f).exists())
        self.shard_done = shard_done or (lambda s: False)
        self.tiers = passplan.TierFiles()
        self.failures: list[dict] = []
        self.stats = collections.Counter()
        self._lock = threading.Lock()

    # ---- files
    def tier_path(self, file: int) -> Path:
        return Path(self.tier_root or self.root / "tier") / f"{file:03d}.parquet"

    def keep_path(self, shard: str) -> Path:
        return self.root / "exam_texts" / f"{shard.replace('/', '_')}.parquet"

    def _write_keep(self, shard: str, rows: list[dict]) -> None:
        """A shard's exam documents, whole (D47); written again, the same, when a stopped run reads the shard again."""
        p = self.keep_path(shard)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd", compression_level=6)
        tmp.replace(p)
        self.stats["kept_documents"] += len(rows)

    def _open(self, todo: passplan.Todo) -> list[Task]:
        """A file's tasks: its footer read once and saved for the workers, its link resolved (one counted request)."""
        fp = todo.file
        size = self.sizes[fp.path]
        fpath = footer_path(self.root, fp.path)
        if fpath.exists():
            meta = pq.read_metadata(pa.BufferReader(fpath.read_bytes()))
        else:
            meta, raw = self.reader.footer(fp.path, size)
            fpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = fpath.with_name(fpath.name + ".tmp")
            tmp.write_bytes(raw)
            tmp.replace(fpath)
        if not self.partial and meta.num_row_groups != len(fp.groups):
            raise ValueError(f"file {fp.file}: the footer has {meta.num_row_groups} row groups, the index "
                             f"{len(fp.groups)}")
        full = set(todo.full)
        share = self.share_now() if todo.tier else 1.0
        cover = {"share": round(share, 4), "groups": 0, "of_groups": len(fp.groups), "rows": 0,
                 "of_rows": sum(r for _, _, r in fp.groups)}
        tasks = []
        for rg, shard, rows in fp.groups:
            want_full = shard in full
            tier = todo.tier and (shard in fp.full or shard in self.always or self.in_share(fp.file, rg, share))
            if not tier and not want_full:
                continue
            start, end, n = data.row_group_span(meta, rg)
            if n != rows:
                raise ValueError(f"{shard}: the footer says {n} rows, the index {rows}")
            tasks.append(Task(fp.file, fp.path, size, rg, shard, start, end, "", tier, want_full, shard in fp.exam))
            if tier:
                cover["groups"] += 1
                cover["rows"] += rows
        if todo.tier:
            self.stats["tier_groups_left_out"] += cover["of_groups"] - cover["groups"]
            self.stats["tier_rows_left_out"] += cover["of_rows"] - cover["rows"]
            self.cover[fp.file] = cover
            if cover["groups"]:
                self.tiers.open(fp, cover["groups"])
            else:
                self._write_tier(fp.file, [])
        return tasks

    def in_share(self, file: int, row_group: int, share: float) -> bool:
        """A seeded choice of row groups, the same in every run."""
        return share >= 1.0 or zlib.crc32(
            f"{self.seed}:{file}:{row_group}".encode()
        ) < share * 4_294_967_296

    def share_now(self) -> float:
        """The share of row groups the index still has time for."""
        s = self.tier_share
        if callable(s):
            s = s(None if self.stop_at is None
                  else self.stop_at - self.clock(), list(self._left))
        return float(min(1.0, max(0.0, s)))

    def _write_tier(self, file: int, parts: list[pa.Table]) -> None:
        t = pa.concat_tables(parts) if parts else TIER_SCHEMA.empty_table()
        p = self.tier_path(file)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        pq.write_table(t, tmp, compression="zstd", compression_level=6)
        tmp.replace(p)
        c = self.cover.pop(file, None)
        if c is not None:  # D56: what share of the file the tier rows cover, for the weights of any estimate
            p.with_suffix(".json").write_text(json.dumps(c), encoding="utf-8")
        self.stats["tier_files"] += 1
        self.stats["tier_rows"] += t.num_rows

    # ---- results
    def _submit(self, task: Task):
        task.url = self.reader.link(task.path)  # cached for most of its hour; one counted request when new
        return self.pool.submit(work, task)

    def _done(self, task: Task, res: dict | None, exc: BaseException | None, retry) -> None:
        if exc is not None:
            res = {"shard": task.shard, "error": scrub(f"{type(exc).__name__}: {str(exc)[:300]}")}
        if res.get("expired"):
            self.reader.forget(task.path)
            self.stats["expired"] += 1
            task.refused += 1
            if task.refused <= MAX_REFUSED:
                retry(task)  # an expired link is not the row group's fault: no attempt is spent
                return
            res = {"shard": task.shard, "error": f"the link was refused {task.refused} times"}
        if "error" in res:
            if task.attempt < 2:
                task.attempt += 1
                self.stats["retried"] += 1
                retry(task)
                return
            self.failures.append({"file": task.file, "row_group": task.row_group, "shard": task.shard,
                                  "error": res["error"], "attempt": task.attempt})
            self.stats["failed"] += 1
            if task.tier:  # the file still completes: the failure is recorded, its rows counted as missing
                done = self.tiers.add(task.file, task.row_group, TIER_SCHEMA.empty_table())
                if done is not None:
                    self._write_tier(task.file, done)
            return
        self.stats["row_groups"] += 1
        self.stats["documents"] += res["n"]
        self.stats["bytes"] += res["bytes"]
        self.stats["fetch_s"] += res["fetch_s"]
        self.stats["cpu_s"] += res["cpu_s"]
        if res.get("keep"):
            self._write_keep(task.shard, res["keep"])
        if task.full:
            self.on_full(task.shard, res["rows"], task.exam)
            self.stats["full_shards"] += 1
        if task.tier:
            done = self.tiers.add(task.file, task.row_group, res["tier"])
            if done is not None:
                self._write_tier(task.file, done)

    def run(self) -> dict:
        todo = passplan.todo(self.plans, self.tier_done, self.shard_done)
        if self.first is not None:
            todo = passplan.order(todo, self.first, self.seed)
        self.stats["files_to_do"] = len(todo)
        queue_files = collections.deque(todo)
        self._left = queue_files  # D56: tier_share sees the files not opened yet
        open_tasks: collections.OrderedDict[int, collections.deque] = collections.OrderedDict()
        retry_q: collections.deque[Task] = collections.deque()
        futures: dict = {}
        last = self.clock()
        t0 = time.perf_counter()

        def next_task() -> Task | None:
            if retry_q:
                return retry_q.popleft()
            while len(open_tasks) < self.files_open and queue_files:
                if self.stop_at is not None and self.clock() >= self.stop_at:
                    self.stats["files_left_at_the_stop"] = len(queue_files)
                    queue_files.clear()  # the deadline: no new file; the open ones finish (D43)
                    break
                td = queue_files.popleft()
                open_tasks[td.file.file] = collections.deque(self._open(td))
            for f in list(open_tasks):  # round robin over the open files, so they finish in about file order
                if open_tasks[f]:
                    t = open_tasks[f].popleft()
                    open_tasks.move_to_end(f)
                    return t
                del open_tasks[f]
            return None

        while True:
            while len(futures) < self.in_flight and (len(futures) < MIN_IN_FLIGHT or self._memory_ok()):
                t = next_task()
                if t is None:
                    break
                futures[self._submit(t)] = t
            if not futures:
                if not retry_q and not open_tasks and not queue_files:
                    break
                time.sleep(0.5)  # D63: memory is low with nothing in flight; the card's thread frees it meanwhile
                continue
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for fut in done:
                task = futures.pop(fut)
                exc = fut.exception()
                self._done(task, None if exc else fut.result(), exc, retry_q.append)
            if self.clock() - last >= self.progress_every:
                last = self.clock()
                self.write_progress(time.perf_counter() - t0)
        if self.tiers.open_files():
            raise AssertionError(f"{self.tiers.open_files()} files left incomplete")
        return self.write_progress(time.perf_counter() - t0, final=True)

    def _memory_ok(self) -> bool:
        """D63: no new read while the machine has less than MIN_AVAILABLE_GB free (a read's rows, its shard's backlog and
        the workers' copies all take memory; on Session C2's VM the pass was killed by the kernel at 56 GB)."""
        free = available_gb()
        if free is None or free >= MIN_AVAILABLE_GB:
            return True
        self.stats["memory_waits"] += 1
        return False

    def write_progress(self, seconds: float, final: bool = False) -> dict:
        rep = {**dict(self.stats), "seconds": round(seconds, 1), "final": final,
               "counted_requests": getattr(self.reader, "counted", None),
               "gb_per_s": round(self.stats["bytes"] / max(seconds, 1e-9) / 1e9, 4),
               "failures": self.failures[-50:]}
        p = self.root / "progress.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
        tmp.replace(p)
        if final and self.failures:
            (self.root / "failures.jsonl").write_text(
                "\n".join(json.dumps(x) for x in self.failures) + "\n", encoding="utf-8")
        return rep
