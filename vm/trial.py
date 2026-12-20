"""vm/trial.py: session B's pipeline on the VM (the plan: session B, and the order of work, step 4).

    python vm/trial.py kindclf      fastText on the training documents' heads; scored on the first development half
    python vm/trial.py devpass      the pipeline on the 1,500 development documents, every candidate kept
    python vm/trial.py fit          the vote's records, calibration and thresholds from the development pass: release v1
    python vm/trial.py trial        the 1,000 trial shards streamed from the host, one lake shard each
    python vm/trial.py exams        v1 on every exam document (the 300 exam shards, re-read): outputs kept unscored
    python vm/trial.py cuad         v1 on CUAD's 102 test contracts (exam 3), texts only, outputs kept unscored
    python vm/trial.py hard         the 5,000 hard documents for loop 3, none a near copy of an exam document

What it reads (sent up by the session's driver into runs/home): building.parquet, the shard index, the draw and the
document lists, and labels/ with the artifacts (core labels, kinds_final, programs, schemas, truth). The tagger
comes from vm/train_tagger.py's pick. Every step skips what it already finished, and each shard is one task.

The work is split three ways: one thread reads shards ahead from the host (ranged reads on signed links, one counted
request per file an hour); the main process runs the kind classifier and the tagger in batches (the tagger on the
GPU); a pool of processes runs the plain-code part of every document (split, programs, vote, guard) and a writer
thread stores each finished shard. A document that fails is retried once, then goes to the failures table.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import queue
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from refinery import calibrate, config, data, docs, kindclf, labelling, lake, lines, neardup, pipeline, tagger  # noqa: E402

HOME = config.RUNS / "home"
LABELS = HOME / "labels"
OUT = config.RUNS / "trial"
LAKE_V1, LAKE_EXAMS = config.RUNS / "lake" / "v1", config.RUNS / "lake" / "v1_exams"
LAKE_CUAD = config.RUNS / "lake" / "v1_cuad"
TAGGERS = config.RUNS / "tagger"
CPU_WORKERS = max(1, (os.cpu_count() or 4) - 4)  # leave room for the reader thread and the GPU's feeder
COLUMNS = ["text", "page_ends", "date", "extractor", "is_truncated", "ocr_quality_scores", "file_path", "offset"]
VOTE_SAMPLE = 100  # every 100th trial document keeps its votes (the plan: a 1% sample)
AHEAD = 2  # shards read ahead and shards waiting to be written, each
CHUNK = 16  # documents a worker task runs (D41: its lake rows come back as Arrow tables, not as rows)
WINDOW_WORKERS, WINDOW_CHUNK = 6, 25  # the processes that pick windows beside the card (D41), and their task size
IN_FLIGHT = 3  # shards in the worker pool at once (D41): one slow document no longer leaves the other workers idle
HARD = config.RUNS / "hard"
HARD_DOCS, HARD_SPARE = 5_000, 1.2  # the hard documents for loop 3, and the candidates drawn for near copies removed


def _need_vm() -> None:
    if not config.on_vm():
        raise config.TooBigForThisPC("session B's pipeline runs on the VM only (D5)")


def art(name: str):
    return json.loads((LABELS / f"{name}.json").read_text("utf-8"))


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def building(keys: list[str] | None = None) -> dict[str, dict]:
    t = pq.read_table(HOME / "building.parquet", columns=["key", *COLUMNS])
    if keys is not None:
        t = t.filter(pc.is_in(t["key"], value_set=pa.array(sorted(set(keys)))))
    return {r["key"]: r for r in t.to_pylist()}


# ---- the release's parts
def record_to_json(rec: dict) -> list:
    return [[*k, *v] for k, v in sorted(rec.items())]


def record_from_json(rows: list) -> dict:
    return {(a, b, c): (r, g) for a, b, c, r, g in rows}


def release(version: str = "v1", fitted: dict | None = None, programs: dict | None = None) -> pipeline.Release:
    """A release from the artifacts: version 1's programs unless others are given (session C's version 2)."""
    tag = json.loads((TAGGERS / "pick.json").read_text("utf-8"))["pick"] if (TAGGERS / "pick.json").exists() else ""
    rel = pipeline.Release.from_artifacts(version, programs if programs is not None else art("programs"),
                                          art("schemas"), tagger=tag or "",
                                          schema_version=f"kinds_final/{art('kinds_final').get('version', 1)}")
    if fitted:
        rel.record = record_from_json(fitted["record"])
        rel.calib = fitted["calib"]
        rel.thresholds = fitted["threshold_values"]
        rel.absent_ok = fitted.get("absent_ok") or {}
    return rel


_REL: pipeline.Release | None = None


def _init(version: str, fitted_path: str | None, programs_path: str | None = None, cap=None) -> None:
    """A worker process's release; `cap` (head, tail) limits how far its programs read (D43, session C)."""
    global _REL
    fitted = json.loads(Path(fitted_path).read_text("utf-8")) if fitted_path else None
    progs = json.loads(Path(programs_path).read_text("utf-8")) if programs_path else None
    pipeline.PROGRAM_CHARS = tuple(cap) if cap else None
    _REL = release(version, fitted, progs)


def spans_of(job: dict) -> dict:
    """The tagger's spans of one job: as the job carries them, or decoded here from its window and raw prediction
    (D41: the decode runs in the worker processes, not in the process that drives the card)."""
    if job.get("spans") is not None:
        return job["spans"]
    offsets, tags, probs = job["pred"]
    if hasattr(tags, "tolist"):  # numpy rows from the raw infer: the same lists infer gives without raw
        offsets, tags, probs = [tuple(o) for o in offsets.tolist()], tags.tolist(), probs.tolist()
    return tagger.decode(job["window"], job["text"], offsets, tags, probs)


def _one(job: dict) -> dict:
    """One document's plain-code part, in a worker process. A failure comes back as a row, never raised."""
    try:
        return pipeline.process(job["key"], job["text"], job["page_ends"], _REL, kind_pred=tuple(job["kind_pred"]),
                                tag_spans=job["spans"], tag_kind=job["tag_kind"], crawl_date=job["date"],
                                extractor=job["extractor"], truncated=job["truncated"], keep_votes=job["keep"])
    except Exception as exc:  # noqa: BLE001  recorded in the failures table
        return {"failure": {"key": job["key"], "step": "pipeline", "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                            "attempt": 1}}


def _chunk(jobs: list[dict]) -> dict:
    """A run of documents in one worker process (D41): each job's spans (decoded here when the card side sent its
    raw tags), the plain-code part, a failed document tried once more, and the lake rows as one Arrow table per lake
    table, so the main process neither unpickles nor converts a single row. The kept votes and each job's spans come
    back as they are; both are small."""
    tables: dict[str, list] = {t: [] for t in lake.SCHEMAS}
    votes, spans = [], []
    for job in jobs:
        try:
            sp = spans_of(job)
        except Exception as exc:  # noqa: BLE001  a decode that fails is that document's failure, like the pipeline's
            sp = {}
            tables["failures"].append({"key": job["key"], "step": "decode",
                                       "error": f"{type(exc).__name__}: {str(exc)[:300]}", "attempt": 1})
            spans.append(sp)
            continue
        spans.append(sp)
        job = {**job, "spans": sp}
        res = _one(job)
        if "failure" in res:
            res = _one(job)
            if "failure" in res:
                tables["failures"].append({**res["failure"], "attempt": 2})
                continue
        for t in lake.SCHEMAS:
            tables[t] += res.get(t, [])
        if "votes" in res:
            votes.append({**res["votes"], "kind_p": job["kind_pred"][1], "chances": res["chances"]})
    return {"tables": {t: pa.Table.from_pylist(rows, schema=lake.SCHEMAS[t]) for t, rows in tables.items()},
            "votes": votes, "spans": spans}


_TOK: dict = {}  # D57: a window worker's tokenizer, by the tagger's base


def prep_args(args: tuple) -> tuple:
    """One document's kind, window and the window's tokens, for the window pool of session C's pass (D56, D57): the
    kind from the classifier that passrun.init_worker loaded before the pool forked (kindclf.predict over one text
    gives what it gives over a batch), the window from lines.pick, the tokens from train_tagger.encode_one with the
    tagger's own tokenizer, loaded once a worker."""
    from refinery import passrun

    text, page_ends, weights, base = args
    win = lines.pick(text, page_ends, weights)
    enc = None
    if base is not None:
        import train_tagger as tt

        if base not in _TOK:
            from transformers import AutoTokenizer

            _TOK[base] = AutoTokenizer.from_pretrained(base)
        enc = tt.encode_one(_TOK[base], win.text)
    return passrun._W.classify([text])[0], win, enc


# ---- the GPU part: kinds and tags for a batch of documents
class Models:
    def __init__(self, kind_path: Path | None = None, tagger_dir: Path | None = None):
        """The kind classifier and the picked tagger on the card; session C passes its retrained ones."""
        import fasttext
        import torch
        from transformers import AutoTokenizer

        import train_tagger as tt

        self.tt = tt
        self.kind = fasttext.load_model(str(kind_path or OUT / "kind.bin"))
        if tagger_dir is None:
            pick = json.loads((TAGGERS / "pick.json").read_text("utf-8"))["pick"]
            tagger_dir = TAGGERS / pick.split("/")[-1]
        d = tagger_dir
        self.rep = json.loads((d / "report.json").read_text("utf-8"))
        self.tagger = tt.build(self.rep["base"], len(self.rep["kinds"])).cuda()
        self.tagger.load_state_dict(torch.load(d / "model.pt", map_location="cuda"))
        self.tagger.eval()
        self.tok = AutoTokenizer.from_pretrained(self.rep["base"])
        # the faster infer unless train found it differs from the first one (D37); reports before D35 have no check
        self.infer = tt.infer if (self.rep.get("infer_check") or {}).get("ok", True) else tt.infer_reference

    def prep(self, rows: list[dict], wpool=None, kind_in_pool: bool = False) -> tuple:
        """The part of jobs that needs no card: each document's kind and window, and the seconds each took. The full
        stage of session C runs it for the next shard while the card tags this one (D55); jobs given its result makes
        the same calls in the same order, so the same answers. With kind_in_pool (D56) the window pool also makes the
        kinds, with the pass's classifier (the same model file, loaded before the pool forked), so the process that
        drives the card does no per-document Python for them."""
        w = self.rep["weights"]
        if wpool is not None and kind_in_pool:
            t0 = time.perf_counter()
            base = self.rep["base"] if self.infer is self.tt.infer else None  # D57: tokens made beside the windows
            got = list(wpool.map(prep_args, [(r["text"], r["page_ends"], w, base) for r in rows],
                                 chunksize=WINDOW_CHUNK))
            encs = [e for _, _, e in got] if base is not None else None
            return [k for k, _, _ in got], [x for _, x, _ in got], 0.0, time.perf_counter() - t0, encs
        t0 = time.perf_counter()
        kinds = kindclf.predict(self.kind, [r["text"] for r in rows])
        t1 = time.perf_counter()
        if wpool is not None:
            wins = list(wpool.map(lines.pick_args, [(r["text"], r["page_ends"], w) for r in rows],
                                  chunksize=WINDOW_CHUNK))
        else:
            wins = [lines.pick(r["text"], r["page_ends"], w) for r in rows]
        return kinds, wins, t1 - t0, time.perf_counter() - t1

    def jobs(self, rows: list[dict], keep_every: int | None = None, keep_all: bool = False, wpool=None,
             raw: bool = False, prepped: tuple | None = None) -> tuple[list[dict], dict]:
        """Each document's kind, window and tags, as jobs for the worker pool; and the seconds each part took.

        With wpool, the windows are picked in that process pool; with raw, the tags stay undecoded (each job carries
        its window and its raw prediction) and the worker pool decodes them (spans_of), filling each job's spans
        when run_docs returns. Both keep the process that drives the card free of per-document Python work (D41);
        the answers are the same either way. Callers that read a job's spans before run_docs leave raw off.
        `prepped` is prep's result for these rows, made earlier (D55)."""
        kinds, wins, kind_s, window_s, *more = prepped if prepped is not None else self.prep(rows, wpool)
        encs = more[0] if more else None
        tw = time.perf_counter()
        if encs is not None:  # D57: the windows' tokens came from the window pool
            preds = self.infer(self.tagger, self.tok, [x.text for x in wins], raw=raw, pre=encs)
        else:
            preds = self.infer(self.tagger, self.tok, [x.text for x in wins], raw=raw)
        t2 = time.perf_counter()
        out = []
        for i, (r, win, p, k) in enumerate(zip(rows, wins, preds, kinds)):
            kp = p["kind_probs"]
            tk = self.rep["kinds"][max(range(len(kp)), key=kp.__getitem__)] if kp else None
            job = {"key": r["key"], "text": r["text"], "page_ends": r["page_ends"], "date": r.get("date"),
                   "extractor": r.get("extractor"), "truncated": r.get("is_truncated"), "kind_pred": list(k),
                   "spans": None, "tag_kind": tk, "keep": keep_all or (keep_every is not None and i % keep_every == 0)}
            if raw:
                job["window"], job["pred"] = win, (p["offsets"], p["tags"], p["probs"])
            else:
                job["spans"] = tagger.decode(win, r["text"], p["offsets"], p["tags"], p["probs"])
            out.append(job)
        return out, {"kind_s": kind_s, "window_s": window_s, "tag_s": t2 - tw,
                     "tokens": sum(len(p["tags"]) for p in preds)}


def run_docs(pool: ProcessPoolExecutor, jobs: list[dict], chunk: int = CHUNK) -> tuple[dict[str, pa.Table], list[dict]]:
    """The worker pool over one batch: lake tables (Arrow, one per lake table), and the kept votes. A failed
    document is tried once more in its worker; a second failure becomes a failures row (the dead-letter queue).
    Each job's spans are filled in from the workers, for callers that read them afterwards (D41)."""
    parts = list(pool.map(_chunk, [jobs[i:i + chunk] for i in range(0, len(jobs), chunk)]))
    tables = {t: pa.concat_tables([p["tables"][t] for p in parts]) if parts else lake.SCHEMAS[t].empty_table()
              for t in lake.SCHEMAS}
    for job, sp in zip(jobs, (s for p in parts for s in p["spans"])):
        job["spans"] = sp
    return tables, [v for p in parts for v in p["votes"]]


# ---- steps
def step_kindclf() -> dict:
    _need_vm()
    mapping = art("kinds_final")["mapping"]
    train_rows, dev_rows = art("core_training"), art("core_development")
    choose_keys, _ = labelling.dev_halves([r["key"] for r in dev_rows])
    texts = {k: r["text"] for k, r in building().items()}
    rows = [(mapping.get(r["kind"], r["kind"]), texts[r["key"]]) for r in train_rows if r.get("kind")]
    counts = kindclf.write_train_file(OUT / "kind_train.txt", rows)
    t0 = time.time()
    model = kindclf.train(OUT / "kind_train.txt")
    model.save_model(str(OUT / "kind.bin"))
    choose = [r for r in dev_rows if r["key"] in set(choose_keys) and r.get("kind")]
    preds = kindclf.predict(model, [texts[r["key"]] for r in choose])
    report = {"train_counts": counts, "seconds": round(time.time() - t0, 1), "params": kindclf.PARAMS,
              **kindclf.score([mapping.get(r["kind"], r["kind"]) for r in choose], preds)}
    _write(OUT / "kindclf.json", report)
    return report


def step_devpass() -> dict:
    """The development documents through the pipeline with every candidate kept; the vote is re-run on them by
    step_fit, so this release needs no records yet."""
    _need_vm()
    dev = building([r["key"] for r in art("core_development")])
    rows = [dev[k] for k in sorted(dev)]
    models = Models()
    t0 = time.time()
    with ProcessPoolExecutor(CPU_WORKERS, initializer=_init, initargs=("v1", None)) as pool:
        jobs, timing = models.jobs(rows, keep_all=True)
        tables, votes = run_docs(pool, jobs)
    with open(OUT / "dev_votes.jsonl", "w", encoding="utf-8") as fh:
        for v in votes:
            fh.write(json.dumps(v, ensure_ascii=False, default=str) + "\n")
    report = {"documents": len(rows), "failures": len(tables["failures"]), "seconds": round(time.time() - t0, 1),
              **{k: round(v, 2) if isinstance(v, float) else v for k, v in timing.items()}}
    _write(OUT / "devpass.json", report)
    return report


def step_fit() -> dict:
    """Release v1's records, calibration and thresholds (refinery/calibrate.py)."""
    votes = [json.loads(x) for x in (OUT / "dev_votes.jsonl").read_text("utf-8").splitlines() if x.strip()]
    labels = {r["key"]: r for r in art("core_development")}
    choose_keys, second_keys = labelling.dev_halves(list(labels))
    kind_p = {v["key"]: v["kind_p"] for v in votes}
    choices = calibrate.items_of([v for v in votes if v["key"] in set(choose_keys)], labels, kind_p)
    second = calibrate.items_of([v for v in votes if v["key"] in set(second_keys)], labels, kind_p)
    fitted = calibrate.fit(choices, second, art("truth"))
    out = {**fitted, "record": record_to_json(fitted["record"])}
    _write(OUT / "release_v1.json", out)
    return {"label_precision": fitted["label_precision"], "thresholds": fitted["threshold_values"],
            "accepted": {f: t["accepted"] for f, t in fitted["thresholds"].items()}}


def shard_list(name: str) -> list[str]:
    return sorted(json.loads((HOME / "pools" / "draw.json").read_text("utf-8"))["lists"][name])


def stream_shards(shards: list[str], keep: dict[str, set] | None = None):
    """Each shard's rows from the host, read ahead in a thread; one counted request per file an hour."""
    index = {r["shard"]: r for r in pq.read_table(HOME / "index" / "shards.parquet").to_pylist()}
    sizes = {f["path"]: f["size"] for f in data.load_tree()}
    reader, metas, lock = data.HubReader(), {}, threading.Lock()
    stream_shards.reader = reader  # its counts go in the step's report

    def read(s: str):
        r = index[s]
        with lock:
            if r["path"] not in metas:
                metas[r["path"]] = reader.footer(r["path"], sizes[r["path"]])[0]
            meta = metas[r["path"]]
        t = reader.row_group(r["path"], sizes[r["path"]], meta, r["row_group"], COLUMNS)
        rows = t.to_pylist()
        for i, row in enumerate(rows):
            row["key"] = docs.doc_key(s, i)
            row["extractor"] = str(row["extractor"]) if row.get("extractor") is not None else None
        if keep is not None:
            rows = [row for row in rows if row["key"] in keep.get(s, set())]
        return s, rows

    with ThreadPoolExecutor(AHEAD) as ex:
        futs = [ex.submit(read, s) for s in shards[:AHEAD]]
        for i in range(len(shards)):
            s, rows = futs[i].result()
            if i + AHEAD < len(shards):
                futs.append(ex.submit(read, shards[i + AHEAD]))
            yield s, rows


def run_shards(shards: list[str], root: Path, *, keep: dict[str, set] | None = None, keep_all: bool = False,
               label: str = "trial", source=None) -> dict:
    """The pipeline over shards into a lake; finished shards are skipped, so a killed run resumes. The rows come
    from the host (stream_shards) unless `source(todo, keep)` yields them (CUAD's contracts come from a local file)."""
    _need_vm()
    todo = [s for s in shards if not lake.shard_done(root, s)]
    config.size_guard(len(todo) * config.SHARD_ROWS, label)
    models = Models()
    fitted = str(OUT / "release_v1.json")
    stats = {"shards": 0, "documents": 0, "failures": 0, "kind_s": 0.0, "window_s": 0.0, "tag_s": 0.0, "tokens": 0,
             "cpu_wall_s": 0.0}
    done_q: queue.Queue = queue.Queue(maxsize=AHEAD)

    kill_after = int(os.environ.get("PR_KILL_AFTER_SHARDS") or 0)  # vm/rehearse.py real: a hard exit mid-run

    errors: list[BaseException] = []  # the writer's failure, so the loop stops instead of waiting on a full queue

    def writer():
        written = 0
        try:
            while (item := done_q.get()) is not None:
                s, tables, votes = item
                if votes:
                    p = OUT / "votes" / label / f"{s.replace('/', '_')}.jsonl"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text("\n".join(json.dumps(v, ensure_ascii=False, default=str) for v in votes) + "\n",
                                 encoding="utf-8")
                lake.write_shard(root, s, tables)
                written += 1
                if kill_after and written >= kill_after:
                    os._exit(9)  # no cleanup: the reader thread, the worker pool and the GPU work die where they are
        except BaseException as exc:  # noqa: BLE001  D40: a dead writer hung session B's trial until its time limit
            errors.append(exc)

    def put(item) -> None:
        while True:
            if errors:
                raise RuntimeError("the lake writer failed, so the run stops (D40)") from errors[0]
            try:
                done_q.put(item, timeout=5)
                return
            except queue.Full:
                continue

    def cpu_part(pool, s: str, n: int, jobs: list[dict]):
        c0 = time.time()
        tables, votes = run_docs(pool, jobs)
        return s, n, tables, votes, time.time() - c0

    def finish(fut) -> None:
        s, n, tables, votes, secs = fut.result()
        stats["cpu_wall_s"] += secs
        stats["shards"] += 1
        stats["documents"] += n
        stats["failures"] += len(tables["failures"])
        put((s, tables, votes))

    w = threading.Thread(target=writer, daemon=True)
    w.start()
    t0 = time.time()
    # the GPU tags the next shard while the worker pool runs the plain-code part of up to IN_FLIGHT shards, and the
    # shards reach the writer in their order
    # D41: the windows are picked in their own small pool and the tags decoded in the worker pool, whose tasks hand
    # back Arrow tables; this process only classifies, drives the card and moves whole tables
    with ProcessPoolExecutor(CPU_WORKERS, initializer=_init, initargs=("v1", fitted)) as pool, \
            ProcessPoolExecutor(WINDOW_WORKERS) as wpool, ThreadPoolExecutor(IN_FLIGHT) as cpu:
        pending: collections.deque = collections.deque()
        for s, rows in (source or stream_shards)(todo, keep):
            jobs, timing = models.jobs(rows, keep_every=None if keep_all else VOTE_SAMPLE, keep_all=keep_all,
                                       wpool=wpool, raw=True)
            for k in ("kind_s", "window_s", "tag_s", "tokens"):
                stats[k] += timing[k]
            pending.append(cpu.submit(cpu_part, pool, s, len(rows), jobs))
            while len(pending) > IN_FLIGHT:  # the oldest shard first, so the writer gets them in order
                finish(pending.popleft())
        while pending:
            finish(pending.popleft())
    put(None)
    w.join()
    if errors:
        raise RuntimeError("the lake writer failed (D40)") from errors[0]
    reader = getattr(stream_shards, "reader", None)
    report = {**{k: round(v, 1) if isinstance(v, float) else v for k, v in stats.items()},
              "seconds": round(time.time() - t0, 1), "skipped_done": len(shards) - len(todo),
              "tokens_per_s": round(stats["tokens"] / max(stats["tag_s"], 1e-9)),
              "counted_requests": getattr(reader, "counted", None), "bytes": getattr(reader, "bytes", None)}
    _write(OUT / f"{label}.json", report)
    return report


def step_trial() -> dict:
    _need_vm()
    return run_shards(shard_list("trial"), LAKE_V1, label="trial")


def step_exams() -> dict:
    """v1 on every exam document, outputs kept unscored until session C ends (the plan); every vote is kept."""
    _need_vm()
    lists = json.loads((HOME / "pools" / "docs.json").read_text("utf-8"))
    wanted = set(lists["exam_random"]) | set(lists["questions"]) | set(lists["spare"]) | set(lists["registry"])
    keep: dict[str, set] = {}
    for k in wanted:
        keep.setdefault(k.rsplit(":", 1)[0], set()).add(k)
    return run_shards(sorted(keep), LAKE_EXAMS, keep=keep, keep_all=True, label="exams")


def step_cuad() -> dict:
    """v1 on CUAD's test contracts (exam 3): their texts only, sent up by the driver (refinery/cuad.py), as one
    lake shard; every vote kept, scored on this PC after session C."""
    _need_vm()
    rows = pq.read_table(HOME / "cuad" / "contracts.parquet").to_pylist()
    shard = rows[0]["key"].rsplit(":", 1)[0]
    return run_shards([shard], LAKE_CUAD, keep_all=True, label="cuad",
                      source=lambda todo, keep: iter([(shard, rows)] if shard in todo else []))


def exam_keys() -> set[str]:
    """Every exam document, the outside documents of exam 7 included: what no building input may copy."""
    lists = json.loads((HOME / "pools" / "docs.json").read_text("utf-8"))
    return set().union(*(set(lists[n]) for n in ("exam_random", "questions", "spare", "registry", "new_docs")))


def by_shard(keys) -> dict[str, set]:
    keep: dict[str, set] = {}
    for k in keys:
        keep.setdefault(k.rsplit(":", 1)[0], set()).add(k)
    return keep


def hard_order(unsettled: list[str], failed: list[str], n: int) -> list[str]:
    """Up to n candidates in a seeded order: every trial document v1 left with a core field not settled, or that
    failed a step, drawn uniformly, so the hard documents show the failures in proportion."""
    pool = sorted(set(unsettled) | set(failed))
    return docs.stream(config.DRAW_SEED, "hard_documents").sample(pool, min(len(pool), n))


def _cols(root: Path, table: str, cols: list[str]) -> pa.Table:
    files = sorted((root / table).glob("*/*.parquet"))
    return pa.concat_tables([pq.read_table(p, columns=cols) for p in files]) if files else \
        lake.SCHEMAS[table].empty_table().select(cols)


def step_hard() -> dict:
    """The hard documents for loop 3 (the plan, Stage 2): HARD_DOCS of the trial documents v1 did not take straight
    through, in hard_order, none a near copy of an exam document (refinery/neardup, as in session A). Their texts
    are read again from the host (the lake keeps positions, never copies) and stored with v1's outputs, for the
    Failure Analyst's tickets and the new labels."""
    _need_vm()
    d = _cols(LAKE_V1, "documents", ["key", "straight_through", "kind", "kind_p", "kind2", "kind2_p"])
    failed = _cols(LAKE_V1, "failures", ["key"])["key"].to_pylist()
    unsettled = [k for k, st in zip(d["key"].to_pylist(), d["straight_through"].to_pylist()) if not st]
    order = hard_order(unsettled, failed, int(HARD_DOCS * HARD_SPARE))
    rows = {r["key"]: r for _, rs in stream_shards(sorted(by_shard(order)), by_shard(order)) for r in rs}
    ek = exam_keys()
    exam = {r["key"]: r["text"] for _, rs in stream_shards(sorted(by_shard(ek)), by_shard(ek)) for r in rs}
    if len(exam) != len(ek):
        raise AssertionError(f"{len(exam)} exam documents read, {len(ek)} listed")
    flagged = neardup.flag(exam, {k: rows[k]["text"] for k in order})
    chosen = [k for k in order if k not in flagged][:HARD_DOCS]
    meta = {r["key"]: r for r in d.filter(pc.is_in(d["key"], value_set=pa.array(chosen))).to_pylist()}
    f = _cols(LAKE_V1, "fields", ["key", "field", "kind_field", "status", "value", "prob", "source", "reason"])
    f = f.filter(pc.is_in(f["key"], value_set=pa.array(chosen)))
    v1: dict[str, dict] = {k: {} for k in chosen}
    for r in f.to_pylist():
        v1[r["key"]][r["field"]] = {x: r[x] for x in ("kind_field", "status", "value", "prob", "source", "reason")}
    out = [{**{c: rows[k].get(c) for c in ("key", *COLUMNS)}, **{c: (meta.get(k) or {}).get(c) for c in
            ("kind", "kind_p", "kind2", "kind2_p")}, "failed": k in set(failed),
            "v1": json.dumps(v1[k], ensure_ascii=False, default=str)} for k in chosen]
    HARD.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(out), HARD / "hard.parquet", compression="zstd", compression_level=9)
    unsettled_fields: dict[str, int] = {}
    for k in chosen:
        for name, x in v1[k].items():
            if not x["kind_field"] and x["status"] not in lake.SETTLED:
                unsettled_fields[name] = unsettled_fields.get(name, 0) + 1
    kinds: dict[str, int] = {}
    for k in chosen:
        kinds[str((meta.get(k) or {}).get("kind"))] = kinds.get(str((meta.get(k) or {}).get("kind")), 0) + 1
    report = {"trial_documents": d.num_rows, "unsettled": len(unsettled), "failed": len(failed),
              "drawn": len(order), "exam_documents": len(exam),
              "near_copies": {h: sum(1 for v in flagged.values() if v[0] == h) for h in ("exact", "near")},
              "kept": len(chosen), "by_kind": dict(sorted(kinds.items(), key=lambda x: -x[1])),
              "unsettled_core_fields": unsettled_fields,
              "flagged_keys": {k: list(v) for k, v in sorted(flagged.items())}}
    _write(HARD / "hard.json", report)
    return {k: v for k, v in report.items() if k != "flagged_keys"}


STEPS = {"kindclf": step_kindclf, "devpass": step_devpass, "fit": step_fit, "trial": step_trial, "exams": step_exams,
         "cuad": step_cuad, "hard": step_hard}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=sorted(STEPS))
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    print(json.dumps(STEPS[a.step](), indent=1, default=str))


if __name__ == "__main__":
    main()
