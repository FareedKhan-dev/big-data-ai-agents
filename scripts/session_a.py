"""scripts/session_a.py: drive session A from the laptop: rent, send, start, watch, bring home, delete.

  session_a.py start [--wait-min 60]     rent a spot A6000 (on demand after the wait), send the code and the plan,
                                          start vm/chain.py on the VM; it then runs by itself
  session_a.py watch [--every-min 3]     copy the small results home every few minutes; when every step is done,
                                          copy the building documents and the index, check them, delete the VM
  session_a.py resume                    after `watch` returned 2 and the code is fixed: send it again and restart
                                          the chain on the same VM (finished steps are skipped)
  session_a.py status                    one line: the step and the hours

Every command takes --session A (the default), A2, the short follow-up that times the CPU gates again (D16), or B,
the 1M trial: the tagger and the kind classifier trained, release v1 fitted on the development documents, the
pipeline on the 1,000 trial shards and on every exam document (kept unscored), the 5,000 hard documents for loop 3,
the readers tuned and run, and Qwen3.5-4B's baseline for H1. `start --session B` refuses to rent a card until every
artifact it sends up exists (B_ARTIFACTS, the review truth, session A's index and lists); it sends only the building
documents the artifacts name.

The VM runs the steps itself (vm/chain.py), so the laptop can go off between copies; only the end needs it,
because only the laptop holds the provider's key and can delete the VM. A session deadline (SESSION_HOURS of
running time) makes `watch` copy what exists and delete the VM, whatever the steps are doing. The global cap
(config.VM_HARD_STOP_HOURS) is kept by refinery.gpu and scripts/gpu_watchdog.py as before.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_ctl  # noqa: E402

from refinery import config, gpu  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SESSION_HOURS = 1.75  # about 1.3 h expected (setup, data, gates with two vLLM cold starts); past it, copy and delete
COPY_GRACE_HOURS = 0.25  # past the deadline by this much the VM is deleted even when nothing could be copied (D11)
FINAL_TRIES = 3  # complete final copies before a finished chain's VM is deleted even if something is missing
HOME_DIR = config.RUNS / "session_a"
SMALL = ("runs/index/check.json runs/pools/*.json runs/gates/*.json runs/rehearsal/report.json "
         "runs/chain logs")  # copied every few minutes (kilobytes)
FINAL = "runs/home runs/index/shards.parquet"  # copied once, at the end
PUSH = ["refinery", "vm", "data/finepdfs/tree.json", "data/fixtures/manifest.json"]
SESSION = "A"
SESSIONS = {  # the settings each session runs with; `--session` picks one at the start (A is the default)
    "A": {"hours": 1.75, "home": "session_a", "small": SMALL, "final": FINAL},
    # A2 (D16): the CPU gates again, timed in the steady state, with the profiler; nothing big comes home
    "A2": {"hours": 1.0, "home": "session_a2", "small": "runs/gates/*.json runs/chain logs", "final": ""},
    # B: the 1M trial, the exam pass, the readers; its small and final copies are set below its steps
    "B": {"hours": 3.0, "home": "session_b", "small": "", "final": ""},
}
A2_RESULTS = ("gate_cpu200.json", "gate_cpu10m.json", "gate_readpath.json", "profile_parts.json", "profile_read.json",
              "gate_reader.json")

# ---- session B: the 1M trial (the plan: session B, 2.85 hours)
A_RUNS = config.RUNS / "session_a" / "runs"  # what session A brought home: the shard index, the draw, the lists
B_ARTIFACTS = ("core_training", "core_development", "kinds_final", "schemas", "kind_pools", "kind_labels", "programs")
B_TRUTH = config.RUNS / "review" / "truth.json"  # the review's verdicts (tools/review_truth.py)
B_COPIES = ("index/shards.parquet", "pools/draw.json", "pools/docs.json", "pools/neardup.json")
B_CUAD = config.ROOT / "data" / "cuad" / "contracts.parquet"  # exam 3's texts only; the labels never leave this PC
DOC_KEY = re.compile(r"^\d{3}_\d{5}/\d{4}:\d{3}$")
ENCODERS = {"ettin17": "jhu-clsp/ettin-encoder-17m", "ettin32": "jhu-clsp/ettin-encoder-32m",
            "minilm": "microsoft/MiniLM-L12-H384-uncased"}  # vm/train_tagger.py ENCODERS, trained the same way


def _w(name: str, minutes: int, command: str) -> dict:
    return {"name": name, "kind": "run", "venv": "work", "minutes": minutes, "command": command}


B_SIDE = True  # D41: the reader steps that do not need the trial run beside it (vm/side_readers.sh)
B_STEPS = [
    {"name": "setup", "kind": "run", "minutes": 45, "command": "bash vm/setup.sh"},
    _w("kindclf", 15, "python vm/trial.py kindclf"),
    _w("gate_cpu200", 15, "python vm/gates.py cpu200 --real"),  # the 200M tier with the real programs (H5's speed)
    _w("profile_tier", 10, "python vm/profile_cpu.py tier --shards 8"),  # D37: where the tier's time goes, by kind
    _w("profile_split", 10, "python vm/profile_cpu.py split"),  # D18, change 3: where the splitter's time goes
    _w("tagger_prepare", 15, "python vm/train_tagger.py prepare"),
    *[_w(f"tagger_{n}", 30, f"python vm/train_tagger.py train --base {b}") for n, b in ENCODERS.items()],
    _w("tagger_pick", 5, "python vm/train_tagger.py pick"),  # exits 2 when no encoder is fast enough
    _w("devpass", 20, "python vm/trial.py devpass"),
    _w("fit", 10, "python vm/trial.py fit"),  # release v1: the vote's records, calibration, thresholds
    _w("rehearsal", 20, "python vm/rehearse.py real"),  # 2,000 trial documents, killed and resumed, real parts
    _w("trial", 60, "python vm/trial.py trial"),
    _w("exams", 30, "python vm/trial.py exams"),
    _w("cuad", 10, "python vm/trial.py cuad"),  # exam 3: v1 on CUAD's 102 test contracts
    _w("hard", 20, "python vm/trial.py hard"),  # the 5,000 hard documents for loop 3, checked against the exams
    # D41: on session B's second VM the four reader steps below that do not need the trial (baseline, prep, tune,
    # dev) run beside it in vm/side_readers.sh, started over SSH; the chain waits for it before its own server. A
    # fresh VM sets B_SIDE False to run them here, in this order.
    *([_w("side_wait", 70, "python vm/side_wait.py")] if B_SIDE else [
        _w("reader_baseline", 25, "python vm/readers.py baseline"),  # H1's 4B, early so a late cut cannot lose it
        _w("reader_prep", 15, "python vm/readers.py prep"),
        _w("reader_tune", 50, "python vm/readers.py tune"),
        _w("reader_dev", 30, "python vm/readers.py dev")]),
    _w("reader_route", 30, "python vm/readers.py route"),
    _w("reader_pages", 30, "python vm/readers.py pages"),
]
B_RESULTS = ("runs/trial/kindclf.json", "runs/gates/gate_cpu200_real.json", "runs/gates/profile_tier.json",
             "runs/tagger/pick.json",
             "runs/trial/devpass.json", "runs/trial/release_v1.json", "runs/rehearsal/real.json",
             "runs/trial/trial.json", "runs/trial/exams.json", "runs/trial/cuad.json", "runs/hard/hard.json",
             "runs/hard/hard.parquet",
             "runs/reader/baseline.json", "runs/reader/tune.json", "runs/reader/dev.json", "runs/reader/route.json",
             "runs/reader/pages.json")
SMALL_B = ("runs/chain logs runs/trial/*.json runs/tagger/*.json runs/tagger/*/report.json runs/gates/*.json "
           "runs/rehearsal/*.json runs/hard/*.json runs/reader/*.json")


def final_b() -> str:
    """What session B's last copy brings: every result, the lakes, the hard documents, the tuned reader's adapter
    and the picked tagger's weights (session C trains both further). Left on the VM: the fastText model and its
    training file (session C retrains the kind classifier), the readers' exported models and tokenized data."""
    pick_file = HOME_DIR / "runs" / "tagger" / "pick.json"
    pick = json.loads(pick_file.read_text("utf-8")).get("pick") if pick_file.exists() else None
    model = f" runs/tagger/{pick.rsplit('/', 1)[-1]}/model.pt" if pick else ""
    return ("--exclude=runs/trial/kind.bin --exclude=runs/trial/kind_train.txt --exclude=runs/reader/models "
            "--exclude=runs/reader/data/*.npz "
            f"runs/trial runs/lake runs/hard runs/reader runs/tagger/pick.json runs/tagger/*/report.json{model}")


def b_artifacts(c=None) -> dict[str, tuple[int, object]]:
    """The latest version of every artifact session B sends up, read through the Conductor (its hash checked)."""
    from refinery.conductor import Conductor

    c = c or Conductor()
    out = {}
    for name in B_ARTIFACTS:
        try:
            out[name] = c.artifact(name)
        except KeyError:
            pass
    return out


def b_missing(arts: dict) -> list[str]:
    """What session B cannot start without: every artifact, the review truth, session A's index and lists."""
    lack = [f"artifact {n}" for n in B_ARTIFACTS if n not in arts]
    lack += [] if B_TRUTH.exists() else [config.portable(B_TRUTH)]
    lack += [f"session A's {p}" for p in B_COPIES if not (A_RUNS / p).exists()]
    lack += [] if (A_RUNS / "home" / "building.parquet").exists() else ["session A's home/building.parquet"]
    lack += [] if B_CUAD.exists() else [config.portable(B_CUAD)]
    return lack


def keys_in(obj, out: set | None = None) -> set:
    """Every document key anywhere in a JSON value, dictionary keys included."""
    out = set() if out is None else out
    if isinstance(obj, str):
        if DOC_KEY.match(obj):
            out.add(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            keys_in(k, out)
            keys_in(v, out)
    elif isinstance(obj, list):
        for v in obj:
            keys_in(v, out)
    return out


def stage_b(stage: Path, arts: dict) -> dict:
    """Session B's inputs laid out as the VM reads them (runs/home): the artifacts and the truth under labels/, the
    index and the lists, and only the building documents some artifact names (zstd), with a manifest."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    home = stage / "runs" / "home"
    (home / "labels").mkdir(parents=True, exist_ok=True)
    manifest, keys = {"artifacts": {}}, set()
    for name, (version, obj) in arts.items():
        blob = json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False).encode("utf-8")
        (home / "labels" / f"{name}.json").write_bytes(blob)
        manifest["artifacts"][name] = {"version": version, "sha256": hashlib.sha256(blob).hexdigest()}
        keys_in(obj, keys)
    truth = B_TRUTH.read_bytes()
    (home / "labels" / "truth.json").write_bytes(truth)
    manifest["truth_sha256"] = hashlib.sha256(truth).hexdigest()
    keys_in(json.loads(truth), keys)
    for p in B_COPIES:
        (home / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(A_RUNS / p, home / p)
    (home / "cuad").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(B_CUAD, home / "cuad" / "contracts.parquet")
    manifest["cuad_sha256"] = hashlib.sha256(B_CUAD.read_bytes()).hexdigest()
    t = pq.read_table(A_RUNS / "home" / "building.parquet")
    t = t.filter(pc.is_in(t["key"], value_set=pa.array(sorted(keys))))
    missing = sorted(keys - set(t["key"].to_pylist()))
    if missing:
        raise SystemExit(f"{len(missing)} labelled documents are not in session A's building documents, "
                         f"e.g. {missing[:3]}")
    pq.write_table(t, home / "building.parquet", compression="zstd", compression_level=9)
    manifest["building_documents"] = t.num_rows
    (home / "labels" / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


SESSIONS["B"].update(small=SMALL_B, final=final_b)


# ---- session C: production, one read of all 579 files (the plan: session C; D29, D33)
B_RUNS = config.RUNS / "session_b" / "runs"  # what session B brought home
C_ARTIFACTS = B_ARTIFACTS + ("programs_v2", "hard_labels")
C_FROM_B = ("trial/dev_votes.jsonl", "trial/release_v1.json", "trial/devpass.json", "trial/kindclf.json",
            "trial/trial.json", "reader/dev_answers.jsonl", "reader/dev.json", "reader/gains.json",
            "reader/release_v1_reader.json", "reader/trial_hard.jsonl", "hard/hard.parquet", "tagger/pick.json")
C_STEPS = [
    {"name": "setup", "kind": "run", "minutes": 45, "command": "bash vm/setup.sh"},
    _w("kindclf", 15, "python vm/production.py kindclf"),
    _w("topup", 20, "python vm/production.py topup"),
    _w("reader", 15, "python vm/production.py reader"),
    _w("devpass", 20, "python vm/production.py devpass"),
    _w("fit", 15, "python vm/production.py fit"),
    _w("gate", 5, "python vm/production.py gate"),
    _w("tiercost", 10, "python vm/production.py tiercost"),  # D39: patterns too dear for the tier are left out
    _w("rehearse_pass", 15, "python vm/rehearse.py pass"),  # two files, killed and resumed, identical tier tables
    _w("pass", 450, "python vm/production.py pass"),  # D18: about 5.7 hours of reading, then the reader's hour
    _w("pages", 30, "python vm/production.py pages"),
]
C_RESULTS = tuple(f"runs/production/{n}.json" for n in ("kindclf", "topup", "reader", "devpass", "fit", "gate", "pass",
                                                         "pages"))
SMALL_C = "runs/chain logs runs/production/*.json runs/pass/progress.json"
BIG_C = ("runs/pass/tier runs/pass/failures.jsonl runs/pass/exam_texts runs/pass/exam_keep.json runs/lake/c "
         "runs/lake/c_reader runs/production runs/pass/prelude_tier runs/pass/prelude.json runs/pass/*.json")
#        copied as written (exam_texts: D47; the exam prelude: D60)
C_MARGIN_HOURS = 0.1  # kept under the 12-hour stop besides the copy grace


def c_deadline(now: float | None = None) -> float | None:
    """Session C's deadline as epoch seconds: its VM's create time plus SESSION_HOURS (D43), so the pass can stop in
    time on its own; None before the VM exists."""
    if not gpu.STATE.exists():
        return None
    v = json.loads(gpu.STATE.read_text(encoding="utf-8"))
    if v.get("session") not in (None, "C", "C2") or v.get("deleted"):
        return None
    now = now or time.time()
    return now - session_hours(v["id"], now=now) * 3600 + SESSION_HOURS * 3600


def c_steps(deadline: float | None) -> list[dict]:
    """C_STEPS with the deadline given to the steps that stop by it (the pass and the page reader)."""
    out = [dict(st) for st in C_STEPS]
    if deadline is not None:
        for st in out:
            if st["name"] in ("pass", "pages"):
                st["command"] += f" --deadline {deadline:.0f}"
    return out

def c_hours(now: float | None = None) -> float:
    """Session C's deadline: the hours left under the stop when its VM was created, less the copy grace and a margin.
    A live session C VM's own hours are left out of the running total (D43): a driver started again mid-session
    (watch, resume) must find the same deadline, not one that shrinks with every hour the VM runs."""
    used = gpu.running_hours()
    if gpu.STATE.exists():
        v = json.loads(gpu.STATE.read_text(encoding="utf-8"))
        if v.get("session") in ("C", "C2") and not v.get("deleted"):
            used -= session_hours(v["id"], now=now)
    return max(0.0, config.VM_HARD_STOP_HOURS - used - COPY_GRACE_HOURS - C_MARGIN_HOURS)


def c_artifacts(c=None) -> dict[str, tuple[int, object]]:
    from refinery.conductor import Conductor

    c = c or Conductor()
    out = {}
    for name in C_ARTIFACTS:
        try:
            out[name] = c.artifact(name)
        except KeyError:
            pass
    return out


def tagger_files() -> list[str]:
    """The picked tagger's report and weights, as session B brought them home."""
    pick_file = B_RUNS / "tagger" / "pick.json"
    pick = json.loads(pick_file.read_text("utf-8")).get("pick") if pick_file.exists() else None
    name = pick.rsplit("/", 1)[-1] if pick else "none"
    return [f"tagger/{name}/report.json", f"tagger/{name}/model.pt"]


def c_missing(arts: dict) -> list[str]:
    """What session C cannot start without: every artifact (loop 3's included), session B's results, the tagger,
    the reader's adapter, the review truth, session A's index and lists."""
    lack = [f"artifact {n}" for n in C_ARTIFACTS if n not in arts]
    lack += [] if B_TRUTH.exists() else [config.portable(B_TRUTH)]
    lack += [f"session A's {p}" for p in B_COPIES if not (A_RUNS / p).exists()]
    lack += [] if (A_RUNS / "home" / "building.parquet").exists() else ["session A's home/building.parquet"]
    lack += [f"session B's {p}" for p in (*C_FROM_B, *tagger_files()) if not (B_RUNS / p).exists()]
    lack += [] if (B_RUNS / "reader" / "train" / "main" / "final").is_dir() else ["session B's reader adapter"]
    return lack


def stage_c(stage: Path, arts: dict) -> dict:
    """Session C's inputs under runs/home: session B's (stage_b, without CUAD's texts), loop 3's artifacts, session
    B's results, the tagger and the reader's adapter, and the 500 outside shards for the full pipeline."""
    import pyarrow.parquet as pq

    from refinery import pools

    base = {k: v for k, v in arts.items() if k in B_ARTIFACTS}
    manifest = stage_b(stage, base)
    home = stage / "runs" / "home"
    for name in ("programs_v2", "hard_labels"):
        version, obj = arts[name]
        blob = json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False).encode("utf-8")
        (home / "labels" / f"{name}.json").write_bytes(blob)
        manifest["artifacts"][name] = {"version": version, "sha256": hashlib.sha256(blob).hexdigest()}
    shutil.rmtree(home / "cuad", ignore_errors=True)  # staged copies only (never the PC's own files)
    for rel in (*C_FROM_B, *tagger_files()):
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(B_RUNS / rel, home / rel)
    shutil.copytree(B_RUNS / "reader" / "train" / "main" / "final", home / "reader" / "train" / "main" / "final",
                    dirs_exist_ok=True)
    rows = pq.read_table(A_RUNS / "index" / "shards.parquet").to_pylist()
    dj = json.loads((A_RUNS / "pools" / "draw.json").read_text("utf-8"))
    d = pools.Draw(**dj["lists"], excluded=dj["manifest"]["excluded"], seed=dj["manifest"]["seed"])
    outside = pools.outside_full(rows, d)
    (home / "pools" / "outside_full.json").write_text(json.dumps(outside), encoding="utf-8")
    manifest["outside_full"] = len(outside)
    (home / "labels" / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def c_complete() -> list[str]:
    """Session C is home when every result is, the tier holds all 579 files, the 10M's lake every full shard the
    pass reported, and every exam document's text is home (D47)."""
    lack = [p for p in C_RESULTS if not (HOME_DIR / p).exists()]
    tier = {p.name for p in (HOME_DIR / "runs" / "pass" / "tier").glob("*.parquet")}
    if SESSION == "C2":  # D59: session C's tier files count too
        tier |= {p.name for p in (C1_HOME / "pass" / "tier").glob("*.parquet")}
    tier = len(tier)
    if tier != 579:
        lack.append(f"tier holds {tier} of 579 files")
    if "runs/production/pass.json" not in lack:
        rep = json.loads((HOME_DIR / "runs" / "production" / "pass.json").read_text("utf-8"))
        want = rep["pass"].get("full_shards", 0)
        have = len(list((HOME_DIR / "runs" / "lake" / "c" / "documents").glob("*/*.parquet")))
        if have < want:
            lack.append(f"lake c holds {have} shards, the pass wrote {want}")
    keep = HOME_DIR / "runs" / "pass" / "exam_keep.json"
    if keep.exists():
        import pyarrow.parquet as pq

        want = sum(len(v) for v in json.loads(keep.read_text("utf-8")).values())
        have = sum(pq.read_metadata(p).num_rows for p in (keep.parent / "exam_texts").glob("*.parquet"))
        if have < want:
            lack.append(f"exam texts: {have} of {want} documents home")
    return lack


SESSIONS["C"] = {"hours": 8.0, "home": "session_c", "small": SMALL_C, "final": "runs/production runs/pass/progress.json"}
# D59: session C's pass, finished on a second VM. Session C's step results go up with its inputs, so only setup, the
# reader's merge, the pass and the page reader run; the pass skips the 10M shards and tier files session C finished
# (`runs/home/pass_done.json`), and its kept exam rows go up so their exam reads are made again after the pass.
SESSIONS["C2"] = {**SESSIONS["C"], "home": "session_c2"}
C2_STEPS = ("setup", "reader", "pass", "pages")
C2_MIN_HOURS = 4.0  # the pass needs about 3.5 hours of reading besides setup and the after-pass reads
C1_HOME = config.RUNS / "session_c" / "runs"
C1_PRODUCTION = ("*.json", "kind.bin", "dev_votes_v1.jsonl", "dev_votes_v2.jsonl")  # not the votes nor kind_train


def pass_done(c1: Path = C1_HOME) -> dict:
    """D59: what session C's pass finished, from its copies home: the 10M shards whose lake documents (the done
    marker, written last) arrived, and the tier files written whole."""
    docs = sorted(f"{p.parent.name}/{p.stem}" for p in (c1 / "lake" / "c" / "documents").glob("*/*.parquet"))
    tier = sorted(int(p.stem) for p in (c1 / "pass" / "tier").glob("*.parquet") if p.stem.isdigit())
    return {"shards": docs, "tier_files": tier}


def stage_c2(stage: Path, c1: Path = C1_HOME) -> dict:
    """D59: session C's step results, its kept exam rows and the list of what its pass finished, under the stage."""
    out = stage / "runs" / "production"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for pattern in C1_PRODUCTION:
        for f in (c1 / "production").glob(pattern):
            shutil.copyfile(f, out / f.name)
            n += 1
    if (c1 / "pass" / "exam_texts").is_dir():
        shutil.copytree(c1 / "pass" / "exam_texts", stage / "runs" / "pass" / "exam_texts", dirs_exist_ok=True)
    done = pass_done(c1)
    (stage / "runs" / "home").mkdir(parents=True, exist_ok=True)
    (stage / "runs" / "home" / "pass_done.json").write_text(json.dumps(done), encoding="utf-8")
    return {"production_files": n, "done_shards": len(done["shards"]), "done_tier_files": len(done["tier_files"])}


def use_session(name: str) -> None:
    """Point the driver at one session's settings (its deadline, home folder and copies)."""
    global SESSION, SESSION_HOURS, HOME_DIR, SMALL, FINAL
    cfg = SESSIONS[name]
    SESSION, SESSION_HOURS, HOME_DIR = name, cfg["hours"], config.RUNS / cfg["home"]
    if name in ("C", "C2"):
        SESSION_HOURS = min(cfg["hours"], c_hours())
    SMALL, FINAL = cfg["small"], cfg["final"]


def say(msg: str) -> None:
    print(f"  {time.strftime('%H:%M:%S')} {msg}", flush=True)


def plan() -> dict:
    """The current session's steps for vm/chain.py, in order, each with its time limit (minutes)."""
    py = "python vm/session_a.py"
    if SESSION == "B":
        return {"steps": [dict(s) for s in B_STEPS]}
    if SESSION == "C":
        return {"steps": c_steps(c_deadline())}
    if SESSION == "C2":
        return {"steps": [st for st in c_steps(c_deadline()) if st["name"] in C2_STEPS]}
    if SESSION == "A2":
        return {"steps": [
            {"name": "setup", "kind": "run", "minutes": 45, "command": "bash vm/setup.sh"},
            {"name": "index", "kind": "run", "venv": "work", "minutes": 30, "command": f"{py} index --threads 32"},
            {"name": "draw", "kind": "run", "venv": "work", "minutes": 5, "command": f"{py} draw"},
            {"name": "read", "kind": "run", "venv": "work", "minutes": 45, "command": f"{py} read --threads 24"},
            {"name": "docs", "kind": "run", "venv": "work", "minutes": 25, "command": f"{py} docs"},
            {"name": "gate_cpu200", "kind": "run", "venv": "work", "minutes": 15, "command": "python vm/gates.py cpu200"},
            {"name": "gate_cpu10m", "kind": "run", "venv": "work", "minutes": 20, "command": "python vm/gates.py cpu10m"},
            {"name": "profile_parts", "kind": "run", "venv": "work", "minutes": 20,
             "command": "python vm/profile_cpu.py parts --shards 6"},
            {"name": "gate_readpath", "kind": "run", "venv": "work", "minutes": 15, "command": "python vm/gates.py readpath"},
            {"name": "profile_read", "kind": "run", "venv": "work", "minutes": 15,
             "command": "python vm/profile_cpu.py read --files 6"},
            {"name": "gate_reader", "kind": "run", "venv": "work", "minutes": 40, "command": "python vm/gpu_gates.py reader"},
        ]}
    return {"steps": [
        {"name": "setup", "kind": "run", "minutes": 45, "command": "bash vm/setup.sh"},
        {"name": "index", "kind": "run", "venv": "work", "minutes": 30, "command": f"{py} index --threads 32"},
        {"name": "draw", "kind": "run", "venv": "work", "minutes": 5, "command": f"{py} draw"},
        {"name": "read", "kind": "run", "venv": "work", "minutes": 45, "command": f"{py} read --threads 24"},
        {"name": "docs", "kind": "run", "venv": "work", "minutes": 25, "command": f"{py} docs"},
        {"name": "neardup", "kind": "run", "venv": "work", "minutes": 25, "command": f"{py} neardup"},
        {"name": "embed", "kind": "run", "venv": "work", "minutes": 30, "command": "python vm/embed.py --batch 32"},
        {"name": "gate_cpu200", "kind": "run", "venv": "work", "minutes": 15, "command": "python vm/gates.py cpu200"},
        {"name": "gate_cpu10m", "kind": "run", "venv": "work", "minutes": 15, "command": "python vm/gates.py cpu10m"},
        {"name": "gate_readpath", "kind": "run", "venv": "work", "minutes": 15, "command": "python vm/gates.py readpath"},
        {"name": "rehearsal", "kind": "run", "venv": "work", "minutes": 15, "command": "python vm/rehearse.py"},
        {"name": "gate_tagger", "kind": "run", "venv": "work", "minutes": 20, "command": "python vm/gpu_gates.py tagger"},
        {"name": "gate_reader", "kind": "run", "venv": "work", "minutes": 40, "command": "python vm/gpu_gates.py reader"},
        {"name": "gate_page", "kind": "run", "venv": "serve", "minutes": 40, "command": "python vm/gpu_gates.py page"},
        {"name": "gate_report", "kind": "run", "venv": "work", "minutes": 2, "command": "python vm/gates.py report"},
    ]}


def session_hours(vm_id, ledger: Path | None = None, now: float | None = None) -> float:
    """Running hours of this VM alone, from its create event in the GPU ledger (billing starts at create)."""
    ledger = ledger or gpu.LEDGER
    created = [json.loads(x)["t"] for x in ledger.read_text(encoding="utf-8").splitlines()
               if x.strip() and json.loads(x).get("event") == "create" and json.loads(x).get("vm") == vm_id]
    return ((now or time.time()) - created[-1]) / 3600 if created else 0.0


def start(wait_min: float) -> None:
    if gpu.STATE.exists():
        old = json.loads(gpu.STATE.read_text(encoding="utf-8"))
        if old.get("session") == SESSION and not old.get("deleted"):
            sys.exit(f"session {SESSION} already has a VM in runs/gpu/vm.json: use `watch`, or `status`")
    if SESSION == "B":  # every input checked before a card is rented, so no running hour waits on the laptop
        lack = b_missing(b_artifacts())
        if lack:
            sys.exit(f"session B cannot start yet, missing: {lack}")
    if SESSION in ("C", "C2"):
        lack = c_missing(c_artifacts())
        if SESSION == "C2" and not (C1_HOME / "production" / "gate.json").exists():
            lack.append("session C's gate result")
        if lack:
            sys.exit(f"session {SESSION} cannot start yet, missing: {lack}")
        if SESSION_HOURS < (6.5 if SESSION == "C" else C2_MIN_HOURS):
            sys.exit(f"only {SESSION_HOURS:.2f} hours left under the stop: not enough for the pass")
    gpu_ctl.main(["up", "--hours", str(SESSION_HOURS), "--wait-min", str(wait_min)])
    v = gpu_ctl.vm()
    v["session"] = SESSION
    gpu.STATE.write_text(json.dumps(v, indent=2), encoding="utf-8")
    pid = send_and_launch(v)
    say(f"session {SESSION} started on VM {v['id']} ({v['flavor']}), chain pid {pid}")


def send_and_launch(v: dict) -> str:
    """Send the code and the plan to the VM and start vm/chain.py detached; returns its pid."""
    stage = config.RUNS / "gpu" / f"push_{v['id']}"
    (stage / "runs" / "chain").mkdir(parents=True, exist_ok=True)
    (stage / "runs" / "chain" / "plan.json").write_text(json.dumps(plan(), indent=1), encoding="utf-8", newline="\n")
    if SESSION == "B":
        m = stage_b(stage, b_artifacts())
        say(f"staged {len(m['artifacts'])} artifacts, the truth and {m['building_documents']} building documents")
    if SESSION in ("C", "C2"):
        m = stage_c(stage, c_artifacts())
        say(f"staged {len(m['artifacts'])} artifacts, session B's results and {m['outside_full']} outside shards")
    if SESSION == "C2":
        say(f"staged session C's results for C2: {stage_c2(stage)}")
    gpu_ctl.push([Path(p) for p in PUSH])
    gpu_ctl.push([Path("runs")], base=stage)
    return gpu.ssh(v["ip"], gpu.detached_line("chain", "python3 -u vm/chain.py runs/chain/plan.json", None),
                   timeout=60).stdout.strip()


def resume() -> None:
    """After `watch` returned 2 and the code is fixed: send it again and restart the chain on the same VM.

    The chain skips the steps already done and starts again at the one that failed. Refused unless the VM is
    session A's and alive, and the last copied state says failed, so two chains never run at once."""
    v = gpu_ctl.vm()
    if v.get("session") != SESSION or v.get("deleted"):
        sys.exit(f"no live session {SESSION} VM in runs/gpu/vm.json: use `start`")
    if state().get("status") != "failed":
        sys.exit(f"the last copied chain state is {state().get('status', 'missing')!r}, not 'failed': run `watch`")
    pid = send_and_launch(v)
    say(f"chain restarted on VM {v['id']}, pid {pid}; the finished steps are skipped")


def unpack(blob, dest: Path) -> int:
    """Extract a tar.gz (bytes, or an open file) under dest; links and odd paths are skipped. Returns the number of
    files."""
    n = 0
    root = dest.resolve()
    fileobj = io.BytesIO(blob) if isinstance(blob, (bytes, bytearray)) else blob
    with tarfile.open(fileobj=fileobj, mode="r:gz") as tf:
        for m in tf:
            rel = Path(m.name)
            # on Windows "/x" is not "absolute" (no drive) yet lands at the drive's root: refuse any root or drive
            if not m.isfile() or rel.is_absolute() or rel.drive or rel.root or ".." in rel.parts:
                continue
            target = dest / rel
            if not target.resolve().is_relative_to(root):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            with tf.extractfile(m) as src, open(part, "wb") as out:
                shutil.copyfileobj(src, out)
            part.replace(target)
            n += 1
    return n


def bring(ip: str, what: str, timeout: int = 1800) -> int:
    """Copy `what` (tar arguments, run in the VM's project folder) under HOME_DIR; the stream goes through a
    temporary file, so a large final copy (session B's lakes) is never held in memory."""
    cmd = f"cd {gpu.HOME} && tar czf - {what} 2>/dev/null"
    with tempfile.TemporaryFile() as fh:
        subprocess.run(gpu._ssh_base(ip) + [cmd], stdout=fh, stderr=subprocess.DEVNULL, timeout=timeout)
        if fh.tell() == 0:
            return 0
        fh.seek(0)
        return unpack(fh, HOME_DIR)


def vm_clock(ip: str) -> int:
    """The VM's clock (seconds), read before an incremental copy so the next one starts where this one did."""
    out = subprocess.run(gpu._ssh_base(ip) + ["date +%s"], capture_output=True, text=True, timeout=60)
    return int(out.stdout.strip())


COPY_STREAMS = 6  # D61: one SSH stream from the VM gave 0.5 MB/s on Dec 18, four 2.6 and eight 3.2 in all


def remote_list(ip: str, what: str, since: int) -> list[tuple[int, str]]:
    """Files under `what` (run in the VM's project folder) written since the VM's clock read `since`, with their
    sizes. Outputs are written under a temporary name and renamed, so leaving out *.tmp never lists a half-written
    file (D33). The listing ends with a marker: a broken connection raises instead of reading as no new files."""
    cmd = (f"cd {gpu.HOME} && (find {what} -type f -newermt @{since} ! -name '*.tmp' -printf '%s %p\\n' "
           "2>/dev/null; echo __END__)")
    out = subprocess.run(gpu._ssh_base(ip) + [cmd], capture_output=True, text=True, timeout=300)
    lines = out.stdout.splitlines()
    if not lines or lines[-1] != "__END__":
        raise subprocess.SubprocessError(f"the file listing did not finish (exit {out.returncode})")
    rows, seen = [], set()
    for line in lines[:-1]:
        size, _, path = line.partition(" ")
        if size.isdigit() and path and path not in seen:  # BIG_C names some files twice (its glob and by name):
            seen.add(path)  # one name in two streams would unpack into the same file at once
            rows.append((int(size), path))
    return rows


def split_by_size(rows: list[tuple[int, str]], streams: int) -> list[list[str]]:
    """Files dealt to at most `streams` groups of about equal bytes (the largest file first, to the lightest group)."""
    groups = [[0, []] for _ in range(max(1, streams))]
    for size, path in sorted(rows, key=lambda r: (-r[0], r[1])):
        g = min(groups, key=lambda x: x[0])
        g[0] += size
        g[1].append(path)
    return [g[1] for g in groups if g[1]]


def bring_list(ip: str, paths: list[str], timeout: int = 3600) -> int:
    """Copy the named files (paths in the VM's project folder) under HOME_DIR in one SSH stream; the names go on
    the stream's input. A broken connection raises, so the round is copied again (D61)."""
    cmd = f"cd {gpu.HOME} && tar czf - -T - 2>/dev/null"
    names = ("\n".join(paths) + "\n").encode("utf-8")
    with tempfile.TemporaryFile() as fh:
        r = subprocess.run(gpu._ssh_base(ip) + [cmd], input=names, stdout=fh, stderr=subprocess.DEVNULL,
                           timeout=timeout)
        if r.returncode == 255:  # ssh's own failure; tar's 2 (a file gone since the listing) is not one
            raise subprocess.SubprocessError("the copy's connection broke")
        if fh.tell() == 0:
            return 0
        fh.seek(0)
        try:
            return unpack(fh, HOME_DIR)
        except EOFError as exc:  # a stream cut short: copy the round again
            raise tarfile.ReadError(str(exc)) from exc


def bring_since(ip: str, what: str, since: int, timeout: int = 3600, streams: int | None = None) -> int:
    """Files under `what` written since the VM's clock read `since`, in up to COPY_STREAMS parallel SSH streams
    (D61); a failed stream raises once every stream has ended, and the round is copied again."""
    from concurrent.futures import ThreadPoolExecutor

    rows = remote_list(ip, what, since)
    if not rows:
        return 0
    groups = split_by_size(rows, streams or COPY_STREAMS)
    with ThreadPoolExecutor(len(groups)) as ex:
        futures = [ex.submit(bring_list, ip, g, timeout) for g in groups]
    return sum(f.result() for f in futures)


def big_copy(ip: str) -> int:
    """Session C's outputs as they are written: each round copies what is newer than the last round's start."""
    p = HOME_DIR / "runs" / "copy_since.json"
    since = json.loads(p.read_text("utf-8"))["since"] if p.exists() else 0
    t = vm_clock(ip)
    n = bring_since(ip, BIG_C, since)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"since": t}), encoding="utf-8")
    return n


def state() -> dict:
    p = HOME_DIR / "runs" / "chain" / "state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def complete() -> list[str]:
    """What the final copy still lacks; [] when the building documents and the index are home and consistent
    (session A), when every gate and profile result is home (session A2), or when every result of session B is
    home and the trial's lake holds every shard the trial reported (session B)."""
    if SESSION == "A2":
        return [n for n in A2_RESULTS if not (HOME_DIR / "runs" / "gates" / n).exists()]
    if SESSION in ("C", "C2"):
        return c_complete()
    if SESSION == "B":
        lack = [p for p in B_RESULTS if not (HOME_DIR / p).exists()]
        if "runs/trial/trial.json" not in lack:
            rep = json.loads((HOME_DIR / "runs" / "trial" / "trial.json").read_text("utf-8"))
            want = rep["shards"] + rep["skipped_done"]
            have = len(list((HOME_DIR / "runs" / "lake" / "v1" / "documents").glob("*/*.parquet")))
            if have != want:
                lack.append(f"lake v1 holds {have} shards, the trial wrote {want}")
        return lack
    lack = []
    docs_json, neardup_json = HOME_DIR / "runs" / "pools" / "docs.json", HOME_DIR / "runs" / "pools" / "neardup.json"
    building, index = HOME_DIR / "runs" / "home" / "building.parquet", HOME_DIR / "runs" / "index" / "shards.parquet"
    for p in (docs_json, neardup_json, building, index):
        if not p.exists():
            lack.append(p.name)
    if lack:
        return lack
    import pyarrow.parquet as pq

    d = json.loads(docs_json.read_text(encoding="utf-8"))
    drawn = sum(len(d[k]) for k in ("development", "embed_pool", "kind_tests", "training"))
    flagged = json.loads(neardup_json.read_text(encoding="utf-8"))["flagged"]
    if pq.read_metadata(building).num_rows != drawn - flagged:
        lack.append(f"building.parquet rows {pq.read_metadata(building).num_rows}, expected {drawn - flagged}")
    return lack


def delete_vm(hub, v: dict, note: str, lack: list) -> int:
    """Delete the VM through the provider's API (no SSH needed) and record it; 0 only for a clean, complete end."""
    s, d = hub.delete(v["id"])
    if s == 200:
        v["deleted"] = True
        gpu.STATE.write_text(json.dumps(v, indent=2), encoding="utf-8")
    say(f"{note}; results home in {config.portable(HOME_DIR)}; delete HTTP {s} {d.get('message', '')}; "
        f"{gpu.running_hours():.2f} running hours, {gpu.spent():.2f} USD in all")
    return 0 if s == 200 and not lack else 3


def watch(every_min: float) -> int:
    """Copy home every few minutes; delete the VM when done, at the deadline, or at the hard stop whatever happens.

    A failed step before the deadline returns 2 with the VM still up, so it can be fixed and the chain resumed;
    from the deadline on, nothing (a failed step, a broken copy, an unreachable VM) can keep it running."""
    hub = gpu.Cloud()
    copy_errors = (subprocess.SubprocessError, OSError, tarfile.TarError, ValueError)  # ValueError: no VM clock
    final_tries = 0
    while True:
        v = gpu_ctl.vm()
        hours = session_hours(v["id"])
        late, hard = hours >= SESSION_HOURS, hours >= SESSION_HOURS + COPY_GRACE_HOURS
        try:
            bring(v["ip"], SMALL, timeout=300)
            if SESSION in ("C", "C2"):
                big_copy(v["ip"])
        except copy_errors as exc:
            if hard:
                return delete_vm(hub, v, f"hard stop, the copy failed ({type(exc).__name__})", ["copy"])
            try:
                rule = hub.allow_me(v["id"])
            except Exception as net:  # noqa: BLE001  the laptop's own network is down: try again later
                rule = f"no address yet ({type(net).__name__})"
            say(f"copy failed ({type(exc).__name__}); SSH rule for this address: {rule}")
            time.sleep(60)
            continue
        st = state()
        say(f"{st.get('status', '?')} {st.get('step', '')}, {gpu.running_hours():.2f} running hours")
        if st.get("status") == "failed" and not late:
            say(f"a step failed; the VM is still up until the deadline:\n{st.get('error', '')[-1500:]}")
            return 2
        if st.get("status") == "done" or late:
            what = FINAL() if callable(FINAL) else FINAL
            try:
                n = bring(v["ip"], what) if what else 0
            except copy_errors as exc:
                if not hard:
                    say(f"the final copy failed ({type(exc).__name__}); trying again in a minute")
                    time.sleep(60)
                    continue
                n = 0
            lack = complete()
            final_tries += 1
            # a finished chain writes nothing more: a copy that still lacks something after FINAL_TRIES complete
            # copies is not worth more running hours, so the VM goes and the exit code says what is missing
            if lack and not late and final_tries < FINAL_TRIES:
                say(f"not deleting yet, the copy lacks {lack} ({n} files came)")
                time.sleep(60)
                continue
            return delete_vm(hub, v, "deadline" if late else "done", lack)
        time.sleep(every_min * 60)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("start", "watch", "resume", "status"))
    ap.add_argument("--session", choices=sorted(SESSIONS), default="A")
    ap.add_argument("--wait-min", type=float, default=60.0)
    ap.add_argument("--every-min", type=float, default=3.0)
    a = ap.parse_args()
    use_session(a.session)
    if a.cmd == "start":
        start(a.wait_min)
    elif a.cmd == "resume":
        resume()
    elif a.cmd == "watch":
        sys.exit(watch(a.every_min))
    else:
        st = state()
        say(f"{st.get('status', 'no copy yet')} {st.get('step', '')}; {gpu.running_hours():.2f} of "
            f"{config.VM_HARD_STOP_HOURS} running hours, {gpu.spent():.2f} USD")


if __name__ == "__main__":
    main()
