"""vm/rehearse.py: the kill-and-resume rehearsals, with stand-ins (session A) and with the real parts (session B).

    python vm/rehearse.py                    session A: 2,000 building documents through stand-in parts (the parent)
    python vm/rehearse.py --child            the run that parent kills inside its sixth job
    python vm/rehearse.py real               session B: the first REAL_SHARDS trial shards through vm/trial.py's
                                             run_shards (host reads, kind classifier, tagger, worker pool, writer),
                                             once clean, once killed after its first shard and resumed
    python vm/rehearse.py real --child --root DIR
    python vm/rehearse.py pass               session C: the pass's tier on its first 2 files, once clean, once killed
                                             after 150 row groups and resumed; every tier table must be identical

A clean run and a killed-then-resumed run of the same documents must give identical tables (the plan's
verification); with the real parts, floats are compared to 4 decimals, since the tagger's GPU arithmetic may differ
in the last bits. The reports go to runs/rehearsal/report.json and runs/rehearsal/real.json.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from refinery import conductor, config, docs, rehearsal, standins  # noqa: E402

OUT = config.RUNS / "rehearsal"
N_SHARDS, KILL_AFTER = 2, 5
REAL_SHARDS = 2  # 2,000 trial documents


def documents() -> pa.Table:
    """The first two building shards in the draw's order: 2,000 documents."""
    lists = json.loads((config.RUNS / "pools" / "draw.json").read_text("utf-8"))["lists"]
    tables = []
    for s in lists["building"][:N_SHARDS]:
        stem, rg = s.split("/")
        t = pq.read_table(config.RUNS / "shards" / stem / f"{rg}.parquet", columns=["text", "page_ends"])
        tables.append(t.append_column("key", pa.array([docs.doc_key(s, i) for i in range(t.num_rows)])))
    return pa.concat_tables(tables)


def comparable(root: Path, table: str) -> list[str]:
    """A lake table's rows as sorted JSON lines, floats rounded to 4 decimals."""
    from refinery import lake

    def norm(v):
        if isinstance(v, float):
            return round(v, 4)
        if isinstance(v, list):
            return [norm(x) for x in v]
        return v

    rows = lake.read(root, table).to_pylist()
    return sorted(json.dumps({k: norm(v) for k, v in r.items()}, sort_keys=True, default=str) for r in rows)


def run_killed(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    """A run that kills itself mid-way (os._exit in its writer or loop). It starts in a session of its own, and the
    worker processes its pools leave behind are ended after it (session B's rehearsal left 24 of them, holding
    memory, for an hour; D41)."""
    p = subprocess.Popen(cmd, start_new_session=True, **kw)
    code = p.wait()
    if hasattr(os, "killpg"):
        try:
            os.killpg(p.pid, getattr(signal, "SIGKILL", 9))
        except (ProcessLookupError, PermissionError):
            pass
    return subprocess.CompletedProcess(cmd, code)

def real_child(root: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import trial

    trial.run_shards(trial.shard_list("trial")[:REAL_SHARDS], root, label=f"rehearsal_{root.name}")


def real_parent() -> dict:
    from refinery import lake

    out = OUT / "real"
    clean, killed = out / "clean", out / "killed"
    me = [sys.executable, __file__, "real", "--child", "--root"]
    r_clean = subprocess.run(me + [str(clean)])
    r_killed = run_killed(me + [str(killed)], env={**os.environ, "PR_KILL_AFTER_SHARDS": "1"})
    after_kill = len(list((killed / "documents").glob("*/*.parquet")))
    r_resumed = subprocess.run(me + [str(killed)])
    tables = {t: comparable(clean, t) == comparable(killed, t) for t in lake.SCHEMAS}
    docs_t, led = lake.read(clean, "documents").to_pylist(), lake.read(clean, "ledger").to_pylist()
    placed: dict[str, int] = {}
    for r in led:
        placed[r["key"]] = placed.get(r["key"], 0) + r["chars"]
    report = {"shards": REAL_SHARDS, "documents": len(docs_t), "clean_exit": r_clean.returncode,
              "killed_exit": r_killed.returncode, "shards_done_at_the_kill": after_kill,
              "resumed_exit": r_resumed.returncode, "tables_identical": tables,
              "every_character_placed": bool(docs_t) and all(placed.get(d["key"]) == d["chars"] for d in docs_t)}
    report["passed"] = (r_clean.returncode == 0 and r_killed.returncode == 9 and after_kill == 1
                        and r_resumed.returncode == 0 and all(tables.values()) and report["every_character_placed"])
    out.mkdir(parents=True, exist_ok=True)
    (OUT / "real.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


# ---- session C: the single pass (refinery/passrun.py), its tier only, on the first PASS_FILES files (D33)
PASS_FILES, PASS_KILL_AFTER = 2, 150


def pass_child(root: Path, kill_after: int = 0) -> None:
    """The pass's tier on the first PASS_FILES files with the real workers (host reads, the classifier, the chosen
    programs); full shards are only counted (their card part was rehearsed in session B). Exits 9 after
    `kill_after` row groups."""
    if not config.on_vm():
        raise config.TooBigForThisPC("the pass's rehearsal reads whole files: the VM only")
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import production as prod

    from refinery import data, passplan, passrun

    index = pq.read_table(prod.HOME / "index" / "shards.parquet").to_pylist()
    files = sorted({r["file"] for r in index})[:PASS_FILES]
    index = [r for r in index if r["file"] in files]
    draw = json.loads((prod.HOME / "pools" / "draw.json").read_text("utf-8"))["lists"]
    plans = passplan.plan(index, set(draw["ten_m"]) & {r["shard"] for r in index}, set())
    sizes = {f["path"]: f["size"] for f in data.load_tree()}
    root.mkdir(parents=True, exist_ok=True)
    (root / "tier_programs.json").write_text(prod.chosen()["programs"].read_text("utf-8"), encoding="utf-8")
    passrun.init_worker(str(root), str(prod.kind_path()), str(root / "tier_programs.json"), prod.tier_drop_path())
    pool = ProcessPoolExecutor(prod.TIER_WORKERS, mp_context=mp.get_context("fork"))
    seen = [0]

    class Killable(passrun.Pass):
        def _done(self, *args, **kw):
            super()._done(*args, **kw)
            seen[0] += 1
            if kill_after and seen[0] >= kill_after:
                os._exit(9)  # no cleanup: the workers and the open files die where they are

    Killable(plans, data.HubReader(), sizes, root, pool, lambda s, rows, exam: None, files_open=PASS_FILES,
             in_flight=prod.IN_FLIGHT).run()
    pool.shutdown()


def pass_parent() -> dict:
    out = OUT / "pass"
    clean, killed = out / "clean", out / "killed"
    me = [sys.executable, __file__, "pass", "--child", "--root"]
    r_clean = subprocess.run(me + [str(clean)])
    r_killed = run_killed(me + [str(killed), "--kill-after", str(PASS_KILL_AFTER)])
    at_kill = sorted(p.name for p in (killed / "tier").glob("*.parquet"))
    r_resumed = subprocess.run(me + [str(killed)])
    names = sorted(p.name for p in (clean / "tier").glob("*.parquet"))
    same = bool(names) and names == sorted(p.name for p in (killed / "tier").glob("*.parquet")) and all(
        pq.read_table(clean / "tier" / n).equals(pq.read_table(killed / "tier" / n)) for n in names)
    prog = {k: json.loads((r / "progress.json").read_text("utf-8")) for k, r in (("clean", clean), ("resumed", killed))
            if (r / "progress.json").exists()}
    report = {"files": PASS_FILES, "clean_exit": r_clean.returncode, "killed_exit": r_killed.returncode,
              "tier_files_at_the_kill": at_kill, "resumed_exit": r_resumed.returncode, "tier_identical": same,
              "rows": sum(pq.read_metadata(clean / "tier" / n).num_rows for n in names),
              "clean": {k: prog.get("clean", {}).get(k) for k in ("seconds", "gb_per_s", "counted_requests", "failed")},
              "resumed": {k: prog.get("resumed", {}).get(k) for k in ("seconds", "counted_requests", "files_to_do")}}
    report["passed"] = (r_clean.returncode == 0 and r_killed.returncode == 9 and r_resumed.returncode == 0 and same
                        and len(at_kill) < len(names))
    (OUT / "pass.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="standin", choices=("standin", "real", "pass"))
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--root", default="")
    ap.add_argument("--kill-after", type=int, default=0)
    a = ap.parse_args()
    if a.mode == "pass":
        if a.child:
            pass_child(Path(a.root), a.kill_after)
            return
        report = pass_parent()
        print(json.dumps(report))
        if not report["passed"]:
            sys.exit(1)
        return
    if a.mode == "real":
        if a.child:
            real_child(Path(a.root))
            return
        report = real_parent()
        print(json.dumps(report))
        if not report["passed"]:
            sys.exit(1)
        return
    table = documents()
    config.size_guard(table.num_rows, "rehearsal")
    if a.child:
        c = conductor.Conductor(OUT / "killed" / "c.sqlite", stop_file=OUT / "STOP")
        rehearsal.run(c, table, OUT / "killed" / "out", standins.STANDIN, kill_after=KILL_AFTER)
        return
    clean = rehearsal.run(conductor.Conductor(OUT / "clean" / "c.sqlite", stop_file=OUT / "STOP"),
                          table, OUT / "clean" / "out", standins.STANDIN)
    r = subprocess.run([sys.executable, __file__, "--child"], capture_output=True, text=True)
    c2 = conductor.Conductor(OUT / "killed" / "c.sqlite", stop_file=OUT / "STOP")
    resumed = rehearsal.run(c2, table, OUT / "killed" / "out", standins.STANDIN)
    same = rehearsal.collect(OUT / "killed" / "out").equals(rehearsal.collect(OUT / "clean" / "out"))
    rows = rehearsal.collect(OUT / "clean" / "out").to_pylist()
    report = {"documents": table.num_rows, "clean": clean, "child_exit": r.returncode, "recovered": c2.recovered,
              "resumed": resumed, "identical": same,
              "every_character_placed": all(sum(x["chars"] for x in row["ledger"]) == row["chars"] for row in rows)}
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))
    if not (same and report["every_character_placed"] and r.returncode == 9 and c2.recovered == 1):
        sys.exit(1)


if __name__ == "__main__":
    main()
