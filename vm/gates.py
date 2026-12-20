"""vm/gates.py: session A's speed gates for the CPU parts, measured on the VM with every vCPU busy.

    python vm/gates.py cpu200 | cpu10m | readpath | report
    python vm/gates.py cpu200 --real     (session B) the same timing with the real parts

  cpu200    the 200M tier (refinery.tier200) on building shards, one process per vCPU, with a stand-in kind
            classifier (fastText trained on random labels, the size the real one will have) and a stand-in program
            at the full budget (16 patterns): needs config.GATE_TIER200_MS per document per vCPU
  cpu10m    the 10M CPU part on building shards: decompression, the splitter and its ledger check, three programs
            on the full text, the tagger's tokenizer on the picked head, the grounding check, writing the rows:
            needs GATE_CPU10M_MS per document per vCPU
  readpath  three files streamed by row group against the same three downloaded whole: needs GATE_READ_GBPS,
            and the streamed read must cost one counted request per file
  report    every gate's verdict against its threshold -> runs/gates/gates.json

The stand-ins are replaced by the real parts in session B (`cpu200 --real`): the kind classifier vm/trial.py
kindclf trained, and each kind's program for the tier (refinery/tier200.tier_programs), timed the same way on trial
shards read from the host into local files first, so the reading is not timed, as in session A2. Its result goes to
runs/gates/gate_cpu200_real.json. Nothing here is ever run on the laptop (D5): every gate refuses without
PR_ON_VM=1.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from refinery import config, data, programs, split, standins  # noqa: E402

GATE_TIER200_MS, GATE_CPU10M_MS, GATE_READ_GBPS = 1.2, 6.0, 0.2
OUT = config.RUNS / "gates"
EXPECTED = ("cpu200", "cpu10m", "readpath", "tagger", "reader", "page")  # every gate session A must measure
TOKENIZER = "jhu-clsp/ettin-encoder-17m"

STANDIN = standins.STANDIN  # one definition, shared with the rehearsal


def _need_vm() -> None:
    if not config.on_vm():
        raise config.TooBigForThisPC("speed gates run on the VM only (D5)")


def building_shards(n: int) -> list[Path]:
    """The first n building shards in the draw's order: the gates never time on exam shards."""
    lists = json.loads((config.RUNS / "pools" / "draw.json").read_text("utf-8"))["lists"]
    out = []
    for s in lists["building"][:n]:
        stem, rg = s.split("/")
        out.append(config.RUNS / "shards" / stem / f"{rg}.parquet")
    return out


def standin_classifier(sample_texts: list[str], path: Path, kinds: int = 24) -> Path:
    """A fastText model of the real one's size, trained on random labels: its speed, not its sense, is measured."""
    import fasttext

    rng = random.Random(0)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        for t in sample_texts:
            f.write(f"__label__k{rng.randrange(kinds)} {' '.join(t[:3500].split())}\n")
    model = fasttext.train_supervised(f.name, dim=64, wordNgrams=2, epoch=2, minCount=2, bucket=2_000_000, thread=4,
                                      verbose=0)
    os.unlink(f.name)
    model.save_model(str(path))
    return path


def _tier200_worker(args: tuple[list[str], str]) -> tuple[int, float]:
    import fasttext
    import pyarrow.parquet as pq

    from refinery import tier200

    paths, model_path = args
    clf = fasttext.load_model(model_path)
    cp = programs.Compiled(STANDIN)

    def classify(heads):
        labels, probs = clf.predict([" ".join(h.split()) for h in heads], k=2)
        return [(lb[0][9:], float(p[0]), lb[1][9:] if len(lb) > 1 else "", float(p[1]) if len(p) > 1 else 0.0)
                for lb, p in zip(labels, probs)]

    n, t0 = 0, time.perf_counter()
    for p in paths:
        t = pq.read_table(p, columns=["text", "page_ends"])
        tier200.run_batch(t, [f"{i}" for i in range(t.num_rows)], classify, lambda k: cp)
        n += t.num_rows
    return n, time.perf_counter() - t0


def _cpu10m_worker(paths: list[str]) -> tuple[int, float]:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    cps = [programs.Compiled(STANDIN) for _ in range(3)]  # a kind's three programs
    n, t0 = 0, time.perf_counter()
    for p in paths:
        t = pq.read_table(p, columns=["text", "page_ends"])
        rows = []
        for text, pe in zip(t["text"].to_pylist(), t["page_ends"].to_pylist()):
            sp = split.split_document(text, pe)
            sp.check()
            found = [cp.run(text)[0] for cp in cps]
            head = text[:4000]  # the picked lines' stand-in: what fills 512 tokens
            ids = tok(head, truncation=True, max_length=512)["input_ids"]
            grounded = sum(1 for res in found for x in res.values() if x is not None and text[x.start:x.end])
            rows.append({"blocks": len(sp.blocks), "tables": len(sp.tables), "tokens": len(ids), "grounded": grounded})
        with tempfile.TemporaryDirectory() as tmp:
            pq.write_table(pa.Table.from_pylist(rows), Path(tmp) / "out.parquet", compression="zstd")
        n += t.num_rows
    return n, time.perf_counter() - t0


def _pool_gate(name: str, worker, jobs: list, n_proc: int) -> dict:
    """Every vCPU busy at once. The gate decides on the steady state: the CPU seconds the workers spent on documents
    (each worker times itself after loading its model and tokenizer), over the documents. The wall-clock figure,
    loading and uneven ends included, is kept beside it (session A's first gates used only that one, D16)."""
    t0 = time.perf_counter()
    with ProcessPoolExecutor(n_proc) as ex:
        parts = list(ex.map(worker, jobs))
    wall = time.perf_counter() - t0
    docs = sum(n for n, _ in parts)
    cpu = sum(s for _, s in parts)
    return {"gate": name, "documents": docs, "processes": n_proc, "wall_s": round(wall, 2), "worker_cpu_s": round(cpu, 2),
            "ms_per_doc_per_vcpu": round(cpu * 1000 / docs, 4),
            "ms_per_doc_per_vcpu_wall": round(wall * n_proc * 1000 / docs, 4), "mem_free_gb": mem_free_gb(),
            "disk_free_gb": round(shutil.disk_usage("/").free / 2**30, 1)}


def mem_free_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / 2**20, 1)
    except OSError:
        return None
    return None


def gate_cpu200(n_shards: int) -> dict:
    import pyarrow.parquet as pq

    _need_vm()
    paths = building_shards(n_shards)
    sample = pq.read_table(paths[0], columns=["text"])["text"].to_pylist()
    model = standin_classifier(sample * 2, OUT / "standin_kind.bin")
    n_proc = os.cpu_count() or 1
    jobs = [([str(p) for p in paths[i::n_proc]], str(model)) for i in range(n_proc) if paths[i::n_proc]]
    r = _pool_gate("cpu200", _tier200_worker, jobs, len(jobs))
    r.update(threshold_ms=GATE_TIER200_MS, passed=r["ms_per_doc_per_vcpu"] <= GATE_TIER200_MS)
    return r


def _tier200_real_worker(args: tuple[list[str], str, str, str | None]) -> tuple[int, float]:
    import fasttext
    import pyarrow.parquet as pq

    from refinery import kindclf, tier200

    paths, model_path, programs_path, drop_path = args
    clf = fasttext.load_model(model_path)
    drop = json.loads(Path(drop_path).read_text("utf-8")) if drop_path else None
    progs = {k: programs.Compiled(p) for k, p in
             tier200.tier_programs(json.loads(Path(programs_path).read_text("utf-8")), drop=drop).items()}
    n, t0 = 0, time.perf_counter()
    for p in paths:
        t = pq.read_table(p, columns=["text", "page_ends"])
        tier200.run_batch(t, [f"{i}" for i in range(t.num_rows)], lambda heads: kindclf.predict(clf, heads),
                          progs.get)
        n += t.num_rows
    return n, time.perf_counter() - t0


def trial_shards_local(n: int, dest: Path) -> list[Path]:
    """The first n trial shards, read from the host once and written as local files (text and page ends)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import trial

    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for s, rows in trial.stream_shards(trial.shard_list("trial")[:n]):
        p = dest / f"{s.replace('/', '_')}.parquet"
        pq.write_table(pa.Table.from_pylist([{"text": r["text"], "page_ends": r["page_ends"]} for r in rows]), p)
        out.append(p)
    return out


COST_SHARDS = 8  # the shards on which the tier's patterns are measured before the gate leaves the dear ones out


def gate_cpu200_real(n_shards: int) -> dict:
    """The 200M tier with session B's real kind classifier and programs, every vCPU busy. First, in this process,
    each tier pattern's cost on the first COST_SHARDS shards (tier200.pattern_costs), and the tier then runs
    without the patterns dearer than tier200.TIER_PATTERN_MS, as session C's pass will (D39)."""
    _need_vm()
    import fasttext
    import pyarrow.parquet as pq

    from refinery import kindclf, tier200

    model = config.RUNS / "trial" / "kind.bin"
    progs = config.RUNS / "home" / "labels" / "programs.json"
    art = json.loads(progs.read_text("utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        paths = trial_shards_local(n_shards, Path(tmp))
        texts = [x for p in paths[:COST_SHARDS] for x in pq.read_table(p, columns=["text"])["text"].to_pylist()]
        clf = fasttext.load_model(str(model))
        kinds = [k[0] for k in kindclf.predict(clf, texts)]
        del clf  # the pool's processes load their own
        costs = tier200.pattern_costs({k: programs.Compiled(p) for k, p in tier200.tier_programs(art).items()},
                                      texts, kinds)
        drop = tier200.slow_patterns(costs)
        drop_file = Path(tmp) / "tier_drop.json"
        drop_file.write_text(json.dumps(drop), encoding="utf-8")
        n_proc = os.cpu_count() or 1
        jobs = [([str(p) for p in paths[i::n_proc]], str(model), str(progs), str(drop_file)) for i in range(n_proc)
                if paths[i::n_proc]]
        r = _pool_gate("cpu200_real", _tier200_real_worker, jobs, len(jobs))
    r.update(threshold_ms=GATE_TIER200_MS, passed=r["ms_per_doc_per_vcpu"] <= GATE_TIER200_MS,
             kinds_with_a_program=len(tier200.tier_programs(art, drop=drop)), drop=drop,
             pattern_limit_ms=tier200.TIER_PATTERN_MS,
             dearest=sorted(((k, n, ms) for k, d in costs.items() for n, ms in d["ms"].items()),
                            key=lambda x: -x[2])[:10])
    return r


def gate_cpu10m(n_shards: int) -> dict:
    _need_vm()
    paths = building_shards(n_shards)
    n_proc = os.cpu_count() or 1
    jobs = [[str(p) for p in paths[i::n_proc]] for i in range(n_proc) if paths[i::n_proc]]
    r = _pool_gate("cpu10m", _cpu10m_worker, jobs, len(jobs))
    r.update(threshold_ms=GATE_CPU10M_MS, passed=r["ms_per_doc_per_vcpu"] <= GATE_CPU10M_MS)
    return r


def _cpu10m_real_worker(args: tuple[list[str], str, str, list | None]) -> tuple[int, float]:
    """The 10M's plain-code part with session B's real parts (D43): release v1 and the trial's kind classifier, each
    document's two kinds, no tagger spans (they add a few candidates); the programs read whole or capped. Only the
    pipeline is timed: the classifier runs on the card's side of the pass."""
    import fasttext
    import pyarrow.parquet as pq

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import trial

    from refinery import kindclf, pipeline

    paths, model_path, fitted_path, cap = args
    pipeline.PROGRAM_CHARS = tuple(cap) if cap else None
    rel = trial.release("v1", json.loads(Path(fitted_path).read_text("utf-8")))
    clf = fasttext.load_model(model_path)
    n, secs = 0, 0.0
    for p in paths:
        t = pq.read_table(p, columns=["text", "page_ends"])
        texts, pes = t["text"].to_pylist(), t["page_ends"].to_pylist()
        kinds = kindclf.predict(clf, texts)
        t0 = time.perf_counter()
        for i, (text, pe, k) in enumerate(zip(texts, pes, kinds)):
            pipeline.process(f"d:{i}", text, pe, rel, kind_pred=tuple(k), tag_spans={})
        secs += time.perf_counter() - t0
        n += len(texts)
    return n, secs


def gate_cpu10m_real(n_shards: int, caps: list) -> dict:
    """The 10M's plain-code part with session B's real release, every vCPU busy, once for each program cap (None:
    the whole text, as session B's trial ran). Session C's pass sets its cap and its pool sizes from these (D43)."""
    _need_vm()
    model = config.RUNS / "trial" / "kind.bin"
    fitted = config.RUNS / "trial" / "release_v1.json"
    out = {"gate": "cpu10m_real", "threshold_ms": GATE_CPU10M_MS, "runs": []}
    with tempfile.TemporaryDirectory() as tmp:
        paths = trial_shards_local(n_shards, Path(tmp))
        n_proc = os.cpu_count() or 1
        for cap in caps:
            jobs = [([str(p) for p in paths[i::n_proc]], str(model), str(fitted), list(cap) if cap else None)
                    for i in range(n_proc) if paths[i::n_proc]]
            r = _pool_gate("cpu10m_real", _cpu10m_real_worker, jobs, len(jobs))
            out["runs"].append({"cap": list(cap) if cap else None, **{k: r[k] for k in (
                "documents", "processes", "wall_s", "worker_cpu_s", "ms_per_doc_per_vcpu", "ms_per_doc_per_vcpu_wall")}})
    out["passed"] = any(x["ms_per_doc_per_vcpu"] <= GATE_CPU10M_MS for x in out["runs"])
    return out


def gate_readpath(n_files: int = 3, threads: int = 16) -> dict:
    import httpx

    _need_vm()
    tree = data.load_tree()
    files = tree[-n_files - 10:-10]  # three files from the end of the listing, away from the fixture file
    reader = data.HubReader()
    t0 = time.perf_counter()
    for f in files:
        meta, _ = reader.footer(f["path"], f["size"])
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda i: reader.row_group(f["path"], f["size"], meta, i, ["text"]).num_rows,
                        range(meta.num_row_groups)))
    streamed_s = time.perf_counter() - t0
    streamed = {"bytes": reader.bytes, "seconds": round(streamed_s, 1), "gbps": round(reader.bytes / 1e9 / streamed_s, 3),
                "counted_requests": reader.counted}
    t0, got = time.perf_counter(), 0
    with tempfile.TemporaryDirectory(dir=str(config.RUNS)) as tmp, httpx.Client(follow_redirects=True, timeout=600,
                                                                                headers={"User-Agent": config.USER_AGENT}) as c:
        for f in files:
            with c.stream("GET", data.resolve_url(f["path"])) as r, open(Path(tmp) / "f.parquet", "wb") as out:
                for chunk in r.iter_bytes(1 << 22):
                    out.write(chunk)
                    got += len(chunk)
            (Path(tmp) / "f.parquet").unlink()
    whole_s = time.perf_counter() - t0
    whole = {"bytes": got, "seconds": round(whole_s, 1), "gbps": round(got / 1e9 / whole_s, 3), "counted_requests": n_files}
    best = max(streamed["gbps"], whole["gbps"])
    choice = "stream" if streamed["gbps"] >= 0.9 * whole["gbps"] else "whole"  # a near tie goes to less disk
    return {"gate": "readpath", "files": [f["path"].rsplit("/", 1)[-1] for f in files], "streamed": streamed,
            "whole": whole, "choice": choice, "threshold_gbps": GATE_READ_GBPS,
            "passed": best >= GATE_READ_GBPS and streamed["counted_requests"] <= n_files}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gate", choices=("cpu200", "cpu10m", "readpath", "report"))
    ap.add_argument("--shards", type=int, default=0, help="0: four per process, so every process stays busy")
    ap.add_argument("--real", action="store_true", help="cpu200 with session B's real classifier and programs")
    ap.add_argument("--caps", default="none,20000:3500,10000:3500",
                    help="cpu10m --real: program caps to time, head:tail or none (D43)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.gate == "report":
        found = {p.stem: json.loads(p.read_text("utf-8")) for p in sorted(OUT.glob("gate_*.json"))}
        for name in EXPECTED:  # a gate whose step never wrote its result has not passed, never "skipped"
            found.setdefault(f"gate_{name}", {"gate": name, "passed": False, "error": "no result was written"})
        rep = {"gates": found, "all_passed": all(g.get("passed") for g in found.values())}
        (OUT / "gates.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(json.dumps({k: v.get("passed") for k, v in found.items()}))
        return
    n_shards = a.shards or 4 * (os.cpu_count() or 1)
    caps = [None if c == "none" else tuple(int(x) for x in c.split(":")) for c in a.caps.split(",")]
    fn = {"cpu200": lambda: gate_cpu200_real(n_shards) if a.real else gate_cpu200(n_shards),
          "cpu10m": lambda: gate_cpu10m_real(n_shards, caps) if a.real else gate_cpu10m(n_shards),
          "readpath": gate_readpath}[a.gate]
    name = f"{a.gate}_real" if a.gate in ("cpu200", "cpu10m") and a.real else a.gate
    try:
        r = fn()
    except config.TooBigForThisPC:
        raise
    except Exception as exc:  # noqa: BLE001  a gate that cannot measure is recorded as not passed; the session goes on
        import traceback

        r = {"gate": name, "passed": False, "error": f"{type(exc).__name__}: {exc}",
             "trace": traceback.format_exc()[-1500:]}
    (OUT / f"gate_{name}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in r.items() if k != "trace"}))


if __name__ == "__main__":
    main()
