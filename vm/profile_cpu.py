"""vm/profile_cpu.py: where the CPU time of both tiers goes, and how fast the host reads with more connections.

  python vm/profile_cpu.py parts [--shards 6]   one process, steady state (loading excluded): milliseconds per
                                                document for every part of the 10M CPU part and of the 200M tier,
                                                overall and by document length (quartiles of characters)
  python vm/profile_cpu.py read [--files 6]     the read path with 16, 32 and 64 connections across several files
                                                at once: GB a second and counted requests
  python vm/profile_cpu.py split [--docs 200]   session B (D18, change 3): the splitter and its ledger check under
                                                cProfile, on the longest building documents and on as many drawn at
                                                random: milliseconds per document and the functions that cost most
  python vm/profile_cpu.py tier [--shards 6]    session B (D37): the 200M tier with the real kind classifier and
                                                programs, on trial shards: each part timed apart, the programs by
                                                kind, and the functions and files that cost most under cProfile
  python vm/profile_cpu.py pipeline [--docs 200]  session B (D41): the 10M's plain-code part (pipeline.process with
                                                release v1) on random building documents: the splitter, the
                                                programs and the whole call per document, by length and by kind,
                                                the slowest documents, and the costliest functions under cProfile

Session A's gates timed a pool of 28 processes from its start, model loading included, over one or two shards each;
this measures the parts themselves, so a fix can be aimed at what costs. Writes runs/gates/profile_<mode>.json.
A mode that fails writes its error there instead and exits cleanly, so a profile never stops the session's chain.
Runs only on the VM (PR_ON_VM=1).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from refinery import config, data, programs, split, tier200  # noqa: E402

OUT = config.RUNS / "gates"


def _need_vm() -> None:
    if not config.on_vm():
        raise config.TooBigForThisPC("vm/profile_cpu.py times the pipeline: it runs only on the VM (PR_ON_VM=1)")


def parts(n_shards: int) -> dict:
    import fasttext
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    import gates  # vm/gates.py: the stand-in program, classifier and tokenizer of session A's gates

    _need_vm()
    paths = gates.building_shards(n_shards)
    sample = pq.read_table(paths[0], columns=["text"])["text"].to_pylist()
    clf = fasttext.load_model(str(gates.standin_classifier(sample * 2, OUT / "profile_kind.bin")))
    tok = AutoTokenizer.from_pretrained(gates.TOKENIZER)
    cp = programs.Compiled(gates.STANDIN)
    per_doc: list[dict] = []
    shard_parts = {"read_to_python": 0.0, "arrow_counts": 0.0, "classify_batch": 0.0, "tokenize_batch": 0.0}
    for p in paths:
        t0 = time.perf_counter()
        t = pq.read_table(p, columns=["text", "page_ends"])
        texts, pes = t["text"].to_pylist(), t["page_ends"].to_pylist()
        shard_parts["read_to_python"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        import pyarrow.compute as pc

        pc.count_substring_regex(t["text"], tier200.TABLE_LINE)
        pc.count_substring_regex(t["text"], tier200.HEADING_LINE)
        shard_parts["arrow_counts"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        clf.predict([" ".join(x[:tier200.HEAD].split()) for x in texts], k=2)
        shard_parts["classify_batch"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        tok([x[:4000] for x in texts], truncation=True, max_length=512)
        shard_parts["tokenize_batch"] += time.perf_counter() - t0
        for text, pe in zip(texts, pes):
            row = {"chars": len(text)}
            t0 = time.perf_counter()
            sp = split.split_document(text, pe)
            row["split"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            sp.check()
            row["check"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            cp.run(text)
            row["program_full_text"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            for a, b, _ in tier200.regions(len(text)):
                cp.run(text, region=(a, b))
            row["program_head_tail"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            tok(text[:4000], truncation=True, max_length=512)
            row["tokenize_one"] = time.perf_counter() - t0
            per_doc.append(row)
    n = len(per_doc)
    keys = ["split", "check", "program_full_text", "program_head_tail", "tokenize_one"]
    ms = {k: round(1000 * sum(r[k] for r in per_doc) / n, 4) for k in keys}
    ms.update({k: round(1000 * v / n, 4) for k, v in shard_parts.items()})
    q = statistics.quantiles([r["chars"] for r in per_doc], n=4)
    bands = []
    for lo, hi in zip([0, *q], [*q, float("inf")]):
        rs = [r for r in per_doc if lo <= r["chars"] < hi]
        bands.append({"chars_from": int(lo), "chars_to": None if hi == float("inf") else int(hi), "documents": len(rs),
                      **{k: round(1000 * sum(r[k] for r in rs) / max(1, len(rs)), 4) for k in keys}})
    tenm = ms["read_to_python"] + ms["split"] + ms["check"] + 3 * ms["program_full_text"] + ms["tokenize_batch"]
    tier = ms["read_to_python"] + ms["arrow_counts"] + ms["classify_batch"] + ms["program_head_tail"]
    return {"documents": n, "shards": len(paths), "mean_chars": round(sum(r["chars"] for r in per_doc) / n),
            "ms_per_doc": ms, "by_length": bands, "one_core": {"tenm_ms": round(tenm, 3), "tier200_ms": round(tier, 3)}}


def read(n_files: int) -> dict:
    _need_vm()
    tree = data.load_tree()
    files = tree[-n_files - 20:-20]  # away from the gate's files and the fixture file
    out = []
    for threads in (16, 32, 64):
        reader = data.HubReader()
        metas = [(f, reader.footer(f["path"], f["size"])[0]) for f in files]
        jobs = [(f, m, i) for f, m in metas for i in range(m.num_row_groups)][: threads * 8]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda j: reader.row_group(j[0]["path"], j[0]["size"], j[1], j[2], ["text"]).num_rows, jobs))
        s = time.perf_counter() - t0
        out.append({"threads": threads, "row_groups": len(jobs), "files": len(files), "bytes": reader.bytes,
                    "seconds": round(s, 1), "gbps": round(reader.bytes / 1e9 / s, 3), "counted": reader.counted})
    return {"runs": out}


def split_profile(n_docs: int, building: Path | None = None) -> dict:
    """Where the splitter's time goes, on the documents that cost it most: the n_docs longest of the building
    documents session B holds, and n_docs drawn at random from the rest (seeded)."""
    import cProfile
    import pstats
    import random

    import pyarrow.parquet as pq

    _need_vm()
    t = pq.read_table(building or config.RUNS / "home" / "building.parquet", columns=["key", "text", "page_ends"])
    rows = sorted(t.to_pylist(), key=lambda r: -len(r["text"] or ""))
    longest, rest = rows[:n_docs], rows[n_docs:]
    drawn = random.Random(0).sample(rest, min(n_docs, len(rest)))
    out = {}
    for name, docs_ in (("longest", longest), ("random", drawn)):
        prof = cProfile.Profile()
        t0 = time.perf_counter()
        prof.enable()
        for r in docs_:
            split.split_document(r["text"] or "", r["page_ends"]).check()
        prof.disable()
        secs = time.perf_counter() - t0
        st = pstats.Stats(prof)
        top = sorted(st.stats.items(), key=lambda kv: -kv[1][2])[:25]  # by time inside the function itself
        out[name] = {"documents": len(docs_), "mean_chars": round(sum(len(r["text"] or "") for r in docs_)
                                                                    / max(1, len(docs_))),
                     "ms_per_doc_profiled": round(1000 * secs / max(1, len(docs_)), 3),
                     "top_by_own_time": [{"function": f"{Path(f).name}:{line} {fn}", "calls": nc,
                                          "own_s": round(tt, 4), "cumulative_s": round(ct, 4)}
                                         for (f, line, fn), (cc, nc, tt, ct, _) in top]}
    return out


def own_time(stats, top: int) -> tuple[list[dict], list[dict]]:
    """cProfile's functions by the time spent inside each one, and the same time summed by the file it lives in (a
    chooser is its own file, '<chooser kind name>'; '~' is code in C)."""
    rows = sorted(stats.stats.items(), key=lambda kv: -kv[1][2])
    total = sum(v[2] for _, v in rows) or 1e-12
    funcs = [{"function": f"{Path(f).name}:{line} {fn}", "calls": nc, "own_s": round(tt, 4),
              "cumulative_s": round(ct, 4), "own_share": round(tt / total, 4)}
             for (f, line, fn), (cc, nc, tt, ct, _) in rows[:top]]
    by_file: dict[str, float] = {}
    for (f, _, _), v in rows:
        by_file[Path(f).name or f] = by_file.get(Path(f).name or f, 0.0) + v[2]
    files = [{"file": k, "own_s": round(s, 4), "own_share": round(s / total, 4)}
             for k, s in sorted(by_file.items(), key=lambda kv: -kv[1])[:top]]
    return funcs, files


def tier_profile(n_shards: int, profiled_shards: int = 2, top: int = 30) -> dict:
    """Where the 200M tier's time goes with session B's real parts (D37): the kind classifier vm/trial.py kindclf
    trained and each kind's program cut to its core fields (tier200.tier_programs), on the first n_shards trial
    shards, read from the host into local files first as gate_cpu200_real reads them. One process, steady state:
    loading and reading are not timed. The parts are timed apart (Arrow's counts, the texts into Python, preparing
    the heads, classifying them, the programs) and the programs kind by kind, each also through the wrapper's str
    path as before D38 (Compiled.run_reference, the same output) to show what D38 saves; then tier200.batch_rows runs
    on the same shards, once as it is and once under cProfile (the first profiled_shards). One process has a core to
    itself, where the gate's 28 share 14, so the shares carry over to the gate better than the milliseconds."""
    import cProfile
    import pstats
    import tempfile

    import fasttext
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    import gates  # vm/gates.py: the trial shards gate_cpu200_real times on
    from refinery import kindclf

    _need_vm()
    clf = fasttext.load_model(str(config.RUNS / "trial" / "kind.bin"))
    art = json.loads((config.RUNS / "home" / "labels" / "programs.json").read_text("utf-8"))
    progs = {k: programs.Compiled(p) for k, p in tier200.tier_programs(art).items()}
    with tempfile.TemporaryDirectory() as tmp:
        tables = [pq.read_table(p, columns=["text", "page_ends"]) for p in gates.trial_shards_local(n_shards, Path(tmp))]
    part = {"to_python": 0.0, "arrow_counts": 0.0, "prepare_heads": 0.0, "classify": 0.0, "programs": 0.0}
    kinds: dict[str, dict] = {}
    n = chars = 0
    str_path = 0.0
    for t in tables:
        t0 = time.perf_counter()
        texts = t["text"].to_pylist()
        t1 = time.perf_counter()
        pc.utf8_length(t["text"])
        pc.list_value_length(t["page_ends"])
        pc.count_substring_regex(t["text"], tier200.TABLE_LINE)
        pc.count_substring_regex(t["text"], tier200.HEADING_LINE)
        t2 = time.perf_counter()
        heads = [kindclf.prep(x[:tier200.HEAD]) for x in texts]
        t3 = time.perf_counter()
        labels, _ = clf.predict(heads, k=2)
        t4 = time.perf_counter()
        for k, v in zip(part, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
            part[k] += v
        for x, lab in zip(texts, labels):
            kind = kindclf.kind_of(lab[0]) if len(lab) else "-"
            d = kinds.setdefault(kind, {"documents": 0, "seconds": 0.0, "seconds_str_path": 0.0, "chars": 0,
                                        "hits": 0, "tails": 0, "fields": 0, "errors": 0})
            d["documents"] += 1
            d["chars"] += len(x)
            n, chars = n + 1, chars + len(x)
            cp = progs.get(kind)
            if cp is None:
                continue
            s0, got = time.perf_counter(), set()
            for a, b, where in tier200.regions(len(x)):
                if where == "tail" and all(f in got for f in cp.program.fields):
                    break  # as batch_rows does (D36)
                res, st = cp.run(x, region=(a, b))
                d["hits"] += st.hits
                d["errors"] += len(st.errors)
                d["tails"] += where == "tail"
                got |= {f for f, v in res.items() if v is not None}
            d["fields"] += len(got)
            secs = time.perf_counter() - s0
            d["seconds"] += secs
            part["programs"] += secs
            s0, got = time.perf_counter(), set()  # the same work through the wrapper's str path, as before D38
            for a, b, where in tier200.regions(len(x)):
                if where == "tail" and all(f in got for f in cp.program.fields):
                    break
                res, _ = cp.run_reference(x, region=(a, b))
                got |= {f for f, v in res.items() if v is not None}
            ref = time.perf_counter() - s0
            d["seconds_str_path"] += ref
            str_path += ref
    program_s = part["programs"] or 1e-12
    by_kind = [{"kind": k, "documents": d["documents"], "mean_chars": round(d["chars"] / d["documents"]),
                "patterns": len(progs[k].rx) if k in progs else 0,
                "fields": len(progs[k].program.fields) if k in progs else 0,
                "program_ms_per_doc": round(1000 * d["seconds"] / d["documents"], 4),
                "program_ms_per_doc_str_path": round(1000 * d["seconds_str_path"] / d["documents"], 4),
                "share_of_program_time": round(d["seconds"] / program_s, 4),
                "hits_per_doc": round(d["hits"] / d["documents"], 2),
                "tail_share": round(d["tails"] / d["documents"], 3),
                "fields_per_doc": round(d["fields"] / d["documents"], 2), "chooser_errors": d["errors"]}
               for k, d in sorted(kinds.items(), key=lambda kv: -kv[1]["seconds"])]

    def classify(heads):
        return kindclf.predict(clf, heads)

    t0 = time.perf_counter()
    for t in tables:
        tier200.batch_rows(t, [str(i) for i in range(t.num_rows)], classify, progs.get)
    whole = time.perf_counter() - t0
    prof, m = cProfile.Profile(), 0
    t0 = time.perf_counter()
    prof.enable()
    for t in tables[:profiled_shards]:
        tier200.batch_rows(t, [str(i) for i in range(t.num_rows)], classify, progs.get)
        m += t.num_rows
    prof.disable()
    profiled = time.perf_counter() - t0
    funcs, files = own_time(pstats.Stats(prof), top)
    return {"documents": n, "shards": len(tables), "mean_chars": round(chars / max(1, n)),
            "kinds_with_a_program": len(progs),
            "ms_per_doc": {k: round(1000 * v / max(1, n), 4) for k, v in part.items()},
            "ms_per_doc_parts_sum": round(1000 * sum(part.values()) / max(1, n), 4),
            "ms_per_doc_programs_str_path": round(1000 * str_path / max(1, n), 4),  # before D38's byte path
            "ms_per_doc_batch_rows": round(1000 * whole / max(1, n), 4),
            "by_kind": by_kind,
            "profiled": {"documents": m, "ms_per_doc_under_profiler": round(1000 * profiled / max(1, m), 4),
                         "by_file": files, "top_by_own_time": funcs}}


def pipeline_profile(n_docs: int, profiled: int = 300, top: int = 30) -> dict:
    """Where the 10M's plain-code part spends its time with session B's release v1 (D41): pipeline.process on
    building documents drawn at random (seeded), one process, each document's two kinds from the trial's own
    classifier and no tagger spans. Per document, timed apart: the splitter with its check, the programs of the first
    kind (every field), and the whole call; by length quartile; then the first `profiled` documents again under
    cProfile, with the functions and files that cost most (a chooser is a file of its own)."""
    import cProfile
    import pstats
    import random

    import fasttext
    import pyarrow.parquet as pq

    import trial as tr
    from refinery import kindclf, pipeline

    _need_vm()
    t = pq.read_table(config.RUNS / "home" / "building.parquet", columns=["key", "text", "page_ends", "date",
                                                                         "extractor", "is_truncated"])
    rows = [r for r in t.to_pylist() if r["text"]]
    rows = random.Random(0).sample(rows, min(n_docs, len(rows)))
    fitted = json.loads((tr.OUT / "release_v1.json").read_text("utf-8"))
    rel = tr.release("v1", fitted)
    kinds = kindclf.predict(fasttext.load_model(str(tr.OUT / "kind.bin")), [r["text"] for r in rows])
    per = []
    for r, k in zip(rows, kinds):
        k = list(k)
        t0 = time.perf_counter()
        split.split_document(r["text"], r["page_ends"]).check()
        t1 = time.perf_counter()
        pipeline.program_cands(rel, k[0], r["text"])
        t2 = time.perf_counter()
        pipeline.process(r["key"], r["text"], r["page_ends"], rel, kind_pred=tuple(k), tag_spans={},
                         crawl_date=r.get("date"), extractor=r.get("extractor"), truncated=r.get("is_truncated"))
        t3 = time.perf_counter()
        per.append({"chars": len(r["text"]), "kind": k[0], "split": t1 - t0, "programs_first_kind": t2 - t1,
                    "process": t3 - t2})

    def summary(xs: list[dict]) -> dict:
        n = max(1, len(xs))
        return {"documents": len(xs), "mean_chars": round(sum(x["chars"] for x in xs) / n),
                **{f"{p}_ms": round(1000 * sum(x[p] for x in xs) / n, 3)
                   for p in ("split", "programs_first_kind", "process")},
                "process_ms_median": round(1000 * statistics.median([x["process"] for x in xs]), 3) if xs else None,
                "process_ms_max": round(1000 * max((x["process"] for x in xs), default=0.0), 1)}

    by_len = sorted(per, key=lambda x: x["chars"])
    q = max(1, len(by_len) // 4)
    quartiles = [{"chars_from": c[0]["chars"], "chars_to": c[-1]["chars"], **summary(c)}
                 for c in (by_len[:q], by_len[q:2 * q], by_len[2 * q:3 * q], by_len[3 * q:]) if c]
    by_kind: dict[str, list] = {}
    for x in per:
        by_kind.setdefault(x["kind"], []).append(x)
    kinds_out = sorted(({"kind": kd, **summary(xs)} for kd, xs in by_kind.items()),
                       key=lambda d: -d["process_ms"] * d["documents"])
    # the slowest documents: their share of the whole time
    slow = sorted(per, key=lambda x: -x["process"])
    total = sum(x["process"] for x in per) or 1e-12
    prof = cProfile.Profile()
    prof.enable()
    for r, k in list(zip(rows, kinds))[:profiled]:
        pipeline.process(r["key"], r["text"], r["page_ends"], rel, kind_pred=tuple(k), tag_spans={},
                         crawl_date=r.get("date"), extractor=r.get("extractor"), truncated=r.get("is_truncated"))
    prof.disable()
    funcs, files = own_time(pstats.Stats(prof), top)
    return {"all": summary(per), "by_length": quartiles, "by_kind": kinds_out,
            "slowest_share": {"top_1pct": round(sum(x["process"] for x in slow[:max(1, len(slow) // 100)]) / total, 4),
                              "top_10pct": round(sum(x["process"] for x in slow[:max(1, len(slow) // 10)]) / total,
                                                 4)},
            "slowest": [{"chars": x["chars"], "kind": x["kind"], "process_ms": round(1000 * x["process"], 1),
                         "split_ms": round(1000 * x["split"], 1),
                         "programs_ms": round(1000 * x["programs_first_kind"], 1)} for x in slow[:15]],
            "profiled_documents": min(profiled, len(rows)), "top_by_own_time": funcs, "files_by_own_time": files}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("parts", "read", "split", "tier", "pipeline"))
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--files", type=int, default=6)
    ap.add_argument("--docs", type=int, default=200)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        r = {"parts": lambda: parts(a.shards), "read": lambda: read(a.files),
             "split": lambda: split_profile(a.docs), "tier": lambda: tier_profile(a.shards),
             "pipeline": lambda: pipeline_profile(a.docs)}[a.what]()
    except Exception as exc:  # noqa: BLE001  a profile informs, so its failure is recorded and the chain goes on
        import traceback

        r = {"error": f"{type(exc).__name__}: {exc}"[:2000], "trace": traceback.format_exc()[-4000:]}
    (OUT / f"profile_{a.what}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r)[:3000])


if __name__ == "__main__":
    main()
