"""refinery/rehearsal.py: the plumbing rehearsal: documents through stand-in parts into clean tables, resumable.

Session A runs 2,000 building documents through the real splitter and ledger, a stand-in kind and the stand-in
program, the grounding guard, and the store, as Conductor jobs of JOB_DOCS documents each. A run killed in the
middle must resume to exactly the output of a run never killed (the plan's verification). Session B repeats it
with the real parts.

Every job writes its rows to its own parquet file through a temporary name and a rename, so a killed job leaves
no half file, and the same input always gives the same rows.
"""

from __future__ import annotations

import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import conductor, programs, split

JOB_DOCS = 100


def process(keys: list[str], texts: list[str], page_ends: list, cp: programs.Compiled) -> list[dict]:
    """One job's documents: split and ledger, programs, the grounding guard, one row each."""
    rows = []
    for k, t, pe in zip(keys, texts, page_ends):
        sp = split.split_document(t, pe)
        sp.check()
        res, st = cp.run(t)
        fields = {}
        for f, x in sorted(res.items()):
            if x is None:
                continue
            grounded = 0 <= x.start < x.end <= len(t)
            fields[f] = {"value": x.value, "start": x.start, "end": x.end, "grounded": grounded}
            if not grounded:  # the guard: a value with no place in the text is never stored
                raise AssertionError(f"{k}: field {f} has no place in the text")
        totals = sp.totals()
        rows.append({"key": k, "chars": len(t), "blocks": len(sp.blocks), "tables": len(sp.tables),
                     "sections": len(sp.sections),
                     "ledger": [{"kind": kind, "chars": n} for kind, n in sorted(totals.items())],
                     "fields": [{"field": f, "value": v["value"], "start": v["start"], "end": v["end"]}
                                for f, v in fields.items()],
                     "char_scans": st.char_scans})
    return rows


def plan(c: conductor.Conductor, keys: list[str], job_docs: int | None = None) -> list[str]:
    """One Conductor job per JOB_DOCS documents (read when called), in key order; planning again changes nothing."""
    job_docs = JOB_DOCS if job_docs is None else job_docs
    ids = []
    for i in range(0, len(keys), job_docs):
        j = f"rehearsal/{i // job_docs:04d}"
        c.add(j, "rehearsal", {"first": i, "count": min(job_docs, len(keys) - i)})
        ids.append(j)
    return ids


def run(c: conductor.Conductor, table: pa.Table, out: Path, p: programs.Program, kill_after: int | None = None) -> dict:
    """Process every pending job; with kill_after, the process dies hard inside that job (for the rehearsal)."""
    keys, texts, pes = table["key"].to_pylist(), table["text"].to_pylist(), table["page_ends"].to_pylist()
    cp = programs.Compiled(p)
    out.mkdir(parents=True, exist_ok=True)
    done = [0]

    def work(payload: dict) -> dict:
        a, n = payload["first"], payload["count"]
        if kill_after is not None and done[0] == kill_after:
            os._exit(9)  # a hard kill: no cleanup, the job stays `running` until the next Conductor recovers it
        rows = process(keys[a:a + n], texts[a:a + n], pes[a:a + n], cp)
        path = out / f"{a:07d}.parquet"
        tmp = path.with_name(path.name + ".tmp")
        pq.write_table(pa.Table.from_pylist(rows), tmp)
        tmp.replace(path)
        done[0] += 1
        return {"rows": len(rows), "file": path.name}

    plan(c, keys)
    return c.run("rehearsal", work)


def collect(out: Path) -> pa.Table:
    """Every job's rows in key order: what two runs are compared on."""
    return pa.concat_tables([pq.read_table(p) for p in sorted(out.glob("*.parquet"))]).sort_by("key")
