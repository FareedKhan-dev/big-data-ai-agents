"""scripts/loop3.py: loop 3 of the plan (Stage 2, the 'release' sub-cap, cap 120), from session B's hard documents to
version 2's programs. It runs once session B's results are home (runs/session_b/runs/hard/hard.parquet).

  loop3.py check     no requests: the inputs, the hard documents by kind, and each step's worst case against what is
                     left of the sub-cap
  loop3.py labels    Reader A (3.8-27B) core labels with kinds on every hard document (jobs of CHUNK documents), then
                     kind labels on up to KIND_SAMPLE of them per kind, in a seeded order among the documents Reader A
                     gives that kind. Artifact hard_labels {core, kind (kind -> rows), schemas (the version used)}
  loop3.py tickets   refinery/loop3's comparison and groups, then the Failure Analyst on each group. Artifact tickets
                     {table (outcomes per field), total failures, clusters, tickets}
  loop3.py repairs   per kind with a program_gap or new_layout ticket, loop 2's rounds from version 1's programs on
                     the kind's Engineer documents plus its hard documents, decided on its repair documents plus the
                     held-out hard ones. Artifact programs_v2 {kind -> programs, repaired, scores before and after,
                     tickets}, with the page reader's priorities and the sub-kinds proposed
  loop3.py report    no requests: runs/loop3/report.md, every ticket and every repaired program, for the review

A new sub-kind is reported and not made: a split needs its own pool of labelled documents, schema and programs,
which the hard documents alone cannot give. Every request is cached and every unit is a Conductor job, so a stopped
run resumes; a step refuses to start when its worst case does not fit what is left of the sub-cap.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyarrow.parquet as pq  # noqa: E402

from refinery import clients, config, kind_fields, labelling, loop3, readers  # noqa: E402
from refinery.conductor import Conductor  # noqa: E402
from refinery.docs import stream  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HARD = config.RUNS / "session_b" / "runs" / "hard" / "hard.parquet"
OUT = config.RUNS / "loop3"
CHUNK, KIND_SAMPLE = 250, 40
CHEAP, MAX37 = config.QWEN_PRICE[config.READER_A], config.QWEN_PRICE[config.QMAX37]
HARD_COLUMNS = ["key", "text", "page_ends", "date", "extractor", "is_truncated", "kind", "kind_p", "failed", "v1"]


def need(c: Conductor, name: str):
    try:
        return c.artifact(name)[1]
    except KeyError:
        sys.exit(f"no {name} artifact yet: run the step that writes it first")


def left(store: clients.Store) -> float:
    return config.QWEN_SUBCAPS[loop3.ROLE] - store.spent("qwen", loop3.ROLE)


def fits(store: clients.Store, worst: float, what: str) -> None:
    room = left(store)
    print(f"{what}: worst case {worst:.1f} credits, {room:.1f} left of the '{loop3.ROLE}' sub-cap")
    if worst > room:
        sys.exit(f"{what} could cross the '{loop3.ROLE}' sub-cap: not started")


def load_hard(path: Path | None = None) -> list[dict]:
    path = path or HARD  # read when called, so a test or a rerun can point it elsewhere
    if not path.exists():
        sys.exit(f"{path} is not home yet: session B writes it")
    return pq.read_table(path, columns=HARD_COLUMNS).to_pylist()


def as_doc(r: dict) -> readers.Doc:
    return readers.Doc(key=r["key"], text=r["text"], page_ends=r["page_ends"], crawl_date=r["date"])


def schemas_now(c: Conductor) -> tuple[int, dict]:
    v, sch = c.artifact("schemas")
    return v, {s["kind"]: s for s in sch}


def kind_sample(core: list[dict], kind: str) -> list[str]:
    keys = sorted(r["key"] for r in core if r.get("kind") == kind)
    return stream(config.DRAW_SEED, f"loop3/kind_sample/{kind}").sample(keys, len(keys))[:KIND_SAMPLE]


def step_labels(c: Conductor, store: clients.Store, qwen, hard: list[dict]) -> None:
    final = need(c, "kinds_final")["kinds"]
    by_name = {k["name"]: k for k in final}
    sv, sch = schemas_now(c)
    docs = {r["key"]: as_doc(r) for r in hard}
    keys = [r["key"] for r in hard]
    chunks = [keys[i:i + CHUNK] for i in range(0, len(keys), CHUNK)]
    worst_core = 1.5 * CHEAP * len(readers.packs([docs[k] for k in keys]))
    worst_kind = 1.5 * CHEAP * sum(1 for s in sch.values() if s["fields"]) * math.ceil(
        KIND_SAMPLE / readers.PACK_DOCS_KIND)
    for i, ch in enumerate(chunks):
        c.add(f"hard_labels/core/{i:03d}", "hard_core", {"keys": ch})
    pending = [i for i in range(len(chunks)) if c.job(f"hard_labels/core/{i:03d}")["state"] != "done"]
    fits(store, worst_core * len(pending) / max(1, len(chunks)) + worst_kind,
         f"labels: {len(pending)} of {len(chunks)} core chunks, then kind fields")

    def core_work(p):
        rows, log = labelling.label(qwen, config.READER_A, [docs[k] for k in p["keys"]], role=loop3.ROLE,
                                    kinds=final, run="hard_labels/core", workers=4)
        return {"rows": rows, "requests": len(log)}

    print(f"core jobs {c.run_parallel('hard_core', core_work, workers=2)}")
    jobs = [c.job(f"hard_labels/core/{i:03d}") for i in range(len(chunks))]
    if any(j["state"] != "done" for j in jobs):
        print("core labels not complete: nothing written")
        return
    core = [r for j in jobs for r in j["result"]["rows"]]
    todo = {k: kind_sample(core, k) for k, s in sch.items() if s["fields"]}
    todo = {k: v for k, v in todo.items() if v}
    for k, ks in todo.items():
        c.add(f"hard_labels/kind/{k}", "hard_kind", {"kind": k, "keys": ks, "schemas": sv})

    def kind_work(p):
        if p["schemas"] != sv:
            raise RuntimeError(f"planned on schemas v{p['schemas']}, now v{sv}")
        rows, log = kind_fields.label_kind(qwen, config.READER_A, by_name[p["kind"]], sch[p["kind"]]["fields"],
                                           [docs[k] for k in p["keys"]], role=loop3.ROLE,
                                           run=f"hard_labels/{p['kind']}", workers=1)
        return {"rows": rows, "requests": len(log)}

    print(f"kind jobs {c.run_parallel('hard_kind', kind_work, workers=4)}")
    kj = {k: c.job(f"hard_labels/kind/{k}") for k in todo}
    if any(j["state"] != "done" for j in kj.values()):
        print("kind labels not complete: nothing written")
        return
    v = c.put_artifact("hard_labels", {"core": core, "kind": {k: j["result"]["rows"] for k, j in kj.items()},
                                       "schemas": sv}, note=f"{len(core)} core rows, {len(kj)} kinds")
    print(f"hard_labels v{v}: {len(core)} documents, kind labels for {len(kj)} kinds; '{loop3.ROLE}' credits "
          f"{store.spent('qwen', loop3.ROLE):.1f} of {config.QWEN_SUBCAPS[loop3.ROLE]}")


def labels_by_key(lab: dict) -> tuple[dict, dict, dict]:
    """Core rows, kind rows and both merged, each by key."""
    core = {r["key"]: r for r in lab["core"]}
    kind = {r["key"]: r for rows in lab["kind"].values() for r in rows}
    merged = {k: {**core.get(k, {}), **{f: v for f, v in kind.get(k, {}).items() if f not in ("key", "kind")}}
              for k in set(core) | set(kind)}
    return core, kind, merged


def kind_types(sch: dict) -> dict[str, dict[str, str]]:
    return {k: {f["name"]: f["type"] for f in s["fields"]} for k, s in sch.items()}


def step_tickets(c: Conductor, store: clients.Store, qwen, hard: list[dict]) -> None:
    lab = need(c, "hard_labels")
    sv, sch = schemas_now(c)
    if lab["schemas"] != sv:
        sys.exit(f"the hard labels used schemas v{lab['schemas']}, the latest is v{sv}")
    core, kind, merged = labels_by_key(lab)
    per = loop3.outcomes(hard, core, kind, kind_types(sch))
    groups, total = loop3.clusters(per)
    for g in groups:
        c.add(f"tickets/{g['kind']}/{g['field']}/{g['outcome']}", "tickets", {"cluster": g["id"], "n": g["n"]})
    pending = [g for g in groups if c.job(f"tickets/{g['kind']}/{g['field']}/{g['outcome']}")["state"] != "done"]
    fits(store, CHEAP * len(pending), f"tickets for {len(pending)} of {len(groups)} groups ({total} failures)")
    docs = {r["key"]: as_doc(r) for r in hard}
    v1 = {r["key"]: json.loads(r["v1"]) for r in hard}
    by_id = {g["id"]: g for g in groups}

    def work(p):
        g = by_id[p["cluster"]]
        if g["n"] != p["n"]:
            raise RuntimeError(f"group {g['id']} changed since it was planned")
        return loop3.analyse(qwen, g, docs, v1, merged, run=f"tickets/{g['kind']}/{g['field']}/{g['outcome']}")

    counts = c.run_parallel("tickets", work, workers=8)
    jobs = [c.job(f"tickets/{g['kind']}/{g['field']}/{g['outcome']}") for g in groups]
    tickets = [j["result"] for j in jobs if j["state"] == "done"]
    v = c.put_artifact("tickets", {"table": loop3.outcome_table(per), "total": total, "clusters": groups,
                                   "tickets": tickets, "schemas": sv}, note=f"{len(tickets)} of {len(groups)} groups")
    kinds_of = {}
    for t in tickets:
        kinds_of[t["type"]] = kinds_of.get(t["type"], 0) + 1
    print(f"tickets v{v}: {len(tickets)} of {len(groups)} groups; by type {kinds_of}; jobs {counts}")


def step_repairs(c: Conductor, store: clients.Store, qwen, hard: list[dict]) -> None:
    t = need(c, "tickets")
    v1 = need(c, "programs")
    sv, sch = schemas_now(c)
    if t["schemas"] != sv:
        sys.exit(f"the tickets used schemas v{t['schemas']}, the latest is v{sv}")
    final = {k["name"]: k for k in need(c, "kinds_final")["kinds"]}
    pools, lab = need(c, "kind_pools"), need(c, "hard_labels")
    core_tr = {r["key"]: r for r in need(c, "core_training")}
    kind_tr = {k: {r["key"]: r for r in v["a"]} for k, v in need(c, "kind_labels").items()}
    hcore, hkind, _ = labels_by_key(lab)
    by_kind: dict[str, list[dict]] = {}
    for x in t["tickets"]:
        if x["type"] in loop3.REPAIRABLE and (v1.get(x["kind"]) or {}).get("programs"):
            by_kind.setdefault(x["kind"], []).append(x)
    for k in by_kind:
        c.add(f"repairs/{k}", "repairs", {"kind": k})
    pending = [k for k in by_kind if c.job(f"repairs/{k}")["state"] != "done"]
    fits(store, len(pending) * loop3.MAX_ROUNDS * (MAX37 + CHEAP), f"repairs for {len(pending)} kinds")
    hdocs = {r["key"]: as_doc(r) for r in hard}
    keys = sorted({x for k in by_kind for part in ("engineer", "repairs") for x in pools[k][part]})
    tdocs = {d.key: d for d in labelling.load_pool("training", keys=keys)}

    def work(p):
        k, pool = p["kind"], pools[p["kind"]]
        mine = sorted(key for key, r in hcore.items() if r.get("kind") == k)
        agents, held = loop3.split_hard(mine, k)
        train = ([(tdocs[x], core_tr.get(x), kind_tr.get(k, {}).get(x)) for x in pool["engineer"]]
                 + [(hdocs[x], hcore.get(x), hkind.get(x)) for x in agents])
        val = ([(tdocs[x], core_tr.get(x), kind_tr.get(k, {}).get(x)) for x in pool["repairs"]]
               + [(hdocs[x], hcore.get(x), hkind.get(x)) for x in held])
        return loop3.repair_kind(qwen, final[k], sch.get(k), v1[k]["programs"], by_kind[k], train, val,
                                 run=f"repairs/{k}")

    counts = c.run_parallel("repairs", work, workers=4)
    out = {}
    for k, r in v1.items():
        job = c.job(f"repairs/{k}") if k in by_kind else None
        if job and job["state"] == "done":
            res = job["result"]
            changed = repaired(r["programs"], res["programs"])
            out[k] = {"programs": res["programs"] if changed else r["programs"], "repaired": changed,
                      "before": res["before"], "after": res["after"], "tickets": res["tickets"], "log": res["log"]}
        else:
            out[k] = {"programs": r["programs"], "repaired": False, "before": None, "after": None,
                      "tickets": [x["cluster"] for x in by_kind.get(k, [])], "log": []}
    release = {"programs": out, "page_priority": loop3.page_priority(t["tickets"]),
               "sub_kinds": [x for x in t["tickets"] if x["type"] == "new_sub_kind"], "schemas": sv}
    v = c.put_artifact("programs_v2", release, note=f"{sum(o['repaired'] for o in out.values())} kinds repaired")
    print(f"programs_v2 v{v}: repaired {sorted(k for k, o in out.items() if o['repaired'])}; jobs {counts}; "
          f"'{loop3.ROLE}' credits {store.spent('qwen', loop3.ROLE):.1f} of {config.QWEN_SUBCAPS[loop3.ROLE]}")


def repaired(before: list[dict], after: list[dict]) -> bool:
    """A kind is repaired when one of its programs differs from version 1's (a version number alone says nothing:
    loop 2 already raised it)."""
    was = {p["program"]["name"]: p["program"] for p in before}
    return any(was.get(p["program"]["name"]) != p["program"] for p in after)


def step_report(c: Conductor) -> None:
    t = need(c, "tickets")
    lines = ["# Loop 3: tickets and repairs", "", f"Failures: {t['total']}; groups with a ticket: {len(t['clusters'])}",
             "", "## Outcomes per field", ""]
    for f, row in t["table"].items():
        lines.append(f"- {f}: " + ", ".join(f"{o} {n}" for o, n in row.items() if n))
    lines += ["", "## Tickets", ""]
    for x in t["tickets"]:
        lines += [f"### {x['cluster']} {x['kind']} / {x['field']} / {x['outcome']} ({x['n']}): {x['type']}", "",
                  f"Cause: {x['cause']}", "", f"Action: {x['action']}", "", f"Documents: {', '.join(x['documents'])}",
                  ""]
    try:
        rel = c.artifact("programs_v2")[1]
    except KeyError:
        rel = None
    if rel:
        lines += ["## Repaired programs", ""]
        for k, o in sorted(rel["programs"].items()):
            if not o["repaired"]:
                continue
            lines += [f"### {k}", "", f"Repair-set mean F1 before {o['before']}, after {o['after']}", ""]
            for item in o["programs"]:
                p = item["program"]
                lines += [f"#### {p['name']} (version {p['version']})", "", "```json",
                          json.dumps({"patterns": p["patterns"], "fields": p["fields"]}, ensure_ascii=False,
                                     indent=1), "```", "", "```python", p["chooser"], "```", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT / 'report.md'}")


def step_check(c: Conductor, store: clients.Store) -> None:
    have = {}
    for name in ("programs", "schemas", "hard_labels", "tickets", "programs_v2"):
        try:
            have[name] = c.artifact(name)[0]
        except KeyError:
            have[name] = None
    print(f"artifacts (latest version): {have}; '{loop3.ROLE}' left {left(store):.1f}")
    if HARD.exists():
        kinds = pq.read_table(HARD, columns=["kind"])["kind"].to_pylist()
        print(f"hard documents {len(kinds)}; by kind " + ", ".join(
            f"{k} {kinds.count(k)}" for k in sorted(set(map(str, kinds)), key=lambda x: -kinds.count(x))))
    else:
        print(f"{HARD} is not home yet")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("check", "labels", "tickets", "repairs", "report"))
    a = ap.parse_args(argv)
    c, store = Conductor(), clients.Store()
    if a.step == "check":
        return step_check(c, store)
    if a.step == "report":
        return step_report(c)
    hard = load_hard()
    qwen = clients.QwenClient(store)
    {"labels": step_labels, "tickets": step_tickets, "repairs": step_repairs}[a.step](c, store, qwen, hard)


if __name__ == "__main__":
    main()
