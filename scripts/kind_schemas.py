"""scripts/kind_schemas.py: Stage 1 after the core labels, from the final kinds to each kind's own labelled fields.

  kind_schemas.py merge    kinds with fewer than kinds.MIN_KIND_DOCS training documents join a broader kind
                           (the Taxonomist, one request; the 'kinds' sub-cap). Artifact kinds_final:
                           {kinds, mapping (old name -> final name), counts}
  kind_schemas.py pools    no requests: up to 160 training documents per final kind in a seeded order, split 100 for
                           the Engineer, 30 to decide repairs and 30 sealed for the kind-field calibration.
                           Artifact kind_pools
  kind_schemas.py schemas  per kind: the Schema Architect on 4 Engineer documents and the survey's facts, then the
                           Loss Auditor on 16 more and on 8 after that, each round followed by a revision when it found
                           gaps that hold up ('kinds' sub-cap). Artifact schemas
  kind_schemas.py repair   the schema contract (D27): code's findings and the review's (tools/review_aids/
                           schema_findings.py), then one Architect request per kind that has any ('kinds' sub-cap);
                           a field that still breaks the contract is dropped with its reason. A new version of the
                           schemas artifact, each kind with its contract record {findings, notes, dropped, base}
  kind_schemas.py refill   the review's drops of repaired fields that still break the contract in substance (AFTER_REPAIR),
                           then one Architect request for new fields for each kind left with fewer than
                           schemas.MIN_FIELDS ('kinds' sub-cap). A new version of the schemas artifact
  kind_schemas.py labels   Reader A (3.8-27B) on all 160 of every pool and Reader B (3.8-Flash-Next) on the 30
                           sealed, in packs of 8 ('kind_labels' sub-cap; the readers chosen on the review, D22).
                           Artifact kind_labels
  kind_schemas.py coverage no requests, after the labels: a field stays only when Reader A found it in at least
                           COVER_SHARE of its kind's labelled documents (and COVER_MIN of them), and when its values
                           do not repeat a core field's (the same value, by the sealed rules, in REPEAT_SHARE or more
                           of at least REPEAT_MIN documents where both were found). A new version of the schemas
                           artifact, each kind with its coverage record; loop 2 reads it
  kind_schemas.py check    no requests: what each step would do, and its worst-case credits against what is left

A step refuses to start when its worst case does not fit what is left of its sub-cap, so a stage is never left
half done by the guard. Every request is cached and every step is a set of Conductor jobs, so a stopped run resumes.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from refinery import clients, config, kind_fields, kinds, labelling, matching, readers, schemas  # noqa: E402
from refinery.conductor import Conductor  # noqa: E402
from refinery.docs import stream  # noqa: E402
from tools.review_aids.schema_findings import AFTER_REPAIR, extra_findings  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ENGINEER, REPAIRS, SEALED = 100, 30, 30
POOL = ENGINEER + REPAIRS + SEALED
ROUND_DOCS = (16, 8)  # Loss Auditor documents per round, from the Engineer's 100 after the Architect's 4
REFILL_DOCS = 8  # documents a refill request reads, the first of the Engineer's 100
COVER_SHARE, COVER_MIN = 0.10, 8  # the plan's rule for a field: at least 10% of the kind's documents need it
REPEAT_SHARE, REPEAT_MIN = 0.90, 8
CORE_CHECKED = ("title", "issuer", "date", "identifier", "place")
COMPARABLE = {"text": ("title", "issuer", "place"), "identifier": ("identifier",), "date": ("date",)}
MAX37, CHEAP = config.QWEN_PRICE[config.QMAX37], config.QWEN_PRICE[config.READER_A]


def need(c: Conductor, name: str):
    try:
        return c.artifact(name)[1]
    except KeyError:
        sys.exit(f"no {name} artifact yet: run the step that writes it first")


def left(store: clients.Store, role: str) -> float:
    return config.QWEN_SUBCAPS[role] - store.spent("qwen", role)


def fits(store: clients.Store, role: str, worst: float, what: str) -> None:
    room = left(store, role)
    print(f"{what}: worst case {worst:.1f} credits, {room:.1f} left of the '{role}' sub-cap")
    if worst > room:
        sys.exit(f"{what} could cross the '{role}' sub-cap: not started")


def final_kinds(c: Conductor) -> tuple[list[dict], dict[str, str]]:
    k = need(c, "kinds_final")
    return k["kinds"], k["mapping"]


def schema_worst(n_kinds: int) -> float:
    packs = sum(-(-d // schemas.AUDIT_PACK) for d in ROUND_DOCS)
    return n_kinds * (MAX37 * (1 + len(ROUND_DOCS)) + CHEAP * packs)


def label_worst(pools: dict) -> float:
    a = sum(-(-len(p["engineer"] + p["repairs"] + p["sealed"]) // readers.PACK_DOCS_KIND) for p in pools.values())
    b = sum(-(-len(p["sealed"]) // readers.PACK_DOCS_KIND) for p in pools.values())
    return 1.5 * CHEAP * (a + b)  # half again for re-asks


def step_merge(c: Conductor, store: clients.Store, qwen) -> None:
    ks = need(c, "kinds")
    counts = Counter(r["kind"] for r in need(c, "core_training") if r.get("kind"))
    fits(store, "kinds", MAX37, "merge")
    final, mapping = kinds.merge_rare(qwen, ks, dict(counts))
    c.put_artifact("kinds_final", {"kinds": final, "mapping": mapping, "counts": dict(counts)},
                   note=f"{len(ks)} kinds to {len(final)}")
    moved = {o: n for o, n in mapping.items() if o != n}
    print(f"kinds {len(ks)} -> {len(final)}; merged {moved}")


def step_pools(c: Conductor) -> dict:
    final, mapping = final_kinds(c)
    by_kind: dict[str, list[str]] = {}
    for r in need(c, "core_training"):
        k = mapping.get(r.get("kind") or "")
        if k and k != kinds.OTHER:
            by_kind.setdefault(k, []).append(r["key"])
    pools = {}
    for k in final:
        keys = sorted(by_kind.get(k["name"], []))
        if k["name"] == kinds.OTHER:
            continue
        order = stream(config.DRAW_SEED, f"kind_pool/{k['name']}").sample(keys, len(keys))[:POOL]
        pools[k["name"]] = {"available": len(keys), "engineer": order[:ENGINEER],
                            "repairs": order[ENGINEER:ENGINEER + REPAIRS], "sealed": order[ENGINEER + REPAIRS:POOL]}
    c.put_artifact("kind_pools", pools, note=f"{len(pools)} kinds, up to {POOL} documents each")
    short = {k: p["available"] for k, p in pools.items() if p["available"] < POOL}
    print(f"pools for {len(pools)} kinds; under {POOL}: {short or 'none'}")
    return pools


def one_schema(qwen, kind: dict, facts: list[str], docs: dict, engineer: list[str]) -> dict:
    samples = [docs[k] for k in engineer[:schemas.SAMPLE_DOCS]]
    run = f"schema/{kind['name']}"
    sch = schemas.architect(qwen, kind, facts, samples, run=run)
    rounds, start = [], schemas.SAMPLE_DOCS
    for n in ROUND_DOCS:
        keys = engineer[start:start + n]
        start += n
        if not keys:
            break
        gaps = schemas.audit(qwen, sch, [docs[k] for k in keys], run=run)
        sch, notes = schemas.revise(qwen, sch, gaps, keys, run=run)
        rounds.append({"docs": len(keys), "gaps": gaps, "notes": notes})
    return {**sch, "rounds": rounds}


def step_schemas(c: Conductor, store: clients.Store, qwen) -> None:
    final, mapping = final_kinds(c)
    pools = need(c, "kind_pools")
    old_kinds = need(c, "kinds")
    notes = [n for n in need(c, "survey_notes") if n.get("ok")]  # loop 1 numbered only the usable notes
    ids_of: dict[str, list[str]] = {}
    for k in old_kinds:
        ids_of.setdefault(mapping.get(k["name"], k["name"]), []).extend(k.get("notes") or [])
    todo = [k for k in final if k["name"] in pools]
    pending = [k for k in todo if c.add(f"schema/{k['name']}", "schemas", {"kind": k["name"]})
               or c.job(f"schema/{k['name']}")["state"] != "done"]
    fits(store, "kinds", schema_worst(len(pending)), f"schemas for {len(pending)} kinds")
    keys = sorted({k for p in pools.values() for k in p["engineer"]})
    docs = {d.key: d for d in labelling.load_pool("training", keys=keys)}
    by_name = {k["name"]: k for k in todo}

    def work(p):
        k = by_name[p["kind"]]
        return one_schema(qwen, k, schemas.facts_of(notes, ids_of.get(k["name"], [])), docs,
                          pools[k["name"]]["engineer"])

    counts = c.run_parallel("schemas", work)
    out = [c.job(f"schema/{k['name']}")["result"] for k in todo if c.job(f"schema/{k['name']}")["state"] == "done"]
    c.put_artifact("schemas", out, note=f"{len(out)} of {len(todo)} kinds")
    for s in out:
        print(f"{s['kind']}: {len(s['fields'])} fields; problems {s['problems'][:3]}; "
              f"gaps by round {[len(r['gaps']) for r in s['rounds']]}")
    print(f"jobs {counts}; 'kinds' credits {store.spent('qwen', 'kinds'):.1f} of {config.QWEN_SUBCAPS['kinds']}")


def step_repair(c: Conductor, store: clients.Store, qwen) -> None:
    final, _ = final_kinds(c)
    by_name = {k["name"]: k for k in final}
    base_v, base = c.artifact("schemas")
    if any("contract" in s for s in base):  # a rerun would rebuild an older version over the review and refill
        sys.exit(f"schemas v{base_v} has been through the contract already: nothing to repair")
    pools = need(c, "kind_pools")
    found = {s["kind"]: schemas.merged_findings(s["fields"], extra_findings(s["kind"])) for s in base}
    todo = [s for s in base if found[s["kind"]]]
    pending = [s for s in todo if c.add(f"schema_repair/{s['kind']}", "schema_repair",
                                        {"kind": s["kind"], "base": base_v})
               or c.job(f"schema_repair/{s['kind']}")["state"] != "done"]
    fits(store, "kinds", MAX37 * len(pending), f"contract repairs for {len(pending)} of {len(base)} kinds")
    keys = sorted({k for s in todo for k in pools[s["kind"]]["engineer"][:schemas.SAMPLE_DOCS]})
    docs = {d.key: d for d in labelling.load_pool("training", keys=keys)}
    by_kind = {s["kind"]: s for s in base}

    def work(p):
        if p["base"] != base_v:
            raise RuntimeError(f"planned on schemas v{p['base']}, the base is now v{base_v}")
        s = by_kind[p["kind"]]
        samples = [docs[k] for k in pools[p["kind"]]["engineer"][:schemas.SAMPLE_DOCS]]
        return schemas.repair(qwen, by_name[p["kind"]], s, samples, run=f"schema_repair/{p['kind']}",
                              extra=extra_findings(p["kind"]))

    counts = c.run_parallel("schema_repair", work)
    out = []
    for s in base:
        rec = {"fields": s["fields"], "findings": {}, "notes": [], "dropped": {}}
        if found[s["kind"]]:
            job = c.job(f"schema_repair/{s['kind']}")
            if job["state"] != "done":
                print(f"{s['kind']}: repair {job['state']}; nothing written")
                return
            rec = job["result"]
        out.append({**s, "fields": rec["fields"], "contract": {"base": base_v, "findings": rec["findings"],
                                                               "notes": rec["notes"], "dropped": rec["dropped"]}})
    v = c.put_artifact("schemas", out, note=f"contract repair of v{base_v}")
    for s in out:
        k = s["contract"]
        print(f"{s['kind']}: {len(s['fields'])} fields; {len(k['findings'])} with findings; "
              f"dropped {sorted(k['dropped'])}")
    print(f"schemas v{v}; jobs {counts}; 'kinds' credits {store.spent('qwen', 'kinds'):.1f} of "
          f"{config.QWEN_SUBCAPS['kinds']}")


def kind_facts(c: Conductor) -> dict[str, list[str]]:
    """The survey's noted facts for each final kind, through the notes the Taxonomist gave its old kinds."""
    final, mapping = final_kinds(c)
    notes = [n for n in need(c, "survey_notes") if n.get("ok")]  # loop 1 numbered only the usable notes
    ids_of: dict[str, list[str]] = {}
    for k in need(c, "kinds"):
        ids_of.setdefault(mapping.get(k["name"], k["name"]), []).extend(k.get("notes") or [])
    return {k["name"]: schemas.facts_of(notes, ids_of.get(k["name"], [])) for k in final}


def step_refill(c: Conductor, store: clients.Store, qwen) -> None:
    final, _ = final_kinds(c)
    by_name = {k["name"]: k for k in final}
    base_v, base = c.artifact("schemas")
    if not all("contract" in s for s in base) or any("refill" in s["contract"] for s in base):
        sys.exit(f"schemas v{base_v} is not a contract repair's output: run repair (and refill only once)")
    reviewed = []
    for s in base:
        drops = {name: why for (k, name), why in AFTER_REPAIR.items() if k == s["kind"]}
        missing = sorted(set(drops) - {f["name"] for f in s["fields"]})
        if missing:
            sys.exit(f"{s['kind']}: review drops for fields it does not have: {missing}")
        reviewed.append({**s, "fields": [f for f in s["fields"] if f["name"] not in drops], "_drops": drops})
    todo = {s["kind"] for s in reviewed if len(s["fields"]) < schemas.MIN_FIELDS}
    pending = [k for k in sorted(todo) if c.add(f"schema_refill/{k}", "schema_refill", {"kind": k, "base": base_v})
               or c.job(f"schema_refill/{k}")["state"] != "done"]
    fits(store, "kinds", MAX37 * len(pending), f"refills for {len(pending)} kinds under {schemas.MIN_FIELDS} fields")
    pools, facts = need(c, "kind_pools"), kind_facts(c)
    keys = sorted({k for name in todo for k in pools[name]["engineer"][:REFILL_DOCS]})
    docs = {d.key: d for d in labelling.load_pool("training", keys=keys)}
    by_kind = {s["kind"]: s for s in reviewed}

    def work(p):
        if p["base"] != base_v:
            raise RuntimeError(f"planned on schemas v{p['base']}, the base is now v{base_v}")
        samples = [docs[k] for k in pools[p["kind"]]["engineer"][:REFILL_DOCS]]
        return schemas.refill(qwen, by_name[p["kind"]], by_kind[p["kind"]], samples, facts[p["kind"]],
                              run=f"schema_refill/{p['kind']}")

    counts = c.run_parallel("schema_refill", work)
    out = []
    for s in reviewed:
        fields, refill = s["fields"], None
        if s["kind"] in todo:
            job = c.job(f"schema_refill/{s['kind']}")
            if job["state"] != "done":
                print(f"{s['kind']}: refill {job['state']}; nothing written")
                return
            fields, refill = job["result"]["fields"], {k: job["result"][k] for k in ("notes", "dropped")}
        rec = {k: v for k, v in s.items() if k != "_drops"}
        out.append({**rec, "fields": fields,
                    "contract": {**s["contract"], "review_dropped": s["_drops"], "refill": refill}})
    v = c.put_artifact("schemas", out, note=f"review drops and refills of v{base_v}")
    for s in out:
        k = s["contract"]
        print(f"{s['kind']}: {len(s['fields'])} fields; review dropped {sorted(k['review_dropped'])}; "
              f"refill {k['refill']['notes'] if k['refill'] else '-'}")
    print(f"schemas v{v}; jobs {counts}; 'kinds' credits {store.spent('qwen', 'kinds'):.1f} of "
          f"{config.QWEN_SUBCAPS['kinds']}")


def coverage(field: dict, rows: list[dict], core: dict[str, dict]) -> dict:
    """How often Reader A's labels state one kind field, and whether its values repeat a core field's."""
    name, n = field["name"], len(rows)
    status = Counter((r.get(name) or {}).get("status", "missing") for r in rows)
    need_docs = max(COVER_MIN, math.ceil(round(COVER_SHARE * n, 6)))
    repeats = None
    for cf in COMPARABLE.get(field["type"], ()):
        both = [(r[name]["value"], core[r["key"]][cf]["value"]) for r in rows
                if (r.get(name) or {}).get("status") == "found" and r["key"] in core
                and (core[r["key"]].get(cf) or {}).get("status") == "found"]
        same = sum(matching.same(cf, v, cv) for v, cv in both)
        if len(both) >= REPEAT_MIN and same >= REPEAT_SHARE * len(both):
            repeats = {"core": cf, "same": same, "both": len(both)}
            break
    found = status.get("found", 0)
    why = ("" if found >= need_docs and not repeats else
           f"found in {found} of {n}, under {need_docs}" if found < need_docs else
           f"repeats {repeats['core']}: the same value in {repeats['same']} of {repeats['both']}")
    return {"n": n, "status": dict(status), "found": found, "rate": round(found / n, 4) if n else 0.0,
            "need": need_docs, "repeats": repeats, "kept": not why, "why": why}


def step_coverage(c: Conductor) -> None:
    base_v, base = c.artifact("schemas")
    if not all("refill" in (s.get("contract") or {}) for s in base) or any("coverage" in s for s in base):
        sys.exit(f"schemas v{base_v} is not the refill's output: run repair and refill first (coverage runs once)")
    labels = need(c, "kind_labels")
    missing = [s["kind"] for s in base if s["fields"] and s["kind"] not in labels]
    if missing:
        sys.exit(f"no kind labels for {missing}: run labels first")
    core = {r["key"]: r for r in need(c, "core_training")}
    out = []
    for s in base:
        rows = (labels.get(s["kind"]) or {}).get("a") or []
        cov = {f["name"]: coverage(f, rows, core) for f in s["fields"]}
        out.append({**s, "fields": [f for f in s["fields"] if cov[f["name"]]["kept"]],
                    "coverage": {"base": base_v, "fields": cov}})
        kept = [f"{n} {v['found']}" for n, v in cov.items() if v["kept"]]
        gone = {n: v["why"] for n, v in cov.items() if not v["kept"]}
        print(f"{s['kind']}: kept {len(kept)} of {len(cov)} ({', '.join(kept)}); dropped {gone}")
    v = c.put_artifact("schemas", out, note=f"coverage of v{base_v} on the kind labels")
    print(f"schemas v{v}: {sum(len(s['fields']) for s in out)} fields in {sum(1 for s in out if s['fields'])} kinds")


def step_labels(c: Conductor, store: clients.Store, qwen) -> None:
    final, _ = final_kinds(c)
    pools = need(c, "kind_pools")
    sch = {s["kind"]: s for s in need(c, "schemas") if s["fields"]}
    pools = {k: p for k, p in pools.items() if k in sch}
    fits(store, "kind_labels", label_worst(pools), f"kind-field labels for {len(pools)} kinds")
    by_name = {k["name"]: k for k in final}
    keys = sorted({k for p in pools.values() for part in ("engineer", "repairs", "sealed") for k in p[part]})
    docs = {d.key: d for d in labelling.load_pool("training", keys=keys)}
    for name, p in pools.items():
        all_keys = p["engineer"] + p["repairs"] + p["sealed"]
        c.add(f"kind_labels/{name}/a", "kind_labels", {"kind": name, "model": config.READER_A, "keys": all_keys})
        c.add(f"kind_labels/{name}/b", "kind_labels", {"kind": name, "model": config.READER_B, "keys": p["sealed"]})

    def work(p):
        rows, log = kind_fields.label_kind(qwen, p["model"], by_name[p["kind"]], sch[p["kind"]]["fields"],
                                           [docs[k] for k in p["keys"]], role="kind_labels",
                                           run=f"kind_labels/{p['kind']}", workers=1)
        return {"rows": rows, "requests": len(log), "re_asks": sum(x["depth"] > 0 for x in log),
                "repaired": sum(x["repaired"] for x in log)}

    counts = c.run_parallel("kind_labels", work)
    out = {}
    for name in pools:
        a, b = c.job(f"kind_labels/{name}/a"), c.job(f"kind_labels/{name}/b")
        if a["state"] == "done" and b["state"] == "done":
            out[name] = {"a": a["result"]["rows"], "b": b["result"]["rows"]}
    c.put_artifact("kind_labels", out, note=f"{len(out)} of {len(pools)} kinds")
    print(f"jobs {counts}; kinds labelled {len(out)}; 'kind_labels' credits "
          f"{store.spent('qwen', 'kind_labels'):.1f} of {config.QWEN_SUBCAPS['kind_labels']}")


def step_check(c: Conductor, store: clients.Store) -> None:
    have = {}
    for name in ("kinds", "core_training", "kinds_final", "kind_pools", "schemas", "kind_labels"):
        try:
            have[name] = c.artifact(name)[0]
        except KeyError:
            have[name] = None
    print(f"artifacts (latest version): {have}")
    if have["kinds_final"]:
        final, _ = final_kinds(c)
        print(f"final kinds {len(final)}; schemas worst case {schema_worst(len(final) - 1):.1f}, "
              f"'kinds' left {left(store, 'kinds'):.1f}")
    if have["kind_pools"]:
        print(f"kind labels worst case {label_worst(need(c, 'kind_pools')):.1f}, "
              f"'kind_labels' left {left(store, 'kind_labels'):.1f}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("merge", "pools", "schemas", "repair", "refill", "labels", "coverage", "check"))
    a = ap.parse_args(argv)
    c, store = Conductor(), clients.Store()
    if a.step == "check":
        return step_check(c, store)
    if a.step == "pools":
        step_pools(c)
        return
    if a.step == "coverage":
        return step_coverage(c)
    qwen = clients.QwenClient(store)
    {"merge": step_merge, "schemas": step_schemas, "repair": step_repair, "refill": step_refill,
     "labels": step_labels}[a.step](c, store, qwen)


if __name__ == "__main__":
    main()
