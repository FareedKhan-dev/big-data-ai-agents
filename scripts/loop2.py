"""scripts/loop2.py: loop 2 of the plan, the extraction programs of every final kind (the 'programs' sub-cap, cap 95).

  loop2.py run     per final kind with a pool: the Engineer (3.8-27B) writes three programs from 12 of the kind's
                   documents and their labels; the Tester (code) runs them in the sandbox on the kind's 100 Engineer
                   documents and its 30 repair documents; the Reviewer (3.7-Max) reads the training failures and says
                   what to change; the Engineer repairs; a repair is kept only when the repair documents' score rises
                   (refinery/loop2.improve, at most four rounds). One Conductor job a kind, WORKERS at a time.
                   Artifact programs: per kind, the kept programs with their training and repair scores, and the log
  loop2.py report  no requests: every kept program written out for the review, its patterns, field map, chooser and
                   scores (runs/programs/<kind>.md), and a summary line per kind. No program goes to the VM before
                   a Claude model has read it (notes/program_review.md).
  loop2.py check   no requests: the kinds ready, and the worst case against what is left of the sub-cap

Inputs are the artifacts kinds_final, kind_pools, schemas (a kind with no schema gets programs for the core fields),
core_training (the core labels) and kind_labels (Reader A's labels of the kind's own fields). Every request is cached
and every kind is a Conductor job, so a stopped run resumes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from refinery import clients, config, labelling, loop2  # noqa: E402
from refinery.conductor import Conductor  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WORKERS = 4  # each kind's requests run one after another, so at most 4 are in flight
OUT = config.RUNS / "programs"
# the most one kind can ask: the Engineer's first programs and one retry, then per round a review and a repair
WORST_A_KIND = ((2 + loop2.MAX_ROUNDS) * config.QWEN_PRICE[loop2.ENGINEER]
                + loop2.MAX_ROUNDS * config.QWEN_PRICE[loop2.REVIEWER])


def need(c: Conductor, name: str):
    try:
        return c.artifact(name)[1]
    except KeyError:
        sys.exit(f"no {name} artifact yet: run the step that writes it first")


def inputs(c: Conductor) -> tuple[dict, dict, dict, dict, dict]:
    final = {k["name"]: k for k in need(c, "kinds_final")["kinds"]}
    pools = need(c, "kind_pools")
    schemas = {s["kind"]: s for s in need(c, "schemas")}
    core = {r["key"]: r for r in need(c, "core_training")}
    kind_rows = {k: {r["key"]: r for r in v["a"]} for k, v in need(c, "kind_labels").items()}
    return final, pools, schemas, core, kind_rows


def left(store: clients.Store) -> float:
    return config.QWEN_SUBCAPS[loop2.ROLE] - store.spent("qwen", loop2.ROLE)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report", "check"))
    a = ap.parse_args(argv)
    c = Conductor()
    if a.cmd == "report":
        report(need(c, "programs"))
        return
    final, pools, schemas, core, kind_rows = inputs(c)
    todo = [name for name in pools if name in final]
    pending = [k for k in todo if c.add(f"programs/{k}", "programs", {"kind": k})
               or c.job(f"programs/{k}")["state"] != "done"]
    store = clients.Store()
    worst = WORST_A_KIND * len(pending)
    print(f"kinds {len(todo)} ({len(pending)} to run), {sum(1 for k in todo if schemas.get(k, {}).get('fields'))} "
          f"with fields of their own; worst case {worst:.1f} credits, {left(store):.1f} left of '{loop2.ROLE}'")
    if a.cmd == "check":
        return
    if worst > left(store):
        sys.exit(f"the worst case could cross the '{loop2.ROLE}' sub-cap: not started")
    keys = sorted({k for name in todo for part in ("engineer", "repairs") for k in pools[name][part]})
    docs = {d.key: d for d in labelling.load_pool("training", keys=keys)}
    qwen = clients.QwenClient(store)

    def work(p):
        name = p["kind"]
        pool, rows = pools[name], kind_rows.get(name, {})
        train = [(docs[k], core.get(k), rows.get(k)) for k in pool["engineer"]]
        val = [(docs[k], core.get(k), rows.get(k)) for k in pool["repairs"]]
        return loop2.improve(qwen, final[name], schemas.get(name), train, val, run=f"programs/{name}")

    counts = c.run_parallel("programs", work, workers=WORKERS)
    out = {k: c.job(f"programs/{k}")["result"] for k in todo if c.job(f"programs/{k}")["state"] == "done"}
    c.put_artifact("programs", out, note=f"{len(out)} of {len(todo)} kinds")
    print(f"jobs {counts}; kinds with programs {sum(1 for r in out.values() if r['programs'])} of {len(todo)}; "
          f"credits '{loop2.ROLE}' {store.spent('qwen', loop2.ROLE):.1f} of {config.QWEN_SUBCAPS[loop2.ROLE]}")
    report(out)


def _scores(sc: dict) -> str:
    return ", ".join(f"{f} {v['f1']:.2f}" for f, v in sc["fields"].items() if v["found"]) or "no labelled field"


def report(out: dict) -> None:
    """One file a kind for the review, and a line a kind here."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name, r in sorted(out.items()):
        lines = [f"# {name}", "", f"Fields: {', '.join(r['fields'])}", ""]
        for item in r["programs"]:
            p = item["program"]
            lines += [f"## {p['name']} (version {p['version']})", "",
                      f"- repair documents: mean F1 {item['val']['mean_f1']:.3f} ({_scores(item['val'])})",
                      f"- training documents: mean F1 {item['train']['mean_f1']:.3f} ({_scores(item['train'])})", "",
                      "Patterns:", "", "```"]
            lines += [f"{k}: {v}" for k, v in p["patterns"].items()]
            lines += ["```", "", "Fields:", "", "```"]
            lines += [f"{f}: {', '.join(names)}" for f, names in p["fields"].items()]
            lines += ["```", "", "Chooser:", "", "```python", p["chooser"].rstrip(), "```", ""]
        lines += ["## Log", "", "```", *(json.dumps(x, ensure_ascii=False) for x in r["log"]), "```", ""]
        (OUT / f"{name}.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
        best = max((x["val"]["mean_f1"] for x in r["programs"]), default=0.0)
        print(f"{name}: {len(r['programs'])} programs kept, best repair-set mean F1 {best:.3f}, "
              f"rounds {len(r['log']) - 1}")
    print(f"written to {config.portable(OUT)}")


if __name__ == "__main__":
    main()
