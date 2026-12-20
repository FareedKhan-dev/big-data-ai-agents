"""scripts/loop1.py: loop 1 of the plan, the kinds of document (the credit table's 'kinds' line, cap 80).

  loop1.py run     the Surveyor on session A's 64 survey groups (Conductor stage 'survey', 8 jobs at a time), then
                   the Taxonomist and the two critics on the 900 kind_tests documents in a seeded order, until the
                   critics' kappa reaches 0.75 or three rounds have run (stage 'taxonomy', one job)
  loop1.py check   no requests: the groups, the documents and the most requests the run can make

Writes the Conductor's artifacts survey_notes, kinds, kinds_log and critic_labels (runs/artifacts/), each versioned
with its sha256. Every request is cached, so a rerun after a stop replays at no cost.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from refinery import clients, config, kinds, labelling  # noqa: E402
from refinery.conductor import Conductor  # noqa: E402
from refinery.docs import stream  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SURVEY = config.RUNS / "session_a" / "runs" / "pools" / "survey.json"


def survey_groups() -> dict[int, list[str]]:
    if not SURVEY.exists():
        sys.exit(f"{config.portable(SURVEY)} is not home yet: session A copies it")
    groups: dict[int, list[str]] = {}
    for g, key in json.loads(SURVEY.read_text("utf-8"))["survey"]:
        groups.setdefault(int(g), []).append(key)
    return groups


def kind_tests_in_order() -> list:
    docs = labelling.load_pool("kind_tests")
    by = {d.key: d for d in docs}
    order = stream(config.DRAW_SEED, "kind_tests_order").sample(sorted(by), len(by))
    return [by[k] for k in order]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "check"))
    a = ap.parse_args(argv)
    groups = survey_groups()
    keys = [k for ks in groups.values() for k in ks]
    by = {d.key: d for d in labelling.load_pool("embed_pool", keys=keys)}
    missing = [k for k in keys if k not in by]
    if missing:
        sys.exit(f"{len(missing)} survey documents are not in the building file, for example {missing[:3]}")
    packs = -(-kinds.ROUND_DOCS // kinds.SORT_PACK)
    most = len(groups) + kinds.MAX_ROUNDS * (1 + 2 * packs)
    if a.cmd == "check":
        print(f"{len(groups)} survey groups, {len(keys)} documents; the most requests: {most} "
              f"({len(groups)} Surveyor, {kinds.MAX_ROUNDS} Taxonomist, {kinds.MAX_ROUNDS * 2 * packs} critic); "
              f"sub-cap 'kinds' {config.QWEN_SUBCAPS['kinds']}")
        return
    store = clients.Store()
    qwen = clients.QwenClient(store)
    c = Conductor()
    ids = []
    for g, ks in sorted(groups.items()):
        ids.append(f"survey/g{g:02d}")
        c.add(ids[-1], "survey", {"group": g, "keys": ks})
    done = c.run_parallel("survey", lambda p: kinds.survey_group(qwen, p["group"], [by[k] for k in p["keys"]]))
    failed = [j for j in ids if c.job(j)["state"] != "done"]
    if failed:
        sys.exit(f"survey jobs not done: {failed}; their errors are in the Conductor ({config.portable(c.path)})")
    notes = [n for j in ids for n in c.job(j)["result"]]
    c.put_artifact("survey_notes", notes, note="the Surveyor's notes on the 64 groups")
    ok = [n for n in notes if n["ok"]]
    print(f"survey: {done}; {len(ok)} of {len(notes)} notes usable")
    tests = kind_tests_in_order()
    c.add("loop1/rounds", "taxonomy", {"notes": len(ok), "kind_tests": len(tests)}, needs=ids)

    def rounds(_payload):
        res = kinds.rounds(qwen, ok, tests)
        return {k: res[k] for k in ("kinds", "round", "kappa", "log", "x", "y")}

    c.run("taxonomy", rounds)
    job = c.job("loop1/rounds")
    if job["state"] != "done":
        sys.exit(f"loop 1 is {job['state']}: {job['error']}")
    res = job["result"]
    c.put_artifact("kinds", res["kinds"], note=f"round {res['round']}, kappa {res['kappa']:.3f}")
    c.put_artifact("kinds_log", res["log"])
    c.put_artifact("critic_labels", {"x": res["x"], "y": res["y"], "critics": [m.rsplit("/", 1)[-1]
                                                                                 for m in kinds.CRITICS]})
    for line in res["log"]:
        print(json.dumps({k: v for k, v in line.items() if k != "confusions"}))
    print(f"kinds ({len(res['kinds'])}): {', '.join(k['name'] for k in res['kinds'])}")
    print(f"credits on the ledger for 'kinds': {store.spent('qwen', 'kinds'):.1f} of {config.QWEN_SUBCAPS['kinds']}")


if __name__ == "__main__":
    main()
