"""scripts/core_labels.py: Stage 1's core labels with kinds (the credit table's 'core_labels' line, cap 205).

  core_labels.py run    first the 1,500 development documents, read by Reader A and Reader B, with the Adjudicator
                        on their disputes; then the training documents of a seeded order, read by Reader A alone, as
                        many as the stage's credits still allow (at most TRAINING_DOCS). Every document gets its six
                        core fields and its kind from loop 1.
  core_labels.py check  no requests: the readers, the pack size, the review's scores and the expected requests

The readers come from the review (D22): Reader A is 3.8-27B, the best on both sets (0.907 on the check set, the only
reader to pass the 0.90 gate there), and Reader B is 3.8-Flash-Next, for development only. Development's labels are the
Adjudicator's merge (0.920 on the check set). Packs stay at 25 documents: the packing test found that reading one
document at a time is no better. The plan's 16,000 training labels assumed 25 documents a request, but packs filled
by tokens average about 19 documents; so after development the run measures what Reader A really cost there, sizes
the training set to the credits left (with a margin), and records that size, so a resumed run asks the same jobs.

Each job is JOB_DOCS documents, run 8 at a time through the Conductor, so a stopped run resumes where it stopped, and
every request is cached. Writes the Conductor's artifacts core_development, core_disputes, core_training_plan and
core_training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from refinery import adjudicator, clients, config, labelling, readers  # noqa: E402
from refinery.conductor import Conductor  # noqa: E402
from refinery.docs import stream  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCORES = config.RUNS / "review" / "scores.json"
READER_A, READER_B = config.READER_A, config.READER_B  # D22
GATE_KEYS = {"training": "C2", "development": "M2"}  # the review's names for 27B alone and the Adjudicator's merge
JOB_DOCS, TRAINING_DOCS, MARGIN = 250, 8_000, 0.92
# Measured on the review (D22): about 19 documents a pack; Reader A asks again for about 27% of its packs, Reader B 36%;
# the Adjudicator settled 190 documents' disputes in 7 requests. Used only for `check` and before development has run.
DOCS_A_PACK, REASK = 19, {READER_A: 1.27, READER_B: 1.36}
ADJ_REQUESTS_PER_DOC = 7 / 190


def review_verdict() -> None:
    """Stop unless the review found packs no worse than single documents and both label sources pass the gate."""
    if not SCORES.exists():
        sys.exit(f"{config.portable(SCORES)} is missing: run the review set and score it first (tools/adjudicate.py)")
    s = json.loads(SCORES.read_text("utf-8"))
    if not all(p.get("packs_stay") for p in s["packing"].values()):
        sys.exit("the packing test found packs worse than single documents: decide the pack size again (D22)")
    failed = [use for use, key in GATE_KEYS.items() if not s["reader_gate"].get(key)]
    if failed:
        sys.exit(f"the {' and '.join(failed)} labels fail the review's 0.90 gate: choose the readers again (D22)")


def latest_kinds(c: Conductor) -> list[dict]:
    try:
        return c.artifact("kinds")[1]
    except KeyError:
        sys.exit("no kinds artifact yet: run scripts/loop1.py first")


def training_order(docs: list[readers.Doc]) -> list[readers.Doc]:
    by = {d.key: d for d in docs}
    return [by[k] for k in stream(config.DRAW_SEED, "training_readers").sample(sorted(by), len(by))]


def jobs_for(c: Conductor, stage: str, name: str, model: str, docs: list[readers.Doc]) -> list[str]:
    ids = []
    for s in range(0, len(docs), JOB_DOCS):
        ids.append(f"{stage}/{name}/{s // JOB_DOCS:03d}")
        c.add(ids[-1], stage, {"model": model, "keys": [d.key for d in docs[s:s + JOB_DOCS]]})
    return ids


def cost_per_doc(model: str, n_docs: int, requests: int | None = None) -> float:
    """Credits a document: measured from a finished run's requests, or the review's rates before one exists."""
    if requests is None:
        requests = n_docs / DOCS_A_PACK * REASK[model]
    return requests * config.QWEN_PRICE[model] / n_docs


def training_size(c: Conductor, store: clients.Store, dev_ids: list[str], n_dev: int, n_train: int) -> int:
    """How many training documents the stage's credits still allow, fixed the first time it is asked."""
    try:
        return c.artifact("core_training_plan")[1]["documents"]
    except KeyError:
        pass
    asked = sum(c.job(j)["result"]["requests"] for j in dev_ids)
    per_doc = cost_per_doc(READER_A, n_dev, asked)
    left = config.QWEN_SUBCAPS["core_labels"] - store.spent("qwen", "core_labels")
    n = max(0, min(TRAINING_DOCS, n_train, int(MARGIN * left / per_doc)))
    c.put_artifact("core_training_plan", {"documents": n, "credits_left": round(left, 1),
                                          "credits_a_document": round(per_doc, 5), "margin": MARGIN},
                   note=f"{n} training documents for Reader A")
    return n


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "check"))
    a = ap.parse_args(argv)
    review_verdict()
    c = Conductor()
    kinds = latest_kinds(c)
    train = training_order(labelling.load_pool("training"))
    dev = labelling.load_pool("development")
    if a.cmd == "check":
        dev_cost = len(dev) * (cost_per_doc(READER_A, len(dev)) + cost_per_doc(READER_B, len(dev)))
        adj_cost = len(dev) * ADJ_REQUESTS_PER_DOC * config.QWEN_PRICE[config.QMAX37]
        left = config.QWEN_SUBCAPS["core_labels"] - clients.Store().spent("qwen", "core_labels") - dev_cost - adj_cost
        n = min(TRAINING_DOCS, len(train), int(MARGIN * left / cost_per_doc(READER_A, 1_000)))
        print(f"kinds {len(kinds)}; packs of {readers.PACK_DOCS}; development {len(dev)} x 2 readers, about "
              f"{dev_cost:.0f} credits, and the Adjudicator about {adj_cost:.0f}; then about {n} of {len(train)} "
              f"training documents for Reader A in the credits left; sub-cap {config.QWEN_SUBCAPS['core_labels']}")
        return
    store = clients.Store()
    qwen = clients.QwenClient(store)
    by = {d.key: d for d in train + dev}

    def work(p):
        rows, log = labelling.label(qwen, p["model"], [by[k] for k in p["keys"]], role="core_labels",
                                    max_docs=readers.PACK_DOCS, run="core_labels", workers=1, kinds=kinds)
        return {"rows": rows, "requests": len(log), "re_asks": sum(x["depth"] > 0 for x in log)}

    # 1. development: two readers, then the Adjudicator on their disputes
    dev_ids = {"dev_a": jobs_for(c, "core", "dev_a", READER_A, dev),
               "dev_b": jobs_for(c, "core", "dev_b", READER_B, dev)}
    c.run_parallel("core", work)
    bad = [j for js in dev_ids.values() for j in js if c.job(j)["state"] != "done"]
    if bad:
        sys.exit(f"{len(bad)} development jobs not done, for example {bad[:3]}: see the Conductor "
                 f"({config.portable(c.path)})")
    rows = {name: {r["key"]: r for j in js for r in c.job(j)["result"]["rows"]} for name, js in dev_ids.items()}
    decided = adjudicator.settle(qwen, dev, rows["dev_a"], rows["dev_b"], kinds=kinds)
    merged = adjudicator.merge(dev, rows["dev_a"], rows["dev_b"], decided)
    c.put_artifact("core_development", merged, note="Reader A and Reader B, disputes settled by the Adjudicator")
    c.put_artifact("core_disputes", [{"key": k, "field": f, **v} for (k, f), v in sorted(decided.items())])
    print(f"development {len(merged)} documents, {len(decided)} disputes; credits 'core_labels' "
          f"{store.spent('qwen', 'core_labels'):.1f} of {config.QWEN_SUBCAPS['core_labels']}")

    # 2. training: Reader A alone, the first documents of the seeded order that the credits left allow
    n = training_size(c, store, dev_ids["dev_a"], len(dev), len(train))
    train_ids = jobs_for(c, "core", "train_a", READER_A, train[:n])
    counts = c.run_parallel("core", work)
    done = [j for j in train_ids if c.job(j)["state"] == "done"]
    training = [r for j in done for r in c.job(j)["result"]["rows"]]
    c.put_artifact("core_training", training, note=f"Reader A, {len(training)} of {n} planned documents")
    print(f"jobs {counts}; training {len(training)} of {n} planned ({len(train_ids) - len(done)} jobs not done); "
          f"credits 'core_labels' {store.spent('qwen', 'core_labels'):.1f} of {config.QWEN_SUBCAPS['core_labels']}")


if __name__ == "__main__":
    main()
