"""scripts/review_set.py: Stage 1's review set and packing test, on session A's development documents.

  review_set.py run    Reader A (3.8-Flash-Next) and Reader B (3.7-Plus) label the 150 review documents in packs of up
                       to 25 (stage core_labels, about 12 requests); Reader A also labels the first 100 one at a time
                       (stage probe, 100 requests: the packing test). Thinking off, temperature 0, every call cached.
  review_set.py check  no requests: the documents chosen, their pack sizes and the expected requests

Then `tools/adjudicate.py sheets`, the reviewer's verdicts in runs/review/verdicts.jsonl (a Claude model read the
sheets, no person), and `tools/adjudicate.py score`.
Writes runs/review/{a_packed,b_packed,a_single}.jsonl, one row per document, and a log of every request.

Two rounds (D21). The first five runs used the first field rules (readers.FIELD_RULES_V1); they replay from the cache
only, and a cache miss stops the script rather than paying for a request under rules no longer in use. The second
round (a2, b2, c2) uses the rules the review wrote out, on the review set and on the check set of 40 documents the
rules did not come from; each reader's rows for both sets go into one file, review documents first.
Then the Adjudicator (3.7-Max) settles where 27B (Reader A) and Flash-Next disagree on all 190 documents, and the
merge goes to m2_merged.jsonl, so its labels are scored as the development labels will be made (D22).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from refinery import adjudicator, clients, config, labelling, readers  # noqa: E402
from refinery.matching import CORE_FIELDS, agree  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = config.RUNS / "review"
SINGLE_DOCS = 100
RUNS = (("a_packed", config.QFLASH, "core_labels", readers.PACK_DOCS, None),
        ("b_packed", config.QPLUS, "core_labels", readers.PACK_DOCS, None),
        ("a_single", config.QFLASH, "probe", 1, SINGLE_DOCS),
        ("c_packed", config.Q27B, "core_labels", readers.PACK_DOCS, None),  # a third reader, measured (D20)
        ("c_single", config.Q27B, "probe", 1, SINGLE_DOCS))  # its packing test
RUNS2 = (("a2_packed", config.QFLASH), ("b2_packed", config.QPLUS), ("c2_packed", config.Q27B))  # rules written out


def review_docs(which: str = "review") -> list[readers.Doc]:
    if not labelling.BUILDING.exists():
        sys.exit(f"{config.portable(labelling.BUILDING)} is not home yet: session A copies it at its end")
    dev = labelling.load_pool("development")
    by = {d.key: d for d in dev}
    pick = labelling.review_set if which == "review" else labelling.check_set
    return [by[k] for k in pick(list(by))]


def summary(rows: list[dict]) -> dict:
    return {f: dict(Counter(r[f]["status"] for r in rows)) for f in CORE_FIELDS}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "check"))
    a = ap.parse_args(argv)
    docs, check = review_docs(), review_docs("check")
    if a.cmd == "check":
        plan = [(n, m, r, d, (docs[:lim] if lim else docs)) for n, m, r, d, lim in RUNS]
        plan += [(n, m, "core_labels", readers.PACK_DOCS, sub) for n, m in RUNS2 for sub in (docs, check)]
        for name, model, role, max_docs, sub in plan:
            sizes = [len(p) for p in readers.packs(sub, max_docs=max_docs)]
            print(f"{name}: {len(sub)} documents in {len(sizes)} requests (packs {min(sizes)} to {max(sizes)}), "
                  f"{config.QWEN_PRICE[model] * len(sizes):.1f} credits at most, stage {role}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    store = clients.Store()
    qwen = clients.QwenClient(store)
    got = {}

    def write(name: str, rows: list[dict], log: list[dict]) -> None:
        (OUT / f"{name}.jsonl").write_text(readers.dumps(rows) + "\n", encoding="utf-8", newline="\n")
        (OUT / f"{name}_log.jsonl").write_text("\n".join(json.dumps(x) for x in log) + "\n", encoding="utf-8",
                                                newline="\n")
        got[name] = {r["key"]: r for r in rows}
        print(f"{name}: {len(rows)} documents, {len(log)} requests, {sum(x['depth'] > 0 for x in log)} re-asks")
        print("  " + json.dumps(summary(rows)))

    first = labelling.core_spec(field_rules=readers.FIELD_RULES_V1)
    clients.set_cache_only(True)  # the first round is history: replayed, never paid for again
    try:
        for name, model, role, max_docs, limit in RUNS:
            sub = docs[:limit] if limit else docs
            write(name, *labelling.label(qwen, model, sub, role=role, max_docs=max_docs, run=f"review_{name}",
                                         spec=first))
    finally:
        clients.set_cache_only(False)
    for name, model in RUNS2:
        rows, log = [], []
        for sub, tag in ((docs, "review"), (check, "check")):
            r, lg = labelling.label(qwen, model, sub, role="core_labels", run=f"review_{name}_{tag}")
            rows += r
            log += lg
        write(name, rows, log)
    every = docs + check
    a2, c2 = got["a2_packed"], got["c2_packed"]
    decided = adjudicator.settle(qwen, every, c2, a2, run="review_m2")
    merged = adjudicator.merge(every, c2, a2, decided)
    (OUT / "m2_merged.jsonl").write_text(readers.dumps(merged) + "\n", encoding="utf-8", newline="\n")
    (OUT / "m2_decisions.jsonl").write_text("\n".join(json.dumps({"key": k, "field": f, **v}, ensure_ascii=False)
                                                     for (k, f), v in sorted(decided.items())) + "\n",
                                           encoding="utf-8", newline="\n")
    print(f"m2_merged: {len(merged)} documents, {len(decided)} disputes settled: "
          f"{json.dumps(Counter(v['status'] for v in decided.values()))}")
    a_rows, b_rows = got["a_packed"], got["b_packed"]
    both = [(a_rows[k][f], b_rows[k][f], f) for k in a_rows for f in CORE_FIELDS]
    agreed = sum(agree(f, x.get("value") if x["status"] == "found" else None,
                       y.get("value") if y["status"] == "found" else None) for x, y, f in both)
    print(f"A and B agree on {agreed} of {len(both)} values under the sealed rules; "
          f"credits on the ledger: probe {store.spent('qwen', 'probe'):.1f}, "
          f"core_labels {store.spent('qwen', 'core_labels'):.1f}")


if __name__ == "__main__":
    main()
