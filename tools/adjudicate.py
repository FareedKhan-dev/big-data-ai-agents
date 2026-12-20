"""tools/adjudicate.py: the review set's values as short windows of evidence to check, then the readers' scores.

  adjudicate.py sheets [--per 50]  runs/review/sheets/sheet_NN.md: one item per document and core field. Readers
                                   that agree under the sealed rules share one entry; each differing value gets its
                                   own, with the words around its quote. A field every reader calls not stated
                                   shows the document's opening, where such a field would be.
  adjudicate.py score              the reviewer's verdicts (runs/review/verdicts.jsonl, one line per item:
                                   {"id": "R012.date", "truth": "2018-06-05" or null for not stated}, or
                                   {"id": ..., "skip": true} when the document cannot settle it) against each reader,
                                   by field, and the packing test (Reader A in packs against one at a time).

The reviewer is a Claude model (Opus 5.5) reading the sheets, no person (D20).

Readers: A is 3.8-Flash-Next in packs, B is 3.7-Plus in packs, S is 3.8-Flash-Next one document at a time (the
first 100 documents only), C and T are 3.8-27B packed and alone (D20). A2, B2 and C2 are the same three models in packs
under the field rules the review wrote out (D21), on the review set (R000 to R149) and the check set (R150 to R189),
which the rules did not come from. M2 is the Adjudicator (3.7-Max) over C2 and A2's disputes, merged as the
development labels will be (D22). A value counts as given only when code kept it (status found); an unresolved
value counts as not given, as it will in the pipeline.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from refinery import config, labelling  # noqa: E402
from refinery.matching import CORE_FIELDS, agree, outcome  # noqa: E402

REVIEW = config.RUNS / "review"
READERS = {"A": "a_packed.jsonl", "B": "b_packed.jsonl", "S": "a_single.jsonl", "C": "c_packed.jsonl",
           "T": "c_single.jsonl", "A2": "a2_packed.jsonl", "B2": "b2_packed.jsonl", "C2": "c2_packed.jsonl",
           "M2": "m2_merged.jsonl"}
SECOND = ("A2", "B2", "C2")  # the second round, under the written-out rules (D21)
CHECKED = (*SECOND, "M2")  # read on the check set, the Adjudicator's merge included (D22)
SINGLE_OF = {"A": "S", "C": "T"}  # each packed reader's own single-document run, for its packing test
WINDOW, OPENING = 150, 600
PACK_MARGIN, PACK_BOUND, READER_GATE = 0.02, 0.80, 0.90


def load_rows(folder: Path = REVIEW) -> dict[str, dict[str, dict]]:
    out = {}
    for r, name in READERS.items():
        p = folder / name
        out[r] = {row["key"]: row for row in map(json.loads, p.read_text("utf-8").splitlines())} if p.exists() else {}
    return out


def doc_order(rows: dict[str, dict[str, dict]]) -> list[str]:
    """R000 to R149 are the review set, in the first round's order; R150 on are the check set, in the second's."""
    review = list(rows["A"])
    seen = set(review)
    return review + [k for r in SECOND for k in rows.get(r, {}) if k not in seen and not seen.add(k)]


def given(v: dict):
    return v.get("value") if v.get("status") == "found" else None


def groups(field: str, vals: dict[str, dict]) -> list[tuple[list[str], dict]]:
    """Readers grouped by agreement: found values by the sealed rules, anything else by its status."""
    out: list[tuple[list[str], dict]] = []
    for r, v in vals.items():
        for members, rep in out:
            st = v.get("status")
            if st != rep.get("status"):
                continue
            if (st == "found" and agree(field, given(v), given(rep))) or st in ("not_stated", "unclear") \
                    or (st == "unresolved" and v.get("value") == rep.get("value")):
                members.append(r)
                break
        else:
            out.append(([r], v))
    return out


def window(text: str, v: dict) -> str:
    if v.get("start") is None:
        return ""
    a, b = v["start"], v["end"]
    left, right = text[max(0, a - WINDOW):a], text[b:b + WINDOW]
    return " ".join(f"{left}>>{text[a:b]}<<{right}".split())


def items(rows: dict[str, dict[str, dict]], texts: dict[str, str]) -> list[dict]:
    order = doc_order(rows)
    out = []
    for i, key in enumerate(order):
        for f in CORE_FIELDS:
            vals = {r: rows[r][key][f] for r in READERS if key in rows.get(r, {})}
            g = groups(f, vals)
            entries = []
            for members, v in g:
                e = {"readers": members, "status": v.get("status"), "value": v.get("value")}
                if v.get("status") in ("found", "unresolved") and v.get("start") is not None:
                    e["evidence"] = window(texts[key], v)
                if v.get("status") == "unresolved":
                    e.update(quote=v.get("quote"), reason=v.get("reason"))
                entries.append(e)
            item = {"id": f"R{i:03d}.{f}", "key": key, "field": f, "agree": len(g) == 1, "entries": entries}
            if all(e["status"] != "found" for e in entries):
                item["opening"] = " ".join(texts[key][:OPENING].split())
            out.append(item)
    return out


def render(batch: list[dict]) -> str:
    lines = []
    for it in batch:
        lines.append(f"### {it['id']}  {'agree' if it['agree'] else 'DIFFER'}  ({it['key']})")
        for e in it["entries"]:
            lines.append(f"- {'+'.join(e['readers'])}: {e['status']} {json.dumps(e['value'], ensure_ascii=False)}")
            if e.get("evidence"):
                lines.append(f"  evidence: {e['evidence']}")
            if e.get("reason"):
                lines.append(f"  unresolved ({e['reason']}): quote {json.dumps(e.get('quote'), ensure_ascii=False)}")
        if it.get("opening"):
            lines.append(f"  opening: {it['opening']}")
        lines.append("")
    return "\n".join(lines)


def load_verdicts(path: Path = REVIEW / "verdicts.jsonl") -> dict[str, dict]:
    if not path.exists():
        return {}
    return {v["id"]: v for v in (json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip())}


def score(rows: dict[str, dict[str, dict]], verdicts: dict[str, dict], part: str | None = None) -> dict:
    """Per reader and field: right, wrong, missed, invented, absent; accuracy counts right and absent as right.
    `part` limits it to the review set ("review", R000 to R149) or the check set ("check", from R150)."""
    order = doc_order(rows)
    n_review = len(rows["A"])
    report = {}
    for r in READERS:
        if not rows.get(r):
            continue  # a reader with no rows (not run) is not scored
        counts = {f: {"right": 0, "wrong": 0, "missed": 0, "invented": 0, "absent": 0} for f in CORE_FIELDS}
        for i, key in enumerate(order):
            if key not in rows[r] or (part == "review" and i >= n_review) or (part == "check" and i < n_review):
                continue
            for f in CORE_FIELDS:
                v = verdicts.get(f"R{i:03d}.{f}")
                if v is None or v.get("skip"):
                    continue
                counts[f][outcome(f, given(rows[r][key][f]), v.get("truth"))] += 1
        total = {k: sum(c[k] for c in counts.values()) for k in ("right", "wrong", "missed", "invented", "absent")}
        n = sum(total.values())
        report[r] = {"by_field": counts, "total": total, "items": n,
                     "accuracy": (total["right"] + total["absent"]) / n if n else None,
                     "precision": total["right"] / (total["right"] + total["wrong"] + total["invented"])
                     if total["right"] + total["wrong"] + total["invented"] else None}
    return report


def doc_accuracy(rows, verdicts, r: str, keys: list[str], order: list[str]) -> list[float]:
    out = []
    for key in keys:
        i = order.index(key)
        ok = [outcome(f, given(rows[r][key][f]), verdicts[f"R{i:03d}.{f}"].get("truth")) in ("right", "absent")
              for f in CORE_FIELDS if f"R{i:03d}.{f}" in verdicts and not verdicts[f"R{i:03d}.{f}"].get("skip")]
        out.append(sum(ok) / len(ok) if ok else 0.0)
    return out


def packing_test(rows, verdicts, packed: str = "A", single: str = "S", n_boot: int = 10_000) -> dict:
    """One reader's single minus packed accuracy per document, bootstrapped over documents; packs fail only when the
    one-sided 80% lower bound of that gain is above 2 points."""
    order = doc_order(rows)
    keys = [k for k in order if k in rows.get(single, {}) and k in rows.get(packed, {})]
    s, a = doc_accuracy(rows, verdicts, single, keys, order), doc_accuracy(rows, verdicts, packed, keys, order)
    d = [x - y for x, y in zip(s, a)]
    if not d:
        return {"documents": 0}
    rng = random.Random(config.SEED)
    means = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n_boot))
    low = means[int((1 - PACK_BOUND) * n_boot)]
    return {"documents": len(d), "single_minus_packed": sum(d) / len(d), "lower_80": low,
            "packs_stay": low <= PACK_MARGIN}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("sheets", "score"))
    ap.add_argument("--per", type=int, default=50)
    a = ap.parse_args(argv)
    rows = load_rows()
    if not rows["A"]:
        sys.exit("no review rows yet: run scripts/review_set.py first")
    if a.cmd == "sheets":
        keys = set(doc_order(rows))
        texts = {d.key: d.text for d in labelling.load_pool("development") if d.key in keys}
        its = items(rows, texts)
        (REVIEW / "sheets").mkdir(parents=True, exist_ok=True)
        for n, s in enumerate(range(0, len(its), a.per), 1):
            (REVIEW / "sheets" / f"sheet_{n:02d}.md").write_text(render(its[s:s + a.per]), encoding="utf-8",
                                                                  newline="\n")
        print(f"{len(its)} items, {sum(not it['agree'] for it in its)} where the readers differ, "
              f"{-(-len(its) // a.per)} sheets in {config.portable(REVIEW / 'sheets')}")
        return
    v = load_verdicts()
    rep = {"readers": score(rows, v, "review"), "check": score(rows, v, "check"), "verdicts": len(v),
           "packing": {r: packing_test(rows, v, r, one) for r, one in SINGLE_OF.items() if rows.get(one)}}
    # The gate: the first round on the review set; the second round on the check set, which its rules did not
    # come from (D21); a reader with no checked documents yet has no verdict
    rep["reader_gate"] = {r: (x["accuracy"] or 0) >= READER_GATE for r, x in rep["readers"].items()
                          if r not in SINGLE_OF.values() and r not in CHECKED}
    rep["reader_gate"].update({r: (x["accuracy"] or 0) >= READER_GATE for r, x in rep["check"].items()
                               if r in CHECKED and x["items"]})
    (REVIEW / "scores.json").write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    for part in ("readers", "check"):
        print(part, json.dumps({r: {k: (round(x[k], 4) if isinstance(x[k], float) else x[k])
                                    for k in ("items", "accuracy", "precision")}
                                for r, x in rep[part].items() if x["items"]}))
    print(json.dumps(rep["packing"]), json.dumps(rep["reader_gate"]))


if __name__ == "__main__":
    main()
