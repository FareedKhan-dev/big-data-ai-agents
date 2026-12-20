"""tools/check_parser_amendment.py: the sealed date and number parsers against the ones the scoring runs.

D38 (Dec 17, after the seal at 06:53 UTC and before any exam was graded) made `toolbox.parse_date` return at once on
text with no digit and gave `toolbox.to_number` a pattern compiled once. The sealed sources are kept in
`backups/programs_before_d38/toolbox.py` (their hashes equal the seal's). This tool runs every comparison the exams make
(exam 2's outcomes, the judge's and the gold's outcomes of exams 6 and 7, CUAD, the registries) with both versions of
both functions side by side, and prints every string on which they differ. Nothing is written.

    python tools/check_parser_amendment.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from refinery import matching, registries, toolbox  # noqa: E402

SEALED_FILE = ROOT / "backups" / "programs_before_d38" / "toolbox.py"
SEAL = ROOT / "notes" / "hypotheses.sha256"
NAMES = ("parse_date", "to_number")


def load_sealed():
    spec = importlib.util.spec_from_file_location("toolbox_sealed", SEALED_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sealed_hashes_match() -> dict[str, bool]:
    """Each kept function's source hashes to the seal's first line for it (so the backup holds the sealed version)."""
    import ast

    text = SEALED_FILE.read_text("utf-8")
    lines = SEAL.read_text("utf-8").splitlines()
    out = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name in NAMES:
            src = "".join(text.splitlines(keepends=True)[node.lineno - 1:node.end_lineno]).encode("utf-8")
            first = [ln for ln in lines if ln.endswith(f"toolbox.py::{node.name}")][0]
            out[node.name] = hashlib.sha256(src).hexdigest() == first.split()[0]
    return out


def constants_alike(mod) -> list[str]:
    """The module-level patterns and tables the two functions read, compared between the sealed file and now."""
    diff = []
    for name in dir(mod):
        if (not name.startswith("_") and name != "MONTHS") or name.startswith("__"):
            continue
        a, b = getattr(mod, name), getattr(toolbox, name, None)
        if hasattr(a, "pattern"):
            if b is None or a.pattern != b.pattern or a.flags != b.flags:
                diff.append(name)
        elif isinstance(a, (dict, str, tuple)) and a != b:
            diff.append(name)
    return diff


class Both:
    """Calls the current function (its value is the one used) and the sealed one, and keeps every difference."""

    def __init__(self, name, new, old):
        self.name, self.new, self.old = name, new, old
        self.calls, self.strings, self.diffs = 0, set(), []

    def __call__(self, s):
        a, b = self.new(s), self.old(s)
        self.calls += 1
        self.strings.add(s)
        if a != b:
            self.diffs.append((s, a, b))
        return a


def main() -> None:
    old = load_sealed()
    print(f"  the sealed file's functions hash to the seal: {sealed_hashes_match()}")
    print(f"  module patterns and tables that differ between the sealed file and now: {constants_alike(old) or 'none'}")
    both = {n: Both(n, getattr(toolbox, n), getattr(old, n)) for n in NAMES}
    matching.parse_date, matching.to_number = both["parse_date"], both["to_number"]
    registries.parse_date = both["parse_date"]

    import exam_registries as er
    import exam_score as es
    from refinery import examdata

    # exam 2: the gold step's outcomes, every system
    gold = json.loads(es.GOLD.read_text("utf-8"))
    d = es.lists()
    gr = [k for k in d["gold_random"] if k in gold]
    sp = es.EX / "gold" / "spread.json"
    gs = [k for k in json.loads(sp.read_text("utf-8"))["keys"] if k in gold] if sp.exists() else []
    gn = [k for k in d["new_gold"] if k in gold]
    tenm = gr + gs
    rows = examdata.exam_rows(list(gold))
    systems = {"v2": es.stored_system(tenm, examdata.lakes()), "v1": es.stored_system(tenm, [es.V1_LAKE]),
               "b4": es.b4_system(gr), "tier": es.tier_system(gr + gn, rows)}
    n2 = sum(len([es.outcomes_for(v, gold[k]) for k, v in vals.items() if k in gold]) for vals in systems.values())
    print(f"  exam 2: {n2:,} documents scored over {len(systems)} systems")
    # exams 6 and 7: the judge's and the gold's outcomes on every judged document
    sides = {s: es.judged(s) for s in ("c10m", "tier10m", "tiernew")}
    vw = es.views(set().union(*(set(v) for v in sides.values())))
    n6 = 0
    for s, recs in sides.items():
        for k, r in recs.items():
            if k in vw:
                es.judge_outcomes(r, *vw[k])
                n6 += 1
            if k in gold:
                es.gold_outcomes(r, gold[k])
    print(f"  exams 6 and 7: {n6:,} judged documents")
    # exam 3: CUAD under its sealed mapping
    cu = es.cuad_score()
    print(f"  exam 3: {cu['contracts']} contracts")
    # exam 1: every answered registry record against our values
    reg = er.registry_docs()
    rrows = examdata.exam_rows(reg)
    ids = er.identify(reg, rrows)
    ours = examdata.stored_values(list(reg), er.lakes(), er.FIELDS)
    look = registries.Lookup()
    n1 = 0
    for k, v in ids.items():
        hit = look.cached(v["source"], v["id"]) if v["id"] else None
        if hit and hit.get("status") == "answered":
            mine = {f: examdata.value_of((ours.get(k) or {}).get(f)) for f in er.FIELDS}
            registries.compare(mine, hit["record"])
            n1 += 1
    print(f"  exam 1: {n1:,} answered registry records")
    for n, b in both.items():
        print(f"  {n}: {b.calls:,} calls, {len(b.strings):,} distinct strings, {len(b.diffs)} differences")
        for s, a, c in b.diffs[:10]:
            print(f"    {s!r}: now {a!r}, sealed {c!r}")
    sys.exit(1 if any(b.diffs for b in both.values()) else 0)


if __name__ == "__main__":
    main()
