"""refinery/route.py: which hard documents the readers get (the plan, step 9; H7 tests it).

A document is hard when one of its core fields is not accepted. The readers cost GPU time, so documents are ranked:

  expected gain   each core field's gain is measured on the development documents, where the text reader read every
                  one: given the field's status without the reader (accepted, unresolved by its chance, not found),
                  how much more often it ends accepted and right with the reader than without. A field that ends
                  accepted and right in no development value, with the reader or without (its threshold accepts
                  nothing), is measured by how much more often its best value is right instead (D45), so the readers
                  still go where they add right values. A document's gain is the sum over its fields; it is divided
                  by the document's cost (the reader's prompt grows with the text, up to its view) and the best
                  ratios are taken until the budget is spent
  lowest first    the comparison H7 names: documents by their lowest core-field chance (a field not found counts as
                  zero), lowest first, until the same budget is spent

Both rankings read only what the pipeline knows before the reader runs, so on the gold documents (where the reader
runs on every document) each budget's result can be read off for both, paired.
"""

from __future__ import annotations

from collections import defaultdict

from .lake import SETTLED
from .matching import CORE_FIELDS
from .textreader import HEAD_CHARS, TAIL_CHARS

BINS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.01)  # chance bins of an unresolved value
MIN_CELL = 20  # a status and bin with fewer development values falls back to its status alone


def state(status: str, prob: float | None) -> str:
    """What the pipeline knew of a field before the reader: accepted, trusted absent (not stated), unresolved in a
    chance bin, or not found."""
    if status in ("accepted", "not_stated"):
        return status
    if status == "not_found" or prob is None:
        return "not_found"
    for lo, hi in zip(BINS, BINS[1:]):
        if lo <= prob < hi:
            return f"unresolved:{lo:.2f}"
    return "unresolved:0.90"


def gains(rows: list[dict]) -> dict[str, dict]:
    """Per field and state, how much more often the field ends accepted and right with the reader than without.
    A field that ends accepted and right in no row, with the reader or without, is measured by its best value
    instead: how much more often the value the vote picks is right (D45). Each field's 'measure' says which.
    rows: {'field', 'state', 'right_without', 'right_with', 'best_without', 'best_with'} (right: accepted and
    matching the label; best: the vote's value matching it, whatever its status)."""
    strict = {r["field"] for r in rows if r["right_with"] or r["right_without"]}
    cell: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        if r["field"] in strict:
            d = float(r["right_with"]) - float(r["right_without"])
        else:
            d = float(r.get("best_with", 0)) - float(r.get("best_without", 0))
        cell[(r["field"], r["state"])].append(d)
        cell[(r["field"], r["state"].split(":")[0])].append(d)
    out: dict[str, dict] = {f: {} for f in CORE_FIELDS}
    for (f, s), ds in cell.items():
        if f in out:
            out[f][s] = sum(ds) / len(ds) if len(ds) >= MIN_CELL or ":" not in s else None
    for f in out:
        out[f]["measure"] = "accepted" if f in strict else "best"
    return out


def field_gain(table: dict, f: str, st: str) -> float:
    g = table.get(f, {}).get(st)
    if g is None:
        g = table.get(f, {}).get(st.split(":")[0], 0.0) or 0.0
    return max(0.0, g)


def doc_gain(table: dict, fields: dict[str, tuple[str, float | None]]) -> float:
    """fields: core field -> (status, chance) as the pipeline left it."""
    return sum(field_gain(table, f, state(*fields[f])) for f in CORE_FIELDS if f in fields)


def cost(chars: int) -> float:
    """The reader's relative cost: its prompt is the view, so it grows with the text up to the view's size."""
    return 1.0 + min(chars, HEAD_CHARS + TAIL_CHARS) / 1_000


def lowest(fields: dict[str, tuple[str, float | None]]) -> float:
    vals = [1.0 if s in SETTLED else (0.0 if s == "not_found" or p is None else p) for s, p in fields.values()]
    return min(vals) if vals else 1.0


def select(docs: list[dict], budget: float, table: dict | None = None, rule: str = "gain") -> list[str]:
    """The keys the readers get within `budget` (in cost units). docs: {'key', 'chars', 'fields'}; only hard
    documents (a core field not accepted) are candidates. rule 'gain' ranks by expected gain per cost, 'lowest'
    by the lowest chance; a document that does not fit the budget left is skipped and the next one tried."""
    hard = [d for d in docs if any(s not in SETTLED for s, _ in d["fields"].values())]
    if rule == "gain":
        ranked = sorted(hard, key=lambda d: (-doc_gain(table or {}, d["fields"]) / cost(d["chars"]), d["key"]))
        ranked = [d for d in ranked if doc_gain(table or {}, d["fields"]) > 0]
    elif rule == "lowest":
        ranked = sorted(hard, key=lambda d: (lowest(d["fields"]), d["key"]))
    else:
        raise ValueError(f"unknown rule {rule!r}")
    out, left = [], budget
    for d in ranked:
        c = cost(d["chars"])
        if c <= left:
            out.append(d["key"])
            left -= c
    return out
