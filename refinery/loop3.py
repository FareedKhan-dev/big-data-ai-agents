"""refinery/loop3.py: loop 3 of the plan (Stage 2, the 'release' sub-cap, cap 120): from the 1M trial's failures to
version 2.

  compare     code: version 1's stored outcome of every field of a hard document against Reader A's new label of it,
              under the sealed matching rules (right, wrong, invented, missed_absent, held_back, unresolved_wrong,
              unresolved_extra, missed, absent_ok, or unknown when the label is not usable); the kind itself is a
              field too (wrong when Reader A gives another kind), and a kind's own fields are compared only where
              Reader A and the classifier agree on the kind
  clusters    code: the failures grouped by (version 1's kind, field, outcome); a group that holds at least
              TICKET_SHARE of all failures (and TICKET_MIN of them) gets a ticket, with the traits of its documents
              (scans, cut-off files, a kind Reader A disagrees with, the kind classifier's confidence)
  tickets     the Failure Analyst (3.8-27B), one request per group: it reads SAMPLE of the group's documents with
              version 1's values and the labels and writes a ticket: its type (program_gap, new_layout, threshold,
              damaged_scan, wrong_label, new_sub_kind), the cause, the documents that show it and the action. Code
              keeps a ticket only when it cites at least two of the documents it was shown
  repairs     per kind with a program_gap or new_layout ticket: loop 2's Reviewer and Engineer start from version 1's
              programs, with the tickets in front of them; a repair is kept only when the score on held-out labels
              rises (loop2.keep). Version 1's programs stay where nothing is kept
  version 2   the programs, the new labels (training data for the tagger, the text reader and the kind classifier
              in session C), and the page reader's priorities from damaged_scan tickets

A new sub-kind may only split an existing kind (so the exams' kind labels stay valid), and only when it has at least
kinds.MIN_KIND_DOCS labelled documents; otherwise its ticket is reported and nothing changes.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter

from . import config, lake, loop2, matching, readers
from .docs import stream
from .kinds import DATA_RULE, short_view
from .matching import CORE_FIELDS

ROLE = "release"
OUTCOMES = ("right", "wrong", "invented", "missed_absent", "held_back", "unresolved_wrong", "unresolved_extra",
            "missed", "absent_ok", "unknown")
FAILURES = ("wrong", "invented", "missed_absent", "missed", "held_back", "unresolved_wrong")
TICKET_TYPES = ("program_gap", "new_layout", "threshold", "damaged_scan", "wrong_label", "new_sub_kind")
REPAIRABLE = ("program_gap", "new_layout")
TICKET_SHARE, TICKET_MIN, SAMPLE = 0.005, 20, 8
SAMPLE_HEAD, SAMPLE_TAIL, CONTEXT = 1_500, 300, 150
HELD_OUT = 0.3  # the share of a kind's labelled hard documents kept to decide its repairs
MAX_ROUNDS = 2


def compare(field: str, v1: dict | None, lab: dict | None, kind_type: str | None = None) -> str:
    """Version 1's outcome for one field against a new label (see the module's list)."""
    status = (lab or {}).get("status")
    if status not in ("found", "not_stated"):
        return "unknown"
    ans = lab.get("value") if status == "found" else None
    have, val = (v1 or {}).get("status", "not_found"), lake.decode_value(field, (v1 or {}).get("value"))
    kw = {"kind_type": kind_type} if kind_type else {}

    def same() -> bool:
        try:
            return val is not None and matching.same(field, val, ans, **kw)
        except ValueError:
            return False

    if have == "accepted":
        return "invented" if ans is None else ("right" if same() else "wrong")
    if have == "not_stated":
        return "right" if ans is None else "missed_absent"
    if have == "unresolved":
        return "unresolved_extra" if ans is None else ("held_back" if same() else "unresolved_wrong")
    return "absent_ok" if ans is None else "missed"


def traits(row: dict) -> dict:
    """What the data says about a hard document, before anyone reads it."""
    return {"scan": str(row.get("extractor") or "").lower() not in ("", "docling"),
            "cut_off": bool(row.get("is_truncated")), "kind_p": row.get("kind_p")}


def outcomes(hard: list[dict], core: dict[str, dict], kind_rows: dict[str, dict],
             kind_types: dict[str, dict[str, str]]) -> list[dict]:
    """Per hard document: its kind, Reader A's kind, its traits and every field's outcome. `core` and `kind_rows`
    are Reader A's labels by key; `kind_types` maps a kind to its fields' types."""
    out = []
    for row in hard:
        v1 = json.loads(row["v1"]) if isinstance(row.get("v1"), str) else (row.get("v1") or {})
        lab = core.get(row["key"]) or {}
        kind = row.get("kind")
        res = {f: compare(f, v1.get(f), lab.get(f)) for f in CORE_FIELDS}
        if lab.get("kind"):  # the kind itself: Reader A's kind against the classifier's
            res["kind"] = "right" if lab["kind"] == kind else "wrong"
        krow = kind_rows.get(row["key"])
        if krow and lab.get("kind") == kind:  # a kind's own fields are compared only where both agree on the kind
            for f, t in (kind_types.get(kind) or {}).items():
                res[f] = compare(f, v1.get(f), krow.get(f), kind_type=t)
        out.append({"key": row["key"], "kind": kind, "label_kind": lab.get("kind"), **traits(row), "fields": res})
    return out


def clusters(per_doc: list[dict]) -> tuple[list[dict], int]:
    """Failure groups by (kind, field, outcome) that earn a ticket, largest first, and the number of failures."""
    groups: dict[tuple, list[dict]] = {}
    for d in per_doc:
        for f, o in d["fields"].items():
            if o in FAILURES:
                groups.setdefault((str(d["kind"]), f, o), []).append(d)
    total = sum(len(v) for v in groups.values())
    need = max(TICKET_MIN, math.ceil(round(TICKET_SHARE * total, 6)))
    out = []
    for (kind, field, outcome), docs in sorted(groups.items(), key=lambda x: (-len(x[1]), x[0])):
        if len(docs) < need:
            continue
        ps = [d["kind_p"] for d in docs if isinstance(d["kind_p"], (int, float))]
        order = stream(config.DRAW_SEED, f"loop3/{kind}/{field}/{outcome}").sample(
            sorted(d["key"] for d in docs), len(docs))
        out.append({"id": f"C{len(out) + 1:03d}", "kind": kind, "field": field, "outcome": outcome, "n": len(docs),
                    "share": round(len(docs) / total, 4), "keys": order,
                    "traits": {"scan": round(sum(d["scan"] for d in docs) / len(docs), 3),
                               "cut_off": round(sum(d["cut_off"] for d in docs) / len(docs), 3),
                               "other_kind": round(sum(1 for d in docs if d["label_kind"] not in (None, d["kind"]))
                                                   / len(docs), 3),
                               "kind_p_median": round(statistics.median(ps), 3) if ps else None}})
    return out, total


# ---- the Failure Analyst
ANALYST_SYSTEM = (
    "You analyse where an extraction pipeline fails on documents of one kind. You get one group of failures (the "
    "same kind, field and kind of failure), what the data says about the group's documents, and some of them: what "
    "the pipeline stored for the field, what a careful reader labelled, and the words around the label. Find the one "
    "cause that explains most of them and call record_ticket once:\n"
    "- type: program_gap (the patterns miss a common wording), new_layout (the documents lay the field out in a "
    "way the programs do not expect), threshold (right values were held back as unsure, or wrong ones accepted as "
    "sure), damaged_scan (the text itself is damaged, so only the original page can help), wrong_label (the label is "
    "wrong and the pipeline right), or new_sub_kind (the documents form a kind of their own inside this kind);\n"
    "- cause: what goes wrong, in two or three sentences;\n"
    "- documents: the ids of the shown documents that show this cause;\n"
    "- action: what should change, concretely;\n"
    "- sub_kind: for new_sub_kind only, its name and a one-sentence definition.\n" + DATA_RULE)


def ticket_tool() -> dict:
    sub = {"type": "object", "properties": {"name": {"type": "string"}, "definition": {"type": "string"}}}
    return {"type": "function", "function": {
        "name": "record_ticket", "description": "Record the ticket for this group of failures.",
        "parameters": {"type": "object", "properties": {
            "type": {"type": "string", "enum": list(TICKET_TYPES)}, "cause": {"type": "string"},
            "documents": {"type": "array", "items": {"type": "string"}}, "action": {"type": "string"},
            "sub_kind": sub}, "required": ["type", "cause", "documents", "action"]}}}


def _sample_text(i: int, doc: readers.Doc, field: str, v1: dict, lab: dict) -> str:
    near = ""
    if lab.get("start") is not None:
        near = doc.text[max(0, lab["start"] - CONTEXT):lab["end"] + CONTEXT]
    stored = {k: v1.get(k) for k in ("status", "value", "source", "reason", "prob")}
    return (f'<document id="F{i + 1:02d}">\n{readers._inert(short_view(doc, SAMPLE_HEAD, SAMPLE_TAIL))}\n'
            f"</document>\nThe pipeline stored for {field}: {json.dumps(stored, ensure_ascii=False, default=str)}\n"
            f"The reader's label: {json.dumps(lab.get('value'), ensure_ascii=False)} ({lab.get('status')})\n"
            f"Words around the label: {readers._inert(near) if near else '(none)'}")


def analyse(qwen, cluster: dict, docs: dict[str, readers.Doc], v1: dict[str, dict], labels: dict[str, dict],
            run: str) -> dict:
    """One ticket for one group; a ticket citing fewer than two shown documents is kept as 'unclear'."""
    shown = [k for k in cluster["keys"] if k in docs][:SAMPLE]
    f = cluster["field"]

    def stored(k: str) -> dict:  # the kind itself: what the classifier said is the group's kind (D50)
        return {"status": "classifier", "value": cluster["kind"]} if f == "kind" else (v1.get(k) or {}).get(f) or {}

    def label(k: str) -> dict:  # Reader A's kind is a name, a field's label a dict
        x = (labels.get(k) or {}).get(f)
        return x if isinstance(x, dict) else ({"status": "found", "value": x} if x is not None else {})

    body = "\n\n".join(_sample_text(i, docs[k], f, stored(k), label(k)) for i, k in enumerate(shown))
    user = (f"Kind: {cluster['kind']}\nField: {cluster['field']}\nFailure: {cluster['outcome']} in {cluster['n']} "
            f"documents ({cluster['share']:.1%} of all failures)\nWhat the data says about them: "
            f"{json.dumps(cluster['traits'])}\n\nSome of them:\n\n{body}\n\nRecord the ticket.")
    r = qwen.chat(config.Q27B, [{"role": "system", "content": ANALYST_SYSTEM}, {"role": "user", "content": user}],
                  role=ROLE, tools=[ticket_tool()], max_tokens=4_000, run=run)
    call = next((c for c in r.tool_calls if c["name"] == "record_ticket" and isinstance(c["arguments"], dict)), None)
    args = (call or {}).get("arguments") or {}
    ids = {f"F{i + 1:02d}": k for i, k in enumerate(shown)}
    cited = sorted({ids[x] for x in args.get("documents") or [] if x in ids})
    kind_ok = args.get("type") in TICKET_TYPES and len(cited) >= 2
    out = {"cluster": cluster["id"], "kind": cluster["kind"], "field": cluster["field"],
           "outcome": cluster["outcome"], "n": cluster["n"], "shown": shown,
           "type": args.get("type") if kind_ok else "unclear", "cause": str(args.get("cause") or "")[:1500],
           "documents": cited, "action": str(args.get("action") or "")[:1500]}
    if out["type"] == "new_sub_kind":
        sub = args.get("sub_kind") or {}
        out["sub_kind"] = {"name": str(sub.get("name") or "").strip().lower(),
                           "definition": str(sub.get("definition") or "").strip()}
    return out


def ticket_note(tickets: list[dict]) -> str:
    """What loop 2's Reviewer and Engineer read first when they repair a kind's programs."""
    lines = [f"- {t['field']}: {t['outcome']} in {t['n']} trial documents. Cause: {t['cause']} Action: {t['action']}"
             for t in tickets]
    return ("Tickets from the trial on a million documents, written after reading where these programs failed:\n"
            + "\n".join(lines))


def split_hard(keys: list[str], kind: str) -> tuple[list[str], list[str]]:
    """A kind's labelled hard documents: the part the agents see, and the held-out part that decides repairs."""
    order = stream(config.DRAW_SEED, f"loop3/held_out/{kind}").sample(sorted(keys), len(keys))
    cut = len(order) - int(round(HELD_OUT * len(order)))
    return order[:cut], order[cut:]


def repair_kind(qwen, kind: dict, schema: dict | None, v1_programs: list[dict], tickets: list[dict],
                train: list[tuple], val: list[tuple], run: str) -> dict:
    """Loop 2's rounds, started from version 1's programs with the kind's tickets in front of the agents."""
    from . import programs
    fields = loop2.fields_for(schema)
    tdocs, vdocs = [d for d, _, _ in train], [d for d, _, _ in val]
    tlabs = [{**(c or {}), **(k or {})} for _, c, k in train]
    vlabs = [{**(c or {}), **(k or {})} for _, c, k in val]
    progs = [programs.Program.from_json(json.dumps(p["program"])) for p in v1_programs]
    start = {"refused": []}
    kept = loop2.measure(progs, tdocs, tlabs, vdocs, vlabs, fields, start["refused"])
    before = {n: k["val"]["mean_f1"] for n, k in kept.items()}
    first = 1 + max((p.version for p in progs), default=1)
    labels = loop2._labels_of(tlabs, fields, [d.text for d in tdocs])
    log = loop2.rounds(qwen, kind, fields, kept, labels, tdocs, tlabs, vdocs, vlabs, run, MAX_ROUNDS,
                       first_version=first, note=ticket_note(tickets), examples=train[:loop2.EXAMPLE_DOCS])
    return {"kind": kind["name"], "fields": [f.name for f in fields], "tickets": [t["cluster"] for t in tickets],
            "before": before, "after": {n: k["val"]["mean_f1"] for n, k in kept.items()},
            "programs": [{"program": json.loads(k["program"].to_json()), "train": k["train"], "val": k["val"]}
                         for k in kept.values()], "log": [start, *log]}


def page_priority(tickets: list[dict]) -> list[dict]:
    """The page reader's priorities in version 2: the kinds and fields whose failures a ticket traced to damaged
    text."""
    return [{"kind": t["kind"], "field": t["field"], "cluster": t["cluster"], "n": t["n"]}
            for t in tickets if t["type"] == "damaged_scan"]


def outcome_table(per_doc: list[dict]) -> dict[str, dict[str, int]]:
    """Counts of every outcome per field, for the report."""
    table: dict[str, Counter] = {}
    for d in per_doc:
        for f, o in d["fields"].items():
            table.setdefault(f, Counter())[o] += 1
    return {f: {o: c.get(o, 0) for o in OUTCOMES} for f, c in sorted(table.items())}
