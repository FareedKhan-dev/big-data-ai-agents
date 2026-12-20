"""refinery/loop2.py: loop 2 of the plan, the extraction programs (the credit table's 'programs' line, cap 95).

  Engineer  (3.8-27B) writes three different programs for one kind (refinery/programs.py's format: named RE2
            patterns, a map from fields to patterns, a chooser), after reading documents of the kind with their
            labels; later it repairs all three in one request per round
  Tester    (code) runs each program in the sandbox on the kind's training documents (the Engineer's 100) and on
            its 30 repair documents, and scores every field under the sealed matching rules. A repair is kept only
            when the repair documents' score rises, no field drops more than KEEP_DROP, and the program passes
            its checks (budget, chooser, no memorized label)
  Reviewer  (3.7-Max) reads each program and its failures on the training documents, finds the cause and says
            what to change

The repair documents' failures are never shown to an agent, so the keep decision is made on documents the agents
did not see. Stops after MAX_ROUNDS rounds, or after NO_GAIN_STOP rounds in a row in which no program was kept.

D32: every request after the first tells the Engineer why its last programs were refused or raised; a kind left with
fewer than N_PROGRAMS programs is asked for new ones (kept when right on a repair document); the fields no program
tries are named; and a program right on no repair document is dropped at the end.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from . import config, programs, readers
from .kinds import DATA_RULE, short_view
from .matching import CORE_FIELDS, US_STATES, outcome

N_PROGRAMS, MAX_ROUNDS, NO_GAIN_STOP, KEEP_DROP = 3, 4, 2, 0.02
EXAMPLE_DOCS, EXAMPLE_HEAD, EXAMPLE_TAIL = 12, 2_500, 500
FAILURES_PER_FIELD, CONTEXT = 3, 100
ENGINEER, REVIEWER = config.Q27B, config.QMAX37
ROLE = "programs"

CONTRACT = f"""A program is JSON with:
- name: a short lowercase name; approach: one sentence on how it finds the fields;
- patterns: at most {programs.MAX_PATTERNS} named RE2 patterns (Google RE2 syntax: no lookahead, no lookbehind, no
  back-references; (?i) for case-insensitive). Capture groups mark the value: it is the text from the start of the
  first group that matched to the end of the last, or the whole match when there is no group. The compiled patterns
  together must stay small (about {programs.MAX_PROGRAM_SIZE:,} units: avoid huge alternations and long counted
  repeats);
- fields: for each field, the names of the patterns whose hits can fill it; every name must be one of this
  program's own patterns. With at most {programs.MAX_PATTERNS} patterns a program need not try every field: the
  three programs share them;
- chooser: Python source that defines choose(field, cands) once, at the top level; helper functions beside it or
  inside it are allowed. cands lists the hits of that field's patterns in text order, each a dict with pattern,
  value (the capture group, or the whole match), start, end, before and after (up to {programs.CONTEXT} characters
  around the value). It returns {{"cand": index, "value": cleaned value}} or None when no candidate is right.
  Not allowed: import (the re module included), while, with, raise, class, global, print, and names of attributes
  that start with an underscore. It may use len, min, max, sorted, enumerate, range, int, float, str, bool, list,
  dict, set, tuple, any, all, zip, abs, round, sum, isinstance, reversed, and the helpers squash(text) (spaces
  collapsed), parse_date(text) (ISO date at the precision given), to_number(text), search(pattern, text) (RE2: the
  first match's value, from its groups as above, or None) and sub(pattern, repl, text) (RE2: every match replaced
  by repl, inserted as written).
Write values as the field asks: a date as parse_date gives it, a number through to_number, text through squash,
several authors joined by '; '.

A small example:
{{"name": "permit_header", "approach": "labelled lines near the top",
  "patterns": [{{"name": "permit_no", "pattern": "(?i)permit\\\\s+(?:no\\\\.?|number)\\\\s*[:#]?\\\\s*([A-Z0-9-]{{4,20}})"}},
               {{"name": "month_date", "pattern": "(?i)\\\\b((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\\\\.?\\\\s+\\\\d{{1,2}},\\\\s+\\\\d{{4}})"}}],
  "fields": [{{"field": "permit_number", "patterns": ["permit_no"]}}, {{"field": "date", "patterns": ["month_date"]}}],
  "chooser": "def choose(field, cands):\\n    if field == 'date':\\n        for i, c in enumerate(cands):\\n            if 'issued' in c['before'].lower():\\n                return {{'cand': i, 'value': parse_date(c['value'])}}\\n        return {{'cand': 0, 'value': parse_date(cands[0]['value'])}}\\n    return {{'cand': 0, 'value': squash(cands[0]['value'])}}"}}"""

ENGINEER_SYSTEM = (
    "You write extraction programs that run, with no model, on millions of documents of one kind. Each program "
    "finds the fields below in a document's full text with RE2 patterns and a short chooser. Write "
    f"{N_PROGRAMS} programs that work in different ways (for example labelled lines, layout positions, sentence "
    "patterns), so that when one fails another may succeed. A program may leave a field it cannot find to the "
    "others: an empty answer is better than a wrong one. Between them, the programs should try every field that "
    "the documents state in a form a pattern can find (a labelled line, a number with its label, a fixed phrase): "
    "a field no program tries is always missed. Never copy a value from the examples into a pattern or "
    "the chooser: a program that contains an answer is refused. " + DATA_RULE + "\n\n" + CONTRACT)

REVIEW_SYSTEM = (
    "You review extraction programs that failed on some documents. For each program, read its patterns and "
    "chooser and its failures (what the label says, the words around it in the document, and what the program "
    "returned), find the cause, and say exactly what to change: which pattern to fix or add, or how the chooser "
    "should pick. Prefer changes that fix many documents over one-off fixes. Call record_review once. "
    + DATA_RULE)


@dataclass
class Field:
    name: str
    rule: str  # the matching rule: a core field's own name, or a kind field's type
    text: str  # how the Engineer is told about it


def fields_for(schema: dict | None) -> list[Field]:
    """The core fields, then the kind's own fields from its schema."""
    out = [Field(f, f, f"{f} (core): {readers.FIELD_RULES[f]}") for f in CORE_FIELDS]
    for f in (schema or {}).get("fields") or []:
        extra = f" One of: {', '.join(f['values'])}." if f["type"] == "enum" else ""
        out.append(Field(f["name"], f["type"], f"{f['name']} ({f['type']}): {f['description']} Written as: "
                                                f"{f['cleaning']}.{extra}"))
    return out


def truth(row: dict | None, f: str):
    """(known, value): a found label is its value, not_stated is None; anything else is not known."""
    x = (row or {}).get(f) or {}
    if x.get("status") == "found":
        return True, x.get("value")
    if x.get("status") == "not_stated":
        return True, None
    return False, None


# ---- the Tester
def score(results: list[dict], labels: list[dict], fields: list[Field]) -> dict:
    """Outcomes per field over documents whose label is known, the field's F1, and the mean F1 over fields that
    have at least one found value in these labels."""
    per = {}
    for f in fields:
        c = {"right": 0, "wrong": 0, "missed": 0, "invented": 0, "absent": 0}
        for res, lab in zip(results, labels):
            known, ans = truth(lab, f.name)
            if not known:
                continue
            got = ((res or {}).get("fields") or {}).get(f.name)
            ours = got["value"] if got else None
            kw = {} if f.name in CORE_FIELDS else {"kind_type": f.rule}
            try:
                c[outcome(f.name, ours, ans, **kw)] += 1
            except ValueError:
                c["wrong"] += 1
        p_den, r_den = c["right"] + c["wrong"] + c["invented"], c["right"] + c["wrong"] + c["missed"]
        p = c["right"] / p_den if p_den else 0.0
        r = c["right"] / r_den if r_den else 0.0
        per[f.name] = {**c, "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "found": r_den}
    scored = [v["f1"] for v in per.values() if v["found"]]
    return {"fields": per, "mean_f1": round(sum(scored) / len(scored), 4) if scored else 0.0}


def keep(old: dict | None, new: dict | None) -> bool:
    """A repair stays when the mean F1 rises and no field with labels drops
    by more than KEEP_DROP, which is 0.02."""
    if new is None:
        return False
    if old is None:
        return True
    if new["mean_f1"] <= old["mean_f1"]:
        return False
    return all(new["fields"][f]["f1"] >= v["f1"] - KEEP_DROP
               for f, v in old["fields"].items() if v["found"])


def run_program(p: programs.Program, docs: list[readers.Doc]) -> tuple[list[dict] | None, str]:
    """The sandboxed run, in batches of at most the Tester's TESTER_DOC_LIMIT documents (D51: loop 3's sets add
    the hard documents and pass it), and the reason when the program cannot run (it goes back to the Engineer)."""
    try:
        n, out = config.TESTER_DOC_LIMIT, []
        for i in range(0, len(docs), n):
            out += programs.run_sandboxed(p, [d.text for d in docs[i:i + n]])
        return out, ""
    except (ValueError, RuntimeError, TimeoutError) as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:300]}"


def failures(p_results: list[dict], docs: list[readers.Doc], labels: list[dict], fields: list[Field],
             per_field: int = FAILURES_PER_FIELD) -> list[dict]:
    """Wrong, missed and invented values on training documents, with the words around the label and the hit."""
    out = []
    for f in fields:
        n = 0
        for res, doc, lab in zip(p_results, docs, labels):
            known, ans = truth(lab, f.name)
            if not known:
                continue
            got = ((res or {}).get("fields") or {}).get(f.name)
            ours = got["value"] if got else None
            kw = {} if f.name in CORE_FIELDS else {"kind_type": f.rule}
            try:
                o = outcome(f.name, ours, ans, **kw)
            except ValueError:
                o = "wrong"
            if o in ("right", "absent"):
                continue
            x = (lab or {}).get(f.name) or {}
            near = None
            if x.get("start") is not None:
                near = doc.text[max(0, x["start"] - CONTEXT):x["end"] + CONTEXT]
            hit = None
            if got:
                hit = doc.text[max(0, got["start"] - 60):got["end"] + 60]
            out.append({"doc": doc.key, "field": f.name, "outcome": o, "label": ans, "label_context": near,
                        "program_value": ours, "pattern": got["pattern"] if got else None, "hit_context": hit})
            n += 1
            if n >= per_field:
                break
    return out


# ---- the Engineer
def engineer_tool() -> dict:
    prog = {"type": "object", "properties": {
        "name": {"type": "string"}, "approach": {"type": "string"},
        "patterns": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "pattern": {"type": "string"}}, "required": ["name", "pattern"]}},
        "fields": {"type": "array", "items": {"type": "object", "properties": {
            "field": {"type": "string"}, "patterns": {"type": "array", "items": {"type": "string"}}},
            "required": ["field", "patterns"]}},
        "chooser": {"type": "string"}}, "required": ["name", "approach", "patterns", "fields", "chooser"]}
    return {"type": "function", "function": {
        "name": "write_programs", "description": f"Record the {N_PROGRAMS} programs.",
        "parameters": {"type": "object", "properties": {"programs": {"type": "array", "items": prog}},
                       "required": ["programs"]}}}


def review_tool() -> dict:
    item = {"type": "object", "properties": {"name": {"type": "string"}, "cause": {"type": "string"},
                                             "changes": {"type": "string"}}, "required": ["name", "cause", "changes"]}
    return {"type": "function", "function": {
        "name": "record_review", "description": "Record the cause of each program's failures and what to change.",
        "parameters": {"type": "object", "properties": {"programs": {"type": "array", "items": item}},
                       "required": ["programs"]}}}


def to_programs(args: dict | None, kind: str, field_names: list[str], labels: set[str],
                version: int = 1) -> tuple[list[programs.Program], list[str]]:
    """The tool's programs, each checked (budget, chooser, known fields, no memorized label); refused ones are
    reported by name with their problems."""
    out, problems = [], []
    for i, raw in enumerate(((args or {}).get("programs") or [])[:N_PROGRAMS]):
        if not isinstance(raw, dict):
            problems.append(f"program {i + 1} is not an object")
            continue
        name = str(raw.get("name") or f"p{i + 1}").strip().lower().replace(" ", "_")[:40]
        pats = {str(x.get("name", "")).strip(): str(x.get("pattern", "")) for x in raw.get("patterns") or []
                if isinstance(x, dict)}
        fmap = {str(x.get("field", "")).strip(): [str(n) for n in x.get("patterns") or []]
                for x in raw.get("fields") or [] if isinstance(x, dict)}
        unknown = sorted(f for f in fmap if f not in field_names)
        fmap = {f: ns for f, ns in fmap.items() if f in field_names}
        # a pattern RE2 cannot compile is dropped with a note, and the program is judged on the rest (D31)
        bad = sorted(n for n, pat in pats.items() if not programs.compiles(pat))
        if bad and len(bad) < len(pats):
            pats = {n: pat for n, pat in pats.items() if n not in bad}
            fmap = {f: [n for n in ns if n not in bad] for f, ns in fmap.items()}
            fmap = {f: ns for f, ns in fmap.items() if ns}
            problems.append(f"{name}: kept without patterns {bad}, which do not compile under RE2")
        # a field map that names patterns the program never defines keeps its known names (D32: a repair that hit the
        # pattern budget left its old names in the map, and the whole program was refused twice in a row)
        undefined = sorted({n for ns in fmap.values() for n in ns if n not in pats})
        if undefined:
            fmap = {f: [n for n in ns if n in pats] for f, ns in fmap.items()}
            fmap = {f: ns for f, ns in fmap.items() if ns}
            problems.append(f"{name}: its field map named patterns it does not define, {undefined[:8]}; those names "
                            f"were dropped")
        p = programs.Program(kind=kind, patterns=pats, fields=fmap, chooser=str(raw.get("chooser") or ""),
                             name=name, version=version)
        why = programs.vet(p) + [f"memorized label {m!r}" for m in programs.memorized(p, labels)]
        if unknown:
            why.append(f"unknown fields {unknown}")
        if not fmap:
            why.append("no field has a pattern")
        if why:
            problems.append(f"{name}: " + "; ".join(why[:6]))
            continue
        out.append(p)
    return out, problems


def _fields_text(fields: list[Field]) -> str:
    return "\n".join(f"- {f.text}" for f in fields)


def _example(doc: readers.Doc, lab_core: dict, lab_kind: dict | None, fields: list[Field], i: int) -> str:
    lines = []
    for f in fields:
        known, ans = truth(lab_core if f.name in CORE_FIELDS else lab_kind, f.name)
        if known:
            lines.append(f"  {f.name}: {json.dumps(ans, ensure_ascii=False)}")
    return (f'<document id="E{i + 1:02d}">\n{readers._inert(short_view(doc, EXAMPLE_HEAD, EXAMPLE_TAIL))}\n'
            f"</document>\nIts labels:\n" + "\n".join(lines))


def write(qwen, kind: dict, fields: list[Field], examples: list[tuple], labels: set[str],
          run: str) -> tuple[list[programs.Program], list[str]]:
    """The Engineer's first programs; one more request with the problems when fewer than N_PROGRAMS pass."""
    body = "\n\n".join(_example(d, c, k, fields, i) for i, (d, c, k) in enumerate(examples))
    user = (f"The kind: {kind['name']}: {kind.get('definition', '')}\nThe fields:\n{_fields_text(fields)}\n\n"
            f"Documents of this kind with their labels:\n\n{body}\n\nWrite the {N_PROGRAMS} programs.")
    msgs = [{"role": "system", "content": ENGINEER_SYSTEM}, {"role": "user", "content": user}]
    progs, problems = _ask_programs(qwen, msgs, kind["name"], fields, labels, run)
    if len(progs) < N_PROGRAMS and problems:
        msgs2 = msgs + [{"role": "assistant", "content": "(programs written)"},
                        {"role": "user", "content": "These programs were refused:\n" + "\n".join(problems) +
                         f"\n\nWrite all {N_PROGRAMS} programs again, fixing these problems."}]
        again, problems2 = _ask_programs(qwen, msgs2, kind["name"], fields, labels, run)
        if len(again) > len(progs):
            progs, problems = again, problems2
    return progs, problems


def _ask_programs(qwen, msgs, kind_name, fields, labels, run, version=1):
    r = qwen.chat(ENGINEER, msgs, role=ROLE, tools=[engineer_tool()], max_tokens=12_000, run=run)
    call = next((c for c in r.tool_calls if c["name"] == "write_programs" and isinstance(c["arguments"], dict)), None)
    return to_programs(call["arguments"] if call else None, kind_name, [f.name for f in fields], labels, version)


def _program_text(p: programs.Program, sc: dict | None) -> str:
    return json.dumps({"name": p.name, "patterns": p.patterns, "fields": p.fields, "chooser": p.chooser,
                       "training_f1": {f: v["f1"] for f, v in (sc or {}).get("fields", {}).items()}},
                      ensure_ascii=False, indent=1)


def review(qwen, kind: dict, progs: list[programs.Program], train_scores: dict, fails: dict, run: str,
           note: str = "") -> dict:
    """The Reviewer's cause and changes per program name; `note` adds what the reader should know first (loop 3's
    tickets)."""
    parts = [f"Program {p.name}:\n{_program_text(p, train_scores.get(p.name))}\nIts failures on training "
             f"documents:\n{json.dumps(fails.get(p.name, []), ensure_ascii=False, indent=0)}" for p in progs]
    user = (f"The kind: {kind['name']}: {kind.get('definition', '')}\n\n" + (f"{note}\n\n" if note else "")
            + "\n\n".join(parts))
    r = qwen.chat(REVIEWER, [{"role": "system", "content": REVIEW_SYSTEM}, {"role": "user", "content": user}],
                  role=ROLE, tools=[review_tool()], max_tokens=6_000, run=run)
    call = next((c for c in r.tool_calls if c["name"] == "record_review" and isinstance(c["arguments"], dict)), None)
    return {str(x.get("name", "")).strip().lower(): x for x in ((call or {}).get("arguments") or {}).get("programs")
            or [] if isinstance(x, dict)}


def repair(qwen, kind: dict, fields: list[Field], progs: list[programs.Program], advice: dict,
           fails: dict, labels: set[str], run: str, version: int, note: str = "", problems: list[str] | None = None,
           missing: int = 0, examples: list[tuple] | None = None) -> tuple[list[programs.Program], list[str]]:
    """All programs rewritten in one request, from the Reviewer's advice and the training failures.

    D32: `problems` (why last round's programs were refused, or raised) goes back to the Engineer, which before
    repeated a refused pattern round after round; `missing` asks for that many new programs, written from the
    example documents, when fewer than N_PROGRAMS are kept; the fields no program tries are named."""
    parts = []
    for p in progs:
        a = advice.get(p.name, {})
        parts.append(f"Program {p.name} as it is:\n{_program_text(p, None)}\nWhat goes wrong: {a.get('cause', '')}\n"
                     f"What to change: {a.get('changes', '')}\nFailures:\n"
                     f"{json.dumps(fails.get(p.name, []), ensure_ascii=False, indent=0)}")
    tried = {f for p in progs for f in p.fields}
    untried = [f.name for f in fields if f.name not in tried]
    user = (f"The kind: {kind['name']}: {kind.get('definition', '')}\nThe fields:\n{_fields_text(fields)}\n\n"
            + (f"{note}\n\n" if note else ""))
    if problems:
        user += ("Problems with the programs you wrote last time (fix them, and do not repeat them):\n"
                 + "\n".join(f"- {x}" for x in problems) + "\n\n")
    asks = []
    if progs:
        user += "\n\n".join(parts) + "\n\n"
        asks.append(f"Rewrite all {len(progs)} programs with these changes, keeping their names.")
    if missing:
        ex = "\n\n".join(_example(d, c, k, fields, i) for i, (d, c, k) in enumerate(examples or []))
        if ex:
            user += f"Documents of this kind with their labels:\n\n{ex}\n\n"
        start = (f"Also write {missing} new program{'s' if missing > 1 else ''} with new names that work in other "
                 f"ways than these") if progs else f"Write {missing} programs that work in different ways"
        asks.append(start + (f", trying first the fields no program tries yet: {', '.join(untried)}." if progs and
                             untried else "."))
    elif untried:
        asks.append(f"No program tries these fields yet: {', '.join(untried)}. Add patterns for those a pattern "
                    f"can find, within each program's budget.")
    msgs = [{"role": "system", "content": ENGINEER_SYSTEM}, {"role": "user", "content": user + " ".join(asks)}]
    return _ask_programs(qwen, msgs, kind["name"], fields, labels, run, version)


def _labels_of(tlabs: list[dict], fields: list[Field], texts: list[str] | None = None) -> set[str]:
    """Found label values of the training documents: a program holding one of them is refused. Left out: an enum's
    values, which are the schema's own words (before D31 'certificate_of_service' was refused), and a value that is
    the kind's vocabulary rather than one document's answer (D32: a legal filing program was refused for naming
    'Supreme Court'): a label of RECURRING or more training documents, or words found in the text of RECURRING or
    more of them (`texts`)."""
    docs: dict[str, set[int]] = {}
    for i, lab in enumerate(tlabs):
        for f in fields:
            if f.rule == "enum":
                continue
            known, v = truth(lab, f.name)
            if known and v:
                for x in (v if isinstance(v, list) else [v]):
                    docs.setdefault(str(x), set()).add(i)
    seen: dict[str, set[int]] = {}
    for x, ids in docs.items():
        seen.setdefault(_norm(x), set()).update(ids)
    out = {x for x in docs if x.strip().lower() not in GAZETTEER and len(seen[_norm(x)]) < RECURRING}
    if texts:
        flat = [_norm(t) for t in texts]
        out = {x for x in out if sum(1 for t in flat if _norm(x) in t) < RECURRING}
    return out


def _norm(x: str) -> str:
    return " ".join(x.split()).lower()


RECURRING = 3


# General vocabulary a program may name, never one document's answer: the US states the sealed matching rules expand
# (a place pattern that lists them was refused for the label 'Massachusetts' before D31).
GAZETTEER = set(US_STATES.values())


def _raised(name: str, results: list[dict]) -> str:
    """A note when the chooser raised on some documents (each costs its field only, so it is easy to miss)."""
    bad = [r for r in results if (r or {}).get("errors")]
    if not bad:
        return ""
    return (f"{name}: its chooser raised on {len(bad)} of {len(results)} training documents, for example "
            f"{bad[0]['errors'][0]}")


def _rights(sc: dict | None) -> int:
    return sum(v["right"] for v in (sc or {}).get("fields", {}).values())


def measure(progs: list[programs.Program], tdocs, tlabs, vdocs, vlabs, fields: list[Field],
            refused: list[str]) -> dict[str, dict]:
    """Each program that runs, with its training and repair scores and its training failures. A program that cannot
    run, and a chooser that raised, are noted in `refused` (the next request shows them to the Engineer)."""
    kept: dict[str, dict] = {}
    for p in progs:
        (tr, err), (va, err2) = run_program(p, tdocs), run_program(p, vdocs)
        if tr is None or va is None:
            refused.append(f"{p.name}: does not run ({err or err2})")
            continue
        kept[p.name] = {"program": p, "train": score(tr, tlabs, fields), "val": score(va, vlabs, fields),
                        "fails": failures(tr, tdocs, tlabs, fields)}
        if note := _raised(p.name, tr):
            refused.append(note)
    return kept


def rounds(qwen, kind: dict, fields: list[Field], kept: dict[str, dict], labels: set[str], tdocs, tlabs, vdocs,
           vlabs, run: str, max_rounds: int, first_version: int = 2, note: str = "",
           problems: list[str] | None = None, examples: list[tuple] | None = None) -> list[dict]:
    """Review, repair and the keep rule, round after round; `kept` is updated in place. Returns the rounds' log.

    D32: each request carries the previous round's problems (`problems` for the first). With `examples`, a kind
    holding fewer than N_PROGRAMS programs is asked for new ones; a new program is added when it runs and is right
    on at least one value of the repair documents, which the agents never see. A round that adds a program counts
    as a gain."""
    log, no_gain = [], 0
    problems = list(problems or [])
    for rnd in range(1, max_rounds + 1):
        missing = max(0, N_PROGRAMS - len(kept)) if examples is not None else 0
        if (not kept and not missing) or no_gain >= NO_GAIN_STOP:
            break
        cur = [k["program"] for k in kept.values()]
        fails = {n: k["fails"] for n, k in kept.items()}
        advice = review(qwen, kind, cur, {n: k["train"] for n, k in kept.items()}, fails, run, note=note) if cur \
            else {}
        new, refused = repair(qwen, kind, fields, cur, advice, fails, labels, run, version=first_version + rnd - 1,
                              note=note, problems=problems, missing=missing, examples=examples)
        line = {"round": rnd, "refused": refused, "kept": [], "reverted": [], "added": []}
        nxt = list(refused)
        for p in new:
            if p.name not in kept and not missing:
                line["reverted"].append(f"{p.name}: a new name")
                continue
            (tr, err), (va, err2) = run_program(p, tdocs), run_program(p, vdocs)
            if tr is None or va is None:
                line["reverted"].append(f"{p.name} (does not run: {err or err2})")
                nxt.append(f"{p.name}: does not run ({err or err2})")
                continue
            sv = score(va, vlabs, fields)
            entry = {"program": p, "train": score(tr, tlabs, fields), "val": sv,
                     "fails": failures(tr, tdocs, tlabs, fields)}
            if p.name not in kept:
                if _rights(sv) > 0:
                    kept[p.name] = entry
                    line["added"].append(p.name)
                    missing -= 1
                else:
                    line["reverted"].append(f"{p.name}: new, and nothing right on the repair documents")
            elif keep(kept[p.name]["val"], sv):
                kept[p.name] = entry
                line["kept"].append(p.name)
            else:
                line["reverted"].append(p.name)
            if raised := _raised(p.name, tr):
                nxt.append(raised)
        no_gain = 0 if line["kept"] or line["added"] else no_gain + 1
        problems = nxt
        log.append(line)
    return log


def improve(qwen, kind: dict, schema: dict | None, train: list[tuple], val: list[tuple], run: str,
            max_rounds: int = MAX_ROUNDS) -> dict:
    """Loop 2 for one kind. `train` and `val` are lists of (Doc, core label row, kind label row or None).

    Returns the kept programs with their scores, and a log of every round."""
    fields = fields_for(schema)
    tdocs, vdocs = [d for d, _, _ in train], [d for d, _, _ in val]
    tlabs = [{**(c or {}), **(k or {})} for _, c, k in train]
    vlabs = [{**(c or {}), **(k or {})} for _, c, k in val]
    labels = _labels_of(tlabs, fields, [d.text for d in tdocs])
    examples = train[:EXAMPLE_DOCS]
    progs, problems = write(qwen, kind, fields, examples, labels, run)
    log = [{"round": 0, "written": [p.name for p in progs], "refused": problems}]
    kept = measure(progs, tdocs, tlabs, vdocs, vlabs, fields, log[-1]["refused"])
    log += rounds(qwen, kind, fields, kept, labels, tdocs, tlabs, vdocs, vlabs, run, max_rounds,
                  problems=list(log[0]["refused"]), examples=examples)
    # a program right on no value of the repair documents would only cost time on the 10M (D32)
    dropped = [n for n, k in kept.items() if _rights(k["val"]) == 0]
    if dropped:
        log.append({"round": "final", "dropped": [f"{n}: nothing right on the repair documents" for n in dropped]})
        for n in dropped:
            del kept[n]
    return {"kind": kind["name"], "fields": [f.name for f in fields],
            "programs": [{"program": json.loads(k["program"].to_json()), "train": k["train"], "val": k["val"]}
                         for k in kept.values()], "log": log}
