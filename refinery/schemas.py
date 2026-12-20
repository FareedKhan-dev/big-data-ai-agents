"""refinery/schemas.py: each kind's own fields, from two agents (Stage 1, step 6; the credit table's 'kinds' line).

  Schema Architect  (3.7-Max) one request per kind: MIN_FIELDS to MAX_FIELDS fields beyond the six core ones, each
                    with a type from matching.KIND_TYPES, a cleaning rule, what counts as evidence, what "not stated"
                    means, and the allowed values of an enum
  Loss Auditor      (3.8-27B) reads documents of the kind in packs and lists the facts they state that no field
                    holds, each with the exact words; code keeps only gaps whose words are in the document
  revision          the Architect groups the verified gaps; a field is added only when at least GAP_SHARE of the
                    audited documents need it, counted by code from the document ids it gives (AUDIT_ROUNDS rounds)

Code refuses any field that would hold a private person's contact details or identity numbers (the privacy rule),
any type outside KIND_TYPES, an enum without values, and a name that repeats a core field.
"""

from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor

from . import config, readers
from .kinds import DATA_RULE, _call, _docs_message
from .matching import CORE_FIELDS, KIND_TYPES, words

MIN_FIELDS, MAX_FIELDS, GAP_SHARE, AUDIT_ROUNDS = 4, 10, 0.10, 2
AUDIT_PACK, AUDIT_DOCS = 8, 16  # two packs of 8 a kind a round: about 60 requests over 2 rounds and 25 to 30 kinds
SAMPLE_DOCS = 4
AUDIT_HEAD, AUDIT_TAIL = 3_000, 500
PRIVATE = re.compile(r"(?i)\b(e-?mail|phone|telephone|mobile|fax|home address|street address|ssn|social security|"
                     r"passport|driver'?s? licen[cs]e|national id|tax id|date of birth|birth ?date)\b")
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
RESERVED = ("id", "kind")  # keys of every document entry in a reader's tool

ARCHITECT_SYSTEM = (
    "You design the fields a records team extracts from one kind of document. Every document already gets six "
    f"core fields ({', '.join(CORE_FIELDS)}); do not repeat them. Call record_schema once with {MIN_FIELDS} to "
    f"{MAX_FIELDS} fields that most documents of this kind state and that people search or filter by. Each field:\n"
    "- name: lower case with underscores (for example permit_number);\n"
    f"- type: one of {', '.join(KIND_TYPES)};\n"
    "- description: what the field holds, in one sentence;\n"
    "- cleaning: how a value is written once extracted (for example 'digits only', 'ISO date');\n"
    "- evidence: what words in a document state it;\n"
    "- not_stated: what it means when a document does not give it;\n"
    "- values: for an enum only, every allowed value.\n"
    "Never design a field for a private person's email, phone number, street address, date of birth or identity "
    f"number. {DATA_RULE}")

AUDITOR_SYSTEM = (
    "You check whether a list of fields loses information. For every document, list the facts it clearly states "
    "that none of the fields below would hold: give each a short name and copy the exact words of the document "
    "that state it. Leave out page numbers, running headers and boilerplate. Call record_gaps once, with an entry "
    f"for every document (an empty list when nothing is lost). {DATA_RULE}")

REVISE_SYSTEM = (
    "Readers listed facts that documents of this kind state and no field holds. Group the facts that mean the same "
    "thing, and for each group that deserves a field, call record_additions with a new field (as before: name, "
    "type, description, cleaning, evidence, not_stated, values for an enum) and the ids of every document in the "
    "group. Add nothing for facts that are rare, private or boilerplate.")


def field_item(with_docs: bool = False) -> dict:
    props = {"name": {"type": "string"}, "type": {"type": "string", "enum": list(KIND_TYPES)},
             "description": {"type": "string"}, "cleaning": {"type": "string"}, "evidence": {"type": "string"},
             "not_stated": {"type": "string"}, "values": {"type": "array", "items": {"type": "string"}}}
    req = ["name", "type", "description", "cleaning", "evidence", "not_stated"]
    if with_docs:
        props["documents"] = {"type": "array", "items": {"type": "string"}}
        req.append("documents")
    return {"type": "object", "properties": props, "required": req}


def schema_tool() -> dict:
    return {"type": "function", "function": {
        "name": "record_schema", "description": "Record the fields of this kind of document.",
        "parameters": {"type": "object", "properties": {"fields": {"type": "array", "items": field_item()}},
                       "required": ["fields"]}}}


def gaps_tool() -> dict:
    gap = {"type": "object", "properties": {"fact": {"type": "string"}, "quote": {"type": "string"}},
           "required": ["fact", "quote"]}
    item = {"type": "object", "properties": {"id": {"type": "string"}, "gaps": {"type": "array", "items": gap}},
            "required": ["id", "gaps"]}
    return {"type": "function", "function": {
        "name": "record_gaps", "description": "Record the lost facts of every document.",
        "parameters": {"type": "object", "properties": {"documents": {"type": "array", "items": item}},
                       "required": ["documents"]}}}


def additions_tool() -> dict:
    return {"type": "function", "function": {
        "name": "record_additions", "description": "Record the fields to add, each with its documents.",
        "parameters": {"type": "object", "properties": {"fields": {"type": "array", "items": field_item(True)}},
                       "required": ["fields"]}}}


def vet_field(f: dict, taken: set[str]) -> str | None:
    """Why a proposed field is refused, or None when it is kept."""
    name = str(f.get("name", "")).strip().lower()
    text = " ".join(str(f.get(k, "")) for k in ("name", "description", "evidence")).replace("_", " ")
    if not NAME_RE.match(name):
        return f"bad name {name!r}"
    if name in CORE_FIELDS or name in taken or name in RESERVED:
        return f"{name} repeats a field"
    if f.get("type") not in KIND_TYPES:
        return f"{name}: type {f.get('type')!r} is not one of {KIND_TYPES}"
    if f.get("type") == "enum" and not [v for v in f.get("values") or [] if str(v).strip()]:
        return f"{name}: an enum needs its values"
    if PRIVATE.search(text):
        return f"{name}: a private person's contact details or identity are never a field"
    return None


def keep_fields(proposed: list, taken: set[str] | None = None, limit: int = MAX_FIELDS) -> tuple[list[dict], list[str]]:
    taken = set(taken or ())
    kept, refused = [], []
    for f in proposed or []:
        if not isinstance(f, dict):
            continue
        why = vet_field(f, taken)
        if why:
            refused.append(why)
            continue
        if len(kept) >= limit:
            refused.append(f"{f['name']}: over {limit} fields")
            continue
        g = {k: f.get(k) for k in ("name", "type", "description", "cleaning", "evidence", "not_stated")}
        g["name"] = g["name"].strip().lower()
        if f.get("type") == "enum":
            g["values"] = sorted({str(v).strip() for v in f["values"] if str(v).strip()})
        kept.append(g)
        taken.add(g["name"])
    return kept, refused


def architect(qwen, kind: dict, facts: list[str], samples: list[readers.Doc], run: str = "schema") -> dict:
    """One kind's fields: the definition, the facts the survey noted for it and a few documents go in."""
    listed = sorted({f.strip().lower() for f in facts if f and f.strip()})[:60]
    user = (f"The kind: {kind['name']}\nDefinition: {kind['definition']}\nIncludes: {kind.get('includes', '')}\n"
            f"Excludes: {kind.get('excludes', '')}\nFacts the survey noted for it: {'; '.join(listed)}\n\n"
            "Some documents of this kind:\n\n" +
            _docs_message(samples, AUDIT_HEAD, AUDIT_TAIL, "Design this kind's fields."))
    _, args = _call(qwen, config.QMAX37, ARCHITECT_SYSTEM, user, schema_tool(), max_tokens=6_000, run=run)
    kept, refused = keep_fields((args or {}).get("fields"))
    problems = refused + ([f"{len(kept)} fields, fewer than {MIN_FIELDS}"] if len(kept) < MIN_FIELDS else [])
    return {"kind": kind["name"], "fields": kept, "problems": problems}


def fields_text(schema: dict) -> str:
    core = "\n".join(f"- {f} (core): {r}" for f, r in readers.FIELD_RULES.items())
    own = "\n".join(f"- {f['name']} ({f['type']}): {f['description']}" for f in schema["fields"])
    return f"{core}\n{own}"


def audit_pack(qwen, schema: dict, pack: list[readers.Doc], run: str) -> list[dict]:
    """Verified gaps of one pack: [{key, fact, quote, start}], a gap whose words are not in the document dropped."""
    user = (f"The fields of this kind ({schema['kind']}):\n{fields_text(schema)}\n\n" +
            _docs_message(pack, AUDIT_HEAD, AUDIT_TAIL, "List the lost facts of every document above."))
    _, args = _call(qwen, config.Q27B, AUDITOR_SYSTEM, user, gaps_tool(), max_tokens=6_000, run=run)
    ids = {f"D{i + 1:02d}": d for i, d in enumerate(pack)}
    out = []
    for e in readers.entries(args):
        d = ids.get(e.get("id")) if isinstance(e, dict) else None
        for g in (e or {}).get("gaps") or [] if d else []:
            if not isinstance(g, dict) or not str(g.get("fact", "")).strip():
                continue
            where = readers.find_quote(d.text, str(g.get("quote", "")))
            if where:
                out.append({"key": d.key, "fact": str(g["fact"]).strip(), "quote": g["quote"], "start": where[0]})
    return out


def audit(qwen, schema: dict, docs: list[readers.Doc], run: str, workers: int = 8) -> list[dict]:
    packs = [docs[s:s + AUDIT_PACK] for s in range(0, len(docs), AUDIT_PACK)]
    with ThreadPoolExecutor(max(1, min(workers, len(packs)))) as ex:
        return [g for part in ex.map(lambda p: audit_pack(qwen, schema, p, run), packs) for g in part]


def revise(qwen, schema: dict, gaps: list[dict], audited: list[str], run: str) -> tuple[dict, list[str]]:
    """Fields added from the verified gaps, each needed by at least GAP_SHARE of the audited documents."""
    if not gaps:
        return schema, []
    keys = {k: f"G{i + 1:03d}" for i, k in enumerate(sorted({g["key"] for g in gaps}))}
    listing = "\n".join(f"{keys[g['key']]} | {g['fact']} | {' '.join(str(g['quote']).split())[:160]}" for g in gaps)
    user = (f"The kind: {schema['kind']}\nIts fields:\n{fields_text(schema)}\n\nLost facts (document id | fact | "
            f"the document's words):\n{listing}")
    _, args = _call(qwen, config.QMAX37, REVISE_SYSTEM, user, additions_tool(), max_tokens=4_000, run=run)
    back = {v: k for k, v in keys.items()}
    need = needed(len(audited))
    taken = {f["name"] for f in schema["fields"]}
    added, notes = [], []
    for f in (args or {}).get("fields") or []:
        if not isinstance(f, dict):
            continue
        docs = {back[x] for x in f.get("documents") or [] if x in back}
        if len(docs) < need:
            notes.append(f"{f.get('name')}: {len(docs)} documents, under {need}")
            continue
        kept, refused = keep_fields([f], taken, limit=MAX_FIELDS - len(schema["fields"]) - len(added))
        notes += refused
        added += kept
        taken |= {k["name"] for k in kept}
    out = dict(schema, fields=schema["fields"] + added)
    return out, notes + [f"added {a['name']}" for a in added]


def needed(n_audited: int) -> int:
    """Documents a new field must serve: GAP_SHARE of those audited, rounded up (0.1 * 30 is 3, not 4)."""
    return max(1, math.ceil(round(GAP_SHARE * n_audited, 6)))


def facts_of(notes: list[dict], kind_notes: list[str]) -> list[str]:
    """The survey's noted facts for the notes the Taxonomist put in this kind (ids N0001 ...)."""
    out = []
    for nid in kind_notes:
        i = int(nid[1:]) - 1 if re.fullmatch(r"N\d{4}", nid) else -1
        if 0 <= i < len(notes):
            out += [f for f in notes[i].get("facts") or [] if isinstance(f, str)]
    return out


def gap_words(gaps: list[dict]) -> int:
    return sum(len(words(g["fact"])) for g in gaps)


# ---- the schema contract (D27): what every kind field must meet before any label is paid for. Code finds the
# breaches, the Architect repairs its own fields once with the reasons, and a field that still breaks the contract
# is dropped with its reason. Each rule's text goes to the model as written here.
CONTRACT = {
    "one_value": "A field holds one value for the whole document, never one of many repeated items (sessions, "
                 "products, races, claims, line items); repeated items are rows of the document's tables, which "
                 "the pipeline already keeps.",
    "own_words": "A value is a short stretch of the document's own words (at most 300 characters), or that stretch "
                 "in a standard form (a date, a number, an amount, a code); never a summary, a combination of "
                 "statements from different places, words converted to other units, or a long passage such as a "
                 "paragraph (long passages are kept as sections). A list only when the document states it in one "
                 "place, such as a keyword line.",
    "not_stated": "not_stated says when a document does not give the field (for example 'no adjournment time is "
                  "recorded'). It never names a default, an assumed value or a value copied from another field: "
                  "an absent field is recorded as not stated, and a reader never fills it in.",
    "enum_values": "An enum lists values a document states, and every common one; no catch-all such as other, "
                   "unknown or none, and no assumed value.",
    "private": "No private data: never a private person's contact details or identity numbers, anyone's health, "
               "religion, ethnicity or nationality, an applicant's or registrant's own details, or a list of "
               "people who died.",
    "evidence": "evidence names the labels or phrases that state the field in any document of this kind (for "
                "example 'Adjourned at', 'Meeting adjourned'); never quotes from particular documents or their ids.",
    "core": "No repeat of a core field: the title (a letter's or memo's subject line is its title), the issuer, the "
            "authors (including whoever prepared or signed it), the date, the identifier (a DOI, report, docket, "
            "case, form, bill or standard number, or an ISBN) and the place.",
}

DEFAULT_RE = re.compile(r"\b(default\w*|assum\w*|infer\w*|if unspecified|use the (?:core|document|document's|"
                        r"issuing|title)\b|use the \w+ (?:field|value|name)\b|copy the \w+)", re.I)
EMPTY_NOT_STATED = {"", "null", "none", "n a", "na", "blank", "empty", "nil"}
CATCH_ALL = {"other", "others", "unknown", "none", "n a", "na", "unspecified", "not specified", "not applicable",
             "general", "misc", "miscellaneous", "various"}
SUMMARY_RE = re.compile(r"\b(summar\w*|consolidat\w*|concatenat\w*|combin\w*|paraphras\w*|paragraph\w*|"
                        r"full (?:\w+ )?(?:text|statement|disclosure|passage)|normali[sz]e units|"
                        r"standardi[sz]e (?:\w+ )?units|convert\w* (?:\w+ )?(?:to|into) (?:\w+ )?units)\b", re.I)
PER_ITEM_RE = re.compile(r"\b(?:(?:a|an|each|every|one|any) (?:\w+ ){0,2}(?:sessions?|items?|products?|races?|"
                         r"line items?|entries|entry|activit(?:y|ies)|talks?|listings?|lots?|claims?|"
                         r"expenditures?|donations?)|the (?:specific )?(?:item|listing)s?)\b", re.I)
PER_ITEM_NAME = re.compile(r"^(?:session|item|product|race|line|lot|entry)_")
SENSITIVE_RE = re.compile(r"\b(health (?:condition|status|information|record)s?|illness\w*|sick\w*|"
                          r"medical (?:condition|history)|diagnos\w*|disabilit\w*|prayer\w*|religion|"
                          r"religious (?:belief|affiliation|preference)s?|"
                          r"ethnic\w*|racial|nationality|citizenship|immigration|sexual\w*|marital|pregnan\w*|"
                          r"criminal (?:record|history)|applicant\w*|registrant\w*|enrollee\w*|patient\w*|"
                          r"individual (?:registering|applying)|(?:having|who) died|deceased)\b", re.I)
QUOTED_EVIDENCE = re.compile(r"\bG\d{3}\b")  # the revision's ids for documents whose words it quoted
REPEATS_CORE = {"headline": "title", "document_title": "title", "subject_line": "title", "subject": "title",
                "organization_name": "issuer", "issuing_organization": "issuer", "publisher": "issuer",
                "doi": "identifier", "isbn": "identifier", "case_number": "identifier",
                "docket_number": "identifier", "instrument_number": "identifier", "bill_number": "identifier",
                "agenda_preparer": "authors", "prepared_by": "authors", "author_names": "authors"}


def _fold(s) -> str:
    return " ".join(re.sub(r"[_\-]+", " ", str(s or "")).lower().split())


def catch_alls(f: dict) -> list[str]:
    """An enum's catch-all or assumed values, which code removes."""
    return [v for v in f.get("values") or [] if _fold(v) in CATCH_ALL or re.match(r"(assumed|default)\b", _fold(v))]


def contract_findings(f: dict) -> list[str]:
    """The contract's rules one field breaks (keys of CONTRACT), in a fixed order."""
    name = str(f.get("name", ""))
    about = " ".join(str(f.get(k) or "") for k in ("name", "description")).replace("_", " ")
    shape = " ".join(str(f.get(k) or "") for k in ("description", "cleaning"))
    ns = _fold(f.get("not_stated"))
    values = {_fold(v) for v in f.get("values") or []}
    out = []
    if PER_ITEM_NAME.match(name) or PER_ITEM_RE.search(str(f.get("description") or "")):
        out.append("one_value")
    if SUMMARY_RE.search(shape):
        out.append("own_words")
    if (ns in EMPTY_NOT_STATED or ns in values or any(f"'{v}'" in ns or f'"{v}"' in ns for v in values)
            or DEFAULT_RE.search(str(f.get("not_stated") or ""))):
        out.append("not_stated")
    if f.get("type") == "enum" and catch_alls(f):
        out.append("enum_values")
    if PRIVATE.search(about) or SENSITIVE_RE.search(about):
        out.append("private")
    if QUOTED_EVIDENCE.search(str(f.get("evidence") or "")):
        out.append("evidence")
    if name in REPEATS_CORE:
        out.append("core")
    return out


REPAIR_SYSTEM = (
    "You fix the fields of one kind of document so that they meet a records team's contract. You get the kind, "
    "all its fields, and for some fields the rules of the contract they break. Call record_schema once with only "
    "the fields that had findings, each rewritten so that it meets the contract, or left out when it cannot; you may "
    "add a new field that meets the contract in place of one you leave out, when most documents of this kind state "
    "it. Do not return the fields without findings: they are kept as they are. The contract:\n" +
    "\n".join(f"- {t}" for t in CONTRACT.values()) +
    f"\nEach field has a name, a type (one of {', '.join(KIND_TYPES)}), a description, cleaning, evidence, "
    f"not_stated and, for an enum, its values. {DATA_RULE}")


def _field_text(f: dict) -> str:
    s = (f"{f['name']} ({f['type']}): {f.get('description')} | cleaning: {f.get('cleaning')} | evidence: "
         f"{f.get('evidence')} | not_stated: {f.get('not_stated')}")
    return s + (f" | values: {', '.join(f.get('values') or [])}" if f.get("type") == "enum" else "")


def merged_findings(fields: list[dict], extra: dict[str, list[str]] | None = None) -> dict[str, list[str]]:
    """Code's findings for each field joined with a reviewer's (name -> rules), in CONTRACT's order."""
    out = {}
    for f in fields:
        rules = set(contract_findings(f)) | set((extra or {}).get(f["name"], []))
        if rules:
            out[f["name"]] = [r for r in CONTRACT if r in rules]
    return out


def contract_pass(proposed, taken: set[str], limit: int, why: str) -> tuple[list[dict], dict[str, str], list[str]]:
    """Proposed fields through vet_field, catch-all removal and code's whole contract: (kept, dropped, notes)."""
    kept, refused = keep_fields(proposed, taken=taken, limit=limit)
    dropped, notes, added = {}, list(refused), []
    for f in kept:
        if f["type"] == "enum":
            gone = catch_alls(f)
            f["values"] = [v for v in f["values"] if v not in gone]
            if gone:
                notes.append(f"{f['name']}: removed {gone}")
            if not f["values"]:
                dropped[f["name"]] = "an enum with no values left"
                continue
        bad = contract_findings(f)
        if bad:
            dropped[f["name"]] = why + ", ".join(bad)
            continue
        added.append(f)
    return added, dropped, notes


def repair(qwen, kind: dict, schema: dict, samples: list[readers.Doc], run: str,
           extra: dict[str, list[str]] | None = None) -> dict:
    """One request: the Architect rewrites its own fields that break the contract; code checks the result.

    Findings are code's plus a reviewer's (extra: name -> rules). Fields without findings are kept exactly as they
    were, whatever the reply. A rewritten or new field is kept only when it passes vet_field and code's whole
    contract, up to MAX_FIELDS; catch-all enum values are removed by code. Returns {fields, findings (name -> rules,
    before), notes (what changed), dropped (name -> reason)}.
    """
    unknown = sorted(set(extra or {}) - {f["name"] for f in schema["fields"]})
    if unknown:
        raise ValueError(f"review findings for fields the schema does not have: {unknown}")
    findings = merged_findings(schema["fields"], extra)
    ok = [f for f in schema["fields"] if f["name"] not in findings]
    if not findings:
        return {"fields": ok, "findings": {}, "notes": [], "dropped": {}}
    lines = "\n".join(f"- {_field_text(f)}" + (f"\n  BREAKS: {'; '.join(CONTRACT[r] for r in findings[f['name']])}"
                                               if f["name"] in findings else "  (no findings)")
                      for f in schema["fields"])
    user = (f"The kind: {kind['name']}\nDefinition: {kind['definition']}\nIncludes: {kind.get('includes', '')}\n"
            f"Excludes: {kind.get('excludes', '')}\n\nIts fields:\n{lines}\n\nSome documents of this kind:\n\n" +
            _docs_message(samples, AUDIT_HEAD, AUDIT_TAIL, "Rewrite or leave out the fields with findings."))
    _, args = _call(qwen, config.QMAX37, REPAIR_SYSTEM, user, schema_tool(), max_tokens=6_000, run=run)
    added, dropped, notes = contract_pass((args or {}).get("fields"), {f["name"] for f in ok},
                                          MAX_FIELDS - len(ok), "still breaks ")
    names = {f["name"] for f in added}
    for name, rules in findings.items():
        if name not in names and name not in dropped:
            dropped[name] = "left out for " + ", ".join(rules)
    notes += [f"kept {f['name']}" + (" (new)" if f["name"] not in findings else "") for f in added]
    return {"fields": ok + added, "findings": findings, "notes": notes, "dropped": dropped}


REFILL_SYSTEM = (
    "You design the fields a records team extracts from one kind of document. Every document already gets six core "
    f"fields ({', '.join(CORE_FIELDS)}), and this kind keeps the fields listed below. Call record_schema once with "
    "new fields, at most as many as you are told, that most documents of this kind state and that people search or "
    "filter by; none at all when no such field exists. Every field must meet the records team's contract:\n" +
    "\n".join(f"- {t}" for t in CONTRACT.values()) +
    f"\nEach field has a name (lower case with underscores), a type (one of {', '.join(KIND_TYPES)}), a "
    "description, cleaning, evidence, not_stated and, for an enum, its values. " + DATA_RULE)


def refill(qwen, kind: dict, schema: dict, samples: list[readers.Doc], facts: list[str], run: str) -> dict:
    """One request for a kind the contract left with fewer than MIN_FIELDS fields: new fields only, each through
    contract_pass, up to MAX_FIELDS in all. Returns {fields, notes, dropped}."""
    room = MAX_FIELDS - len(schema["fields"])
    listed = sorted({f.strip().lower() for f in facts if f and f.strip()})[:60]
    have = "\n".join(f"- {_field_text(f)}" for f in schema["fields"]) or "(none)"
    user = (f"The kind: {kind['name']}\nDefinition: {kind['definition']}\nIncludes: {kind.get('includes', '')}\n"
            f"Excludes: {kind.get('excludes', '')}\nFacts the survey noted for it: {'; '.join(listed)}\n\n"
            f"Its fields:\n{have}\n\nAt most {room} new fields.\n\nSome documents of this kind:\n\n" +
            _docs_message(samples, AUDIT_HEAD, AUDIT_TAIL, "Design this kind's new fields."))
    _, args = _call(qwen, config.QMAX37, REFILL_SYSTEM, user, schema_tool(), max_tokens=6_000, run=run)
    added, dropped, notes = contract_pass((args or {}).get("fields"), {f["name"] for f in schema["fields"]},
                                          room, "breaks ")
    notes += [f"added {f['name']}" for f in added]
    return {"fields": schema["fields"] + added, "notes": notes, "dropped": dropped}
