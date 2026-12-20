"""refinery/kind_fields.py: labels for each kind's own fields (Stage 1, step 6; the credit table's line for them).

A reader sees packs of up to readers.PACK_DOCS_KIND documents of one kind, with that kind's schema from
refinery/schemas.py, and records each field: its value and the exact words of the document that state it, or that
the document does not state it, or that it cannot tell. Code keeps a value only when its quote is in the document
and states it, by the field's type:

  date        the same date, at the precision given, among the quote's dates; never after the crawl
  identifier  the same identifier inside the quote, spaces and hyphens ignored; a phone number is refused
  number      a number in the quote within 0.5% of the value
  money       the amount in the quote; when both the value and the quote name a currency, the same one
  enum        one of the schema's values, written as the schema writes it; its quote must be in the document
  text        at least 80% of the value's words in the quote; emails and phone numbers masked

Every request goes through labelling.label with this module's Spec, so packs, re-asks, the cache and the sub-cap
work as they do for the core fields.
"""

from __future__ import annotations

import re

from . import readers
from .kinds import DATA_RULE
from .labelling import Spec, label
from .matching import NUMBER_TOL, _money, fold
from .toolbox import parse_date, to_number

TOOL = "record_kind_fields"
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _slot(f: dict) -> dict:
    value = {"type": ["string", "null"]}
    if f["type"] == "enum":
        value = {"type": ["string", "null"], "enum": [*f["values"], None]}
    return {"type": "object", "properties": {
        "status": {"type": "string", "enum": list(readers.STATUSES)},
        "value": value,
        "quote": {"type": ["string", "null"], "description": f"exact words from the document, at most "
                                                             f"{readers.QUOTE_MAX_CHARS} characters"}},
            "required": ["status", "value", "quote"]}


def tool_schema(fields: list[dict]) -> dict:
    doc = {"type": "object", "properties": {"id": {"type": "string"}, **{f["name"]: _slot(f) for f in fields}},
           "required": ["id", *[f["name"] for f in fields]]}
    return {"type": "function", "function": {
        "name": TOOL, "description": "Record this kind's fields for every document in the message, one entry each.",
        "parameters": {"type": "object", "properties": {"documents": {"type": "array", "items": doc}},
                       "required": ["documents"]}}}


def _rule(f: dict) -> str:
    line = (f"- {f['name']} ({f['type']}): {f['description']} Write it as: {f['cleaning']}. Stated by: "
            f"{f['evidence']}. Not stated when: {f['not_stated']}.")
    if f["type"] == "enum":
        line += f" One of: {', '.join(f['values'])}."
    return line


def instructions(kind: dict, fields: list[dict]) -> str:
    rules = "\n".join(_rule(f) for f in fields)
    return (
        f"You read documents of one kind, '{kind['name']}': {kind['definition']} Call {TOOL} once, with one entry "
        "for every document, using its id.\n\n"
        f"The fields:\n{rules}\n\n"
        "For each field give a status:\n"
        "- found: give the value, and in quote copy the exact words of the document that state it "
        f"(at most {readers.QUOTE_MAX_CHARS} characters, character for character);\n"
        "- not_stated: the document does not give this field; value and quote are null;\n"
        "- unclear: the document seems to give it but you cannot tell which value is right; value and quote "
        f"are null.\n\nNever guess a value that the words of the document do not state. {DATA_RULE}")


def _numbers(quote: str) -> list[float]:
    return [float(m.replace(",", "")) for m in _NUMBER.findall(quote)]


def supported(f: dict, value: str, quote: str) -> bool:
    """Does the quote state the value, by the field's type? (enum is checked against the schema's values.)"""
    t = f["type"]
    if t in ("date", "identifier", "text"):
        return readers.supported({"date": "date", "identifier": "identifier", "text": "title"}[t], value, quote)
    if t == "number":
        v = to_number(value)
        return v is not None and any(abs(v - q) <= NUMBER_TOL * max(abs(v), 1e-12) for q in _numbers(quote))
    if t == "money":
        (amount, cur), (_, qcur) = _money(value), _money(quote)
        return (amount is not None and any(abs(abs(amount) - q) < 1e-9 for q in _numbers(quote))
                and not (cur and qcur and cur != qcur))
    if t == "enum":
        return True
    raise ValueError(f"no support rule for field type {t!r}")


def check(doc: readers.Doc, f: dict, raw: dict | None) -> readers.Value:
    """What code keeps of one kind field: found and supported, not stated, or unresolved with the reason."""
    name, t = f["name"], f["type"]
    if not isinstance(raw, dict) or raw.get("status") not in readers.STATUSES:
        return readers.Value(name, "unresolved", reason="no valid entry")
    status, value, quote = raw["status"], raw.get("value"), raw.get("quote")
    if status != "found":
        return readers.Value(name, status)
    if not isinstance(value, str) or not value.strip() or not isinstance(quote, str) or not quote.strip():
        return readers.Value(name, "unresolved", reason="found without a value or a quote")
    if t == "enum":
        canon = {fold(v).strip(): v for v in f["values"]}.get(fold(value).strip())
        if canon is None:
            return readers.Value(name, "unresolved", value=value, reason="not one of the schema's values")
        value = canon
    quote = quote[:readers.QUOTE_MAX_CHARS * 2]
    where = readers.find_quote(doc.text, quote)
    if where is None:
        return readers.Value(name, "unresolved", value=value, quote=quote, reason="quote not in the document")
    if not supported(f, value, quote):
        return readers.Value(name, "unresolved", value=value, quote=quote, start=where[0], end=where[1],
                             reason="quote does not state the value")
    if t == "date" and doc.crawl_date:
        v, c = parse_date(value), parse_date(doc.crawl_date)
        if v and c and v[:len(c)] > c[:len(v)]:
            return readers.Value(name, "unresolved", value=value, quote=quote, start=where[0], end=where[1],
                                 reason="dated after the crawl")
    if t == "identifier" and readers._PHONE.fullmatch(value.strip()):
        return readers.Value(name, "unresolved", value="[phone]", reason="a phone number, not an identifier")
    kept = readers.mask(value) if t == "text" else value
    return readers.Value(name, "found", value=kept, quote=quote, start=where[0], end=where[1])


def parse(reply_args: dict, pack: list[readers.Doc], kind: dict,
          fields: list[dict]) -> tuple[list[readers.Labels], list[str]]:
    """The tool's arguments into Labels for every document of the pack (kind set to this kind), plus problems."""
    ids, by_key = readers.local_ids(pack), {d.key: d for d in pack}
    got, problems = {}, []
    for entry in readers.entries(reply_args):
        i = entry.get("id") if isinstance(entry, dict) else None
        if i not in ids:
            problems.append(f"unknown id {i!r}")
            continue
        if i in got:
            problems.append(f"{i} given twice; the first kept")
            continue
        got[i] = entry
    out = []
    for i, key in ids.items():
        entry = got.get(i)
        if entry is None:
            problems.append(f"{i} missing")
        out.append(readers.Labels(key, {f["name"]: check(by_key[key], f, (entry or {}).get(f["name"]))
                                        for f in fields}, kind["name"]))
    return out, problems


def spec(kind: dict, fields: list[dict]) -> Spec:
    return Spec(instructions(kind, fields), tool_schema(fields), lambda args, pack: parse(args, pack, kind, fields),
                ask="Record this kind's fields for every document above.")


def label_kind(qwen, model: str, kind: dict, fields: list[dict], docs: list[readers.Doc], *, role: str,
               run: str = "", workers: int = 8) -> tuple[list[dict], list[dict]]:
    """Rows for every document (readers.to_row's shape, one entry per field) and the request log."""
    return label(qwen, model, docs, role=role, max_docs=readers.PACK_DOCS_KIND, run=run, workers=workers,
                 spec=spec(kind, fields))
