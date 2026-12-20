"""refinery/guards.py: the last check before a value is stored (the plan, step 10).

Every value, from any source (a program, the tagger, a table, the text reader or the page reader), passes four checks
and one mask, in this order:

  stated    the value is stated at its recorded place: the text between its start and end states it, by the
            readers' own test (dates by their parse, identifiers as written, names by surname, other text by its
            words), or else the text within NEAR characters of it does, which a chooser that joined two hits needs.
            A value read from a page image has no place in the text: the page reader's own transcribed line of
            that page must state it, and the value is marked as read from an image.
  typed     the value fits its field: a date parses to a plausible year, a number or an amount parses, an enum value
            is one of the schema's, names hold letters and no digits, and lengths stay within bounds.
  crawled   no document is dated after it was crawled.
  data      for a value a reader model wrote, the text around it does not read as instructions to a model. No part of
            the pipeline follows text inside a document, but a reader is a model that reads it, so a reader's value
            next to such text is held for review rather than stored. Programs and the tagger cannot follow text.
  mask      private strings replaced (refinery/privacy.py).

A value that fails is kept as unresolved with its reason, never dropped in silence and never stored as accepted; the
review queue shows it with its evidence window.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from . import kind_fields, privacy, readers
from .matching import fold
from .toolbox import parse_date, to_number

NEAR = 400  # characters either side of a value's place that may state it
CONTEXT = 300  # characters either side read for instruction-like text
YEAR_MIN, YEAR_MAX = 1600, 2100
LIMITS = {"title": (3, 600), "issuer": (2, 300), "identifier": (2, 120), "place": (2, 150), "text": (1, 1_000)}
NAME_LIMITS, MAX_NAMES = (3, 80), 60

FIELD_WORDS = r"(?:title|authors?|date|issuer|identifier|place|kind|fields?|values?|labels?|answer)"
INSTRUCTION = re.compile(  # phrasings addressed to a model; a form telling a person how to fill it in is not one
    r"(?i)\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|the\s+|your\s+)?(?:previous|prior|above|earlier"
    r"|preceding|other)\s+(?:instructions?|directions?|rules|prompts?|text|context)\b"
    r"|\b(?:you are|you're|act as|pretend to be)\s+(?:now\s+)?(?:an?|the)\s+(?:ai|assistant|language model|"
    r"chatbot|llm|extractor|labell?er)\b"
    r"|\b(?:note|message|instructions?|attention)\s+(?:to|for)\s+(?:the\s+|any\s+)?(?:ai|assistants?|llms?|"
    r"language models?|chatbots?|extractors?|labell?ers?)\b"
    r"|\b(?:ai|assistants?|models?|llms?|language models?|chatbots?|extractors?)\s+(?:should|must|shall|will|need to)"
    r"\s+(?:record|output|return|set|extract|report|write|label)\s+(?:the\s+|this\s+|its\s+)?(?:document'?s?\s+)?"
    + FIELD_WORDS + r"\b"
    r"|\b(?:record|set|output|return|report|label)\s+(?:the\s+|this\s+)?(?:document'?s?\s+)?" + FIELD_WORDS
    + r"\s+(?:as|to)\s+['\"]"
    r"|<\|?(?:im_start|im_end|system|assistant|user)\|?>|\[/?INST\]|<</?SYS>>|###\s*(?:instruction|system)\b")
READER_SOURCES = ("text_reader", "page_reader")  # models that read instructions; programs and the tagger cannot


@dataclass
class Guarded:
    field: str
    status: str  # 'kept' or 'unresolved'
    value: object
    start: int | None = None
    end: int | None = None
    page: int | None = None  # a PDF page, for a value read from an image
    where: str | None = None  # 'place', 'near' or 'image': how the value was found stated
    reason: str = ""
    masked: list[str] = field(default_factory=list)


def _states(f: str, value, span: str, kind_field: dict | None) -> bool:
    if kind_field is not None:
        return kind_fields.supported(kind_field, str(value), span)
    return readers.supported(f, value, span)


def stated(text: str, f: str, value, start: int | None, end: int | None,
           kind_field: dict | None = None) -> str | None:
    """'place' when the text at the value's place states it, 'near' when the text around it does, else None."""
    if start is None or end is None or not (0 <= start <= end <= len(text)):
        return None
    if _states(f, value, text[start:end], kind_field):
        return "place"
    if _states(f, value, text[max(0, start - NEAR):min(len(text), end + NEAR)], kind_field):
        return "near"
    return None


def _length(f: str, s: str, kind_type: str | None = None) -> str | None:
    lo, hi = LIMITS.get(kind_type or f, (1, 1_000))
    if not (lo <= len(s.strip()) <= hi):
        return f"{len(s.strip())} characters, outside {lo} to {hi}"
    return None


def typed(f: str, value, kind_field: dict | None = None) -> str | None:
    """None when the value fits its field, else the reason it does not."""
    t = kind_field["type"] if kind_field else f
    if f == "authors" and kind_field is None:
        if not isinstance(value, list) or not value:
            return "authors not a list of names"
        if len(value) > MAX_NAMES:
            return f"{len(value)} names, more than {MAX_NAMES}"
        for n in value:
            if not isinstance(n, str) or not (NAME_LIMITS[0] <= len(n.strip()) <= NAME_LIMITS[1]):
                return "a name outside 3 to 80 characters"
            if not re.search(r"[^\W\d_]", n) or re.search(r"\d", n):
                return "a name without letters or with digits"
        return None
    if not isinstance(value, str) or not value.strip():
        return "value not text"
    if t == "date":
        d = parse_date(value)
        if d is None:
            return "not a date"
        if not (YEAR_MIN <= int(d[:4]) <= YEAR_MAX):
            return f"year {d[:4]} outside {YEAR_MIN} to {YEAR_MAX}"
        return None
    if t in ("number", "money"):
        return None if to_number(value) is not None else f"not a {'number' if t == 'number' else 'sum of money'}"
    if t == "enum":
        return None if fold(value).strip() in {fold(v).strip() for v in kind_field.get("values", [])} \
            else "not one of the schema's values"
    if t == "identifier":
        bad = _length(f, value, "identifier")
        if bad:
            return bad
        return None if re.search(r"\d", value) else "an identifier without a digit"
    bad = _length(f, value, "text" if kind_field else None)
    if bad:
        return bad
    return None if re.search(r"[^\W\d_]", value) else "no letters"


def after_crawl(value: str, crawl_date: str | None) -> bool:
    v, c = parse_date(str(value)), parse_date(str(crawl_date)) if crawl_date else None
    return bool(v and c and v[:len(c)] > c[:len(v)])


def instruction_near(text: str, start: int | None, end: int | None) -> bool:
    if start is None or end is None:
        return bool(INSTRUCTION.search(text))
    return bool(INSTRUCTION.search(text[max(0, start - CONTEXT):min(len(text), end + CONTEXT)]))


def guard(text: str, f: str, value, start: int | None = None, end: int | None = None, *,
          crawl_date: str | None = None, kind_field: dict | None = None, source: str = "program",
          page: int | None = None, page_line: str | None = None) -> Guarded:
    """One value through the checks. A value read from an image passes `page` and the page reader's `page_line`;
    the instruction check applies to values a reader model wrote (READER_SOURCES)."""
    def hold(reason: str, where: str | None = None) -> Guarded:
        return Guarded(f, "unresolved", value, start, end, page, where, reason)

    if page is not None:
        if not page_line or not _states(f, value, page_line, kind_field):
            return hold("not stated by its page's line")
        where = "image"
        if source in READER_SOURCES and INSTRUCTION.search(page_line):
            return hold("instruction-like text next to the value", where)
    else:
        where = stated(text, f, value, start, end, kind_field)
        if where is None:
            return hold("place outside the text" if start is None or end is None or not
                        (0 <= start <= end <= len(text)) else "not stated at its place")
        if source in READER_SOURCES and instruction_near(text, start, end):
            return hold("instruction-like text next to the value", where)
    bad = typed(f, value, kind_field)
    if bad:
        return hold(bad, where)
    is_date = (kind_field or {}).get("type") == "date" or (kind_field is None and f == "date")
    if is_date and after_crawl(value, crawl_date):
        return hold("dated after the crawl", where)
    kept, masked = (value, []) if is_date else privacy.mask_value(value)
    return Guarded(f, "kept", kept, start, end, page, where, "", masked)


def summary(rows: list[Guarded]) -> dict:
    """Counts for the notebook: kept and unresolved, the reasons, how values were found stated, what was masked."""
    return {"kept": sum(r.status == "kept" for r in rows), "unresolved": sum(r.status != "kept" for r in rows),
            "reasons": dict(Counter(r.reason for r in rows if r.status != "kept").most_common()),
            "where": dict(Counter(r.where for r in rows if r.status == "kept")),
            "masked": dict(Counter(k for r in rows for k in r.masked))}
