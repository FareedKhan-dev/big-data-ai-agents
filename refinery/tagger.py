"""refinery/tagger.py: the small encoder's data (the plan's step 6), from labels to token tags and back.

The tagger (an Ettin encoder, chosen in session B) reads a document's window (refinery/lines.py) and marks, token by
token, where each core field's value is (BIO tags), and the document's kind from its first token. This module holds
everything around the model that is plain code, so it is tested here; the training and the batched inference run
on the VM (vm/train_tagger.py).

From a label to tags. A reader's quote holds its value and often more ('Approved March 3, 2021' for 2021-03-03,
'Docket No. AB-17' for AB-17), so the value's own words are found inside the quote first (`value_spans`): the date
phrase that parses to the value, each author's name, or the value's words; only when they cannot be found is the
whole quote tagged. A span is used only when the window holds all of it (`Window.to_window`); a found value outside
the window is recorded as not in view, so the vote knows the tagger could not have seen it.

From tags back to values (`decode`): runs of B and I tokens become spans, each with the mean probability of its
tokens; per field the best span wins (for authors every span is a name); each span is mapped back to the document's
own characters through the window, and the value is the document's text there (a date is then parsed by the vote).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import lines, readers
from .matching import CORE_FIELDS, NAME_SUFFIXES, name_key
from .toolbox import parse_date

LABELS = ("O", *(f"{p}-{f}" for f in CORE_FIELDS for p in ("B", "I")))
LABEL_ID = {x: i for i, x in enumerate(LABELS)}
# a date phrase inside a quote: a written month with its day and year, an ISO date, a numbers-only date, a month
# and year, or a lone year; tried in this order, the first that parses to the value wins
_DATE_PHRASES = (
    re.compile(r"(?i)\b\d{1,2}(?:\s*(?:st|nd|rd|th)\b)?\s+(?:day\s+of\s+)?[A-Za-z]{3,9}\.?,?\s+\d{4}\b"),
    re.compile(r"(?i)\b[A-Za-z]{3,9}\.?\s+\d{1,2}(?:\s*(?:st|nd|rd|th)\b)?,?\s+\d{4}\b"),
    re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}\s?[/.\-]\s?\d{1,2}\s?[/.\-]\s?\d{2,4}\b"),
    re.compile(r"(?i)\b[A-Za-z]{3,9}\.?,?\s+\d{4}\b"),
    re.compile(r"\b(?:1[6-9]|20|21)\d\d\b"),
)


@dataclass
class Example:
    key: str
    text: str  # the window
    spans: list[tuple[int, int, str]]  # (window start, window end, field)
    kind: str | None
    pieces: list[tuple[int, int, int]]
    not_in_view: list[str] = field(default_factory=list)  # found fields whose value the window does not hold


def value_spans(text: str, f: str, value, q_start: int, q_end: int) -> list[tuple[int, int]]:
    """Where in the document the value itself is, inside its quote's span."""
    quote = text[q_start:q_end]
    if f == "authors" and isinstance(value, list):
        out = []
        for name in value:
            w = readers.find_quote(quote, str(name))
            if w is None and name_key(str(name)):  # 'Smith, J.' in the value, 'J. Smith' printed: the surname
                raw = str(name).split(",")[0] if "," in str(name) else str(name)
                parts = [x for x in re.findall(r"[^\W\d_][\w'.-]*", raw) if x.strip(".").lower() not in NAME_SUFFIXES]
                m = re.search(rf"(?i)\b{re.escape(parts[-1].strip('.'))}\b", quote) if parts else None
                w = (m.start(), m.end()) if m else None
            if w is not None:
                out.append((q_start + w[0], q_start + w[1]))
        return out or [(q_start, q_end)]
    if f == "date":
        v = parse_date(str(value))
        for rx in _DATE_PHRASES:
            for m in rx.finditer(quote):
                d = parse_date(m.group())
                if v and d and d[:len(v)] == v and len(d) >= len(v):
                    return [(q_start + m.start(), q_start + m.end())]
        return [(q_start, q_end)]
    w = readers.find_quote(quote, str(value))
    return [(q_start + w[0], q_start + w[1])] if w else [(q_start, q_end)]


def example(doc: readers.Doc, row: dict, weights: dict | None = None) -> Example:
    """One training example: the document's window and its labelled values' spans inside it."""
    w = lines.pick(doc.text, doc.page_ends, weights)
    spans, out_of_view = [], []
    for f in CORE_FIELDS:
        v = row.get(f) or {}
        if v.get("status") != "found" or v.get("start") is None:
            continue
        placed = [s for a, b in value_spans(doc.text, f, v.get("value"), v["start"], v["end"])
                  if (s := w.to_window(a, b)) is not None]
        if placed:
            spans += [(a, b, f) for a, b in placed]
        else:
            out_of_view.append(f)
    return Example(doc.key, w.text, sorted(spans), row.get("kind"), w.pieces, out_of_view)


def align(offsets: list[tuple[int, int]], spans: list[tuple[int, int, str]]) -> list[int]:
    """A label id per token from its character offsets (a fast tokenizer's offset mapping): B on the first token of
    each span, I on the rest of it; special tokens ((0, 0) offsets) and tokens outside every span are O."""
    out, prev = [], None
    for s, e in offsets:
        hit = next((k for k, (a, b, _) in enumerate(spans) if s < b and e > a), None) if e > s else None
        if hit is None:
            out.append(LABEL_ID["O"])
        else:
            out.append(LABEL_ID[("I-" if prev == hit else "B-") + spans[hit][2]])
        prev = hit
    return out


def decode(window: lines.Window, doc_text: str, offsets: list[tuple[int, int]], label_ids: list[int],
           probs: list[float]) -> dict[str, list[dict]]:
    """Spans per field from token labels: [{'value', 'start', 'end', 'score'}], the best first; every span of
    authors is kept, one per name. A span that does not map back to the document whole is dropped."""
    found: dict[str, list[dict]] = {}
    cur = None
    for (s, e), lid, p in [*zip(offsets, label_ids, probs), ((0, 0), 0, 0.0)]:
        lab = LABELS[lid] if e > s else "O"
        if cur and lab == f"I-{cur['f']}":
            cur["e"], cur["ps"] = e, cur["ps"] + [p]
            continue
        if cur:
            d = window.to_doc(cur["s"], cur["e"])
            if d is not None:
                found.setdefault(cur["f"], []).append({"value": doc_text[d[0]:d[1]].strip(), "start": d[0],
                                                       "end": d[1], "score": sum(cur["ps"]) / len(cur["ps"])})
            cur = None
        if lab != "O":  # a B, or an I with no span of its field open, starts a span
            cur = {"f": lab[2:], "s": s, "e": e, "ps": [p]}
    return {f: sorted(v, key=lambda x: -x["score"]) if f == "authors" else [max(v, key=lambda x: x["score"])]
            for f, v in found.items()}
