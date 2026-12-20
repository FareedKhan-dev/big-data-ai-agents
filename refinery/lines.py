"""refinery/lines.py: the lines the tagger reads (the plan's step 5).

A document's official title was in its first 3,500 characters in 12 of 27 government files, but somewhere in the text
in 25, so the tagger does not read only the opening. Its 512 tokens are the opening (OPENING_CHARS, cut at a line
end), then the best-scoring lines of the first three pages and of the last page, in document order, until the budget
is filled. Pages are the dataset's own, snapped to line breaks (split.snap_pages).

A line's score is a small linear model over features a person can read (a date, a byline, an identifier, an
organization's word, a place, capitals, its position on its page). The weights start as set below; session B fits
them on the core labels, a line scoring as positive when it holds a labelled quote (`fit`), and keeps the fitted
weights only if they place more labelled values inside the window than these do (`coverage`). The plan's comparison,
the picked lines against simply the first 512 tokens, is `coverage` with `opening_only=True`.

A Window keeps where each of its pieces came from, so a span the tagger marks maps back to the document's own
characters (`to_doc`), and a labelled quote maps into the window for training (`to_window`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from . import split

TOKEN_BUDGET, OPENING_CHARS, FIRST_PAGES, CHARS_PER_TOKEN = 512, 600, 3, 3.5
MAX_LINE_CHARS = 400  # a longer line (a paragraph the extractor kept on one line) is cut to its start
SEP = "\n"
TOP_LINES, BOTTOM_LINES = 12, 8

_MON = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
        r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_STATES = (r"(?:AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|"
           r"ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC)")
FEATURES: dict[str, re.Pattern] = {
    "date": re.compile(rf"(?i)\b{_MON}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s+"
                       rf"{_MON}\.?,?\s+\d{{4}}\b|\b\d{{4}}-\d{{1,2}}-\d{{1,2}}\b|\b\d{{1,2}}[/.]\d{{1,2}}[/.]\d{{2,4}}\b"),
    "month_year": re.compile(rf"(?i)\b{_MON}\.?,?\s+\d{{4}}\b"),
    "year": re.compile(r"\b(?:1[89]\d\d|20\d\d)\b"),
    "byline": re.compile(r"(?i)^\s*(?:by|prepared by|submitted by|written by|authors?:|presented by)\b"),
    "signer": re.compile(r"(?i)\b(?:respectfully submitted|sincerely|recorder|recording secretary|clerk|"
                         r"secretary|chair(?:man|person)?|director|president|judge|attorney)\b"),
    "identifier": re.compile(r"(?i)\b(?:no\.|nos\.|number|docket|case|file|ref(?:erence)?|doi|isbn|issn|report|"
                             r"form|bill|serial)\b\s*(?:no\.?)?\s*[:#]?\s*[A-Z0-9][A-Z0-9./-]{2,}|\b10\.\d{4,9}/\S+"),
    "organization": re.compile(r"(?i)\b(?:department|university|college|council|committee|agency|office|inc|llc|"
                               r"ltd|corporation|company|association|society|institute|commission|court|board|"
                               r"school|county|city of|state of|town of|ministry|bureau|service|foundation)\b"),
    "place": re.compile(rf"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)?,\s*{_STATES}\b|\b\d{{5}}(?:-\d{{4}})?\b"),
    "title_words": re.compile(r"(?i)\b(?:report|plan|policy|minutes|agenda|notice|order|guide|manual|handbook|"
                              r"proposal|study|review|statement|bulletin|newsletter|application|agreement|act)\b"),
}
SHAPES = ("upper", "title_case", "short", "top", "bottom", "first_page")
NAMES = (*FEATURES, *SHAPES)
# The starting weights, chosen from the review (titles sit in capitals or title case near a page's top, signers
# and dates near its bottom); session B refits them on the core labels
WEIGHTS: dict[str, float] = {
    "date": 2.0, "month_year": 1.2, "year": 0.4, "byline": 2.5, "signer": 1.2, "identifier": 1.6,
    "organization": 1.0, "place": 1.0, "title_words": 0.8, "upper": 0.9, "title_case": 0.8, "short": 0.3,
    "top": 0.7, "bottom": 0.5, "first_page": 0.5, "bias": -2.5,
}


@dataclass
class Line:
    start: int
    end: int
    page: int
    index: int  # its number on its page
    on_page: int  # how many lines its page has


@dataclass
class Window:
    text: str
    pieces: list[tuple[int, int, int]] = field(default_factory=list)  # (window start, document start, length)

    def to_doc(self, w_start: int, w_end: int) -> tuple[int, int] | None:
        """A span of the window as the document's characters, when it lies inside one piece."""
        for ws, ds, n in self.pieces:
            if ws <= w_start and w_end <= ws + n:
                return ds + w_start - ws, ds + w_end - ws
        return None

    def to_window(self, d_start: int, d_end: int) -> tuple[int, int] | None:
        """A document span (a labelled quote's place) inside the window, when one piece holds all of it."""
        for ws, ds, n in self.pieces:
            if ds <= d_start and d_end <= ds + n:
                return ws + d_start - ds, ws + d_end - ds
        return None


def lines_of(text: str, page_ends: list[int] | None, pickable_only: bool = False) -> list[Line]:
    """Every non-blank line with its page and its place on that page; with pickable_only, only the lines of the first
    FIRST_PAGES pages and of the last page, the only ones a window takes."""
    out = []
    spans = split.snap_pages(text, page_ends)[0]
    for page, (a, b) in enumerate(spans):
        if pickable_only and FIRST_PAGES <= page < len(spans) - 1:
            continue
        found = []
        for m in re.finditer(r"[^\n]+", text[a:b]):
            if m.group().strip():
                found.append((a + m.start(), a + m.end()))
        out += [Line(s, e, page, i, len(found)) for i, (s, e) in enumerate(found)]
    return out


def features(text: str, ln: Line) -> dict[str, float]:
    s = text[ln.start:ln.end][:MAX_LINE_CHARS]
    f = {name: float(bool(rx.search(s))) for name, rx in FEATURES.items()}
    words = re.findall(r"[A-Za-z][A-Za-z'&.-]*", s)
    caps = sum(w[0].isupper() for w in words)
    f["upper"] = float(2 <= len(words) <= 14 and s.upper() == s and any(c.isalpha() for c in s))
    f["title_case"] = float(2 <= len(words) <= 14 and caps >= 0.6 * len(words))
    f["short"] = float(len(s.strip()) < 80)
    f["top"] = float(ln.index < TOP_LINES)
    f["bottom"] = float(ln.on_page - ln.index <= BOTTOM_LINES)
    f["first_page"] = float(ln.page == 0)
    return f


def score(f: dict[str, float], weights: dict[str, float] | None = None) -> float:
    w = weights or WEIGHTS
    return w.get("bias", 0.0) + sum(w.get(k, 0.0) * v for k, v in f.items())


def pick(text: str, page_ends: list[int] | None = None, weights: dict[str, float] | None = None,
         budget: int = TOKEN_BUDGET, opening_only: bool = False) -> Window:
    """The window: the opening, then the best lines of the first pages and the last page, in document order."""
    limit = int(budget * CHARS_PER_TOKEN)
    if opening_only or len(text) <= limit:
        n = min(len(text), limit)
        return Window(text[:n], [(0, 0, n)])
    cut = text.rfind("\n", 0, OPENING_CHARS + 1)
    opening_end = cut if cut > OPENING_CHARS // 2 else OPENING_CHARS
    cands = [ln for ln in lines_of(text, page_ends, pickable_only=True) if ln.start >= opening_end]
    ranked = sorted(cands, key=lambda ln: (-score(features(text, ln), weights), ln.start))
    used, chosen = opening_end, []
    for ln in ranked:
        n = min(ln.end - ln.start, MAX_LINE_CHARS)
        if used + len(SEP) + n > limit:
            continue
        chosen.append((ln.start, n))
        used += len(SEP) + n
    parts, pieces, pos = [text[:opening_end]], [(0, 0, opening_end)], opening_end
    for start, n in sorted(chosen):
        pos += len(SEP)
        parts.append(text[start:start + n])
        pieces.append((pos, start, n))
        pos += n
    return Window(SEP.join(parts), pieces)


def pick_args(args: tuple) -> Window:
    """pick() over one (text, page_ends, weights) tuple, for a process pool's map (D41)."""
    text, page_ends, weights = args
    return pick(text, page_ends, weights)


def coverage(docs: list[tuple[str, list[int] | None, list[tuple[int, int]]]],
             weights: dict[str, float] | None = None, opening_only: bool = False) -> float:
    """The share of labelled values (their quotes' document spans) that fall whole inside the window."""
    inside = total = 0
    for text, page_ends, spans in docs:
        w = pick(text, page_ends, weights, opening_only=opening_only)
        for a, b in spans:
            total += 1
            inside += w.to_window(a, b) is not None
    return inside / total if total else 0.0


def fit(docs: list[tuple[str, list[int] | None, list[tuple[int, int]]]], epochs: int = 300, rate: float = 1.0,
        l2: float = 0.001) -> dict[str, float]:
    """Logistic weights from labelled documents: a pickable line is positive when a labelled quote lies inside it.
    Full-batch gradient descent with numpy over every pickable line; positives are weighted up to half the loss, so a
    few hundred positives among many thousand lines still pull the weights."""
    rows, ys = [], []
    for text, page_ends, spans in docs:
        for ln in lines_of(text, page_ends, pickable_only=True):
            f = features(text, ln)
            rows.append([f[k] for k in NAMES])
            ys.append(float(any(ln.start <= a and b <= ln.end for a, b in spans)))
    y = np.asarray(ys, dtype=np.float64)
    if not rows or y.min() == y.max():
        return dict(WEIGHTS)
    x = np.asarray(rows, dtype=np.float64)
    sw = np.where(y == 1.0, 0.5 / y.sum(), 0.5 / (len(y) - y.sum()))  # each class carries half the loss
    w, b = np.zeros(x.shape[1]), 0.0
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ w + b, -30.0, 30.0)))
        g = sw * (p - y)
        w -= rate * (x.T @ g + l2 * w)
        b -= rate * g.sum()
    return {**{k: float(v) for k, v in zip(NAMES, w)}, "bias": float(b)}
