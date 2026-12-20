"""refinery/split.py: one document's text cut into blocks that account for every character.

A block is a run of whole lines with one kind: heading, paragraph, list, table, blank, or set aside (a page
number, or a header or footer repeated across pages). The blocks tile the text exactly, which is the ledger's
promise: every character has one recorded place, and `Split.check()` fails on a single missing or doubled one.
Tables become typed cells (text, number, unit, row label, column name), each stored as a position in the
source text, so nothing has to be copied to stay recoverable.

The dataset's page ends are character offsets that drift a little in some documents (the text was cleaned
after they were taken), so each one is snapped to the nearest line break and the shift is recorded.
"""

from __future__ import annotations

import collections
import re
from dataclasses import dataclass, field

from . import config

HEADING = re.compile(r"#{1,6}[ \t]+\S")
LIST_ITEM = re.compile(r"[ \t]*(?:[-*•▪–]|\d{1,3}[.)]|[a-zA-Z][.)])[ \t]+\S")
TABLE_SEP_CELL = re.compile(r":?-{2,}:?")
PAGE_NUMBER = re.compile(r"(?i)[ \t]*[-–(]?[ \t]*(?:page[ \t]*)?\d{1,4}(?:[ \t]*(?:of|/)[ \t]*\d{1,4})?"
                         r"[ \t]*[-–)]?[ \t]*"
                         r"|[ \t]*(?=[ivxlc])c{0,3}(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})[ \t]*")  # real numerals only
NUMBER = re.compile(r"(?<![\w.])[-−(]?[$€£¥]?\d[\d,]*(?:\.\d+)?%?\)?(?![\w])")
SNAP_WINDOW = 400  # characters searched on each side of a page end for a line break


@dataclass
class Block:
    """A run of whole lines of one kind, kept as two positions."""
    start: int
    end: int
    # heading, paragraph, list, table, blank or set_aside
    kind: str
    # For set_aside: page_number, repeated_header or repeated_footer
    reason: str = ""
    page: int = 0


@dataclass
class Cell:
    start: int
    end: int
    row: int
    col: int
    text: str
    value: float | None
    unit: str
    row_label: str
    column: str


@dataclass
class Table:
    block: int  # index into Split.blocks
    n_rows: int
    n_cols: int
    header: list[str]
    cells: list[Cell]
    numbers_in_text: int  # number tokens in the table's own text
    numbers_in_cells: int  # the same tokens counted cell by cell: equal unless the parser lost one


@dataclass
class Section:
    heading: str
    level: int
    start: int
    end: int


@dataclass
class Split:
    """One document, cut into blocks that tile its text."""
    n_chars: int
    pages: list[tuple[int, int]]
    # How far each page end moved to reach a line break
    page_shift: list[int]
    blocks: list[Block] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    sections: list[Section] = field(default_factory=list)

    def check(self) -> None:
        """The ledger: every character has exactly one block."""
        pos = 0
        for b in self.blocks:
            if b.start != pos or b.end <= b.start:
                raise AssertionError(
                    f"block {b} breaks the tiling at character {pos}")
            pos = b.end
        if pos != self.n_chars:
            raise AssertionError(
                f"blocks cover {pos} of {self.n_chars} characters")

        # Every number in a table's text must reach one of its cells
        for t in self.tables:
            if t.numbers_in_cells != t.numbers_in_text:
                raise AssertionError(
                    f"table {t.block}: {t.numbers_in_text} numbers in its "
                    f"text, {t.numbers_in_cells} in its cells")

    def totals(self) -> dict[str, int]:
        """Characters by block kind (set-aside text by its reason): the ledger's summary."""
        out = collections.Counter()
        for b in self.blocks:
            out[b.kind if b.kind != "set_aside" else f"set_aside:{b.reason}"] += b.end - b.start
        return dict(out)


def snap_pages(text: str, page_ends: list[int] | None) -> tuple[list[tuple[int, int]], list[int]]:
    """Page spans from the dataset's page ends, each moved to the nearest line break (or the text's end)."""
    n = len(text)
    if not page_ends:
        return [(0, n)], [0]
    spans, shifts, prev = [], [], 0
    for k, p in enumerate(page_ends):
        p = min(max(int(p), prev), n)
        if k == len(page_ends) - 1:
            q = n
        else:
            lo, hi = max(prev, p - SNAP_WINDOW), min(n, p + SNAP_WINDOW)
            left, right = text.rfind("\n", lo, p), text.find("\n", p, hi)
            cands = [i + 1 for i in (left, right) if i != -1]  # a page starts after its line break
            q = min(cands, key=lambda i: abs(i - p)) if cands else p
            q = max(q, prev)
        shifts.append(q - int(page_ends[k]))
        if q > prev or k == len(page_ends) - 1:
            spans.append((prev, q))
        prev = q
    return spans, shifts


def _lines(text: str) -> list[tuple[int, int]]:
    """(start, end) of every line, the line break included, so the lines tile the text."""
    out, pos = [], 0
    for ln in text.splitlines(keepends=True):
        out.append((pos, pos + len(ln)))
        pos += len(ln)
    return out


def _norm(line: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", line.strip().lower()))


def _boilerplate(text: str, lines: list[tuple[int, int]], pages: list[tuple[int, int]]) -> dict[int, str]:
    """Line index -> reason, for page numbers and for headers or footers repeated across pages.

    A header or footer counts as repeated when its text, with digits made equal, opens (or closes) at least
    three pages and 30% of them. Its first copy stays in place as content, so a title or a table's header row
    is kept once; only the repeats are set aside. Page numbers are set aside everywhere."""
    by_page: list[list[int]] = [[] for _ in pages]
    k = 0
    for i, (s, _) in enumerate(lines):
        while k < len(pages) - 1 and s >= pages[k][1]:
            k += 1
        if text[s:lines[i][1]].strip():
            by_page[k].append(i)
    out: dict[int, str] = {}
    tops, bottoms = collections.Counter(), collections.Counter()
    for idx in by_page:
        for i in idx[:2]:
            tops[_norm(text[lines[i][0]:lines[i][1]])] += 1
        for i in idx[-2:]:
            bottoms[_norm(text[lines[i][0]:lines[i][1]])] += 1
    n_pages = len([p for p in by_page if p])
    need = max(3, int(0.3 * n_pages + 0.999))
    seen_top, seen_bottom = set(), set()
    for idx in by_page:
        for i in dict.fromkeys(idx[:2] + idx[-2:]):  # a page of three lines lists one line twice
            line = text[lines[i][0]:lines[i][1]]
            if PAGE_NUMBER.fullmatch(line.rstrip("\r\n")) and line.strip():
                out[i] = "page_number"
            elif n_pages >= 4 and len(line.strip()) >= 3:
                key = _norm(line)
                if i in idx[:2] and tops[key] >= need:
                    if key in seen_top:
                        out[i] = "repeated_header"
                    seen_top.add(key)
                elif i in idx[-2:] and bottoms[key] >= need:
                    if key in seen_bottom:
                        out[i] = "repeated_footer"
                    seen_bottom.add(key)
    return out


def _kind(line: str) -> str:
    s = line.strip()
    if not s:
        return "blank"
    if s.startswith("|") and s.count("|") >= 2:
        return "table"
    if HEADING.match(line):
        return "heading"
    if LIST_ITEM.match(line):
        return "list"
    return "paragraph"


def _cell_value(s: str) -> tuple[float | None, str]:
    """A cell's number and unit when it holds exactly one number: '(1,234)' -> -1234, '12 kg' -> (12, 'kg')."""
    found = list(NUMBER.finditer(s))
    if len(found) != 1:
        return None, ""
    tok = found[0].group()
    neg = tok.startswith(("-", "−")) or (tok.startswith("(") and tok.endswith(")"))
    unit = "%" if "%" in tok else next((c for c in "$€£¥" if c in tok), "")
    rest = (s[:found[0].start()] + " " + s[found[0].end():]).strip()
    if not unit and rest and len(rest) <= 8 and rest.replace(".", "").isalpha():
        unit = rest
    try:
        v = float(re.sub(r"[^\d.]", "", tok))
    except ValueError:
        return None, ""
    return (-v if neg else v), unit


def _cell(base: int, raw: str) -> tuple[int, int, str]:
    """A cell's span without its padding; a blank cell is an empty span where it opens, never a backward one."""
    if not raw.strip():
        return base, base, ""
    return base + len(raw) - len(raw.lstrip()), base + len(raw.rstrip()), raw.strip()


def _parse_table(text: str, span: tuple[int, int], block_index: int) -> Table:
    s0, e0 = span
    rows: list[list[tuple[int, int, str]]] = []
    sep_after: int | None = None
    raw_numbers = 0  # number tokens read straight off the table's lines, to check the cells against
    for ls, le in _lines(text[s0:e0]):
        line = text[s0 + ls:s0 + le]
        body = line.rstrip("\r\n")
        raw_numbers += len(NUMBER.findall(body))
        bars = [i for i, ch in enumerate(body) if ch == "|"]
        cells = [_cell(s0 + ls + a + 1, body[a + 1:b]) for a, b in zip(bars, bars[1:])]
        if bars and len(body.rstrip()) > bars[-1] + 1:  # text after the last bar is a cell too
            cells.append(_cell(s0 + ls + bars[-1] + 1, body[bars[-1] + 1:]))
        if cells and all(TABLE_SEP_CELL.fullmatch(c[2]) or not c[2] for c in cells) and any(c[2] for c in cells):
            if sep_after is None:
                sep_after = len(rows)
            continue
        rows.append(cells)
    header_rows = sep_after if sep_after else 0
    header = [c[2] for c in rows[0]] if header_rows else []
    out, in_cells = [], 0
    for r, cells in enumerate(rows):
        label = cells[0][2] if cells else ""
        for c, (a, b, t) in enumerate(cells):
            in_cells += len(NUMBER.findall(t))
            if r < header_rows:
                continue
            v, unit = _cell_value(t)
            out.append(Cell(a, b, r - header_rows, c, t, v, unit, label, header[c] if c < len(header) else ""))
    return Table(block_index, max(0, len(rows) - header_rows), max((len(r) for r in rows), default=0), header,
                 out, numbers_in_text=raw_numbers, numbers_in_cells=in_cells)


def split_document(text: str, page_ends: list[int] | None = None) -> Split:
    """Blocks, tables and sections of one document; the blocks tile the text."""
    pages, shifts = snap_pages(text, page_ends)
    lines = _lines(text)
    aside = _boilerplate(text, lines, pages)
    sp = Split(len(text), pages, shifts)
    page_of, k = [], 0
    for s, _ in lines:
        while k < len(pages) - 1 and s >= pages[k][1]:
            k += 1
        page_of.append(k)
    i = 0
    while i < len(lines):
        if i in aside:
            sp.blocks.append(Block(lines[i][0], lines[i][1], "set_aside", aside[i], page_of[i]))
            i += 1
            continue
        kind = _kind(text[lines[i][0]:lines[i][1]])
        j = i + 1
        if kind in ("paragraph", "table", "blank", "list"):
            while j < len(lines) and j not in aside and _kind(text[lines[j][0]:lines[j][1]]) == kind:
                if kind in ("paragraph", "list") and page_of[j] != page_of[i]:
                    break  # a paragraph is kept within one page, so its page is known
                j += 1
        sp.blocks.append(Block(lines[i][0], lines[j - 1][1], kind, "", page_of[i]))
        if kind == "table":
            sp.tables.append(_parse_table(text, (lines[i][0], lines[j - 1][1]), len(sp.blocks) - 1))
        i = j
    if not lines:  # an empty document has no blocks and nothing to account for
        sp.blocks = []
    heads = [(b.start, b) for b in sp.blocks if b.kind == "heading"]
    starts = [0] + [s for s, _ in heads]
    names = [("", 0)] + [(text[b.start:b.end].strip().lstrip("#").strip(),
                          len(text[b.start:b.end]) - len(text[b.start:b.end].lstrip("#"))) for _, b in heads]
    for n, (s, (name, level)) in enumerate(zip(starts, names)):
        e = starts[n + 1] if n + 1 < len(starts) else len(text)
        if e > s:
            sp.sections.append(Section(name, level, s, e))
    return sp


def split_many(docs: list[tuple[str, list[int] | None]]) -> list[Split]:
    """Split several documents; this PC may split at most config.PC_DOC_LIMIT at a time (D5)."""
    config.size_guard(len(docs), "split")
    return [split_document(t, p) for t, p in docs]
