"""refinery/toolbox.py: the small, fixed helpers an agent-written chooser may call, and nothing else.

A chooser runs with no imports and a short list of builtins, so normalizing a date or a number goes through
these functions, which are ours, tested, and the same on this PC and on the VM.
"""

from __future__ import annotations

import functools
import re

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], start=1)}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
MONTHS["sept"] = 9
_MON = "|".join(sorted(MONTHS, key=len, reverse=True))
# an ordinal may stand apart from its day ('5 th June 2016', 'MONDAY 9\nth\nJuly 2018'), as extracted text often has it
_D_MON_Y = re.compile(rf"(?i)\b(\d{{1,2}})(?:\s*(?:st|nd|rd|th)\b)?\s+(?:day\s+of\s+)?(?:of\s+)?({_MON})\.?,?\s+(\d{{4}})\b")
_MON_D_Y = re.compile(rf"(?i)\b({_MON})\.?\s+(\d{{1,2}})(?:\s*(?:st|nd|rd|th)\b)?,?\s+(\d{{4}})\b")
_MON_Y = re.compile(rf"(?i)\b({_MON})\.?,?\s+(\d{{4}})\b")
_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_US = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_DOTTED = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b")
_HYPHEN = re.compile(r"\b(\d{1,2})-(\d{1,2})-(\d{4})\b")  # read only when one part is over 12 (see parse_date)
_YEAR = re.compile(r"\b(1[6-9]\d\d|20\d\d|21\d\d)\b")
# Japanese, Chinese and Korean dates: '2024 年 5 月 9 日', '2024年5月', '2024년 5월 9일' (a few slip into the English
# subset, D22); `\b` cannot bound them, because these characters count as word characters
_CJK_DAY = re.compile(r"(?<!\d)(\d{4})\s*[年년]\s*(\d{1,2})\s*[月월]\s*(\d{1,2})\s*[日일]")
_CJK_MONTH = re.compile(r"(?<!\d)(\d{4})\s*[年년]\s*(\d{1,2})\s*[月월]")


_SPACES = re.compile(r"\s+")
_DIGIT = re.compile(r"\d")
_NUMBER = re.compile(r"(-|−|\()?\s*[$€£]?\s*(\d[\d,]*(?:\.\d+)?)")


def squash(s: str) -> str:
    """Whitespace collapsed to single spaces, ends trimmed."""
    return _SPACES.sub(" ", s or "").strip()


def _ok(y: int, m: int, d: int) -> bool:
    return 1600 <= y <= 2199 and 1 <= m <= 12 and 1 <= d <= 31


def parse_date(s: str) -> str | None:
    """The first date in `s` as ISO text, at the precision it gives: 2021-03-03, 2021-03 or 2021.

    A slash date is read month first (US style), a dotted date day first; a written month wins over both. A
    hyphenated date like 13-01-2022 is read only when one of its first two parts is over 12, so it cannot be misread
    (02-07-2017 gives no day-level date)."""
    s = s or ""
    if not _DIGIT.search(s):  # every form below needs a digit (D38: most candidates have none, and fail fast)
        return None
    # A value written as an ISO month ('2018-06', the form readers are asked for) keeps its month. Only a whole
    # string is read this way: inside text, '2011-12' is more often a financial year than a month (D22)
    m = re.fullmatch(r"\s*(\d{4})-(\d{1,2})\s*", s)
    if m and _ok(int(m[1]), int(m[2]), 1):
        return f"{int(m[1]):04d}-{int(m[2]):02d}"

    def hyphen(g):
        a, b = int(g[0]), int(g[1])
        return (g[2], b, a) if a > 12 >= b else (g[2], a, b) if b > 12 >= a else (0, 0, 0)

    day_forms = (  # (pattern, how to read year, month, day from its groups); the first valid match wins
        (_D_MON_Y, lambda g: (g[2], MONTHS[g[1].lower().rstrip(".")], g[0])),
        (_MON_D_Y, lambda g: (g[2], MONTHS[g[0].lower().rstrip(".")], g[1])),
        (_ISO, lambda g: (g[0], g[1], g[2])),
        (_US, lambda g: (g[2], g[0], g[1])),
        (_DOTTED, lambda g: (g[2], g[1], g[0])),
        (_HYPHEN, hyphen),
        (_CJK_DAY, lambda g: (g[0], g[1], g[2])),
    )
    for rx, read in day_forms:
        for m in rx.finditer(s):
            y, mo, d = (int(x) for x in read(m.groups()))
            if _ok(y, mo, d):
                return f"{y:04d}-{mo:02d}-{d:02d}"
    m = _MON_Y.search(s)
    if m:
        return f"{int(m[2]):04d}-{MONTHS[m[1].lower().rstrip('.')]:02d}"
    for m in _CJK_MONTH.finditer(s):
        if _ok(int(m[1]), int(m[2]), 1):
            return f"{int(m[1]):04d}-{int(m[2]):02d}"
    m = _YEAR.search(s) or re.search(r"(?<!\d)(1[6-9]\d\d|20\d\d|21\d\d)\s*[年년]", s)
    return m[1] if m else None


_TO = r"\s*(?:-|–|—|/|to|&|and)\s*"
_ORD = r"(?:\s*(?:st|nd|rd|th)\b)?"
_MON_RANGE = re.compile(rf"(?i)\b({_MON})\.?{_TO}({_MON})\.?,?\s+(\d{{4}})\b")  # 'April-May 2014'
_MON_D_D_Y = re.compile(rf"(?i)\b({_MON})\.?\s+(\d{{1,2}}){_ORD}{_TO}(\d{{1,2}}){_ORD},?\s+(\d{{4}})\b")  # 'May 6-7, 2017'
_D_D_MON_Y = re.compile(rf"(?i)\b(\d{{1,2}}){_ORD}{_TO}(\d{{1,2}}){_ORD}\s+(?:of\s+)?({_MON})\.?,?\s+(\d{{4}})\b")


def range_dates(s: str) -> set[str]:
    """Every date a range of months or days states, at month and day level: 'April-May 2014' states 2014-04 and
    2014-05, 'May 6-7, 2017' states 2017-05-06, 2017-05-07 and 2017-05. parse_date reads only a range's end (D22)."""
    out = set()

    def add(y: str, mo: int, *days: int) -> None:
        if _ok(int(y), mo, 1):
            out.add(f"{int(y):04d}-{mo:02d}")
            out.update(f"{int(y):04d}-{mo:02d}-{d:02d}" for d in days if _ok(int(y), mo, d))

    for m in _MON_RANGE.finditer(s or ""):
        add(m[3], MONTHS[m[1].lower()])
        add(m[3], MONTHS[m[2].lower()])
    for m in _MON_D_D_Y.finditer(s or ""):
        add(m[4], MONTHS[m[1].lower()], int(m[2]), int(m[3]))
    for m in _D_D_MON_Y.finditer(s or ""):
        add(m[4], MONTHS[m[3].lower()], int(m[1]), int(m[2]))
    return out


def to_number(s: str) -> float | None:
    """The first number in `s`: '1,234.5' -> 1234.5, '(300)' -> -300, '12%' -> 12."""
    m = _NUMBER.search(s or "")
    if not m:
        return None
    v = float(m[2].replace(",", ""))
    return -v if m[1] else v


# ---- RE2 for a chooser (D32). The Engineer kept writing `import re` into choosers, which are refused; these two
# give it the same reach on the engine the plan allows (time linear in the text, so no pattern can hang).
try:
    import re2 as _re2

    _RE2_OPTS = _re2.Options()
    _RE2_OPTS.log_errors = False
except Exception:  # noqa: BLE001  the helpers then raise when called, and the chooser's field is skipped
    _re2, _RE2_OPTS = None, None


@functools.lru_cache(maxsize=512)
def _rx(pattern: str):
    if _re2 is None:
        raise RuntimeError("RE2 is not installed")
    return _re2.compile(pattern, options=_RE2_OPTS)


def search(pattern: str, text: str) -> str | None:
    """RE2: the value of the first match of `pattern` in `text` (from the first group that took part to the last,
    as a program's patterns give it, or the whole match), or None."""
    rx = _rx(pattern)
    m = rx.search(text or "")
    if not m:
        return None
    spans = [m.span(i) for i in range(1, rx.groups + 1)]
    spans = [(a, b) for a, b in spans if a >= 0]
    a, b = (min(x for x, _ in spans), max(y for _, y in spans)) if spans else m.span()
    return (text or "")[a:b]


def sub(pattern: str, repl: str, text: str) -> str:
    """RE2: every match of `pattern` in `text` replaced by `repl`, which is inserted as written."""
    return _rx(pattern).sub(str(repl).replace("\\", "\\\\"), text or "")


REGEX_HELPERS = ("search", "sub")
HELPERS = {"squash": squash, "parse_date": parse_date, "to_number": to_number, "search": search, "sub": sub}
