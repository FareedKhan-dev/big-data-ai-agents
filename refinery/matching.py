"""refinery/matching.py: when two values of a field count as the same, the plan's rules written as code.

Every exam and every review uses these rules, so formatting never decides a score and never reaches a reviewer.
They are sealed by hash with the predictions before any grading (the plan, "Matching rules, sealed before
grading"). A value of None means the field is not stated.

  field        normalized by                                            counts as right
  title        case, punctuation and spacing removed; in a case caption similarity (ANLS) of 0.9 or more
               ('X v. Y') the parties' roles and 'et al.' dropped
  authors      each name reduced to surname and first initial, titles   every name paired one to one: the same
               such as 'Circuit Judge' or 'Dr' dropped                  surname, and the same initial when both
                                                                        sides give one (set F1 of 1.0)
  date         parsed to year, month and day at the answer's precision  exact at that precision
  issuer       case, a leading "the", the sealed alias list             similarity 0.8 or more, or one holds the other
                                                                        with at least 2 words
  identifier   spaces removed; a DOI lowercased, an arXiv id without    exact
               its version, an ISBN or ISSN as its digits; a label up to
               'No.', 'Number' or '#', or a short 'Word:' prefix, dropped
               ('MPRA Paper No. 120022' is 120022); any other id
               case-folded, and an all-number id without hyphens
  place        case and punctuation removed, US state codes expanded    exact, or the answer's words inside ours
  number       the number read from the value                           within 0.5%
  money        amount and currency                                      exact, currency included
  enum         case-folded                                              exact
  text         as title                                                 similarity of 0.8 or more
  not stated   None                                                     right only if both are None

`outcome(field, ours, answer)` gives right, wrong, missed (we gave nothing), invented (the answer is None and we
gave a value) or absent (both None). `agree(field, a, b)` is the strict two-way test used between two readers.
"""

from __future__ import annotations

import re
import unicodedata

from .toolbox import parse_date, to_number

CORE_FIELDS = ("title", "authors", "date", "issuer", "identifier", "place")
KIND_TYPES = ("number", "money", "enum", "text", "date", "identifier")
TITLE_MIN, TEXT_MIN, ISSUER_MIN, NUMBER_TOL = 0.9, 0.8, 0.8, 0.005

ISSUER_ALIASES = {  # word by word, after case and punctuation are removed; sealed with the rules
    "us": "united states", "usa": "united states", "dept": "department", "natl": "national", "govt": "government",
    "assn": "association", "univ": "university", "inst": "institute", "intl": "international",
    "corp": "corporation", "co": "company", "&": "and",
}
US_STATES = {
    "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas", "ca": "california", "co": "colorado",
    "ct": "connecticut", "de": "delaware", "fl": "florida", "ga": "georgia", "hi": "hawaii", "id": "idaho",
    "il": "illinois", "in": "indiana", "ia": "iowa", "ks": "kansas", "ky": "kentucky", "la": "louisiana",
    "me": "maine", "md": "maryland", "ma": "massachusetts", "mi": "michigan", "mn": "minnesota",
    "ms": "mississippi", "mo": "missouri", "mt": "montana", "ne": "nebraska", "nv": "nevada",
    "nh": "new hampshire", "nj": "new jersey", "nm": "new mexico", "ny": "new york", "nc": "north carolina",
    "nd": "north dakota", "oh": "ohio", "ok": "oklahoma", "or": "oregon", "pa": "pennsylvania",
    "ri": "rhode island", "sc": "south carolina", "sd": "south dakota", "tn": "tennessee", "tx": "texas",
    "ut": "utah", "vt": "vermont", "va": "virginia", "wa": "washington", "wv": "west virginia", "wi": "wisconsin",
    "wy": "wyoming", "dc": "district of columbia", "pr": "puerto rico", "gu": "guam", "vi": "virgin islands",
}
NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "phd", "md", "esq", "dr", "prof", "mr", "mrs", "ms",
                 # titles printed beside a name: 'MATEY, Circuit Judge', 'Senior Circuit Judge SENTELLE'
                 "judge", "justice", "circuit", "chief", "senior", "district", "magistrate", "hon", "honorable"}
# a case caption's party roles: 'X, Petitioners v. Y, Respondent' and 'X v. Y' name the same case
_CAPTION_ROLES = {"petitioner", "petitioners", "respondent", "respondents", "appellant", "appellants", "appellee",
                  "appellees", "plaintiff", "plaintiffs", "defendant", "defendants", "intervenor", "intervenors",
                  "et", "al"}

_DOI = re.compile(r"(?i)\b(10\.\d{4,9}/\S+)")
_ISBN_ISSN = re.compile(r"(?i)(isbn|issn)(?:-1[03])?:?\s*([0-9][0-9\- ]{6,16}[0-9x])")
# a label before an identifier's own characters: everything up to 'No.', 'No ', 'Nos.', 'Number', 'Num.' or '#'
_ID_LABEL = re.compile(r"(?i)^(?:.*?(?:\bno\.|\bnos\.|\bno\s+|\bnumber\s*:?\s*|\bnum\.|#)\s*:?\s*|"
                       r"\s*[a-z]+(?:\s+[a-z]+){0,2}\s*:\s*)")
_ARXIV = re.compile(r"(?i)(?:arxiv:)?\s*(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[a-z]{2})?/\d{7})(v\d+)?\b")


# Scripts written without spaces (kana, Chinese characters, Hangul): each character is a word of its own
_UNSPACED = "぀-ヿ㐀-䶿一-鿿豈-﫿가-힯"
_WORD = re.compile(rf"[{_UNSPACED}]|&|(?:(?![{_UNSPACED}])[^\W_])+")
_APOSTROPHES = re.compile("['‘’ʼ`´]")


def fold(s: str) -> str:
    """Accents removed and case folded: 'Bénard' -> 'benard'. A letter with no plain form ('文', 'ø', 'д') is kept,
    so a value in Japanese or Greek still has words to compare (D22)."""
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).casefold()


def words(s: str) -> list[str]:
    """Folded words, punctuation dropped, '&' kept as a word, an apostrophe of any shape joined into its word."""
    return _WORD.findall(_APOSTROPHES.sub("", fold(s)))


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(a: str, b: str) -> float:
    """1 minus the edit distance over the longer length (the ANLS score of one pair); 1.0 for two empty strings."""
    if not a and not b:
        return 1.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def norm_title(s: str) -> str:
    w = words(s)
    if "v" in w or "vs" in w:  # a case caption: the parties' roles and 'et al.' are formatting
        w = [x for x in w if x not in _CAPTION_ROLES]
    return "".join(w)


def norm_issuer(s: str) -> list[str]:
    w = words(s.replace(".", ""))  # "U.S." and "Dept." as one word each
    if w and w[0] == "the":
        w = w[1:]
    return " ".join(ISSUER_ALIASES.get(x, x) for x in w).split()


def norm_place(s: str) -> list[str]:
    """'D.C.' is one word; a postal code is formatting ('Palayamkottai- 627 002 Tirunelveli', 'MN 55416', D22)."""
    return " ".join(US_STATES.get(x, x) for x in words(s.replace(".", "")) if not x.isdigit()).split()


def norm_identifier(s: str) -> str:
    s = s.strip()
    m = _DOI.search(s)
    if m:
        return "doi:" + m.group(1).rstrip(".,;)").casefold()
    m = _ARXIV.fullmatch(s.strip()) or (_ARXIV.search(s) if "arxiv" in s.casefold() else None)
    if m:
        return "arxiv:" + m.group(1).casefold()
    m = _ISBN_ISSN.fullmatch(s)
    if m:  # an ISBN or ISSN is its digits: the label, hyphens and spaces are formatting
        return re.sub(r"[\s\-]", "", m.group(2)).casefold()
    m = _ID_LABEL.match(s)
    if m and s[m.end():].strip():  # 'MPRA Paper No. 120022', 'Episode #103': the label is formatting
        s = s[m.end():]
    t = re.sub(r"\s+", "", s).casefold()
    return t.replace("-", "") if re.fullmatch(r"[0-9x\-]+", t) else t  # an all-number id: hyphens are formatting


def name_key(name: str) -> tuple[str, str] | None:
    """('surname', 'first initial'): 'Smith, John A.', 'John A. Smith' and 'J. Smith' all give ('smith', 'j')."""
    raw = name.strip()
    if not raw:
        return None
    if raw.count(",") == 1:  # 'Surname, Given'
        sur, given = raw.split(",")
        sur_w = [w for w in words(sur) if w not in NAME_SUFFIXES]
        given_w = [w for w in words(given) if w not in NAME_SUFFIXES]
        if sur_w and given_w:
            return sur_w[-1], given_w[0][0]
    w = [x for x in words(raw) if x not in NAME_SUFFIXES]
    if not w:
        return None
    return (w[-1], w[0][0]) if len(w) > 1 else (w[0], "")


def author_set(value) -> set[tuple[str, str]]:
    """A list of names, or one string with names joined by ';', ' and ' or '&'."""
    names = value if isinstance(value, (list, tuple)) else re.split(r";|\band\b|&", str(value))
    return {k for k in (name_key(str(n)) for n in names) if k}


def names_same(a: set, b: set) -> bool:
    """Each name pairs with exactly one on the other side: the same surname, and the same initial when both
    sides give one (a surname printed alone, 'MATEY', matches 'Paul B. Matey')."""
    if len(a) != len(b):
        return False
    left, right, used = sorted(a), sorted(b), set()

    def fit(i: int) -> bool:
        if i == len(left):
            return True
        sur, ini = left[i]
        for j, (s2, i2) in enumerate(right):
            if j not in used and s2 == sur and (i2 == ini or not i2 or not ini):
                used.add(j)
                if fit(i + 1):
                    return True
                used.discard(j)
        return False

    return fit(0)


def set_f1(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    hit = len(a & b)
    if hit == 0:
        return 0.0
    p, r = hit / len(a), hit / len(b)
    return 2 * p * r / (p + r)


def _contains(big: list[str], small: list[str]) -> bool:
    """The words of `small`, in order and next to each other, inside `big`."""
    n = len(small)
    return n > 0 and any(big[i:i + n] == small for i in range(len(big) - n + 1))


def _date_same(ours, answer, precision: str | None) -> bool:
    o, a = parse_date(str(ours)), parse_date(str(answer))
    if o is None or a is None:
        return False
    n = {"year": 4, "month": 7, "day": 10}[precision] if precision else len(a)
    return len(o) >= n and o[:n] == a[:n]


def _money(s) -> tuple[float | None, str]:
    t = str(s)
    cur = next((c for sym, c in (("$", "usd"), ("€", "eur"), ("£", "gbp"), ("¥", "jpy")) if sym in t), "")
    if not cur:
        m = re.search(r"(?i)\b(usd|eur|gbp|jpy|cad|aud|inr|cny|chf)\b", t)
        cur = m.group(1).casefold() if m else ""
    return to_number(t), cur


def same(field: str, ours, answer, *, kind_type: str | None = None, date_precision: str | None = None) -> bool:
    """Our value against the answer under the sealed rules (neither is None here; see outcome)."""
    kind = kind_type or field
    if kind == "title":
        return similarity(norm_title(str(ours)), norm_title(str(answer))) >= TITLE_MIN
    if kind == "text":
        return similarity(norm_title(str(ours)), norm_title(str(answer))) >= TEXT_MIN
    if kind == "authors":
        return names_same(author_set(ours), author_set(answer))
    if kind == "date":
        return _date_same(ours, answer, date_precision)
    if kind == "issuer":
        o, a = norm_issuer(str(ours)), norm_issuer(str(answer))
        if similarity(" ".join(o), " ".join(a)) >= ISSUER_MIN:
            return True
        short_, long_ = (o, a) if len(o) <= len(a) else (a, o)
        return len(short_) >= 2 and _contains(long_, short_)
    if kind == "identifier":
        return norm_identifier(str(ours)) == norm_identifier(str(answer))
    if kind == "place":
        o, a = norm_place(str(ours)), norm_place(str(answer))
        return o == a or _contains(o, a)
    if kind == "number":
        x, y = to_number(str(ours)), to_number(str(answer))
        return x is not None and y is not None and abs(x - y) <= NUMBER_TOL * max(abs(y), 1e-12)
    if kind == "money":
        (x, cx), (y, cy) = _money(ours), _money(answer)
        return x is not None and x == y and cx == cy
    if kind == "enum":
        return fold(str(ours)).strip() == fold(str(answer)).strip()
    raise ValueError(f"no matching rule for field type {kind!r}")


def outcome(field: str, ours, answer, **kw) -> str:
    """right, wrong, missed, invented or absent: skipping counts as missing, never as right."""
    if answer is None:
        return "absent" if ours is None else "invented"
    if ours is None:
        return "missed"
    return "right" if same(field, ours, answer, **kw) else "wrong"


def agree(field: str, a, b, **kw) -> bool:
    """Two readers agree when each value matches the other under the rules (a precision gap is a disagreement)."""
    if a is None or b is None:
        return a is None and b is None
    return same(field, a, b, **kw) and same(field, b, a, **kw)
