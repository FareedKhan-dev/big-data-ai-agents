"""refinery/privacy.py: no stored value may hold a private person's contact details or identity numbers (the plan,
step 10). Every stored value passes through mask(), which replaces each such string with a bracketed name and says
which kinds it replaced, so the notebook can count them.

  email        an address with an at sign and a domain
  phone        North American numbers (three, three and four digits) and numbers that start with a country code
  id_number    a US social security number, and any number printed after a label such as 'SSN' or 'passport no.'
  card         a payment card number: 15 or 16 digits starting 3 to 6 that pass the Luhn check (an ISBN starts 97)
  street       a house number, one to four capitalized words and a street word ('1600 Pennsylvania Avenue NW')

Left alone on purpose: dates, years and page ranges, ISBNs and DOIs, postal codes after a city ('Washington, DC
20530') and report or docket numbers. The source text itself is never changed: the pinned dataset is public, and
the stored tables keep positions in it, not copies (step 11). The readers keep their own narrower mask (emails and
phones) so their labels replay from the cache exactly (D22); this one is applied at storage, to every value.
"""

from __future__ import annotations

import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*\w")
PHONE_NA = re.compile(r"(?<![\d-])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\d-])")
PHONE_INTL = re.compile(r"(?<![\w+])\+\d{1,3}(?:[\s.-]?\(?\d{1,4}\)?){2,5}(?!\d)")
SSN = re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])")
ID_LABELLED = re.compile(  # the label in any case; the number in capitals and digits, holding a digit
    r"\b(?i:(ssn|social security(?: no\.?| number)?|passport(?: no\.?| number)?|driver'?s? licen[cs]e(?: no\.?"
    r"| number)?|national id(?:entity)?(?: no\.?| number)?|tax id(?: no\.?| number)?|tin))\s*[:#]?\s*"
    r"((?=[A-Z0-9 -]*\d)[A-Z0-9](?:[A-Z0-9-]|\s(?=\d)){4,18}[A-Z0-9])")
CARD = re.compile(r"(?<![\d-])[3-6]\d{3}(?:[ -]?\d){11,12}(?![\d-])")
STREET_WORDS = ("Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl|Parkway|Pkwy"
                "|Highway|Hwy|Terrace|Ter|Circle|Cir|Square|Sq|Trail|Trl|Alley|Row")
STREET = re.compile(
    rf"(?<![\w-])\d{{1,6}}[A-Z]?\s+(?:(?:[NSEW]|North|South|East|West)\.?\s+)?(?:[A-Z][\w'.-]*\s+){{1,4}}"
    rf"(?:{STREET_WORDS})\b\.?(?:\s+(?:NW|NE|SW|SE|N|S|E|W)\b\.?)?"
    rf"(?:,?\s*(?:Apt|Apartment|Suite|Ste|Unit|Room|Rm|#)\.?\s*[\w-]+)?")


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _cards(text: str) -> str:
    def repl(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return "[card]" if len(digits) in (15, 16) and _luhn(digits) else m.group(0)
    return CARD.sub(repl, text)


def mask(value: str) -> tuple[str, list[str]]:
    """The value with every private string replaced, and the kinds replaced, in order of the checks."""
    kinds: list[str] = []

    def sub(rx: re.Pattern, label: str, s: str, repl=None) -> str:
        new = rx.sub(repl or f"[{label}]", s)
        if new != s:
            kinds.append(label)
        return new

    s = sub(EMAIL, "email", value)
    s = sub(ID_LABELLED, "id_number", s, lambda m: f"{m.group(1)} [id_number]")
    s = sub(SSN, "id_number", s)
    new = _cards(s)
    if new != s:
        kinds.append("card")
    s = new
    s = sub(PHONE_INTL, "phone", s)
    s = sub(PHONE_NA, "phone", s)
    s = sub(STREET, "street", s)
    return s, sorted(set(kinds), key=kinds.index)


def mask_value(value):
    """mask() over a text or a list of names; other values pass unchanged. Returns (value, kinds)."""
    if isinstance(value, str):
        return mask(value)
    if isinstance(value, list):
        out, kinds = [], []
        for x in value:
            m, k = mask(x) if isinstance(x, str) else (x, [])
            out.append(m)
            kinds += [y for y in k if y not in kinds]
        return out, kinds
    return value, []
