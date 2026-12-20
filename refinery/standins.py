"""refinery/standins.py: stand-in parts for the speed gates and the rehearsal, replaced by real ones in session B.

STANDIN is a realistic extraction program at the full budget (16 patterns): the core fields' usual cues.
Its speed, not its accuracy, is what session A measures.
"""

from __future__ import annotations

from . import programs

STANDIN = programs.Program(
    kind="standin", name="budget-16",
    patterns={
        "date_long": r"(?i)\b((?:january|february|march|april|may|june|july|august|september|october|november|"
                     r"december)\s+\d{1,2},\s+\d{4})\b",
        "date_dmy": r"(?i)\b(\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{4})\b",
        "date_num": r"\b(\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2})\b",
        "doi": r"\b(10\.\d{4,9}/[^\s\"<>]+)",
        "isbn": r"(?i)\bisbn(?:-1[03])?:?\s*((?:97[89][- ]?)?\d{1,5}[- ]?\d+[- ]?\d+[- ]?[\dx])\b",
        "issn": r"(?i)\bissn:?\s*(\d{4}-\d{3}[\dx])\b",
        "report_no": r"(?i)\breport\s+(?:no\.?|number)\s*:?\s*([A-Z0-9][A-Z0-9./-]{2,30})",
        "docket": r"(?i)\b(?:docket|case)\s+(?:no\.?|number)\s*:?\s*([A-Z0-9][A-Z0-9:./-]{2,30})",
        "prepared_by": r"(?i)\bprepared\s+by:?\s*([A-Z][^\n]{3,80})",
        "published_by": r"(?i)\bpublished\s+by:?\s*([A-Z][^\n]{3,80})",
        "copyright": r"(?i)(?:copyright|\(c\)|©)\s*((?:19|20)\d{2})",
        "volume": r"(?i)\bvol(?:ume)?\.?\s*(\d{1,4})\b",
        "url": r"(?i)\b(https?://[^\s)\"<>]{4,200})",
        "place_zip": r"\b([A-Z][a-zA-Z .]{2,30},\s*[A-Z]{2}\s+\d{5})(?:-\d{4})?\b",
        "title_line": r"(?m)^#{1,2}[ \t]+([^\n]{5,200})$",
        "page_of": r"(?i)\bpage\s+\d{1,4}\s+of\s+(\d{1,4})\b",
    },
    fields={"date": ["date_long", "date_dmy", "date_num", "copyright"], "identifier": ["doi", "isbn", "issn",
            "report_no", "docket"], "issuer": ["prepared_by", "published_by"], "title": ["title_line"],
            "place": ["place_zip"], "extra": ["volume", "url", "page_of"]},
    chooser='def choose(field, cands):\n    return {"cand": 0, "value": squash(cands[0]["value"])}\n')
