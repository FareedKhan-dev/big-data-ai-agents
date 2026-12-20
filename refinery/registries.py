"""refinery/registries.py: exam 1, the official records (sealed in notes/hypotheses.md, "Exam 1: the registries").

A registry document was drawn in session A by its website (arXiv, GovInfo, ERIC) or by a DOI on its first page
(Crossref). After session C ends, each is looked up once from this PC with the generic User-Agent and no email
address, every answer cached, and a document the registry does not answer is counted as unanswered, never dropped.

  record_id   the record's identifier: arXiv, the id in the address with its version dropped; GovInfo, the package
              id in the address; ERIC, the ED or EJ number in the address; Crossref, the first DOI on page one
  Lookup      the four registries, each answer cached on disk, arXiv asked in batches, one request at a time with a
              pause between them
  parse_*     what a record gives as our fields: title, the person authors, the issue date (arXiv: the first
              version's date and the latest version's, either one counts)
  compare     the sealed rules: title right at similarity 0.9 or more, authors right only at set F1 1.0, date on
              the year (month and day reported apart where both sides give them)
  title_in_text  H6's condition: the official title, folded as matching.norm_title folds it, inside the document's
              text folded the same way, a hyphen at a line break joined first
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

from . import config, matching
from .docs import DOI
from .toolbox import parse_date

SOURCES = ("arxiv", "govinfo", "eric", "crossref")
ARXIV_BATCH, PAUSE = 50, {"arxiv": 3.0, "crossref": 1.0, "govinfo": 1.0, "eric": 1.0}  # seconds between requests
CACHE = config.RUNS / "registries"
_ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5}|[a-z][a-z\-]*(?:\.[A-Za-z]{2})?/\d{7})(?:v\d+)?", re.I)
_GOVINFO = re.compile(r"/(?:pkg|details|package)/([A-Za-z0-9][A-Za-z0-9\-_.]*?)(?:/|$|\?)")
_ERIC = re.compile(r"\b(E[DJ]\d{6,7})\b", re.I)
ATOM = {"a": "http://www.w3.org/2005/Atom"}
MODS = {"m": "http://www.loc.gov/mods/v3"}
# The sealed rule scores a record's person authors (D34): a group named as an author is not a person, and neither is
# ERIC's placeholder for the names it left out
NOT_A_PERSON = re.compile(r"(?i)\b(?:collaboration|consortium)\b|^\s*(?:and\s+)?others\.?\s*$|^\s*et\s+al\.?\s*$")


def _people(names) -> list[str]:
    return [n for n in (" ".join(str(x).split()) for x in names) if n and not NOT_A_PERSON.search(n)]


def record_id(source: str, url: str, first_page: str = "") -> str | None:
    """The identifier the sealed rule names for this registry, or None when the document does not give one."""
    path = urllib.parse.urlsplit(url or "").path
    if source == "arxiv":
        m = _ARXIV_ID.search(path)
        return m.group(1) if m else None  # an old-style subject class keeps its case (math.GT/0309136)
    if source == "govinfo":
        m = _GOVINFO.search(path + "/")
        return m.group(1) if m else None
    if source == "eric":
        m = _ERIC.search(url or "")
        return m.group(1).upper() if m else None
    if source == "crossref":
        m = DOI.search(first_page or "")
        return m.group(0).rstrip(".,;)]}") if m else None
    raise ValueError(f"unknown registry {source!r}")


# ---- parsers: a record as our fields {title, authors, dates}; dates is a list (arXiv gives two)
def parse_arxiv(atom: str) -> dict[str, dict]:
    """arXiv's Atom feed: id (no version) -> its record."""
    out = {}
    root = ET.fromstring(atom)
    for e in root.findall("a:entry", ATOM):
        rid = record_id("arxiv", (e.findtext("a:id", "", ATOM) or "").replace("http://arxiv.org", ""))
        title = " ".join((e.findtext("a:title", "", ATOM) or "").split())
        if not rid or not title or title == "Error":
            continue
        out[rid] = {"title": title, "authors": _people(a.findtext("a:name", "", ATOM) or ""
                                                       for a in e.findall("a:author", ATOM)),
                    "dates": [d for d in (e.findtext("a:published", "", ATOM)[:10],
                                          e.findtext("a:updated", "", ATOM)[:10]) if d]}
    return out


def parse_crossref(obj: dict) -> dict | None:
    m = (obj or {}).get("message") or {}
    title = (m.get("title") or [None])[0]
    if not title:
        return None
    authors = [" ".join(x for x in (a.get("given"), a.get("family")) if x) for a in m.get("author") or []
               if a.get("family")]
    parts = ((m.get("issued") or {}).get("date-parts") or [[None]])[0]
    date = "-".join(f"{int(p):02d}" if i else str(int(p)) for i, p in enumerate(parts) if p) if parts and parts[0] \
        else None
    return {"title": " ".join(title.split()), "authors": authors, "dates": [date] if date else []}


def parse_govinfo(mods: str) -> dict | None:
    root = ET.fromstring(mods)
    title = root.findtext("m:titleInfo/m:title", None, MODS)
    if not title:
        return None
    authors = []
    for n in root.findall("m:name", MODS):
        roles = [(r.text or "").strip().lower() for r in n.findall("m:role/m:roleTerm", MODS)]
        if "author" not in roles or n.get("type") not in (None, "personal"):  # a corporate author is not a person
            continue
        parts = n.findall("m:namePart", MODS)
        family = " ".join((p.text or "").strip() for p in parts if p.get("type") == "family")
        given = " ".join((p.text or "").strip() for p in parts if p.get("type") == "given")
        plain = " ".join((p.text or "").strip() for p in parts if p.get("type") not in ("family", "given", "date"))
        # typed parts become 'Family, Given', which the matching rules read surname first
        authors.append(", ".join(x for x in (family, given) if x) if family else plain)
    date = root.findtext("m:originInfo/m:dateIssued", None, MODS)
    return {"title": " ".join(title.split()), "authors": _people(authors), "dates": [date.strip()] if date else []}


def parse_eric(obj: dict) -> dict | None:
    docs = ((obj or {}).get("response") or {}).get("docs") or []
    if not docs or not docs[0].get("title"):
        return None
    d = docs[0]
    authors = d.get("author") or []
    year = d.get("publicationdateyear")
    return {"title": " ".join(str(d["title"]).split()), "authors": _people(authors),
            "dates": [str(year)] if year else []}


class Lookup:
    """The four registries, one request at a time with a pause, every answer (or its absence) cached on disk."""

    def __init__(self, root: Path = CACHE, transport: httpx.BaseTransport | None = None, sleep=time.sleep):
        self.root, self.sleep = Path(root), sleep
        self.http = httpx.Client(transport=transport, headers={"User-Agent": config.USER_AGENT},
                                 timeout=httpx.Timeout(60), follow_redirects=True)
        self.requests = 0

    def _path(self, source: str, rid: str) -> Path:
        return self.root / source / (re.sub(r"[^A-Za-z0-9._-]", "_", rid) + ".json")

    def cached(self, source: str, rid: str) -> dict | None:
        p = self._path(source, rid)
        return json.loads(p.read_text("utf-8")) if p.exists() else None

    def _keep(self, source: str, rid: str, record: dict | None, status: str) -> dict:
        out = {"source": source, "id": rid, "status": status, "record": record}
        p = self._path(source, rid)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        return out

    def _get(self, source: str, url: str, **kw) -> httpx.Response | None:
        for attempt in range(4):
            if self.requests:
                self.sleep(PAUSE[source] * (2 ** attempt if attempt else 1))
            self.requests += 1
            try:
                r = self.http.get(url, **kw)
            except httpx.HTTPError:
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                continue
            return r
        return None

    def one(self, source: str, rid: str) -> dict:
        """One record by its identifier (arXiv goes through `arxiv`): from the cache when it was asked before."""
        hit = self.cached(source, rid)
        if hit is not None:
            return hit
        if source == "crossref":
            r = self._get(source, f"https://api.crossref.org/works/{urllib.parse.quote(rid, safe='/')}")
            rec = parse_crossref(r.json()) if r is not None and r.status_code == 200 else None
        elif source == "govinfo":
            r = self._get(source, f"https://www.govinfo.gov/metadata/pkg/{rid}/mods.xml")
            rec = parse_govinfo(r.text) if r is not None and r.status_code == 200 else None
        elif source == "eric":
            r = self._get(source, "https://api.ies.ed.gov/eric/", params={
                "search": f"id:{rid}", "fields": "id,title,author,publicationdateyear", "format": "json", "rows": 1})
            rec = parse_eric(r.json()) if r is not None and r.status_code == 200 else None
        else:
            raise ValueError(f"{source} is looked up in batches (Lookup.arxiv)")
        status = "answered" if rec else ("refused" if r is None else f"http {r.status_code}" if r.status_code != 200
                                         else "no record")
        return self._keep(source, rid, rec, status)

    def arxiv(self, ids: list[str]) -> dict[str, dict]:
        """arXiv in batches of ARXIV_BATCH ids (the plan); each id's answer cached on its own."""
        out = {i: self.cached("arxiv", i) for i in ids}
        todo = [i for i, v in out.items() if v is None]
        for k in range(0, len(todo), ARXIV_BATCH):
            batch = todo[k:k + ARXIV_BATCH]
            r = self._get("arxiv", "https://export.arxiv.org/api/query",
                          params={"id_list": ",".join(batch), "max_results": len(batch)})
            recs = parse_arxiv(r.text) if r is not None and r.status_code == 200 else {}
            for i in batch:
                status = "answered" if i in recs else ("refused" if r is None else "no record")
                out[i] = self._keep("arxiv", i, recs.get(i), status)
        return out


# ---- the sealed comparison
def compare(ours: dict, record: dict) -> dict:
    """Each field's outcome against the official record (matching's rules: title at 0.9, authors at set F1 1.0),
    the date on its year with month and day reported apart. A field the record does not give is not scored."""
    out = {}
    if record.get("title"):
        out["title"] = matching.outcome("title", ours.get("title"), record["title"])
    if record.get("authors"):
        out["authors"] = matching.outcome("authors", ours.get("authors"), record["authors"])
    dates = [d for d in (parse_date(str(x)) for x in record.get("dates") or []) if d]
    if dates:
        mine = parse_date(str(ours["date"])) if ours.get("date") else None
        if mine is None:
            out["date"] = "missed"
        else:
            out["date"] = "right" if any(mine[:4] == d[:4] for d in dates) else "wrong"
            fine = [d for d in dates if len(d) >= 7 and len(mine) >= 7 and mine[:4] == d[:4]]
            if fine:
                out["date_month"] = "right" if any(mine[:7] == d[:7] for d in fine) else "wrong"
                both_days = [d for d in fine if len(d) == 10 and len(mine) == 10]
                if both_days:
                    out["date_day"] = "right" if mine in both_days else "wrong"
    return out


def title_in_text(official: str, text: str) -> bool:
    """H6's condition: the folded official title inside the folded text, a hyphen at a line break joined."""
    t = matching.norm_title(official or "")
    return bool(t) and t in matching.norm_title(re.sub(r"-[ \t]*\r?\n[ \t]*", "", text or ""))
