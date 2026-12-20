"""refinery/cuad.py: exam 3, CUAD's 102 test contracts (lawyers' labels, CC BY 4.0), and the rule that maps its
categories to our fields, written before any grading and sealed with the matching rules.

The pipeline reads the contracts' texts only (contracts_table, sent to the VM); the labels stay on this PC
(gold, for scoring after session C). The mapping follows our own field rules (readers.FIELD_RULES):
  title          CUAD's Document Name ("The name of the contract"), any of its spans
  date           Agreement Date ("The date of the contract"), or Effective Date when no Agreement Date is labelled;
                 our date is "issued, published, signed or effective"; a contract with neither is not stated
  issuer         our issuer is "the organization that issued or published the document"; a contract's issuers are its
                 parties, so ours is right when it names one of them: any Parties span that holds a name, a word
                 starting with a capital letter that is neither an article nor a role word ('The seller:',
                 'the Customer' are defined terms, not names)
  governing law  scored only against a kind field whose name holds 'govern' or 'jurisdiction', and only when some
                 final kind's schema has one (no kind in the taxonomy is a contract, so it may not be measurable)
  not scored     authors (CUAD labels the parties, not the people who sign), identifier (no CUAD category), place
                 (no address category; governing law is a jurisdiction, not where the issuer is)

A date span is parsed with the matching rules' own parser, then as a US date with a two-digit year (gold_date, for
the lawyers' labels only); a span that still does not parse leaves that contract's date unknown, counted, never
guessed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import config

CUAD_DIR = config.ROOT / "data" / "cuad"
TEST_JSON = CUAD_DIR / "extracted" / "test.json"
CATEGORIES = ("Document Name", "Parties", "Agreement Date", "Effective Date", "Governing Law")
SHARD = "cuad/0000"  # the contracts as one lake shard; keys cuad/0000:000 to cuad/0000:101
ARTICLES = {"the", "a", "an", "and", "or", "of", "to", "by", "between", "among"}
ROLE_WORDS = {
    "seller", "buyer", "customer", "customers", "company", "companies", "distributor", "supplier", "licensor",
    "licensee", "party", "parties", "manufacturer", "consultant", "contractor", "employee", "employer", "franchisee",
    "franchisor", "lender", "borrower", "purchaser", "vendor", "client", "agent", "partner", "partners", "provider",
    "recipient", "reseller", "owner", "landlord", "tenant", "sponsor", "developer", "publisher", "investor", "member",
    "members", "affiliate", "affiliates", "subsidiary", "parent", "guarantor", "licensees", "end-user", "user",
    "producer", "marketer", "operator", "service", "services", "holder", "holders", "seller(s)", "buyer(s)",
    "contractors", "subcontractor", "manager", "trustee", "bank", "corporation"}
# a word and a company suffix name a party even when the name has no capital letter ('ebix.com, Inc.')
SUFFIX = re.compile(r"[\w.&'-]+,?\s+(?:Inc|Ltd|LLC|L\.L\.C|LLP|Corp|Co|plc|PLC|GmbH|S\.A|L\.P|LP|N\.V|AG|Pty|Limited)\b")
GOVERNING = re.compile(r"(?i)govern|jurisdiction")


def load(path: Path = TEST_JSON) -> list[dict]:
    """The test contracts in the file's order: key, CUAD's title, text, and the answer spans of CATEGORIES."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))["data"]
    out = []
    for i, c in enumerate(data):
        p = c["paragraphs"][0]
        answers = {cat: [] for cat in CATEGORIES}
        for q in p["qas"]:
            cat = q["id"].rsplit("__", 1)[-1]
            if cat in answers:
                answers[cat] = [a["text"] for a in q["answers"]]
        out.append({"key": f"{SHARD}:{i:03d}", "title": c["title"], "text": p["context"], "answers": answers})
    return out


def contracts_table(rows: list[dict]):
    """What the VM reads: each contract's text in the columns the pipeline takes, and no label."""
    import pyarrow as pa

    return pa.Table.from_pylist([{
        "key": r["key"], "text": r["text"], "page_ends": None, "date": None, "extractor": None,
        "is_truncated": False, "ocr_quality_scores": None, "file_path": r["title"], "offset": None} for r in rows],
        schema=pa.schema([("key", pa.string()), ("text", pa.string()), ("page_ends", pa.list_(pa.int64())),
                          ("date", pa.string()), ("extractor", pa.string()), ("is_truncated", pa.bool_()),
                          ("ocr_quality_scores", pa.list_(pa.float64())), ("file_path", pa.string()),
                          ("offset", pa.int64())]))


def is_name(span: str) -> bool:
    """A Parties span that names a party: some word holds a capital letter ('eGain', 'mPhase' too) and is neither an
    article nor a role word, or a word followed by a company suffix."""
    if SUFFIX.search(span):
        return True
    for w in re.findall(r"[A-Za-z][A-Za-z0-9&.'()-]*", span):
        core = w.strip(".'()").lower()
        if any(ch.isupper() for ch in w) and core and core not in ARTICLES and core not in ROLE_WORDS:
            return True
    return False


SHORT_DATE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2})\b")


def gold_date(span: str) -> str | None:
    """A labelled date span as ISO text: the matching rules' own parser, then, for a lawyer's label only, a US date
    with a two-digit year ('3/4/11' is 2011-03-04; years 00 to 30 are 2000s, the rest 1900s). The pipeline gets no
    such reading: in a document's text a two-digit year is too often a ratio or a page."""
    from .toolbox import parse_date

    d = parse_date(span)
    if d:
        return d
    m = SHORT_DATE.search(span)
    if not m:
        return None
    mo, day, yy = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= mo <= 12 and 1 <= day <= 31):
        return None
    return f"{2000 + yy if yy <= 30 else 1900 + yy:04d}-{mo:02d}-{day:02d}"


def gold(rows: list[dict]) -> dict[str, dict]:
    """The exam's answers by our fields, under the mapping above. A field's value is a list of acceptable answers,
    or None for not stated; a date that does not parse is left out (unknown) and listed in '_unparsed'."""
    out = {}
    for r in rows:
        a = r["answers"]
        g: dict = {"title": a["Document Name"] or None,
                   "issuer": [s for s in a["Parties"] if is_name(s)] or None,
                   "governing_law": a["Governing Law"] or None}
        spans = a["Agreement Date"] or a["Effective Date"]
        if not spans:
            g["date"] = None
        else:
            parsed = sorted({d for d in (gold_date(s) for s in spans) if d})
            if parsed:
                g["date"] = parsed
            else:
                g["_unparsed"] = spans
        out[r["key"]] = g
    return out


def governing_fields(schemas_art) -> dict[str, list[str]]:
    """Per final kind, its fields that governing law is scored against (empty: not measurable on that kind)."""
    items = schemas_art if isinstance(schemas_art, list) else [{"kind": k, **v} for k, v in schemas_art.items()]
    return {s["kind"]: [f["name"] for f in s.get("fields", []) if GOVERNING.search(f.get("name", ""))]
            for s in items}


def write(out_dir: Path = CUAD_DIR) -> dict:
    """contracts.parquet (sent to the VM) and gold.json (kept here), with their counts."""
    import pyarrow.parquet as pq

    rows = load()
    pq.write_table(contracts_table(rows), out_dir / "contracts.parquet", compression="zstd")
    g = gold(rows)
    (out_dir / "gold.json").write_text(json.dumps(g, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"contracts": len(rows), "with_title": sum(1 for x in g.values() if x["title"]),
            "with_issuer": sum(1 for x in g.values() if x["issuer"]),
            "with_date": sum(1 for x in g.values() if x.get("date")),
            "date_not_stated": sum(1 for x in g.values() if "date" in x and x["date"] is None),
            "date_unparsed": sum(1 for x in g.values() if "_unparsed" in x),
            "with_governing_law": sum(1 for x in g.values() if x["governing_law"])}
