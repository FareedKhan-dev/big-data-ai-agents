"""scripts/exam_registries.py: exam 1, the official records, after session C (notes/hypotheses.md, "Exam 1").

    python scripts/exam_registries.py lookup   each registry document's record, asked once and cached
    python scripts/exam_registries.py score    our stored title, authors and date against the records, and H6

The registries are outside services: they are asked from this PC only after session C ends, one request at a time
with a pause, arXiv in batches, with the generic User-Agent and no email address (refinery/registries.py). A
document without its text home, without an identifier, or without an answer is counted, never dropped in silence.
Our value is the stored one whatever its status (D43's follow-up), the reader's overlay included.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from refinery import config, examdata, registries, stats  # noqa: E402

DOCS = config.RUNS / "session_a" / "runs" / "pools" / "docs.json"
OUT = config.RUNS / "exams"
H6_BAR, FIELDS = 0.85, ("title", "authors", "date")


def lakes() -> list[Path]:
    return examdata.lakes()  # session C's lake, C2's lake, then C2's reader overlay (D59)


def registry_docs() -> dict[str, str]:
    return json.loads(DOCS.read_text("utf-8"))["registry"]


def identify(reg: dict[str, str], rows: dict[str, dict]) -> dict[str, dict]:
    """key -> {'source', 'id' or None, 'why'}: the record's identifier, from the address (or page one for a DOI)."""
    out = {}
    for k, src in sorted(reg.items()):
        row = rows.get(k)
        if row is None:
            out[k] = {"source": src, "id": None, "why": "text not home"}
            continue
        rid = registries.record_id(src, row.get("url") or "", examdata.first_page(row))
        out[k] = {"source": src, "id": rid, "why": None if rid else "no identifier"}
    return out


def step_lookup(look: registries.Lookup | None = None) -> dict:
    reg = registry_docs()
    ids = identify(reg, examdata.exam_rows(reg))
    look = look or registries.Lookup()
    look.arxiv(sorted({v["id"] for v in ids.values() if v["source"] == "arxiv" and v["id"]}))
    for v in ids.values():
        if v["source"] != "arxiv" and v["id"]:
            look.one(v["source"], v["id"])
    status = Counter()
    for v in ids.values():
        hit = look.cached(v["source"], v["id"]) if v["id"] else None
        status[(v["source"], v["why"] or (hit or {}).get("status", "not asked"))] += 1
    rep = {"documents": len(reg), "requests": look.requests,
           "by_source": {f"{s}: {w}": n for (s, w), n in sorted(status.items())}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "registries_lookup.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def _share(groups: list[str], hits: list[bool], bar: float | None = None, n: int = 10_000) -> dict:
    if not hits:
        return {"n": 0}
    b = stats.cluster_bootstrap(groups, [[float(h), 1.0] for h in hits], lambda s: s[0] / s[1], n=n)
    out = {"n": len(hits), "share": b["point"], "low": b["low"], "high": b["high"], "design_effect": b["design_effect"]}
    if bar is not None:
        out["verdict"] = stats.verdict(b["low"], b["high"], bar, "at_least")
    return out


def step_score(look: registries.Lookup | None = None, n: int = 10_000) -> dict:
    reg = registry_docs()
    rows = examdata.exam_rows(reg)
    ids = identify(reg, rows)
    ours = examdata.stored_values(list(reg), lakes(), FIELDS)
    look = look or registries.Lookup()
    per: dict[str, dict] = {}
    for k, v in ids.items():
        hit = look.cached(v["source"], v["id"]) if v["id"] else None
        if not hit or hit.get("status") != "answered":
            continue
        rec = hit["record"]
        mine = {f: examdata.value_of((ours.get(k) or {}).get(f)) for f in FIELDS}
        per[k] = {"source": v["source"], "outcomes": registries.compare(mine, rec),
                  "title_in_text": registries.title_in_text(rec.get("title") or "", rows[k].get("text") or "")}
    result: dict = {"documents": len(reg), "answered": len(per), "fields": {}, "h6": {}}
    for src in (*registries.SOURCES, "pooled"):
        keys = [k for k, x in per.items() if src == "pooled" or x["source"] == src]
        result["fields"][src] = {f: dict(Counter(per[k]["outcomes"][f] for k in keys if f in per[k]["outcomes"]))
                                 for f in (*FIELDS, "date_month", "date_day")}
        inside = [k for k in keys if per[k]["title_in_text"] and "title" in per[k]["outcomes"]]
        result["h6"][src] = _share([examdata.shard_of(k) for k in inside],
                                   [per[k]["outcomes"]["title"] == "right" for k in inside],
                                   H6_BAR if src == "pooled" else None, n=n)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "registries.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("lookup", "score"))
    a = ap.parse_args()
    print(json.dumps(step_lookup() if a.step == "lookup" else step_score(), indent=1)[:4000])


if __name__ == "__main__":
    main()
