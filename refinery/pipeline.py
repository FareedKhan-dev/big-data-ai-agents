"""refinery/pipeline.py: one document through the plan's steps 2 to 10, in plain code.

The VM's driver (vm/trial.py) feeds it shards: the kind classifier (fastText) and the tagger (on the GPU) run as
batches first, and their outputs come in already computed. Then, per document:

  split     blocks, tables, sections and the ledger (refinery/split.py); a document whose ledger does not hold
            raises, and the driver sends it to the failures table (the dead-letter queue)
  programs  the kind's programs on the full text; the second kind's too when the first is under SECOND_BELOW, and
            the tagger's kind's when the tagger names another, for the core fields only
  tagger    its decoded spans per core field
  tables    for a number or money field of the kind, the first cell whose row label and column name hold every word
            of the field's name
  vote      every candidate per field (refinery/vote.py), weighed by each source's record
  accept    the calibrated chance (refinery/threshold.py) against the field's threshold; kind fields share one
            calibration and one threshold (the plan)
  guard     refinery/guards.py: stated at its place, typed, not after the crawl, masked; then the lake's rows

Sources are named 'program:<kind>/<name>', 'tagger' and 'table', the names the vote's records are kept under.
A Release holds everything one version of the pipeline uses, built from its artifacts, so v1 and v2 can be run
side by side on the same documents.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import guards, lake, programs, split, threshold, vote
from .kindclf import SECOND_BELOW
from .matching import CORE_FIELDS, words

KIND_FIELDS = "*kind*"  # the key of the shared calibration and threshold of every kind's own fields
STOP_WORDS = {"of", "the", "a", "an", "and", "or", "per", "in", "for", "to", "no", "number", "amount", "value"}


@dataclass
class Release:
    version: str  # 'v1' or 'v2'
    programs: dict[str, list[programs.Compiled]] = field(default_factory=dict)  # kind -> compiled programs
    kind_fields: dict[str, list[dict]] = field(default_factory=dict)  # kind -> its own fields (the schema)
    record: dict = field(default_factory=dict)  # the vote's source records
    calib: dict[str, dict] = field(default_factory=dict)  # field (or KIND_FIELDS) -> logistic model
    thresholds: dict[str, float | None] = field(default_factory=dict)  # field (or KIND_FIELDS) -> threshold
    tagger: str = ""  # the tagger's model id, for lineage
    schema_version: str = ""
    absent_ok: dict[str, bool] = field(default_factory=dict)  # core field -> a field no source found is not stated

    @staticmethod
    def from_artifacts(version: str, programs_art: dict, schemas_art: dict, record=None, calib=None,
                       thresholds=None, tagger: str = "", schema_version: str = "", absent_ok=None) -> "Release":
        progs = {k: [programs.Compiled(programs.Program(**p["program"])) for p in r.get("programs", [])]
                 for k, r in programs_art.items()}
        if isinstance(schemas_art, list):  # the schemas artifact is a list of {kind, fields, ...}
            schemas_art = {s["kind"]: s for s in schemas_art}
        fields = {k: list(s.get("fields", [])) for k, s in schemas_art.items()}
        return Release(version, progs, fields, record or {}, calib or {}, thresholds or {}, tagger, schema_version,
                       absent_ok or {})


# How far the programs read (D43): None is the whole text (session B); (head, tail) reads a longer text's first
# `head` characters, then its last `tail` characters only for the fields the head left empty (the 200M tier's rule,
# D36). Session C's worker processes set it; a text no longer than head + tail is read whole either way.
PROGRAM_CHARS: tuple[int, int] | None = None


def run_capped(cp, text: str, cap: tuple[int, int] | None = None) -> dict:
    """One program's picks on a text, read whole or (cap) through its head and, for the fields still empty, its
    tail. Positions are the document's own either way."""
    cap = cap if cap is not None else PROGRAM_CHARS
    n = len(text)
    if cap is None or n <= cap[0] + cap[1]:
        return cp.run(text)[0]
    head, tail = cap
    res = cp.run(text, (0, head))[0]
    if any(x is None for x in res.values()):
        rest = cp.run(text, (n - tail, n))[0]
        res = {f: (x if x is not None else rest.get(f)) for f, x in res.items()}
    return res


def program_cands(rel: Release, kind: str | None, text: str, only: set[str] | None = None) -> dict[str, list]:
    """Every candidate the kind's programs give, per field (only the given fields when `only` is set)."""
    out: dict[str, list[vote.Cand]] = {}
    for cp in rel.programs.get(kind or "", []):
        res = run_capped(cp, text)
        for f, x in res.items():
            if x is None or (only is not None and f not in only):
                continue
            out.setdefault(f, []).append(vote.Cand(f"program:{kind}/{cp.program.name}", x.value, x.start, x.end))
    return out


def tagger_cands(spans: dict[str, list[dict]] | None) -> dict[str, list]:
    """The tagger's decoded spans as candidates: the best span of a field; all of authors as one list of names."""
    out: dict[str, list[vote.Cand]] = {}
    for f, ss in (spans or {}).items():
        if not ss:
            continue
        if f == "authors":
            out[f] = [vote.Cand("tagger", [s["value"] for s in ss], min(s["start"] for s in ss),
                                max(s["end"] for s in ss), sum(s["score"] for s in ss) / len(ss))]
        else:
            s = ss[0]
            out[f] = [vote.Cand("tagger", s["value"], s["start"], s["end"], s["score"])]
    return out


def table_cands(sp: split.Split, kind_fields: list[dict]) -> dict[str, list]:
    """A number or money field's first cell whose row label and column name hold every word of the field's name."""
    out: dict[str, list[vote.Cand]] = {}
    for f in kind_fields:
        if f.get("type") not in ("number", "money"):
            continue
        need = [w for w in words(f["name"].replace("_", " ")) if w not in STOP_WORDS]
        if not need:
            continue
        for t in sp.tables:
            hit = next((c for c in t.cells if c.value is not None
                        and all(w in set(words(f"{c.row_label} {c.column}")) for w in need)), None)
            if hit is not None:
                out[f["name"]] = [vote.Cand("table", hit.text, hit.start, hit.end)]
                break
    return out


def _source_kind(source: str) -> str:
    return source.split(":", 1)[0]


def process(key: str, text: str, page_ends: list[int] | None, rel: Release, *, kind_pred: tuple,
            tag_spans: dict | None = None, tag_kind: str | None = None, crawl_date: str | None = None,
            extractor: str | None = None, truncated: bool | None = None, keep_votes: bool = False,
            extra: dict[str, list] | None = None) -> dict:
    """One document's rows for the lake, the chances the router reads, and (with keep_votes) every candidate.
    `extra` adds candidates from another source (the text reader's checked values, for a routed document), to be
    voted with a release fitted with that source."""
    sp = split.split_document(text, page_ends)
    sp.check()
    k1, p1, k2, _ = kind_pred
    kfields = rel.kind_fields.get(k1 or "", [])
    cands: dict[str, list[vote.Cand]] = {}

    def add(more: dict) -> None:
        for f, cs in more.items():
            cands.setdefault(f, []).extend(cs)

    add(program_cands(rel, k1, text))
    core = set(CORE_FIELDS)
    if k2 and k2 != k1 and p1 < SECOND_BELOW:
        add(program_cands(rel, k2, text, only=core))
    if tag_kind and tag_kind not in (k1, k2):
        add(program_cands(rel, tag_kind, text, only=core))
    add(tagger_cands(tag_spans))
    add(table_cands(sp, kfields))
    add(extra or {})

    rows, chances, votes = [], {}, {}
    by_name = {f["name"]: f for f in kfields}
    for f in [*CORE_FIELDS, *by_name]:
        kf = by_name.get(f)
        if kf is None and f not in core:
            continue
        v = vote.vote(k1 or "*", f, cands.get(f, []), rel.record, kf["type"] if kf else None)
        if keep_votes:
            votes[f] = [vars(c) for c in cands.get(f, [])]
        if v is None:  # no source gave a value: not stated where the release trusts this field's absence (D25)
            status = "not_stated" if kf is None and rel.absent_ok.get(f) else "not_found"
            rows.append(lake.field_row(key, f, status, kind_field=kf is not None))
            continue
        ck = KIND_FIELDS if kf else f
        p = threshold.prob(rel.calib[ck], threshold.features(v, p1, cands.get(f, []), f)) if ck in rel.calib else None
        t = rel.thresholds.get(ck)
        g = guards.guard(text, f, v["value"], v["start"], v["end"], crawl_date=crawl_date, kind_field=kf,
                         source=_source_kind(v["source"]))
        if g.status != "kept":
            status, reason = "unresolved", g.reason
        elif p is None or t is None:
            status, reason = "unresolved", "no threshold for this field"
        elif p < t:
            status, reason = "unresolved", "below the threshold"
        else:
            status, reason = "accepted", ""
        chances[f] = p
        src = _source_kind(v["source"])
        rows.append(lake.field_row(
            key, f, status, value=g.value, start=v["start"], end=v["end"], where=g.where, source=v["source"],
            vote=v, prob=p, threshold=t, reason=reason, masked=g.masked, kind_field=kf is not None,
            program_version=rel.version if src == "program" else None,
            model_version=rel.tagger if src == "tagger" else None))
    doc = lake.document_row(key, len(text), len(sp.pages), rows, extractor=extractor, truncated=truncated,
                            kind=k1, kind_p=p1, kind2=k2, kind2_p=kind_pred[3], schema_version=rel.schema_version,
                            pipeline_version=rel.version)
    out = {"documents": [doc], "fields": rows, **lake.split_rows(key, sp), "chances": chances}
    if keep_votes:
        out["votes"] = {"key": key, "kind": k1, "candidates": json.loads(json.dumps(votes, default=str))}
    return out
