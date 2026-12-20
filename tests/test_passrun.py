"""tests/test_passrun.py: session C's single pass (refinery/passrun.py) on two small files from a fake host that counts
resolves and signs links, with the workers in a thread pool. The tier, the full shards, the resume, an expired link
and a row group that fails twice."""

import io
import json
import re
from concurrent.futures import ThreadPoolExecutor

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from refinery import data, docs, passplan, passrun, programs

PATHS = ["data/eng_Latn/train/000_00000.parquet", "data/eng_Latn/train/000_00001.parquet"]
GROUPS, ROWS = 3, 4


def make_file(f: int) -> bytes:
    n = GROUPS * ROWS
    t = pa.table({
        "text": [f"NOTICE {f}-{i}\nIssued March {i + 1}, 2021\nbody " + "x" * i for i in range(n)],
        "page_ends": [[20, 40] for _ in range(n)],
        "date": ["2024-01-01"] * n,
        "extractor": ["docling"] * n,
        "is_truncated": [False] * n,
        "ocr_quality_scores": [[3.0]] * n,
        "file_path": ["s3://crawl/x"] * n,
        "offset": [7] * n,
        "url": [f"https://www.example.gov/{f}/{i}.pdf" for i in range(n)],  # decoded only for kept rows (D47)
        "token_count": [100 + i for i in range(n)],
    })
    buf = io.BytesIO()
    pq.write_table(t, buf, row_group_size=ROWS, compression="snappy")
    return buf.getvalue()


class Host:
    """resolve -> a signed link naming the file; ranged GETs -> 206. `refuse_once` range starts answer 403 once;
    `broken` ranges answer 500 always."""

    def __init__(self, clock):
        self.blobs = {p: make_file(i) for i, p in enumerate(PATHS)}
        self.clock, self.resolves, self.ranges = clock, 0, 0
        self.refuse_once: set[int] = set()  # range starts refused once
        self.broken: set[tuple[int, int]] = set()  # (file, range start)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "huggingface.co":
            self.resolves += 1
            f = next(i for i, p in enumerate(PATHS) if request.url.path.endswith(p))
            return httpx.Response(302, headers={
                "location": f"https://cdn.example/f{f}?Expires={int(self.clock() + 3600)}&Signature=s{self.resolves}",
                "ratelimit": f'"resolvers";r={3000 - self.resolves};t=120'})
        f = int(request.url.path.lstrip("/f"))
        a, b = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", request.headers["range"]).groups())
        if a in self.refuse_once:
            self.refuse_once.discard(a)
            return httpx.Response(403)
        if (f, a) in self.broken:
            return httpx.Response(500)
        self.ranges += 1
        return httpx.Response(206, content=self.blobs[PATHS[f]][a:b + 1])


def program_for_kind():
    p = programs.Program(kind="notice", patterns={"d": r"Issued ([A-Z][a-z]+ \d+, \d{4})"}, fields={"date": ["d"]},
                         chooser="def choose(field, cands):\n    return {'cand': 0, 'value': parse_date(cands[0]['value'])}")
    cp = programs.Compiled(p)
    return lambda kind: cp if kind == "notice" else None


def classify(heads):
    return [("notice", 0.9, "other", 0.1) for _ in heads]


def index_rows(host: Host) -> list[dict]:
    rows = []
    for f, p in enumerate(PATHS):
        meta = pq.read_metadata(pa.BufferReader(host.blobs[p]))
        for rg in range(meta.num_row_groups):
            rows.append({"file": f, "path": p, "row_group": rg, "shard": data.shard_id(p, rg),
                         "rows": meta.row_group(rg).num_rows})
    return rows


@pytest.fixture()
def world(tmp_path):
    t = [1_000_000.0]
    host = Host(lambda: t[0])

    def sleep(s):
        t[0] += s

    transport = httpx.MockTransport(host)
    reader = data.HubReader(transport=transport, clock=lambda: t[0], sleep=sleep)
    passrun.set_worker(passrun.Worker(tmp_path, classify, program_for_kind(), transport=transport, sleep=sleep))
    idx = index_rows(host)
    full = {idx[1]["shard"], idx[GROUPS + 2]["shard"]}
    exam = {idx[1]["shard"]}
    plans = passplan.plan(idx, full, exam)
    sizes = {p: len(b) for p, b in host.blobs.items()}
    return host, reader, plans, sizes, full, exam


def run_pass(world, root, **kw):
    host, reader, plans, sizes, full, exam = world
    got = []
    with ThreadPoolExecutor(4) as pool:
        ps = passrun.Pass(plans, reader, sizes, root, pool, lambda s, rows, ex: got.append((s, rows, ex)),
                          files_open=2, in_flight=4, **kw)
        rep = ps.run()
    return ps, rep, got


def test_the_pass_writes_every_file_tier_and_sends_the_full_shards_back(world, tmp_path):
    host, reader, plans, sizes, full, exam = world
    ps, rep, got = run_pass(world, tmp_path)
    assert host.resolves == 2, "one counted request per file"
    for f in range(2):
        t = pq.read_table(ps.tier_path(f))
        assert t.num_rows == GROUPS * ROWS and t.schema == passrun.TIER_SCHEMA
        first = t.to_pylist()[0]
        assert first["key"] == docs.doc_key(data.shard_id(PATHS[f], 0), 0) and first["kind"] == "notice"
        assert first["date"] == "2021-03-01"
        text = host.blobs and pq.read_table(pa.BufferReader(host.blobs[PATHS[f]])).column("text")[0].as_py()
        assert text[first["date_start"]:first["date_end"]] == "March 1, 2021"
    assert sorted(s for s, _, _ in got) == sorted(full)
    assert {s: ex for s, _, ex in got} == {s: s in exam for s in full}
    rows = next(r for s, r, _ in got if s in exam)
    assert len(rows) == ROWS and rows[0]["key"] == docs.doc_key(sorted(exam)[0], 0) and "text" in rows[0]
    assert rep["final"] and rep["row_groups"] == 2 * GROUPS and rep["documents"] == 2 * GROUPS * ROWS
    assert rep["full_shards"] == 2 and not rep["failures"] and rep["counted_requests"] == 2
    # a second run finds everything written: no file opened, no request
    ps2, rep2, got2 = run_pass(world, tmp_path, shard_done=lambda s: True)
    assert rep2["files_to_do"] == 0 and host.resolves == 2 and got2 == []


def test_a_resumed_run_reads_only_the_full_shards_still_missing(world, tmp_path):
    host, reader, plans, sizes, full, exam = world
    run_pass(world, tmp_path)
    ranges = host.ranges
    missing = sorted(full)[0]
    ps, rep, got = run_pass(world, tmp_path, shard_done=lambda s: s != missing)
    assert [s for s, _, _ in got] == [missing] and host.ranges == ranges + 1, "the footer is on disk: one read"


def test_an_expired_link_is_asked_for_again(world, tmp_path):
    host, reader, plans, sizes, full, exam = world
    meta = pq.read_metadata(pa.BufferReader(host.blobs[PATHS[0]]))
    host.refuse_once.add(data.row_group_span(meta, 1)[0])  # a worker's read of row group 1 is refused once
    ps, rep, got = run_pass(world, tmp_path)
    assert rep["expired"] >= 1 and host.resolves == 3 and not rep["failures"]
    assert pq.read_table(ps.tier_path(0)).num_rows == GROUPS * ROWS


def test_a_row_group_that_fails_twice_is_recorded_and_its_file_still_completes(world, tmp_path):
    host, reader, plans, sizes, full, exam = world
    meta = pq.read_metadata(pa.BufferReader(host.blobs[PATHS[0]]))
    start, _, _ = data.row_group_span(meta, 2)
    host.broken.add((0, start))
    ps, rep, got = run_pass(world, tmp_path)
    assert rep["failed"] == 1 and rep["retried"] == 1
    assert rep["failures"][0]["shard"] == data.shard_id(PATHS[0], 2) and "HTTP 500" in rep["failures"][0]["error"]
    assert "cdn.example" not in json.dumps(rep), "an error never carries a signed link"
    assert pq.read_table(ps.tier_path(0)).num_rows == (GROUPS - 1) * ROWS
    assert (tmp_path / "failures.jsonl").exists()


def test_a_worker_error_loses_its_links():
    msg = passrun.scrub("ConnectError: https://cdn.example/f0?Expires=1&Signature=abc failed")
    assert "cdn.example" not in msg and "<link>" in msg
    t = passrun.Task(0, "p", 1, 0, "s", 0, 1, "https://cdn.example/secret", True, False, False)
    assert "secret" not in repr(t)


def test_the_exam_files_come_first_and_the_rest_in_a_seeded_order():
    """D43: a pass cut by its deadline holds every exam file and an even share of the others."""
    from types import SimpleNamespace

    items = [passplan.Todo(SimpleNamespace(file=f), True, []) for f in range(20)]
    a = passplan.order(items, {3, 11, 17}, seed=0)
    b = passplan.order(items, {3, 11, 17}, seed=0)
    assert [t.file.file for t in a] == [t.file.file for t in b], "seeded: the same order every run"
    assert {t.file.file for t in a[:3]} == {3, 11, 17} and len(a) == 20
    assert [t.file.file for t in a[3:]] != sorted(t.file.file for t in a[3:]), "the rest is not in file order"


def test_from_the_stop_time_no_new_file_is_opened_and_the_open_ones_finish(world, tmp_path):
    """D43: with the deadline already past at the start, nothing is opened; a later stop lets the open files finish."""
    host, reader, plans, sizes, full, exam = world
    ps, rep, got = run_pass(world, tmp_path, stop_at=0.0)
    assert rep["files_left_at_the_stop"] == 2 and host.resolves == 0 and got == []
    assert not list((tmp_path / "tier").glob("*.parquet"))
    ps, rep, got = run_pass(world, tmp_path / "b", stop_at=1e12, first={1})
    assert host.resolves == 2 and rep["final"] and "files_left_at_the_stop" not in rep


def test_the_exam_documents_rows_are_kept_from_any_shard_d47(world, tmp_path):
    host, reader, plans, sizes, full, exam = world
    tier_only = plans[0].groups[0][1]  # row group 0 of file 0: a tier task, not a full shard
    assert tier_only not in full
    want = {docs.doc_key(tier_only, 0), docs.doc_key(tier_only, 3), docs.doc_key(sorted(exam)[0], 1)}
    passrun._W.keep = {}
    for k in want:
        passrun._W.keep.setdefault(k.rsplit(":", 1)[0], set()).add(k)
    try:
        ps, rep, got = run_pass(world, tmp_path)
    finally:
        passrun._W.keep = {}
    files = sorted((tmp_path / "exam_texts").glob("*.parquet"))
    kept = pa.concat_tables([pq.read_table(p) for p in files], promote_options="default")
    assert len(files) == 2 and sorted(kept.column("key").to_pylist()) == sorted(want)
    assert "text" in kept.column_names and all(kept.column("text").to_pylist())
    assert all(u.startswith("https://www.example.gov/") for u in kept.column("url").to_pylist())
    assert "token_count" in kept.column_names and "id" not in kept.column_names, "only the columns the file has"
    assert rep["kept_documents"] == 3 and len(got) == 2, "the full shards still go to the card"



def test_a_tier_share_reads_a_seeded_part_of_each_file_and_every_full_shard_d56(world, tmp_path):
    """D56: with a share under 1 the tier reads the full shards' row groups and a seeded choice of the others; each
    file's coverage is written beside its tier rows, and the full shards still come back whole."""
    host, reader, plans, sizes, full, exam = world
    asked = []

    def share(seconds, left):
        asked.append((seconds, len(left)))
        return 0.0

    ps, rep, got = run_pass(world, tmp_path, tier_share=share)
    assert asked == [(None, 1), (None, 0)], "asked at each file's opening, with the files not opened yet"
    assert sorted(s for s, _, _ in got) == sorted(full)
    for f in range(2):
        t = pq.read_table(ps.tier_path(f))
        assert t.num_rows == ROWS, "only the full shard's row group"
        cover = json.loads((tmp_path / "tier" / f"{f:03d}.json").read_text("utf-8"))
        assert cover == {"share": 0.0, "groups": 1, "of_groups": GROUPS, "rows": ROWS, "of_rows": GROUPS * ROWS}
    assert rep["tier_groups_left_out"] == 2 * (GROUPS - 1) and rep["tier_rows_left_out"] == 2 * (GROUPS - 1) * ROWS
    # a half share: the same seeded row groups in every run
    p = passrun.Pass(plans, reader, sizes, tmp_path, None, None, seed=0)
    picks = [rg for rg in range(1000) if p.in_share(0, rg, 0.5)]
    assert 430 < len(picks) < 570 and picks == [rg for rg in range(1000) if p.in_share(0, rg, 0.5)]
    assert all(p.in_share(0, rg, 1.0) for rg in range(50))


def test_a_file_with_no_row_group_chosen_gets_an_empty_tier_file_d56(world, tmp_path):
    host, reader, plans, sizes, full, exam = world
    idx = index_rows(host)
    only = {idx[1]["shard"]}  # file 1 has no full shard
    plans2 = passplan.plan(idx, only, set())
    got = []
    with ThreadPoolExecutor(2) as pool:
        ps = passrun.Pass(plans2, reader, sizes, tmp_path, pool, lambda s, rows, ex: got.append(s), files_open=2,
                          in_flight=4, tier_share=0.0)
        rep = ps.run()
    assert rep["final"] and got == [idx[1]["shard"]]
    assert pq.read_table(ps.tier_path(1)).num_rows == 0
    assert json.loads((tmp_path / "tier" / "001.json").read_text("utf-8"))["groups"] == 0


def test_shards_always_read_and_an_exam_prelude_on_a_partial_plan_d60(world, tmp_path):
    """D60: a prelude over a partial plan (some row groups of each file) writes its tier files under its own root and
    leaves the main tier files to the main pass; in the main pass a shard in `always` keeps its tier rows whatever
    the share."""
    import dataclasses

    host, reader, plans, sizes, full, exam = world
    idx = index_rows(host)
    extra = idx[0]["shard"]  # file 0, row group 0: not a full shard
    pre_plans = [dataclasses.replace(fp, groups=[g for g in fp.groups if g[1] in full | {extra}]) for fp in plans]
    got = []
    with ThreadPoolExecutor(2) as pool:
        pre = passrun.Pass(pre_plans, reader, sizes, tmp_path, pool, lambda s, rows, ex: got.append(s), files_open=2,
                           in_flight=4, tier_root=tmp_path / "prelude_tier", partial=True,
                           tier_done=lambda f: (tmp_path / "prelude_tier" / f"{f:03d}.parquet").exists())
        prep = pre.run()
    assert prep["final"] and sorted(got) == sorted(full) and not prep["failures"]
    assert pq.read_table(tmp_path / "prelude_tier" / "000.parquet").num_rows == 2 * ROWS
    assert pq.read_table(tmp_path / "prelude_tier" / "001.parquet").num_rows == ROWS
    assert not (tmp_path / "tier").exists(), "the main tier files are the main pass's"
    ps, rep, got2 = run_pass(world, tmp_path, tier_share=0.0, always={extra})
    assert pq.read_table(ps.tier_path(0)).num_rows == 2 * ROWS, "the full shard's and the always shard's"
    assert pq.read_table(ps.tier_path(1)).num_rows == ROWS


def test_low_memory_with_nothing_in_flight_still_lets_a_few_reads_run_d71(world, tmp_path, monkeypatch):
    """D71: on session C2's VM the D63 guard saw 6 GB free with nothing in flight and waited for good (the memory was
    held by idle processes, so nothing freed it). A few reads now always run, so the pass finishes."""
    monkeypatch.setattr(passrun, "available_gb", lambda: 0.5)
    ps, rep, got = run_pass(world, tmp_path)
    assert rep["final"] and not rep["failures"]
    assert all(ps.tier_path(f).exists() for f in (0, 1))
