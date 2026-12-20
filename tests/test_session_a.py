"""tests/test_session_a.py: session A's data steps end to end, on a miniature dataset behind a fake host."""

import importlib.util
import io
import json
import re

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from refinery import config, data, docs

ROOT = config.ROOT
SIZES = [6, 5, 4]  # full row groups per fake file; each file also ends in a partial group of 417 rows


def fake_file(f: int, full: int) -> bytes:
    rows = []
    for g in range(full + 1):
        for i in range(1000 if g < full else 417):
            n = len(rows)
            url = ["https://arxiv.org/pdf/2401.%05d" % n, "https://www.govinfo.gov/content/pkg/X%d/pdf/x.pdf" % n,
                   "https://files.eric.ed.gov/fulltext/ED%d.pdf" % n, "https://example.org/%d.pdf" % n][n % 4]
            text = f"file {f} group {g} row {i} " + ("doi 10.1234/abc%d " % n if n % 7 == 0 else "") + "words " * 30
            rows.append({"text": text, "id": f"<urn:{f}:{n}>", "url": url, "page_ends": [len(text)],
                         "extractor": "docling" if g % 2 else "rolmOCR", "is_truncated": n % 5 == 0})
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buf, row_group_size=1000, compression="snappy")
    return buf.getvalue()


class Host:
    def __init__(self, blobs):
        self.blobs, self.resolves = blobs, 0

    def __call__(self, req: httpx.Request) -> httpx.Response:
        if req.url.host == "huggingface.co":
            self.resolves += 1
            path = req.url.path.split(f"/resolve/{config.REVISION}/", 1)[1]
            return httpx.Response(302, headers={"location": f"https://cdn.example/{path}?Expires=99999999999",
                                                "ratelimit": '"resolvers";r=2990;t=100',
                                                "x-repo-commit": config.REVISION})
        a, b = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", req.headers["range"]).groups())
        return httpx.Response(206, content=self.blobs[req.url.path.lstrip("/")][a:b + 1])


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("PR_ON_VM", "1")  # the test plays the VM; the data is tiny
    for name, v in dict(EXAM_RANDOM=50, GOLD_RANDOM=10, QUESTIONS=20, SPARE=30, NEW_DOCS=40, NEW_GOLD=5,
                        DEV_SHARDS=1, DEVELOPMENT=30, EMBED_POOL=60, KIND_TESTS=20, TRAINING=100,
                        REGISTRY_TOTAL=15).items():
        monkeypatch.setattr(docs, name, v)
    monkeypatch.setattr(docs, "REGISTRY_CAPS", (("arxiv", 4), ("govinfo", 3), ("eric", 2)))
    blobs = {f"data/eng_Latn/train/{f:03d}_00000.parquet": fake_file(f, n) for f, n in enumerate(SIZES)}
    tree = [{"path": p, "size": len(b)} for p, b in sorted(blobs.items())]
    host = Host(blobs)
    reader = data.HubReader(transport=httpx.MockTransport(host))
    spec = importlib.util.spec_from_file_location("session_a", ROOT / "vm" / "session_a.py")
    sa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sa)
    return sa, tmp_path, tree, reader, host


def test_session_a_data_steps_end_to_end(setup):
    sa, runs, tree, reader, host = setup
    total = sum(n * 1000 + 417 for n in SIZES)
    rep = sa.step_index(runs, tree, reader, threads=3, expected_rows=total)
    assert rep["rows"] == total and rep["full"] == sum(SIZES) and host.resolves == 3
    m = sa.step_draw(runs, excluded=set(), sizes=dict(ten_m=12, exam=3, trial=3, building=4, outside=2))
    assert m["counts"] == {"ten_m": 12, "exam": 3, "trial": 3, "building": 4, "outside": 2, "production_only": 2}
    rep = sa.step_read(runs, tree, reader, threads=3)
    assert rep["read_now"] == 9 and host.resolves == 3, "one counted request per file, however many shards"
    assert sa.step_read(runs, tree, reader, threads=3)["read_now"] == 0, "a second run reads nothing again"
    counts = sa.step_docs(runs)
    assert (counts["exam_random"], counts["new_docs"], counts["training"]) == (50, 40, 100)
    lists = json.loads((runs / "pools" / "docs.json").read_text("utf-8"))
    assert set(lists["registry"].values()) <= {"arxiv", "govinfo", "eric", "crossref"} and len(lists["registry"]) == 15
    b = pq.read_table(runs / "home" / "building.parquet")
    assert b.num_rows == 30 + 60 + 20 + 100 and set(b["pool"].to_pylist()) == {"development", "embed_pool",
                                                                              "kind_tests", "training"}
    # plant a copy of an exam document among the training documents: the check must catch and remove it
    exam_key = lists["exam_random"][0]
    shard, row = exam_key.split(":")
    exam_text = pq.read_table(sa.shard_path(runs, shard), columns=["text"])["text"][int(row)].as_py()
    texts = b["text"].to_pylist()
    victim = b["key"].to_pylist().index(lists["training"][0])
    texts[victim] = exam_text
    pq.write_table(b.set_column(b.column_names.index("text"), "text", pa.array(texts)), runs / "home" / "building.parquet")
    rep = sa.step_neardup(runs)
    assert rep["flagged"] >= 1 and rep["by_how"]["exact"] >= 1
    after = pq.read_table(runs / "home" / "building.parquet")
    assert lists["training"][0] not in after["key"].to_pylist()
    draw = json.loads((runs / "pools" / "draw.json").read_text("utf-8"))
    assert set(draw["code_sha256"]) == {"refinery/pools.py", "refinery/docs.py", "refinery/neardup.py",
                                        "refinery/config.py"}


def test_off_the_vm_the_big_steps_refuse(setup, monkeypatch):
    sa, runs, tree, reader, _ = setup
    monkeypatch.delenv("PR_ON_VM")
    with pytest.raises(config.TooBigForThisPC):
        sa.step_index(runs, tree * 3, reader, threads=1)  # 9 footers is past this PC's share
