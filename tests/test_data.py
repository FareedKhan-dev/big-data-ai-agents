"""tests/test_data.py: the FinePDFs reader against a fake host that counts resolver calls and signs links."""

import io
import re

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from refinery import data

PATH = "data/eng_Latn/train/000_00000.parquet"


def make_file(groups=5, rows=10) -> bytes:
    """A small parquet file with the dataset's shape: row groups of a fixed size."""
    n = groups * rows
    table = pa.table({
        "text": [f"document {i} " + "x" * (i % 7) for i in range(n)],
        "id": [f"<urn:uuid:{i:04d}>" for i in range(n)],
        "page_ends": [[5, 9 + i] for i in range(n)],
    })
    buf = io.BytesIO()
    pq.write_table(table, buf, row_group_size=rows, compression="snappy")
    return buf.getvalue()


class FakeHost:
    """resolve -> 302 to a signed link that expires; ranged GETs on the link -> 206. It counts what it is asked."""

    def __init__(self, blob: bytes, clock):
        self.blob, self.clock = blob, clock
        self.resolves, self.ranges = 0, 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "huggingface.co":
            assert "/resolve/" in request.url.path
            self.resolves += 1
            exp = int(self.clock() + 3600)
            return httpx.Response(302, headers={
                "location": f"https://cdn.example/f?Expires={exp}&Signature=s{self.resolves}",
                "ratelimit": f'"resolvers";r={3000 - self.resolves};t=120',
                "x-repo-commit": "abc"})
        assert request.url.host == "cdn.example"
        if float(request.url.params["Expires"]) <= self.clock():
            return httpx.Response(403)
        a, b = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", request.headers["range"]).groups())
        self.ranges += 1
        return httpx.Response(206, content=self.blob[a:b + 1])


@pytest.fixture()
def host():
    t = [1_000_000.0]
    blob = make_file()
    fake = FakeHost(blob, lambda: t[0])

    def sleep(s):
        t[0] += s

    reader = data.HubReader(transport=httpx.MockTransport(fake), clock=lambda: t[0], sleep=sleep)
    return fake, reader, blob, t


def test_every_row_group_of_a_file_costs_one_counted_request(host):
    fake, reader, blob, _ = host
    meta, _ = reader.footer(PATH, len(blob))
    assert meta.num_row_groups == 5 and meta.num_rows == 50
    got = [reader.row_group(PATH, len(blob), meta, i) for i in range(meta.num_row_groups)]
    assert fake.resolves == 1 and reader.counted == 1
    assert fake.ranges == 1 + 5, "one read for the footer, then one per row group"
    whole = pq.read_table(io.BytesIO(blob))
    assert pa.concat_tables(got).equals(whole)
    assert reader.commit == "abc"


def test_a_link_is_asked_for_again_only_near_its_hour(host):
    fake, reader, blob, t = host
    meta, _ = reader.footer(PATH, len(blob))
    t[0] += 3600 - 400  # still more than five minutes left: the same link
    reader.row_group(PATH, len(blob), meta, 0)
    assert fake.resolves == 1
    t[0] += 200  # under five minutes left: a fresh link before reading
    reader.row_group(PATH, len(blob), meta, 1)
    assert fake.resolves == 2


def test_a_refused_link_is_replaced_once(host):
    fake, reader, blob, t = host
    reader.link(PATH)
    reader.links[PATH].expires = t[0] + 10_000  # the reader believes the link is fine; the host refuses it
    t[0] += 3700
    assert reader.read(PATH, 0, 4) == b"PAR1"
    assert fake.resolves == 2


def test_the_governor_waits_for_the_next_window():
    t, waits = [0.0], []

    def sleep(s):
        waits.append(s)
        t[0] += s

    g = data.Governor(clock=lambda: t[0], sleep=sleep, stop_at=3, limit=5, window_s=300)
    for _ in range(3):
        g.before()
        t[0] += 1
    assert waits == []
    g.before()  # the fourth call in the window waits until the window ends
    assert waits and waits[0] == pytest.approx(300 - 3)
    g.after('"resolvers";r=2;t=50')  # the host says only 2 are left of 5, so 3 were used
    t[0] += 1
    g.before()
    assert len(waits) == 2 and waits[1] == pytest.approx(49)


def test_row_group_spans_tile_the_data_and_ids_are_stable():
    blob = make_file()
    meta = pq.read_metadata(io.BytesIO(blob))
    spans = [data.row_group_span(meta, i) for i in range(meta.num_row_groups)]
    assert all(rows == 10 for _, _, rows in spans)
    assert all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1)), "the ranges never overlap"
    assert data.shard_id(PATH, 7) == "000_00000/0007"


def test_link_expiry_reads_both_signing_styles():
    assert data.link_expiry("https://x/f?Expires=1797445858&Signature=a") == 1797445858
    t = data.link_expiry("https://x/f?X-Amz-Date=20261216T120000Z&X-Amz-Expires=3600")
    assert t == pytest.approx(1797422400 + 3600)
