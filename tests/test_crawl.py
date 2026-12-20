"""tests/test_crawl.py: the original PDF from a WARC record, with a fake crawl (no network)."""

import gzip

import httpx
import pytest

from refinery import crawl


def record(pdf: bytes) -> bytes:
    body = (b"WARC/1.0\r\nWARC-Type: response\r\n\r\nHTTP/1.1 200 OK\r\nContent-Type: application/pdf\r\n\r\n" + pdf)
    return gzip.compress(body)


def test_the_first_record_only_is_read_and_its_pdf_returned():
    pdf = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n%%EOF\n"
    blob = record(pdf) + record(b"%PDF-1.4 the next document") + b"\x00" * 50
    got, ended = crawl.pdf_from_warc(blob)
    assert got == pdf and ended


def test_a_record_cut_by_the_read_is_reported_as_unfinished():
    blob = record(b"%PDF-1.7 " + b"x" * 200_000)
    got, ended = crawl.pdf_from_warc(blob[: len(blob) // 2])
    assert got.startswith(b"%PDF-1.7") and not ended


def test_fetch_reads_one_range_and_backs_off_on_refusals(monkeypatch):
    monkeypatch.setattr(crawl, "PAUSE_S", 0.0)
    monkeypatch.setattr(crawl.time, "sleep", lambda s: None)
    blob = record(b"%PDF-1.5 hello")
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.headers["range"])
        return httpx.Response(503) if len(seen) == 1 else httpx.Response(206, content=blob)

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        got, ended = crawl.fetch_pdf("crawl-data/x.warc.gz", 1000, client=c)
    assert got == b"%PDF-1.5 hello" and ended
    assert seen == [f"bytes=1000-{1000 + crawl.FETCH_BYTES - 1}"] * 2


def test_a_record_without_a_pdf_is_refused():
    with pytest.raises(crawl.NoPdf):
        crawl.pdf_from_warc(record(b"<html>not a pdf</html>"))
