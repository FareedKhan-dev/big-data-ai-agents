"""refinery/crawl.py: a document's original PDF, from the public crawl, by the location its row records.

Every FinePDFs row carries the crawl file (`file_path`) and the byte offset of its WARC record (`offset`). One
ranged read of FETCH_BYTES from that offset holds the record: a gzip member with the WARC headers, the HTTP
headers and the PDF body (the crawl stored at most 1 MB of a PDF, so a cut-off file stays cut off). Only the
first gzip member is decompressed, so the next record's bytes are ignored. The earlier test fetched 6 of 6.

Polite use (the crawl's FAQ): one request at a time, a pause between requests, and back-off on 503.
"""

from __future__ import annotations

import time
import zlib

import httpx

from . import config

CRAWL = "https://data.commoncrawl.org/"
FETCH_BYTES = 1_300_000
PAUSE_S = 1.0


class NoPdf(RuntimeError):
    """The record holds no PDF body."""


def pdf_from_warc(blob: bytes) -> tuple[bytes, bool]:
    """(the PDF bytes, whether the record ended inside the bytes read) from one gzip-compressed WARC record."""
    d = zlib.decompressobj(31)  # 16 + 15: a gzip wrapper
    raw = d.decompress(blob)
    i = raw.find(b"%PDF")
    if i < 0:
        raise NoPdf("no %PDF in the record")
    return raw[i:], d.eof


def fetch_pdf(file_path: str, offset: int, client: httpx.Client | None = None, tries: int = 4) -> tuple[bytes, bool]:
    """One original PDF from the crawl; waits PAUSE_S after the request, longer after a refusal."""
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": config.USER_AGENT}, timeout=120)
    try:
        for attempt in range(tries):
            r = client.get(CRAWL + file_path, headers={"Range": f"bytes={offset}-{offset + FETCH_BYTES - 1}"})
            time.sleep(PAUSE_S)
            if r.status_code == 206:
                return pdf_from_warc(r.content)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(120.0, 10.0 * 2 ** attempt))
                continue
            raise NoPdf(f"the crawl answered HTTP {r.status_code}")
        raise NoPdf("the crawl kept refusing")
    finally:
        if own:
            client.close()
