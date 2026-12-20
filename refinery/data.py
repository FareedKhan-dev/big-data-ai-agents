"""refinery/data.py: FinePDFs read by row group, with one counted request per file an hour.

The dataset's files sit on the host's content network. Asking for a file at the pinned commit (`resolve`) is
the only request the host counts against its limit (3,000 per 5 minutes); it answers with a signed link that
lasts one hour, and every ranged read on that link is free. So the reader asks once per file per hour, keeps
the link, and reads each row group (exactly 1,000 rows, one shard) as one contiguous byte range.

A signed link carries the requester's address, so each machine resolves its own links, and a link is never
logged or printed. The governor reads the host's own RateLimit header and waits for the next window rather
than pass config.RESOLVER_STOP_AT counted requests in one window.
"""

from __future__ import annotations

import collections
import hashlib
import io
import json
import re
import threading
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from . import config

RATE_RE = re.compile(r'"?(\w+)"?\s*;\s*r\s*=\s*(\d+)\s*;\s*t\s*=\s*(\d+)')
REDIRECTS = (301, 302, 303, 307, 308)


class HostRefused(RuntimeError):
    """The host answered in a way the reader cannot continue from."""


def resolve_url(path: str, revision: str = config.REVISION) -> str:
    return f"{config.HUB}/datasets/{config.DATASET}/resolve/{revision}/{path}"


def link_expiry(url: str) -> float | None:
    """The epoch second a signed link stops working, from its own query string."""
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    if "Expires" in q:
        return float(q["Expires"][0])
    if "X-Amz-Date" in q and "X-Amz-Expires" in q:
        t0 = datetime.strptime(q["X-Amz-Date"][0], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp()
        return t0 + float(q["X-Amz-Expires"][0])
    return None


class Governor:
    """Counts the link requests and stops short of the host's limit."""

    def __init__(self, clock=time.time, sleep=time.sleep, stop_at: int = config.RESOLVER_STOP_AT,
                 limit: int = config.RESOLVER_LIMIT, window_s: float = config.RESOLVER_WINDOW_S):
        self.clock, self.sleep = clock, sleep
        self.stop_at, self.limit, self.window_s = stop_at, limit, window_s
        self.times: collections.deque[float] = collections.deque()
        self.host_remaining: int | None = None
        self.host_reset_at: float | None = None
        self.waited_s = 0.0
        self.lock = threading.Lock()

    def used(self, now: float) -> int:
        while self.times and now - self.times[0] >= self.window_s:
            self.times.popleft()
        host = 0
        if self.host_remaining is not None and self.host_reset_at is not None and now < self.host_reset_at:
            host = self.limit - self.host_remaining
        return max(len(self.times), host)

    def before(self) -> None:
        """Runs before each counted request, and waits when the window is
        used up."""
        with self.lock:
            now = self.clock()
            if self.used(now) >= self.stop_at:
                # The host's own reset time wins when it gave one
                if (self.host_reset_at is not None
                        and now < self.host_reset_at):
                    wait = self.host_reset_at - now
                else:
                    wait = (self.window_s - (now - self.times[0])
                            if self.times else self.window_s)
                wait = max(1.0, wait)
                self.sleep(wait)
                self.waited_s += wait
                self.host_remaining = self.host_reset_at = None
                now = self.clock()
                self.used(now)
            self.times.append(now)

    def after(self, header: str | None) -> None:
        """Read the host's own count: `"resolvers";r=<left>;t=<seconds to the next window>`."""
        m = RATE_RE.search(header or "")
        if m:
            with self.lock:
                self.host_remaining, self.host_reset_at = int(m.group(2)), self.clock() + int(m.group(3))


@dataclass
class Link:
    url: str
    expires: float


class HubReader:
    """Signed links per file, ranged reads on them, footers and whole row groups. Safe to share across threads."""

    def __init__(self, transport: httpx.BaseTransport | None = None, clock=time.time, sleep=time.sleep,
                 governor: Governor | None = None, revision: str = config.REVISION):
        self.http = httpx.Client(transport=transport, follow_redirects=False,
                                 headers={"User-Agent": config.USER_AGENT},
                                 timeout=httpx.Timeout(connect=30, read=180, write=60, pool=600),
                                 limits=httpx.Limits(max_connections=64, max_keepalive_connections=32))
        self.clock, self.sleep, self.revision = clock, sleep, revision
        self.governor = governor or Governor(clock=clock, sleep=sleep)
        self.links: dict[str, Link] = {}
        self._locks: dict[str, threading.Lock] = collections.defaultdict(threading.Lock)
        self._count_lock = threading.Lock()
        self.counted = 0  # resolver calls: the only requests the host counts
        self.ranged = 0
        self.bytes = 0
        self.commit = None  # the commit the host said it served

    # ---- links
    def link(self, path: str) -> str:
        with self._locks[path]:  # one resolve per file, however many threads want it
            lk = self.links.get(path)
            if lk and lk.expires - self.clock() > config.LINK_MARGIN_S:
                return lk.url
            for attempt in range(6):
                self.governor.before()
                r = self.http.get(resolve_url(path, self.revision))
                with self._count_lock:
                    self.counted += 1
                self.governor.after(r.headers.get("ratelimit"))
                if r.status_code in REDIRECTS and r.headers.get("location"):
                    url = urllib.parse.urljoin(str(r.url), r.headers["location"])
                    self.commit = r.headers.get("x-repo-commit", self.commit)
                    self.links[path] = Link(url, link_expiry(url) or self.clock() + config.SIGNED_LINK_S)
                    return url
                if r.status_code == 429 or r.status_code >= 500:
                    self.sleep(min(120.0, 5.0 * 2 ** attempt))
                    continue
                raise HostRefused(f"resolve of {path.rsplit('/', 1)[-1]} answered HTTP {r.status_code}")
            raise HostRefused(f"resolve of {path.rsplit('/', 1)[-1]} kept failing")

    def forget(self, path: str) -> None:
        with self._locks[path]:
            self.links.pop(path, None)

    # ---- ranged reads
    def read(self, path: str, start: int, end: int) -> bytes:
        """Bytes [start, end) of one file, as one ranged read on its signed link."""
        want = end - start
        for attempt in range(6):
            url = self.link(path)
            try:
                r = self.http.get(url, headers={"Range": f"bytes={start}-{end - 1}"})
            except httpx.HTTPError:
                self.sleep(min(60.0, 2.0 * 2 ** attempt))
                continue
            if r.status_code == 206 and len(r.content) == want:
                with self._count_lock:
                    self.ranged += 1
                    self.bytes += want
                return r.content
            if r.status_code in (401, 403, 410):  # an expired or refused link: ask for a new one
                self.forget(path)
                continue
            if r.status_code in (429, 500, 502, 503, 504) or r.status_code == 206:
                self.sleep(min(60.0, 2.0 * 2 ** attempt))
                continue
            raise HostRefused(f"ranged read answered HTTP {r.status_code}")
        raise HostRefused(f"ranged read of {path.rsplit('/', 1)[-1]} [{start}, {end}) kept failing")

    def footer(self, path: str, size: int, first: int = 2 << 20) -> tuple[pq.FileMetaData, bytes]:
        """A file's parquet footer: one read of its last 2 MB (the largest footer seen is 1.8 MB), and a second
        read only when the footer is longer than that."""
        tail = self.read(path, max(0, size - first), size)
        if tail[-4:] != b"PAR1":
            raise HostRefused(f"{path.rsplit('/', 1)[-1]} does not end in a parquet footer")
        flen = int.from_bytes(tail[-8:-4], "little")
        if flen + 8 > len(tail):
            tail = self.read(path, size - flen - 8, size)
        raw = tail[-(flen + 8):]
        return pq.read_metadata(pa.BufferReader(raw)), raw

    def row_group(self, path: str, size: int, meta: pq.FileMetaData, i: int,
                  columns: list[str] | None = None) -> pa.Table:
        """One row group (one shard) as a table, from one ranged read of its bytes."""
        start, end, _ = row_group_span(meta, i)
        return decode_row_group(meta, size, i, start, self.read(path, start, end), columns)


def row_group_span(meta: pq.FileMetaData, i: int) -> tuple[int, int, int]:
    """(first byte, end byte, rows) of row group i, one unbroken range."""
    rg = meta.row_group(i)
    start = None
    end = 0
    for c in range(rg.num_columns):
        col = rg.column(c)
        # A column starts at its dictionary page when it has one
        s = (col.dictionary_page_offset if col.has_dictionary_page
             else col.data_page_offset)
        start = s if start is None else min(start, s)
        end = max(end, s + col.total_compressed_size)
    return start, end, rg.num_rows


class _Sparse(io.RawIOBase):
    """A file of `size` bytes of which only some ranges are held; reading anywhere else is an error."""

    def __init__(self, size: int, segments: dict[int, bytes]):
        self.size, self.pos, self.segments = size, 0, sorted(segments.items())

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        for s, data in self.segments:
            if s <= self.pos < s + len(data):
                k = min(n, s + len(data) - self.pos)
                b[:k] = data[self.pos - s:self.pos - s + k]
                self.pos += k
                return k
        raise OSError(f"byte {self.pos} was not fetched")


def decode_row_group(meta: pq.FileMetaData, size: int, i: int, start: int, data: bytes,
                     columns: list[str] | None = None) -> pa.Table:
    f = _Sparse(size, {0: b"PAR1", start: data})
    return pq.ParquetFile(f, metadata=meta).read_row_group(i, columns=columns)


def file_stem(path: str) -> str:
    return path.rsplit("/", 1)[-1].removesuffix(".parquet")


def shard_id(path: str, i: int) -> str:
    """A shard is one row group: `<file stem>/<row group>`, for example 000_00000/0123."""
    return f"{file_stem(path)}/{i:04d}"


def load_tree() -> list[dict]:
    """The 579 files at the pinned commit, in path order, as fetched by scripts/fetch_tree.py."""
    return json.loads(config.TREE_FILE.read_text(encoding="utf-8"))["files"]


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
