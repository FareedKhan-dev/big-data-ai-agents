"""tests/test_pools.py: the shard index from a real footer, and the D7 draw's rules on an index of known shape."""

import collections

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from refinery import config, data, pools


@pytest.fixture(scope="module")
def real_rows():
    raw = (config.FIXTURES / "footer_000_00000.bin").read_bytes()
    meta = pq.read_metadata(pa.BufferReader(raw))
    tree = data.load_tree()
    return pools.index_rows(tree[0]["path"], 0, meta), tree


def test_the_index_of_a_real_file_matches_its_footer(real_rows):
    rows, tree = real_rows
    assert len(rows) == 388 and all(r["rows"] == 1000 for r in rows)
    assert rows[194]["shard"] == "000_00000/0194"
    spans = [(r["start"], r["end"]) for r in rows]
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])) and spans[-1][1] <= tree[0]["size"]
    kinds = collections.Counter("docling" if r["extractor_min"] == r["extractor_max"] == "docling" else
                                "rolmOCR" if r["extractor_min"] == r["extractor_max"] == "rolmOCR" else "mixed"
                                for r in rows)
    assert kinds == {"docling": 285, "rolmOCR": 89, "mixed": 14}  # D2
    assert pools.check_index(rows, tree[:1], expected_rows=388_000)["full"] == 388


def fake_index(sizes):
    """An index with len(sizes) files; file f has sizes[f] full row groups and one partial last group."""
    rows, pos = [], 0
    for f, n in enumerate(sizes):
        for i in range(n + 1):
            rows.append({"shard": f"{f:03d}_00000/{i:04d}", "file": f, "path": f"p{f}", "row_group": i,
                         "rows": 1000 if i < n else 417, "start": pos, "end": pos + 10})
            pos += 10
    return rows


SMALL = dict(ten_m=200, exam=12, trial=40, building=40, outside=10)


def test_the_draw_splits_the_10m_exactly_and_keeps_outside_apart():
    rows = fake_index([5, 50, 120, 300, 525])
    d = pools.draw(rows, excluded={"001_00000/0003"}, seed=7, **SMALL)
    d.check()
    assert (len(d.ten_m), len(d.exam), len(d.trial), len(d.building), len(d.outside)) == (200, 12, 40, 40, 10)
    assert len(d.production_only) == 200 - 12 - 40 - 40
    drawn = set(d.ten_m) | set(d.outside)
    assert "001_00000/0003" not in drawn, "an excluded shard is never drawn"
    assert not any(s.endswith(f"/{n:04d}") and s.startswith(f"{f:03d}") for f, n in enumerate([5, 50, 120, 300, 525])
                   for s in drawn), "a partial last row group is never drawn"


def test_files_get_shards_in_proportion_to_their_size():
    sizes = [5, 50, 120, 300, 525]
    d = pools.draw(fake_index(sizes), excluded=set(), seed=7, **SMALL)
    got = collections.Counter(int(s[:3]) for s in d.ten_m)
    total = sum(sizes)
    for f, n in enumerate(sizes):
        assert abs(got[f] - 200 * n / total) < 1, (f, got[f])


def test_the_same_seed_gives_the_same_draw_and_purposes_do_not_move_each_other():
    rows = fake_index([40, 60, 100])
    a = pools.draw(rows, excluded=set(), seed=3, ten_m=100, exam=10, trial=20, building=20, outside=5)
    b = pools.draw(rows, excluded=set(), seed=3, ten_m=100, exam=10, trial=20, building=20, outside=5)
    assert a.manifest() == b.manifest()
    c = pools.draw(rows, excluded=set(), seed=3, ten_m=100, exam=10, trial=20, building=20, outside=7)
    assert c.ten_m == a.ten_m and c.exam == a.exam, "asking for more outside shards changes nothing else"
    assert pools.draw(rows, excluded=set(), seed=4, ten_m=100, exam=10, trial=20, building=20,
                      outside=5).ten_m != a.ten_m


def test_allocation_rounds_by_largest_remainder():
    assert pools.allocate({0: 1, 1: 1, 2: 1}, 2) == {0: 1, 1: 1, 2: 0}
    assert sum(pools.allocate({0: 7, 1: 13, 2: 980}, 100).values()) == 100
    with pytest.raises(ValueError):
        pools.allocate({0: 2}, 3)


def test_a_broken_index_is_refused(real_rows):
    rows, tree = real_rows
    with pytest.raises(AssertionError):
        pools.check_index(rows[:-1], tree[:1], expected_rows=388_000)  # a row group missing
    with pytest.raises(AssertionError):
        pools.check_index(rows, tree[:1], expected_rows=389_000)  # the row total disagrees with the dataset


def test_the_saved_test_documents_are_excluded():
    assert pools.fixture_exclusions() == {"000_00000/0194", "000_00000/0221"}


def test_the_full_pipeline_shards_outside_the_10m_are_new_and_move_nothing():
    rows = fake_index([5, 50, 120, 300, 525])
    d = pools.draw(rows, excluded={"001_00000/0003"}, seed=7, **SMALL)
    before = d.manifest()
    full = pools.outside_full(rows, d, n=60)
    assert len(full) == len(set(full)) == 60 and full == sorted(full)
    assert not set(full) & (set(d.ten_m) | set(d.outside) | {"001_00000/0003"})
    assert all(r["rows"] == 1000 for r in rows if r["shard"] in set(full))
    assert pools.outside_full(rows, d, n=60) == full and d.manifest() == before
    assert pools.outside_full(rows, d, n=60, seed=8) != full
