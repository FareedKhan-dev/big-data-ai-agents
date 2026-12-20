"""tests/test_tierfill.py: the tier fill (Dec 18): the row groups the pass left unread, listed, split and read."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import tier_fill  # noqa: E402
import test_passrun  # noqa: E402
from refinery import passrun  # noqa: E402
from vm import tierfill  # noqa: E402

index_rows, world = test_passrun.index_rows, test_passrun.world  # the pass's own fake host, a fixture


def test_split_deals_whole_files_to_machines_by_bytes():
    rows = [{"file": f, "row_group": g, "start": 0, "end": size}
            for f, size in ((0, 10), (1, 30), (2, 20)) for g in range(2)]
    plans = tier_fill.split(rows, 2)
    assert sorted(f for p in plans for f in p) == [0, 1, 2]
    assert all(p[f] == [0, 1] for p in plans for f in p), "a file's row groups stay together"
    assert sorted(sorted(p) for p in plans) == [[0, 2], [1]], "file 1 (60 bytes) alone, files 2 and 0 together"


def test_plans_for_keeps_only_the_listed_row_groups_and_no_full_or_exam_shard(world):
    idx = index_rows(world[0])
    plans = tierfill.plans_for(idx, {0: {1}, 1: {0, 2}})
    assert [(fp.file, [g[0] for g in fp.groups], fp.full, fp.exam) for fp in plans] == [
        (0, [1], set(), set()), (1, [0, 2], set(), set())]
    with pytest.raises(ValueError):
        tierfill.plans_for(idx, {0: {99}})


def test_the_fill_reads_exactly_the_row_groups_the_pass_left_out(world, tmp_path):
    host, reader, plans, sizes, full, exam = world
    with ThreadPoolExecutor(2) as pool:  # the pass at share 0: its tier holds the full shards only
        passrun.Pass(plans, reader, sizes, tmp_path, pool, lambda *a: None, files_open=2, in_flight=4,
                     tier_share=0.0).run()
    idx = index_rows(host)
    have = tier_fill.covered([tmp_path / "tier"])
    assert have == full
    want: dict[int, set[int]] = {}
    for r in idx:
        if r["shard"] not in have:
            want.setdefault(r["file"], set()).add(r["row_group"])
    with ThreadPoolExecutor(2) as pool:
        rep = passrun.Pass(tierfill.plans_for(idx, want), reader, sizes, tmp_path, pool, lambda *a: None,
                           files_open=2, in_flight=4, tier_root=tmp_path / "fill", partial=True,
                           tier_share=1.0).run()
    assert rep["final"] and not rep["failures"] and rep.get("full_shards", 0) == 0
    assert tier_fill.covered([tmp_path / "tier", tmp_path / "fill"]) == {r["shard"] for r in idx}
    n_main = sum(pq.read_table(p).num_rows for p in (tmp_path / "tier").glob("*.parquet"))
    n_fill = sum(pq.read_table(p).num_rows for p in (tmp_path / "fill").glob("*.parquet"))
    assert n_main + n_fill == sum(r["rows"] for r in idx), "every row read once, none twice"


def test_errors_and_messages_never_carry_an_address():
    assert tier_fill.scrub("ssh: connect to host 203.0.113.7 port 22: refused") == (
        "ssh: connect to host <address> port 22: refused")
    assert tier_fill.scrub("pyarrow 26.0.1") == "pyarrow 26.0.1"
