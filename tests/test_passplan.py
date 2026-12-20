"""tests/test_passplan.py: session C's single pass, its plain logic (D29)."""

import pytest

from refinery import passplan


def _index():
    rows = []
    for f, n in ((0, 3), (1, 4)):
        for g in range(n):
            rows.append({"file": f, "path": f"data/{f:03d}.parquet", "row_group": g, "shard": f"{f:03d}_00000/{g:04d}",
                         "rows": 1000 if g < n - 1 else 417})
    return rows


def test_the_plan_lists_every_row_group_in_order_and_marks_full_and_exam_shards():
    rows = _index()[::-1]  # any order in, file and row-group order out
    plans = passplan.plan(rows, full={"000_00000/0001", "001_00000/0002"}, exam={"001_00000/0002"})
    assert [p.file for p in plans] == [0, 1]
    assert [g for g, _, _ in plans[1].groups] == [0, 1, 2, 3] and plans[1].groups[3][2] == 417
    assert plans[0].full == {"000_00000/0001"} and plans[1].exam == {"001_00000/0002"}
    with pytest.raises(ValueError):
        passplan.plan(rows, full=set(), exam={"001_00000/0002"})
    with pytest.raises(ValueError):
        passplan.plan(rows, full={"009_00000/0000"}, exam=set())


def test_a_stopped_pass_redoes_only_what_was_not_written():
    plans = passplan.plan(_index(), full={"000_00000/0001", "001_00000/0002", "001_00000/0000"}, exam=set())
    left = passplan.todo(plans, tier_done=lambda f: f == 0, shard_done=lambda s: s in {"000_00000/0001",
                                                                                       "001_00000/0000"})
    assert [(t.file.file, t.tier, t.full) for t in left] == [(1, True, ["001_00000/0002"])]
    left = passplan.todo(plans, tier_done=lambda f: True, shard_done=lambda s: s == "000_00000/0001")
    assert [(t.file.file, t.tier, t.full) for t in left] == [(1, False, ["001_00000/0000", "001_00000/0002"])]
    assert passplan.todo(plans, tier_done=lambda f: True, shard_done=lambda s: True) == []


def test_a_file_is_complete_only_when_every_row_group_is_back():
    plans = passplan.plan(_index(), full=set(), exam=set())
    tf = passplan.TierFiles()
    tf.open(plans[0])
    assert tf.add(0, 2, "c") is None and tf.add(0, 0, "a") is None and tf.open_files() == 1
    with pytest.raises(ValueError):
        tf.add(0, 2, "again")
    assert tf.add(0, 1, "b") == ["a", "b", "c"] and tf.open_files() == 0


def test_the_reader_queue_takes_the_best_ratio_first_above_the_cut_within_its_budget():
    q = passplan.HardQueue(cut=0.5, budget=3.0)
    assert q.push("a", gain=1.0, cost=1.0) and q.push("b", gain=3.0, cost=2.0) and q.push("c", gain=0.9, cost=1.0)
    assert not q.push("d", gain=0.4, cost=1.0) and not q.push("e", gain=0.0, cost=0.5)
    assert q.take() == ("b", 2.0) and q.take() == ("a", 1.0)
    assert q.take() is None and len(q) == 1  # the budget is spent: "c" waits for the readers' step after the pass
    assert (q.pushed, q.skipped) == (3, 2)


def test_the_cut_spends_the_budget_on_the_pass_scaled_from_the_trial():
    trial = [(3.0, 1.0), (2.0, 1.0), (1.0, 1.0), (0.5, 1.0)]
    assert passplan.cut_for(trial, budget=20.0, scale=10.0) == 2.0  # 10 + 10 reach 20 at the second
    assert passplan.cut_for(trial, budget=25.0, scale=10.0) == 1.0
    assert passplan.cut_for(trial, budget=1000.0, scale=10.0) == 0.0
