"""tests/test_production.py: session C's plain-code parts (vm/production.py): the release gate, the hard documents of a
shard, the pass's cut, the reader's queue and turns on the card, and the full stage's bookkeeping, with a fake card
and a fake pool. The card, the servers and the host never run here."""

import importlib.util
import threading

import pyarrow as pa
import pytest

from refinery import config, lake, route

spec = importlib.util.spec_from_file_location("production_vm", config.ROOT / "vm" / "production.py")
prod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prod)

GAINS = {f: {"not_found": 0.3, "unresolved": 0.2, "accepted": 0.0, "not_stated": 0.0} for f in route.CORE_FIELDS}


def test_the_gate_keeps_version_1_unless_version_2_wins_is_precise_and_fast():
    v1 = {"accepted_right": 100, "accepted": 110, "choices_precision": 0.95}
    v2 = {"accepted_right": 110, "accepted": 120, "choices_precision": 0.93}
    assert prod.gate_decision(v1, v2, 0.010, 0.011)["use"] == "v2"  # 0.909 of v1's speed: fast enough
    assert prod.gate_decision(v1, {**v2, "choices_precision": 0.89}, 0.010, 0.010)["use"] == "v1"
    assert prod.gate_decision(v1, v2, 0.010, 0.0130)["use"] == "v1"  # 0.77 of v1's speed
    assert prod.gate_decision(v1, {**v2, "accepted_right": 100}, 0.010, 0.010)["use"] == "v1"  # a tie is no win
    assert prod.gate_decision(v1, {**v2, "choices_precision": None}, 0.010, 0.010)["precise"] is False


def test_gate_numbers_count_core_values_and_the_choices_half():
    outs = [{"key": "a", "field": "title", "status": "accepted", "right": True, "best": True},
            {"key": "a", "field": "date", "status": "accepted", "right": False, "best": False},
            {"key": "b", "field": "title", "status": "accepted", "right": True, "best": True},
            {"key": "b", "field": "court_name", "status": "accepted", "right": True, "best": True},  # a kind field
            {"key": "c", "field": "issuer", "status": "unresolved", "right": False, "best": True}]
    n = prod.gate_numbers(outs, choices={"a"})
    assert n == {"accepted_right": 2, "accepted": 3, "choices_accepted": 2, "choices_right": 1,
                 "choices_precision": 0.5, "best_right": 3}


def test_the_gate_compares_best_values_when_neither_version_accepts_any_d46():
    v1 = {"accepted_right": 0, "accepted": 0, "choices_precision": None, "best_right": 4_000}
    v2 = {"accepted_right": 0, "accepted": 0, "choices_precision": None, "best_right": 4_300}
    d = prod.gate_decision(v1, v2, 0.010, 0.011)
    assert d["use"] == "v2" and d["measure"] == "best" and d["precise"] is True
    assert prod.gate_decision(v1, {**v2, "best_right": 4_000}, 0.010, 0.010)["use"] == "v1"  # a tie is no win
    assert prod.gate_decision(v1, v2, 0.010, 0.0130)["use"] == "v1"  # too slow
    d = prod.gate_decision({**v1, "accepted_right": 5, "accepted": 5, "choices_precision": 1.0}, v2, 0.010, 0.010)
    assert d["measure"] == "accepted" and d["use"] == "v1", "once a version accepts values, those decide"
    d = prod.gate_decision(v1, {**v2, "accepted": 7}, 0.010, 0.010)
    assert d["precise"] is False, "values accepted outside the choices half cannot be checked"


def shard_tables():
    docs = [{"key": "s:000", "chars": 2_000}, {"key": "s:001", "chars": 500}, {"key": "s:002", "chars": 900}]
    fields = []
    for f in route.CORE_FIELDS:
        fields.append({"key": "s:000", "field": f, "status": "accepted", "prob": 0.99})
        fields.append({"key": "s:001", "field": f, "status": "not_found" if f == "date" else "accepted",
                       "prob": None})
        fields.append({"key": "s:002", "field": f, "status": "unresolved" if f == "title" else "not_stated",
                       "prob": 0.4})
    fields.append({"key": "s:001", "field": "court_name", "status": "not_found", "prob": None})  # not core
    return {"documents": docs, "fields": fields}


def test_a_shard_s_hard_documents_carry_their_gain_and_cost():
    hard = {k: (g, c) for k, g, c in prod.hard_of(shard_tables(), GAINS)}
    assert set(hard) == {"s:001", "s:002"}, "every core field settled: not hard"
    assert hard["s:001"] == (pytest.approx(0.3), route.cost(500))
    assert hard["s:002"] == (pytest.approx(0.2), route.cost(900))


def test_hard_documents_read_the_same_from_arrow_tables():
    """D41: the worker pool hands back Arrow tables; the hard documents are the same as from rows."""
    from refinery import lake

    rows = shard_tables()
    arrow = {"documents": pa.Table.from_pylist(rows["documents"], schema=lake.SCHEMAS["documents"]),
             "fields": pa.Table.from_pylist(rows["fields"], schema=lake.SCHEMAS["fields"])}
    assert prod.hard_of(arrow, GAINS) == prod.hard_of(rows, GAINS)
    assert prod.hard_of({}, GAINS) == []


def test_the_pass_cut_spends_the_reader_s_budget_on_the_best_trial_documents():
    trial = [{"chars": 1_000, "fields": {"date": ("not_found", None)}},  # gain 0.3, cost 2.0
             {"chars": 1_000, "fields": {"date": ("unresolved", 0.4)}},  # gain 0.2, cost 2.0
             {"chars": 1_000, "fields": {"date": ("accepted", 0.9)}}]  # no gain: never read
    # one second a cost unit; scaled 10 times, the best document alone costs 20 units against a budget of 20
    assert prod.pass_cut(trial, GAINS, 1.0, 20.0, 10.0) == pytest.approx(0.15)
    assert prod.pass_cut(trial, GAINS, 1.0, 1_000.0, 10.0) == 0.0, "a budget that covers all reads every gain"


def test_damaged_scans_are_ocr_whole_and_low_on_their_first_page():
    row = {"extractor": "rolmOCR", "is_truncated": False, "ocr_quality_scores": [1.2, 3.0], "file_path": "x",
           "offset": 4}
    assert prod.damaged(row)
    assert not prod.damaged({**row, "extractor": "docling"}) and not prod.damaged({**row, "is_truncated": True})
    assert not prod.damaged({**row, "ocr_quality_scores": [2.0]}) and not prod.damaged({**row, "offset": None})


def test_the_reader_queue_orders_by_ratio_keeps_the_best_half_when_full_and_spends_its_budget():
    rq = prod.ReaderQueue(cut=0.05, budget=10.0, max_waiting=4)
    for i, g in enumerate([0.1, 0.5, 0.3, 0.02, 0.4, 0.2]):
        rq.push(f"k{i}", g, 1.0, {"key": f"k{i}"})
    # 0.02 is under the cut; the last push made 5 waiting, over 4: the best 2 kept (0.5 and 0.4), k5 itself dropped
    assert rq.dropped == 3 and sorted(rq.jobs) == ["k1", "k4"]
    rq.push("k6", 0.25, 1.0, {"key": "k6"})
    assert [j["key"] for j in rq.take(2)] == ["k1", "k4"] and rq.q.spent == 2.0
    rq.q.budget = 2.0
    assert rq.take(5) == [], "the budget is spent"
    rq.widen(1.0)
    assert [j["key"] for j in rq.take(5)] == ["k6"]


class FakeFull:
    def __init__(self):
        self.is_idle = True

    def idle(self):
        return self.is_idle


def test_the_reader_takes_the_card_only_while_the_tagger_is_idle_and_within_its_seconds():
    rq = prod.ReaderQueue(cut=0.0, budget=100.0)
    for i in range(5):
        rq.push(f"k{i}", 1.0 + i, 1.0, {"key": f"k{i}"})
    full, t = FakeFull(), [0.0]

    def ask(docs):
        t[0] += 2.0 * len(docs)  # two seconds a document on the fake clock
        return {d["key"]: {"answer": f"a-{d['key']}"} for d in docs}

    st = prod.ReaderStage(rq, full, threading.Lock(), ask, budget_s=5.0, batch=2, clock=lambda: t[0])
    full.is_idle = False
    assert not st.turn(), "a shard waits for the tagger: no reader turn"
    full.is_idle = True
    assert st.turn() and st.turn() and not st.turn(), "two batches spend 8 of 5 seconds: the third waits"
    assert set(st.answers) == {"k4", "k3", "k2", "k1"} and st.answers["k4"]["answer"] == "a-k4"
    st.drain(2.0)  # after the pass: the tagger is done, two more seconds
    assert set(st.answers) == {"k0", "k1", "k2", "k3", "k4"}


def test_the_exam_reads_go_first_outside_the_budget_and_the_drain_stops_at_its_time():
    """D43: gold and spare-pool documents are read during the pass, ahead of the hard documents and outside their
    budget; after the pass no turn starts past `until`."""
    rq = prod.ReaderQueue(cut=0.0, budget=100.0)
    for i in range(3):
        rq.push(f"k{i}", 1.0 + i, 1.0, {"key": f"k{i}"})
    for i in range(3):
        rq.push_exam({"key": f"e{i}"})
    full, t, wall = FakeFull(), [0.0], [100.0]

    def ask(docs):
        t[0] += 2.0 * len(docs)
        wall[0] += 2.0 * len(docs)
        return {d["key"]: {"answer": f"a-{d['key']}"} for d in docs}

    st = prod.ReaderStage(rq, full, threading.Lock(), ask, budget_s=4.0, batch=2, clock=lambda: t[0],
                          wall=lambda: wall[0])
    full.is_idle = True
    assert st.turn() and st.turn(), "two exam turns"
    assert set(st.exam_answers) == {"e0", "e1", "e2"} and st.spent == 0.0 and st.exam_spent == 6.0
    assert st.turn() and not st.turn(), "then the hard documents, within their own four seconds"
    assert set(st.answers) == {"k2", "k1"}
    st.drain(100.0, until=wall[0])  # the deadline is now: no turn starts
    assert set(st.answers) == {"k2", "k1"}
    st.drain(100.0, until=wall[0] + 1.0)
    assert set(st.answers) == {"k0", "k1", "k2"}

def test_the_full_stage_writes_the_lake_and_offers_hard_exam_and_damaged_documents(tmp_path):
    tables = shard_tables()
    rows = [{"key": k, "text": "t", "page_ends": [1], "extractor": "rolmOCR", "is_truncated": False,
             "ocr_quality_scores": [1.0], "file_path": "f", "offset": 9, "date": "2024-01-01"}
            for k in ("s:000", "s:001", "s:002")]

    class Models:
        calls = 0

        def prep(self, rows, wpool=None):
            return ["memo"] * len(rows), ["w"] * len(rows), 0.0, 0.0

        def jobs(self, rows, keep_every=None, keep_all=False, wpool=None, raw=False, prepped=None):
            assert raw, "D41: the full stage decodes in the worker pool"
            assert prepped is not None, "D55: the shard's kinds and windows were made ahead"
            Models.calls += 1
            return [{"key": r["key"], "text": r["text"], "page_ends": r["page_ends"], "date": r["date"],
                     "extractor": r["extractor"], "truncated": r["is_truncated"], "kind_pred": ["memo", 0.9],
                     "spans": [], "tag_kind": "memo", "keep": keep_all} for r in rows], {}

    def run_docs(pool, jobs):
        out = {t: [] for t in lake.SCHEMAS}
        out["documents"] = [{**d, "pages": 1, "kind": "memo"} for d in tables["documents"]]
        out["fields"] = tables["fields"]
        return out, []

    written = []
    orig = lake.write_shard
    lake.write_shard = lambda root, shard, tabs: written.append((shard, len(tabs["fields"])))
    try:
        rq = prod.ReaderQueue(cut=0.0, budget=100.0)
        fs = prod.FullStage(Models(), None, 100, threading.Lock(), rq, GAINS, {"s:002"}, run_docs,
                            lake_root=tmp_path, out=tmp_path)
        fs.submit("s", rows, exam=True)
        fs.close()
    finally:
        lake.write_shard = orig
    assert written == [("s", len(tables["fields"]))] and fs.stats["shards"] == 1 and fs.stats["documents"] == 3
    assert sorted(rq.jobs) == ["s:001", "s:002"] and rq.jobs["s:001"]["kind"] == "memo"
    assert list(fs.exam_jobs) == ["s:002"] and fs.exam_jobs["s:002"]["is_truncated"] is False
    assert sorted(k for _, k, _ in fs.page_cands) == ["s:001", "s:002"], "damaged and hard: page candidates"
    assert fs.idle()


def _rows(shard: str, n: int) -> list[dict]:
    return [{"key": f"{shard}:{i:03d}", "text": "t", "page_ends": [1], "extractor": "docling", "is_truncated": False,
             "ocr_quality_scores": [5.0], "file_path": "f", "offset": 0, "date": None} for i in range(n)]


def _job(r: dict, keep_all: bool) -> dict:
    return {"key": r["key"], "text": r["text"], "page_ends": r["page_ends"], "date": r["date"],
            "extractor": r["extractor"], "truncated": r["is_truncated"], "kind_pred": ["memo", 0.9], "spans": [],
            "tag_kind": "memo", "keep": keep_all}


def _empty_docs(pool, jobs):
    return {t: [] for t in lake.SCHEMAS}, []


def test_the_full_stage_prepares_the_next_shard_while_the_card_tags_one_d55(tmp_path):
    """D55: shard b's kinds and windows are made while shard a is on the card; the shards still reach the lake in
    order, and an exam document of a shard an earlier run finished gets its reader job made again after the pass."""
    import time

    events = []

    class Models:
        def prep(self, rows, wpool=None):
            events.append(("prep", rows[0]["key"]))
            return ["memo"] * len(rows), ["w"] * len(rows), 0.0, 0.0

        def jobs(self, rows, keep_every=None, keep_all=False, wpool=None, raw=False, prepped=None):
            if prepped is None:
                prepped = self.prep(rows, wpool)
            if rows[0]["key"] == "a:000":  # the card holds shard a until shard b is prepared, or 5 seconds
                end = time.time() + 5
                while ("prep", "b:000") not in events and time.time() < end:
                    time.sleep(0.01)
                events.append(("b ready while a was tagged", ("prep", "b:000") in events))
            events.append(("tag", rows[0]["key"]))
            return [_job(r, keep_all) for r in rows], {}

    written = []
    orig = lake.write_shard
    lake.write_shard = lambda root, shard, tabs: written.append(shard)
    try:
        fs = prod.FullStage(Models(), None, 100, threading.Lock(), None, GAINS, {"a:001", "z:007"}, _empty_docs,
                            lake_root=tmp_path, out=tmp_path)
        fs.submit("a", _rows("a", 3), exam=False)
        fs.submit("b", _rows("b", 2), exam=False)
        fs.close()
    finally:
        lake.write_shard = orig
    assert ("b ready while a was tagged", True) in events
    assert written == ["a", "b"] and fs.stats["shards"] == 2 and fs.stats["documents"] == 5
    assert [e for e in events if e[0] == "tag"] == [("tag", "a:000"), ("tag", "b:000")]
    assert list(fs.exam_jobs) == ["a:001"]
    # after a restart, z's shard was finished by the earlier run: its kept exam document gets its job here
    n = fs.add_exam_jobs(_rows("z", 8) + _rows("a", 2))
    assert n == 1 and sorted(fs.exam_jobs) == ["a:001", "z:007"] and fs.exam_jobs["z:007"]["kind"] == "memo"


def test_a_full_stage_that_fails_stops_the_pass_without_hanging_d55(tmp_path):
    """A failure in the preparing thread reaches the pass at its next submit, and close returns (with the error)
    even when the backlog is full."""
    class Models:
        def prep(self, rows, wpool=None):
            raise ValueError("a window failed")

    fs = prod.FullStage(Models(), None, 100, threading.Lock(), None, GAINS, set(), _empty_docs,
                        lake_root=tmp_path, out=tmp_path)
    fs.submit("a", _rows("a", 1), exam=False)
    fs.prep_thread.join(5)
    assert isinstance(fs.error, ValueError)
    with pytest.raises(RuntimeError):
        fs.submit("b", _rows("b", 1), exam=False)
    done = []
    t = threading.Thread(target=lambda: done.append(pytest.raises(RuntimeError, fs.close)))
    t.start()
    t.join(10)
    assert done, "close returned"


def test_tiercost_leaves_out_a_pattern_dearer_than_the_limit_and_the_pass_reads_the_list(tmp_path, monkeypatch):
    """D39: the step measures each tier pattern, writes the ones over the limit, and init_worker builds the tier's
    programs without them. fastText is the VM's, so a stand-in classifier; the costs are set by a stand-in measure,
    because nothing is timed on this PC."""
    import json
    import sys
    import types

    import pyarrow as pa
    import pyarrow.parquet as pq

    from refinery import passrun, tier200

    class Model:
        def predict(self, texts, k=2):
            return [("__label__report", "__label__notice") for _ in texts], [[0.9, 0.1] for _ in texts]

    monkeypatch.setitem(sys.modules, "fasttext", types.SimpleNamespace(load_model=lambda path: Model()))
    prog = {"kind": "report", "name": "core-v0", "version": 1,
            "chooser": 'def choose(field, cands):\n    return {"cand": 0, "value": cands[0]["value"]}\n',
            "patterns": {"date": r"\b(20\d\d)\b", "doi": r"\b(10\.\d{4,9}/\S+)"},
            "fields": {"date": ["date"], "identifier": ["doi"]}}
    art = {"report": {"programs": [{"program": prog, "val": {"fields": {"date": {"f1": 0.5, "found": True}}}}]}}
    home, out = tmp_path / "home", tmp_path / "production"
    home.mkdir()
    out.mkdir()
    (out / "programs.json").write_text(json.dumps(art), encoding="utf-8")
    texts = ["Issued in 2021 with doi 10.1234/ab.5", "nothing but 2019"]
    pq.write_table(pa.table({"text": texts, "page_ends": [[len(x)] for x in texts]}), home / "building.parquet")
    monkeypatch.setattr(prod, "HOME", home)
    monkeypatch.setattr(prod, "OUT", out)
    monkeypatch.setattr(prod, "_need_vm", lambda: None)
    monkeypatch.setattr(prod, "kind_path", lambda: tmp_path / "kind.bin")
    monkeypatch.setattr(prod, "chosen", lambda: {"programs": out / "programs.json"})
    monkeypatch.setattr(tier200, "pattern_costs",
                        lambda compiled, t, k: {"report": {"documents": len(t), "ms": {"date": 9.0, "doi": 0.1}}})
    monkeypatch.setattr(prod, "full_part_cost", lambda model: (20.0, 1.7))  # nothing is timed on this PC (D43)
    r = prod.step_tiercost()
    assert r["drop"] == {"report": ["date"]} and r["documents"] == 2
    assert r["full_ms_per_doc_one_process"] == 20.0 and r["window_ms_per_doc_one_process"] == 1.7
    assert json.loads((out / "tier_drop.json").read_text("utf-8")) == {"report": ["date"]}
    assert prod.tier_drop_path() == str(out / "tier_drop.json")
    monkeypatch.setattr(passrun, "_W", getattr(passrun, "_W", None))  # restored after the test
    passrun.init_worker(str(tmp_path), str(tmp_path / "kind.bin"), str(out / "programs.json"), prod.tier_drop_path())
    rows = passrun._W.classify([texts[0]])
    assert rows[0][0] == "report" and set(passrun._W.program_for("report").rx) == {"doi"}



def test_the_pass_s_vcpus_follow_each_part_s_work():
    """D43: the tier, the 10M's plain-code part and its windows get vCPUs in proportion to their work, all used."""
    split = prod.worker_split(28, tier_ms=1.0, full_ms=20.0, window_ms=1.7, tier_docs=206_900_000,
                              full_docs=10_500_000)
    assert sum(split.values()) == 28 - prod.RESERVE and all(v >= 1 for v in split.values())
    assert split["tier"] > split["window"] and split["pipe"] > split["window"]
    # tier work 206.9M x 1.0 against 10.5M x 20: about half each
    assert abs(split["tier"] - split["pipe"]) <= 2
    tiny = prod.worker_split(4, tier_ms=1.0, full_ms=0.01, window_ms=0.01, tier_docs=10, full_docs=1)
    assert tiny == {"tier": 1, "pipe": 1, "window": 1}, "every part keeps one process, within the 3 vCPUs"


def test_the_pass_s_pools_follow_the_costs_it_measured_d55():
    """D55: at the costs measured in the pass, 25 vCPUs give the tier 12 and the plain-code part 11; the tier gets a
    quarter more workers for its wait on the network, and the window pool 4 to keep ahead of the card."""
    split = prod.pass_split(full_docs=10_500_000, tier_docs=206_917_202, n_cpu=28)
    assert split == {"tier": 22, "pipe": 13, "window": 5}, "D56, D58: the tier's fetches, the card's pace"


def test_the_tier_share_fits_the_bytes_left_to_the_seconds_left_d56(tmp_path):
    """D56: the full shards' bytes first, the rest shared so that all fits at the rate; 1 with no deadline or when
    all fits, never under the floor; the dial on disk can fix the share or change the rate."""
    import json
    from types import SimpleNamespace as NS

    groups = [(g, f"s/{g}", 10) for g in range(10)]
    fps = [NS(file=i, path=f"p{i}", groups=groups, full={"s/0"}) for i in range(2)]
    left = [NS(file=fp, tier=True, full=["s/0"]) for fp in fps]
    sizes = {"p0": 1_000, "p1": 1_000}
    # full: 2 x 100 bytes; the rest 1,800; 1,100 bytes of time leave 900 for the rest
    assert prod.tier_share(left, sizes, 1_100, rate=1.0, floor=0.0) == pytest.approx(0.5)
    assert prod.tier_share(left, sizes, None, rate=1.0) == 1.0
    assert prod.tier_share(left, sizes, 10_000, rate=1.0) == 1.0
    assert prod.tier_share(left, sizes, 10, rate=1.0) == prod.TIER_SHARE_MIN
    only_full = [NS(file=fps[0], tier=False, full=["s/0"])]
    assert prod.tier_share(only_full, sizes, 1, rate=1.0) == 1.0, "no tier bytes left: nothing to share"
    dial = tmp_path / "tier_share.json"
    share = prod.share_dial(dial, sizes)
    assert share(None, left) == 1.0
    dial.write_text(json.dumps({"share": 0.8}), encoding="utf-8")
    assert share(5, left) == 0.8
    dial.write_text(json.dumps({"share": 0.1}), encoding="utf-8")
    assert share(5, left) == prod.TIER_SHARE_MIN
    dial.write_text(json.dumps({"rate": 1.0}), encoding="utf-8")
    assert share(1_100, left) == pytest.approx(max(0.5, prod.TIER_SHARE_MIN))
    dial.write_text("not json", encoding="utf-8")
    assert share(None, left) == 1.0


def test_the_exam_files_are_those_with_an_exam_or_outside_shard():
    from types import SimpleNamespace

    plans = [SimpleNamespace(file=0, exam={"a/1"}, groups=[(0, "a/1", 10)]),
             SimpleNamespace(file=1, exam=set(), groups=[(0, "b/1", 10), (1, "b/2", 10)]),
             SimpleNamespace(file=2, exam=set(), groups=[(0, "c/1", 10)])]
    assert prod.exam_files(plans, {"b/2"}) == {0, 1}


def test_exam_keep_groups_every_exam_document_by_shard_d47():
    lists = {"exam_random": ["001_00051/0180:893", "001_00051/0180:001"], "gold_random": ["001_00051/0180:893"],
             "questions": ["004_00019/0029:499"], "spare": [], "new_docs": ["004_00047/0158:448"],
             "new_gold": ["004_00047/0158:448"], "registry": {"002_00074/0308:872": "arxiv"},
             "development": ["009_00001/0001:001"], "training": ["009_00001/0001:002"]}
    assert prod.exam_keep(lists) == {"001_00051/0180": ["001_00051/0180:001", "001_00051/0180:893"],
                                     "002_00074/0308": ["002_00074/0308:872"],
                                     "004_00019/0029": ["004_00019/0029:499"],
                                     "004_00047/0158": ["004_00047/0158:448"]}, "building documents are home already"


def test_the_pools_warm_up_with_a_helper_that_takes_the_mapped_item_d54():
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(2) as pool:
        assert len(list(pool.map(prod._pid, range(3)))) == 3
    import inspect

    assert "map(os.getpid" not in inspect.getsource(prod), "os.getpid takes no argument"



def test_a_restarted_pass_s_earlier_runs_are_read_in_order_and_other_copies_left_out_d55(tmp_path):
    for name in ("progress_run2.json", "progress_run10.json", "progress_run1.json", "progress_run2_at_kill.json",
                 "progress_at_kill.json", "progress.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    assert [p.name for p in prod.earlier_runs(tmp_path)] == ["progress_run1.json", "progress_run2.json",
                                                              "progress_run10.json"]


def test_a_failed_pool_part_stops_the_full_stage_through_its_bookkeeping_d58(tmp_path):
    """D58: the bookkeeping thread waits for each shard's pool part; a failure there reaches the pass at its next
    submit, and close returns (with the error) without waiting on a dead thread."""
    class Models:
        def prep(self, rows, wpool=None):
            return ["memo"] * len(rows), ["w"] * len(rows), 0.0, 0.0

        def jobs(self, rows, keep_every=None, keep_all=False, wpool=None, raw=False, prepped=None):
            return [_job(r, keep_all) for r in rows], {}

    def broken_docs(pool, jobs):
        raise OSError("a worker died")

    fs = prod.FullStage(Models(), None, 100, threading.Lock(), None, GAINS, set(), broken_docs,
                        lake_root=tmp_path, out=tmp_path, in_flight=1)
    fs.submit("a", _rows("a", 1), exam=False)
    fs.book_thread.join(10)
    assert isinstance(fs.error, OSError)
    with pytest.raises(RuntimeError):
        for s in "bcdefgh":  # the backlog fills, then the error stops the pass
            fs.submit(s, _rows(s, 1), exam=False)
    done = []
    t = threading.Thread(target=lambda: done.append(pytest.raises(RuntimeError, fs.close)))
    t.start()
    t.join(15)
    assert done, "close returned"


def test_rebuilt_exam_jobs_wait_in_the_reader_queue_d72(tmp_path):
    """D72: after a restart the exam jobs rebuilt from the kept rows went into exam_jobs only, so the drain never
    read them and session C2 wrote no exam reads; they now wait in the queue's exam lane."""
    class Models:
        def jobs(self, rows, keep_all=False):
            return [_job(r, keep_all) for r in rows], None

    rq = prod.ReaderQueue(0.0, 1e9)
    fs = prod.FullStage(Models(), None, 100, threading.Lock(), rq, GAINS, {"z:007"}, _empty_docs,
                        lake_root=tmp_path, out=tmp_path)
    try:
        assert fs.add_exam_jobs(_rows("z", 8)) == 1
        assert [j["key"] for j in rq.take_exams(10)] == ["z:007"]
    finally:
        fs.close()
