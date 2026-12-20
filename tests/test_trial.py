"""tests/test_trial.py: the trial driver's plain parts (no GPU, no host, no fastText): its guards, the record's JSON
form, and the worker loop's retry and dead-letter path with a stand-in pool."""

import importlib.util

import pytest

from refinery import config, pipeline, programs, standins
from refinery.matching import CORE_FIELDS


@pytest.fixture()
def tr(monkeypatch):
    spec = importlib.util.spec_from_file_location("trial_vm", config.ROOT / "vm" / "trial.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class SerialPool:
    def map(self, fn, items, chunksize=1):
        return map(fn, items)


def _job(key: str, text: str, keep: bool = False) -> dict:
    return {"key": key, "text": text, "page_ends": None, "date": "2024-01-01", "extractor": "docling",
            "truncated": False, "kind_pred": ["standin", 0.9, "other", 0.05], "spans": {}, "tag_kind": None,
            "keep": keep}


def test_every_heavy_step_refuses_off_the_vm(tr, monkeypatch):
    monkeypatch.delenv("PR_ON_VM", raising=False)
    for fn in (tr.step_kindclf, tr.step_devpass, tr.step_trial, tr.step_exams):
        with pytest.raises(config.TooBigForThisPC):
            fn()


def test_the_record_survives_its_json_form(tr):
    rec = {("memo", "date", "program:memo/a"): (9, 10), ("*", "title", "tagger"): (40, 50)}
    assert tr.record_from_json(tr.record_to_json(rec)) == rec


def test_the_worker_loop_retries_once_then_records_the_failure(tr, monkeypatch):
    rel = pipeline.Release("v1", {"standin": [programs.Compiled(standins.STANDIN)]})
    rel.calib = {f: {"mean": [0.0] * 5, "scale": [1.0] * 5, "w": [0.0] * 5, "b": 5.0} for f in CORE_FIELDS}
    rel.thresholds = {f: 0.5 for f in CORE_FIELDS}
    monkeypatch.setattr(tr, "_REL", rel)
    calls = {"n": 0}
    real = pipeline.process

    def flaky(key, *a, **kw):
        if key == "bad":
            calls["n"] += 1
            raise RuntimeError("a planted failure")
        return real(key, *a, **kw)

    monkeypatch.setattr(pipeline, "process", flaky)
    jobs = [_job("good", "Report issued March 3, 2021.", keep=True), _job("bad", "x")]
    tables, votes = tr.run_docs(SerialPool(), jobs)
    assert calls["n"] == 2, "tried in the pool, then once more"
    assert tables["failures"].to_pylist() == [{"key": "bad", "step": "pipeline",
                                               "error": "RuntimeError: a planted failure", "attempt": 2}]
    assert [d["key"] for d in tables["documents"].to_pylist()] == ["good"]
    assert votes and votes[0]["key"] == "good" and votes[0]["kind_p"] == 0.9 and "date" in votes[0]["chances"]


def _release():
    rel = pipeline.Release("v1", {"standin": [programs.Compiled(standins.STANDIN)]})
    rel.calib = {f: {"mean": [0.0] * 5, "scale": [1.0] * 5, "w": [0.0] * 5, "b": 5.0} for f in CORE_FIELDS}
    rel.thresholds = {f: 0.5 for f in CORE_FIELDS}
    return rel


TEXTS = [
    "ANNUAL REPORT OF THE BOARD\nIssued March 3, 2021 by the Office of Planning\nDocket No. AB-17\n\nThe board met "
    "on the second Tuesday.\nTable 1\nYear  Count\n2019  14\n2020  18\n",
    "Notice of public hearing\nCity of Springfield, Illinois\nJanuary 9, 2020\nAll residents are invited.\n",
    "x",
]


def _raw_case(texts):
    """Jobs as the card side sends them raw (window and numpy tags), and the same jobs decoded as before D41."""
    import numpy as np

    from refinery import lines, tagger

    raw, decoded = [], []
    for i, text in enumerate(texts):
        w = lines.pick(text, None)
        n = min(len(w.text), 40)
        offsets = np.array([[j, j + 1] for j in range(n)], dtype=np.int64)
        tags = np.zeros(n, dtype=np.int64)
        if n > 20:  # a title over the first ten characters, a date span later
            tags[0] = tagger.LABEL_ID["B-title"]
            tags[1:10] = tagger.LABEL_ID["I-title"]
            tags[12] = tagger.LABEL_ID["B-date"]
            tags[13:18] = tagger.LABEL_ID["I-date"]
        probs = np.linspace(0.5, 0.99, n).astype(np.float32)
        base = {**_job(f"k{i}", text, keep=i == 0), "spans": None}
        raw.append({**base, "window": w, "pred": (offsets, tags, probs)})
        lists = ([tuple(o) for o in offsets.tolist()], tags.tolist(), probs.tolist())
        decoded.append({**base, "spans": tagger.decode(w, text, *lists)})
    return raw, decoded


def test_raw_jobs_decoded_in_the_workers_give_the_same_tables_and_spans(tr, monkeypatch):
    """D41: tags decoded in the worker processes and rows built as Arrow there give the very rows and spans of the
    path that decoded in the process driving the card."""
    monkeypatch.setattr(tr, "_REL", _release())
    raw, decoded = _raw_case(TEXTS)
    t_raw, v_raw = tr.run_docs(SerialPool(), raw, chunk=2)
    t_dec, v_dec = tr.run_docs(SerialPool(), decoded, chunk=16)
    for t in t_raw:
        assert t_raw[t].to_pylist() == t_dec[t].to_pylist(), t
    assert v_raw == v_dec and v_raw
    assert [j["spans"] for j in raw] == [j["spans"] for j in decoded]
    assert any(j["spans"] for j in raw), "the planted tags decode to spans"


def test_the_arrow_tables_write_the_same_lake_shard_as_rows(tr, monkeypatch, tmp_path):
    from refinery import lake

    monkeypatch.setattr(tr, "_REL", _release())
    raw, decoded = _raw_case(TEXTS)
    t_raw, _ = tr.run_docs(SerialPool(), raw, chunk=1)  # many chunks: dictionaries to unify
    rows = {t: v.to_pylist() for t, v in t_raw.items()}
    lake.write_shard(tmp_path / "a", "000_00001/0007", t_raw)
    lake.write_shard(tmp_path / "b", "000_00001/0007", rows)
    for t in lake.SCHEMAS:
        a, b = lake.read(tmp_path / "a", t, "000_00001/0007"), lake.read(tmp_path / "b", t, "000_00001/0007")
        assert a.equals(b), t
    assert lake.check_shard(tmp_path / "a", "000_00001/0007") == lake.check_shard(tmp_path / "b", "000_00001/0007")


def test_a_table_with_another_schema_is_refused(tmp_path):
    import pyarrow as pa

    from refinery import lake

    with pytest.raises(ValueError):
        lake.write_table(tmp_path, "failures", "000_00001/0007", pa.table({"key": ["a"]}))


def test_no_job_gives_empty_tables(tr):
    from refinery import lake

    tables, votes = tr.run_docs(SerialPool(), [])
    assert votes == [] and all(tables[t].num_rows == 0 and tables[t].schema.equals(lake.SCHEMAS[t])
                               for t in lake.SCHEMAS)


def test_the_window_pool_picks_the_same_windows(tr):
    from refinery import lines

    w = {"title": 1.0, "bias": -1.0}
    long_text = "\n".join(f"Line {i} of the report, page text" for i in range(900))
    for text in (*TEXTS, long_text):
        assert lines.pick_args((text, None, w)) == lines.pick(text, None, w)


def test_raw_tags_turn_into_the_lists_infer_gives(tr):
    import importlib.util

    import numpy as np

    spec = importlib.util.spec_from_file_location("tt_vm", config.ROOT / "vm" / "train_tagger.py")
    tt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tt)
    off = np.array([[0, 3], [4, 9]], dtype=np.int64)
    tags, probs = np.array([1, 2]), np.array([0.25, 0.75], dtype=np.float32)
    assert tt.as_lists(off, tags, probs) == ([(0, 3), (4, 9)], [1, 2], [0.25, 0.75])
    lists = ([(0, 3)], [1], [0.5])
    assert tt.as_lists(*lists) == lists


def test_the_shard_loop_overlaps_tagging_and_keeps_the_shard_order(tr, monkeypatch, tmp_path):
    """The GPU tags shard i+1 while the pool runs shard i; the writer still gets the shards in order, every count
    adds up, and a shard already in the lake is skipped."""
    import contextlib

    from refinery import lake

    written, tagged = [], []

    class FakeModels:
        def jobs(self, rows, keep_every=None, keep_all=False, wpool=None, raw=False):
            assert raw and wpool is not None, "D41: the trial picks windows in a pool and decodes in the workers"
            tagged.append(rows[0]["key"].rsplit(":", 1)[0])
            return [{"key": r["key"]} for r in rows], {"kind_s": 0.1, "window_s": 0.2, "tag_s": 0.5, "tokens": 100}

    def fake_run_docs(pool, jobs):
        tables = {t: [] for t in lake.SCHEMAS}
        tables["documents"] = [{"key": j["key"]} for j in jobs]
        tables["failures"] = [{"key": jobs[0]["key"]}] if jobs[0]["key"].startswith("s2") else []
        return tables, []

    shards = ["s1", "s2", "s3", "s4"]
    monkeypatch.setattr(tr, "_need_vm", lambda: None)
    monkeypatch.setattr(tr.config, "size_guard", lambda n, label: None)
    monkeypatch.setattr(tr, "OUT", tmp_path)
    monkeypatch.setattr(tr, "Models", FakeModels)
    monkeypatch.setattr(tr, "run_docs", fake_run_docs)
    monkeypatch.setattr(tr, "ProcessPoolExecutor", lambda *a, **kw: contextlib.nullcontext(object()))
    monkeypatch.setattr(tr, "stream_shards", lambda todo, keep: iter([(s, [{"key": f"{s}:{i}"} for i in range(3)])
                                                                     for s in todo]))
    monkeypatch.setattr(tr.lake, "shard_done", lambda root, s: s == "s3")
    monkeypatch.setattr(tr.lake, "write_shard", lambda root, s, tables: written.append((s, len(tables["documents"]))))
    rep = tr.run_shards(shards, tmp_path / "lake", label="t")
    assert written == [("s1", 3), ("s2", 3), ("s4", 3)] and tagged == ["s1", "s2", "s4"]
    assert rep["shards"] == 3 and rep["documents"] == 9 and rep["failures"] == 1 and rep["skipped_done"] == 1
    assert rep["tokens"] == 300 and rep["tag_s"] == 1.5
    assert (tmp_path / "t.json").exists()


def test_the_hard_documents_are_unsettled_or_failed_and_never_copy_an_exam_document(tr, monkeypatch, tmp_path):
    import json

    import pyarrow.parquet as pq

    from refinery import lake

    lake_root, home = tmp_path / "lake", tmp_path / "home"
    texts = {}
    for s in ("000_00000/0001", "000_00000/0002"):
        docs_rows, field_rows = [], []
        for i in range(4):
            k = f"{s}:{i:03d}"
            texts[k] = f"document {k} about water quality testing number {i} " * 20
            status = "accepted" if i % 2 == 0 else "unresolved"
            fr = [lake.field_row(k, f, "accepted", value="x", start=0, end=1) for f in CORE_FIELDS[:-1]]
            fr.append(lake.field_row(k, CORE_FIELDS[-1], status, value="y", start=0, end=1, prob=0.4))
            field_rows += fr
            docs_rows.append(lake.document_row(k, 100, 1, fr, kind="memo", kind_p=0.9))
        lake.write_shard(lake_root, s, {"documents": docs_rows, "fields": field_rows,
                                        "failures": [{"key": f"{s}:009", "step": "pipeline", "error": "x",
                                                      "attempt": 2}] if s.endswith("2") else []})
        texts[f"{s}:009"] = "a document that failed " * 30
    exam_key = "000_00009/0001:000"
    texts[exam_key] = texts["000_00000/0001:001"]  # an unsettled trial document that copies an exam document
    (home / "pools").mkdir(parents=True)
    (home / "pools" / "docs.json").write_text(json.dumps({"exam_random": [exam_key], "questions": [], "spare": [],
                                                          "registry": [], "new_docs": []}), encoding="utf-8")

    def fake_stream(shards, keep):
        for s in shards:
            yield s, [{"key": k, "text": texts[k], "page_ends": None, "date": "2024-01-01", "extractor": "docling",
                       "is_truncated": False, "ocr_quality_scores": [1.9], "file_path": "f", "offset": 0}
                      for k in sorted(keep[s])]

    monkeypatch.setattr(tr, "_need_vm", lambda: None)
    monkeypatch.setattr(tr, "LAKE_V1", lake_root)
    monkeypatch.setattr(tr, "HOME", home)
    monkeypatch.setattr(tr, "HARD", tmp_path / "hard")
    monkeypatch.setattr(tr, "OUT", tmp_path / "trial")
    monkeypatch.setattr(tr, "stream_shards", fake_stream)
    rep = tr.step_hard()
    got = pq.read_table(tmp_path / "hard" / "hard.parquet").to_pylist()
    keys = {r["key"] for r in got}
    assert keys == {"000_00000/0001:003", "000_00000/0002:001", "000_00000/0002:003", "000_00000/0002:009"}
    assert rep["unsettled"] == 4 and rep["failed"] == 1 and rep["near_copies"] == {"exact": 1, "near": 0}
    assert rep["kept"] == 4 and rep["unsettled_core_fields"] == {CORE_FIELDS[-1]: 3}
    row = next(r for r in got if r["key"] == "000_00000/0001:003")
    assert row["text"] == texts[row["key"]] and row["kind"] == "memo" and not row["failed"]
    assert json.loads(row["v1"])[CORE_FIELDS[-1]]["status"] == "unresolved"
    assert next(r for r in got if r["key"].endswith(":009"))["failed"]
    # the order is seeded: the same lake gives the same documents in the same order
    assert tr.hard_order(["b", "a", "c"], ["d"], 4) == tr.hard_order(["c", "a", "b"], ["d"], 4)


def test_a_slow_shard_does_not_hold_back_the_next_ones(tr, monkeypatch, tmp_path):
    """D41: up to IN_FLIGHT shards are in the worker pool at once, so the second shard's documents run while the
    first shard's slow document is still running; the writer still gets the shards in their order."""
    import contextlib
    import threading

    from refinery import lake

    started, written = [], []
    second_started = threading.Event()

    class FakeModels:
        def jobs(self, rows, keep_every=None, keep_all=False, wpool=None, raw=False):
            return [{"key": r["key"]} for r in rows], {"kind_s": 0.0, "window_s": 0.0, "tag_s": 0.0, "tokens": 1}

    def fake_run_docs(pool, jobs):
        s = jobs[0]["key"].rsplit(":", 1)[0]
        started.append(s)
        if s == "s1":
            assert second_started.wait(5), "the second shard never started while the first was running"
        elif s == "s2":
            second_started.set()
        tables = {t: [] for t in lake.SCHEMAS}
        tables["documents"] = [{"key": j["key"]} for j in jobs]
        return tables, []

    monkeypatch.setattr(tr, "_need_vm", lambda: None)
    monkeypatch.setattr(tr.config, "size_guard", lambda n, label: None)
    monkeypatch.setattr(tr, "OUT", tmp_path)
    monkeypatch.setattr(tr, "Models", FakeModels)
    monkeypatch.setattr(tr, "run_docs", fake_run_docs)
    monkeypatch.setattr(tr, "ProcessPoolExecutor", lambda *a, **kw: contextlib.nullcontext(object()))
    monkeypatch.setattr(tr, "stream_shards", lambda todo, keep: iter([(s, [{"key": f"{s}:{i}"} for i in range(2)])
                                                                     for s in todo]))
    monkeypatch.setattr(tr.lake, "shard_done", lambda root, s: False)
    monkeypatch.setattr(tr.lake, "write_shard", lambda root, s, tables: written.append(s))
    rep = tr.run_shards(["s1", "s2", "s3", "s4", "s5"], tmp_path / "lake", label="t")
    assert written == ["s1", "s2", "s3", "s4", "s5"] and rep["shards"] == 5 and rep["documents"] == 10
