"""tests/test_session_a_driver.py: the laptop side of session A, with no VM, no network and no key."""

import importlib.util
import io
import json
import sys
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from refinery import config


@pytest.fixture(scope="module")
def driver():
    sys.path.insert(0, str(config.ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("session_a_driver", config.ROOT / "scripts" / "session_a.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_plan_runs_setup_then_the_data_steps_in_order(driver):
    steps = driver.plan()["steps"]
    assert [s["name"] for s in steps] == ["setup", "index", "draw", "read", "docs", "neardup", "embed",
                                          "gate_cpu200", "gate_cpu10m", "gate_readpath", "rehearsal",
                                          "gate_tagger", "gate_reader", "gate_page", "gate_report"]
    assert "venv" not in steps[0] and all(s.get("venv") in ("work", "serve") for s in steps[1:])
    assert [s["name"] for s in steps if s.get("venv") == "serve"] == ["gate_page"]  # pypdfium2 and Pillow live there
    # step limits are timeouts; the session deadline bounds the whole session, and it sits inside the cap
    assert all(s["minutes"] <= driver.SESSION_HOURS * 60 for s in steps)
    assert driver.SESSION_HOURS < config.VM_HARD_STOP_HOURS


def test_session_hours_count_only_this_vm(driver, tmp_path):
    led = tmp_path / "ledger.jsonl"
    led.write_text("".join(json.dumps(e) + "\n" for e in [
        {"t": 0, "event": "create", "vm": 1}, {"t": 3600, "event": "delete", "vm": 1},
        {"t": 10_000, "event": "create", "vm": 2}]), encoding="utf-8")
    assert driver.session_hours(2, led, now=10_000 + 1800) == pytest.approx(0.5)
    assert driver.session_hours(3, led, now=99) == 0.0


def test_unpack_refuses_odd_paths(driver, tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "HOME_DIR", tmp_path)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, body in (("runs/pools/docs.json", b"{}"), ("../escape.txt", b"x"), ("/abs.txt", b"x")):
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tf.addfile(info, io.BytesIO(body))
    assert driver.unpack(buf.getvalue(), tmp_path) == 1
    assert (tmp_path / "runs" / "pools" / "docs.json").exists() and not (tmp_path.parent / "escape.txt").exists()


def test_the_vm_is_deleted_only_after_a_consistent_copy(driver, tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "HOME_DIR", tmp_path)
    assert "docs.json" in driver.complete()
    pools, home, index = tmp_path / "runs" / "pools", tmp_path / "runs" / "home", tmp_path / "runs" / "index"
    for p in (pools, home, index):
        p.mkdir(parents=True)
    lists = {"development": ["a"], "embed_pool": ["b", "c"], "kind_tests": [], "training": ["d", "e"]}
    (pools / "docs.json").write_text(json.dumps(lists), encoding="utf-8")
    (pools / "neardup.json").write_text(json.dumps({"flagged": 1}), encoding="utf-8")
    pq.write_table(pa.table({"x": [1]}), index / "shards.parquet")
    pq.write_table(pa.table({"key": ["a", "b", "c"]}), home / "building.parquet")
    assert driver.complete() and "rows 3, expected 4" in driver.complete()[0]
    pq.write_table(pa.table({"key": ["a", "b", "c", "d"]}), home / "building.parquet")
    assert driver.complete() == []


class _Hub:
    def __init__(self):
        self.deleted = []

    def delete(self, vm_id):
        self.deleted.append(vm_id)
        return 200, {"message": "deleted"}

    def allow_me(self, vm_id):
        return "rule added"


class _Waited(Exception):
    """time.sleep was called: the watch loop went round again instead of ending."""


def _watch(driver, monkeypatch, tmp_path, *, hours, status="running", small_ok=True, final_ok=True, lack=()):
    hub = _Hub()
    monkeypatch.setattr(driver.gpu, "Cloud", lambda: hub)
    monkeypatch.setattr(driver.gpu, "STATE", tmp_path / "vm.json")
    monkeypatch.setattr(driver.gpu, "running_hours", lambda: hours)
    monkeypatch.setattr(driver.gpu, "spent", lambda: 0.0)
    monkeypatch.setattr(driver.gpu_ctl, "vm", lambda: {"id": 7, "ip": "203.0.113.9"})
    monkeypatch.setattr(driver, "session_hours", lambda vm_id: hours)
    monkeypatch.setattr(driver, "state", lambda: {"status": status, "step": "read", "error": "boom"})
    monkeypatch.setattr(driver, "complete", lambda: list(lack))
    monkeypatch.setattr(driver, "say", lambda msg: None)

    def bring(ip, what, timeout=1800):
        ok = small_ok if what == driver.SMALL else final_ok
        if not ok:
            raise driver.subprocess.TimeoutExpired("ssh", timeout)
        return 3

    def waited(seconds):
        raise _Waited()

    monkeypatch.setattr(driver, "bring", bring)
    monkeypatch.setattr(driver.time, "sleep", waited)
    try:
        code = driver.watch(3)
    except _Waited:
        code = "waited"
    return code, hub.deleted


def test_a_failed_step_before_the_deadline_keeps_the_vm_for_a_fix(driver, monkeypatch, tmp_path):
    assert _watch(driver, monkeypatch, tmp_path, hours=0.5, status="failed") == (2, [])


def test_a_failed_step_after_the_deadline_is_copied_and_deleted(driver, monkeypatch, tmp_path):
    code, deleted = _watch(driver, monkeypatch, tmp_path, hours=driver.SESSION_HOURS, status="failed",
                           lack=["building.parquet"])
    assert (code, deleted) == (3, [7])


def test_a_broken_copy_waits_before_the_hard_stop_and_deletes_after_it(driver, monkeypatch, tmp_path):
    before = driver.SESSION_HOURS + driver.COPY_GRACE_HOURS - 0.01
    assert _watch(driver, monkeypatch, tmp_path, hours=before, small_ok=False) == ("waited", [])
    after = driver.SESSION_HOURS + driver.COPY_GRACE_HOURS
    assert _watch(driver, monkeypatch, tmp_path, hours=after, small_ok=False) == (3, [7])
    assert _watch(driver, monkeypatch, tmp_path, hours=after, final_ok=False, lack=["building.parquet"]) == (3, [7])


def test_a_complete_session_is_deleted_and_marked(driver, monkeypatch, tmp_path):
    assert _watch(driver, monkeypatch, tmp_path, hours=1.0, status="done") == (0, [7])
    assert json.loads((tmp_path / "vm.json").read_text("utf-8"))["deleted"] is True
    assert _watch(driver, monkeypatch, tmp_path, hours=1.0, status="done", lack=["shards.parquet"]) == ("waited", [])


def test_the_deadline_fits_the_gpu_cap_with_sessions_b_and_c(driver):
    assert driver.SESSION_HOURS + driver.COPY_GRACE_HOURS + 2.85 + 5.70 <= config.VM_HARD_STOP_HOURS


def test_resume_is_refused_without_a_live_vm_or_a_failed_chain(driver, monkeypatch):
    monkeypatch.setattr(driver, "state", lambda: {"status": "failed"})
    monkeypatch.setattr(driver.gpu_ctl, "vm", lambda: {"id": 7, "ip": "203.0.113.9", "session": "A", "deleted": True})
    with pytest.raises(SystemExit, match="no live session A VM"):
        driver.resume()
    monkeypatch.setattr(driver.gpu_ctl, "vm", lambda: {"id": 7, "ip": "203.0.113.9", "session": "A"})
    monkeypatch.setattr(driver, "state", lambda: {"status": "running"})
    with pytest.raises(SystemExit, match="not 'failed'"):
        driver.resume()


def test_resume_sends_the_code_then_restarts_the_chain(driver, monkeypatch, tmp_path):
    from pathlib import Path
    from types import SimpleNamespace

    pushed, ran = [], []
    monkeypatch.setattr(driver.config, "RUNS", tmp_path)
    monkeypatch.setattr(driver, "state", lambda: {"status": "failed"})
    monkeypatch.setattr(driver, "say", lambda msg: None)
    monkeypatch.setattr(driver.gpu_ctl, "vm", lambda: {"id": 7, "ip": "203.0.113.9", "session": "A"})
    monkeypatch.setattr(driver.gpu_ctl, "push", lambda paths, base=None: pushed.append(([Path(p).as_posix() for p in paths], base)))
    monkeypatch.setattr(driver.gpu, "ssh", lambda ip, line, timeout=60: ran.append(line) or SimpleNamespace(stdout="4242\n"))
    driver.resume()
    assert pushed[0][0] == driver.PUSH and pushed[1][0] == ["runs"], "the code first, then the plan"
    plan_file = tmp_path / "gpu" / "push_7" / "runs" / "chain" / "plan.json"
    assert json.loads(plan_file.read_text("utf-8")) == driver.plan()
    assert len(ran) == 1 and "vm/chain.py runs/chain/plan.json" in ran[0]


def test_session_a2_has_its_own_steps_home_deadline_and_completeness(driver, monkeypatch, tmp_path):
    try:
        driver.use_session("A2")
        names = [s["name"] for s in driver.plan()["steps"]]
        assert names == ["setup", "index", "draw", "read", "docs", "gate_cpu200", "gate_cpu10m", "profile_parts",
                         "gate_readpath", "profile_read", "gate_reader"]
        assert driver.HOME_DIR.name == "session_a2" and driver.SESSION_HOURS == 1.0 and driver.FINAL == ""
        monkeypatch.setattr(driver, "HOME_DIR", tmp_path)
        assert driver.complete() == list(driver.A2_RESULTS)
        (tmp_path / "runs" / "gates").mkdir(parents=True)
        for n in driver.A2_RESULTS:
            (tmp_path / "runs" / "gates" / n).write_text("{}", "utf-8")
        assert driver.complete() == []
        assert driver.SESSION_HOURS + driver.COPY_GRACE_HOURS + 2.85 + 5.70 + 1.75 <= config.VM_HARD_STOP_HOURS
    finally:
        driver.use_session("A")
    assert driver.HOME_DIR.name == "session_a" and len(driver.plan()["steps"]) == 15


# ---- session B
def test_session_b_plan_trains_then_runs_the_trial_then_the_readers(driver):
    try:
        driver.use_session("B")
        steps = driver.plan()["steps"]
        names = [s["name"] for s in steps]
        assert names == ["setup", "kindclf", "gate_cpu200", "profile_tier", "profile_split", "tagger_prepare", "tagger_ettin17", "tagger_ettin32",
                         "tagger_minilm", "tagger_pick", "devpass", "fit", "rehearsal", "trial", "exams", "cuad",
                         "hard",
                         *(["side_wait"] if driver.B_SIDE else ["reader_baseline", "reader_prep", "reader_tune",
                                                                 "reader_dev"]),
                         "reader_route", "reader_pages"]
        assert "venv" not in steps[0] and all(s["venv"] == "work" for s in steps[1:])
        assert all(s["minutes"] <= driver.SESSION_HOURS * 60 for s in steps)
        # the encoders named in the plan are the ones vm/train_tagger.py trains
        src = (config.ROOT / "vm" / "train_tagger.py").read_text("utf-8")
        assert all(f'"{b}"' in src for b in driver.ENCODERS.values())
        # A and A2 used 0.89 running hours (the GPU ledger, Dec 17); B and C with their copy graces fit the cap
        assert 0.89 + driver.SESSION_HOURS + driver.COPY_GRACE_HOURS + 5.70 + 0.25 <= config.VM_HARD_STOP_HOURS
        assert driver.HOME_DIR.name == "session_b" and driver.SMALL == driver.SMALL_B and driver.FINAL is driver.final_b
    finally:
        driver.use_session("A")


def _session_a_home(root, keys):
    (root / "index").mkdir(parents=True)
    (root / "pools").mkdir(parents=True)
    (root / "home").mkdir(parents=True)
    pq.write_table(pa.table({"shard": ["000_00000/0001"]}), root / "index" / "shards.parquet")
    for name in ("draw", "docs", "neardup"):
        (root / "pools" / f"{name}.json").write_text(json.dumps({"name": name}), encoding="utf-8")
    pq.write_table(pa.table({"key": keys, "text": [f"text of {k}" for k in keys]}), root / "home" / "building.parquet")


def test_session_b_stages_only_the_documents_its_artifacts_name(driver, monkeypatch, tmp_path):
    a_runs, truth = tmp_path / "a", tmp_path / "truth.json"
    keys = [f"000_00000/0001:{i:03d}" for i in range(6)]
    _session_a_home(a_runs, keys)
    truth.write_text(json.dumps({keys[5]: {"title": "x"}}), encoding="utf-8")
    monkeypatch.setattr(driver, "A_RUNS", a_runs)
    monkeypatch.setattr(driver, "B_TRUTH", truth)
    cuad = tmp_path / "contracts.parquet"
    pq.write_table(pa.table({"key": ["cuad/0000:000"], "text": ["SUPPLY AGREEMENT"]}), cuad)
    monkeypatch.setattr(driver, "B_CUAD", cuad)
    arts = {"core_training": (2, [{"key": keys[0]}, {"key": keys[1]}]),
            "core_development": (1, [{"key": keys[2]}]),
            "kinds_final": (1, {"kinds": [], "mapping": {}}),
            "schemas": (1, []), "kind_pools": (1, {"memo": {"engineer": [keys[0]], "repairs": [], "sealed": [keys[3]]}}),
            "kind_labels": (1, {}), "programs": (3, {"memo": {"note": "no keys here, 000_00000/0001 is a shard"}})}
    assert driver.b_missing(arts) == []
    assert driver.b_missing({k: v for k, v in arts.items() if k != "programs"}) == ["artifact programs"]
    stage = tmp_path / "stage"
    m = driver.stage_b(stage, arts)
    home = stage / "runs" / "home"
    got = sorted(pq.read_table(home / "building.parquet")["key"].to_pylist())
    assert got == [keys[0], keys[1], keys[2], keys[3], keys[5]] and m["building_documents"] == 5
    assert pq.read_metadata(home / "building.parquet").row_group(0).column(0).compression == "ZSTD"
    blob = (home / "labels" / "core_training.json").read_bytes()
    assert json.loads(blob) == arts["core_training"][1]
    assert m["artifacts"]["core_training"] == {"version": 2, "sha256": __import__("hashlib").sha256(blob).hexdigest()}
    assert (home / "labels" / "truth.json").exists() and (home / "index" / "shards.parquet").exists()
    assert json.loads((home / "pools" / "draw.json").read_text("utf-8")) == {"name": "draw"}
    assert pq.read_table(home / "cuad" / "contracts.parquet").column_names == ["key", "text"] and m["cuad_sha256"]
    # a labelled document that session A never brought home stops the staging
    arts["core_training"] = (3, [{"key": "000_00000/0002:000"}])
    with pytest.raises(SystemExit, match="not in session A's building documents"):
        driver.stage_b(tmp_path / "stage2", arts)


def test_session_b_rents_nothing_until_its_inputs_exist(driver, monkeypatch, tmp_path):
    rented = []
    monkeypatch.setattr(driver.gpu, "STATE", tmp_path / "vm.json")
    monkeypatch.setattr(driver, "b_artifacts", lambda: {})
    monkeypatch.setattr(driver.gpu_ctl, "main", lambda argv: rented.append(argv))
    try:
        driver.use_session("B")
        with pytest.raises(SystemExit, match="session B cannot start yet"):
            driver.start(0)
    finally:
        driver.use_session("A")
    assert rented == []


def test_session_b_is_complete_only_with_every_result_and_the_whole_lake(driver, monkeypatch, tmp_path):
    try:
        driver.use_session("B")
        monkeypatch.setattr(driver, "HOME_DIR", tmp_path)
        assert set(driver.complete()) == set(driver.B_RESULTS)
        for p in driver.B_RESULTS:
            (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / p).write_text("{}", "utf-8")
        (tmp_path / "runs" / "trial" / "trial.json").write_text(json.dumps({"shards": 2, "skipped_done": 1}), "utf-8")
        lake = tmp_path / "runs" / "lake" / "v1" / "documents" / "000_00000"
        lake.mkdir(parents=True)
        for g in ("0001", "0002"):
            (lake / f"{g}.parquet").write_bytes(b"x")
        assert driver.complete() == ["lake v1 holds 2 shards, the trial wrote 3"]
        (lake / "0003.parquet").write_bytes(b"x")
        assert driver.complete() == []
    finally:
        driver.use_session("A")


def test_session_b_final_copy_brings_the_picked_tagger_only(driver, monkeypatch, tmp_path):
    monkeypatch.setattr(driver, "HOME_DIR", tmp_path)
    what = driver.final_b()
    assert "model.pt" not in what and what.startswith("--exclude=runs/trial/kind.bin")
    (tmp_path / "runs" / "tagger").mkdir(parents=True)
    (tmp_path / "runs" / "tagger" / "pick.json").write_text(json.dumps({"pick": "jhu-clsp/ettin-encoder-17m"}), "utf-8")
    assert driver.final_b().endswith(" runs/tagger/ettin-encoder-17m/model.pt")
    assert "--exclude=runs/reader/models" in what and "runs/lake" in what


def test_a_finished_chain_missing_a_result_is_deleted_after_a_few_copies(driver, monkeypatch, tmp_path):
    hub, sleeps = _Hub(), []
    monkeypatch.setattr(driver.gpu, "Cloud", lambda: hub)
    monkeypatch.setattr(driver.gpu, "STATE", tmp_path / "vm.json")
    monkeypatch.setattr(driver.gpu, "running_hours", lambda: 1.0)
    monkeypatch.setattr(driver.gpu, "spent", lambda: 0.0)
    monkeypatch.setattr(driver.gpu_ctl, "vm", lambda: {"id": 7, "ip": "203.0.113.9"})
    monkeypatch.setattr(driver, "session_hours", lambda vm_id: 1.0)
    monkeypatch.setattr(driver, "state", lambda: {"status": "done", "step": ""})
    monkeypatch.setattr(driver, "complete", lambda: ["runs/hard/hard.json"])
    monkeypatch.setattr(driver, "say", lambda msg: None)
    monkeypatch.setattr(driver, "bring", lambda ip, what, timeout=1800: 1)
    monkeypatch.setattr(driver.time, "sleep", lambda s: sleeps.append(s))
    assert driver.watch(3) == 3 and hub.deleted == [7]
    assert len(sleeps) == driver.FINAL_TRIES - 1


def test_unpack_reads_an_open_file_as_well_as_bytes(driver, tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("runs/trial/trial.json")
        info.size = 2
        tf.addfile(info, io.BytesIO(b"{}"))
    fh = tmp_path / "t.tar.gz"
    fh.write_bytes(buf.getvalue())
    with open(fh, "rb") as f:
        assert driver.unpack(f, tmp_path / "out") == 1
    assert (tmp_path / "out" / "runs" / "trial" / "trial.json").read_text() == "{}"


def test_keys_in_finds_document_keys_anywhere(driver):
    obj = {"000_00001/0002:003": 1, "x": ["000_00004/0005:006", {"y": "000_00007/0008"}], "z": "000_00009/0001:01"}
    assert driver.keys_in(obj) == {"000_00001/0002:003", "000_00004/0005:006"}


# ---- session C (D33)
def test_session_c_plans_the_gate_before_the_pass_and_fits_its_deadline_under_the_stop(driver, monkeypatch, tmp_path):
    monkeypatch.setattr(driver.gpu, "running_hours", lambda: 3.89)
    monkeypatch.setattr(driver.gpu, "STATE", tmp_path / "vm.json")  # not the live session's record
    driver.use_session("C")
    try:
        names = [s["name"] for s in driver.plan()["steps"]]
        assert names == ["setup", "kindclf", "topup", "reader", "devpass", "fit", "gate", "tiercost", "rehearse_pass",
                         "pass", "pages"]
        assert driver.SESSION_HOURS == pytest.approx(12.0 - 3.89 - driver.COPY_GRACE_HOURS - driver.C_MARGIN_HOURS)
        assert driver.SESSION_HOURS + 3.89 + driver.COPY_GRACE_HOURS <= config.VM_HARD_STOP_HOURS
    finally:
        driver.use_session("A")


def test_the_big_copy_takes_only_files_written_since_the_last_round(driver, monkeypatch, tmp_path):
    monkeypatch.setattr(driver, "HOME_DIR", tmp_path)
    clocks, listed, copied = iter([1000, 1600]), [], []
    monkeypatch.setattr(driver, "vm_clock", lambda ip: next(clocks))

    def remote_list(ip, what, since):
        listed.append((what, since))
        return [(5, "runs/lake/c/a.parquet"), (9, "runs/lake/c/b.parquet"), (4, "runs/pass/tier/001.parquet")]

    monkeypatch.setattr(driver, "remote_list", remote_list)
    monkeypatch.setattr(driver, "bring_list", lambda ip, paths, timeout=0: copied.append(sorted(paths)) or len(paths))
    assert driver.big_copy("203.0.113.9") == 3 and driver.big_copy("203.0.113.9") == 3
    assert listed[0] == (driver.BIG_C, 0) and listed[1] == (driver.BIG_C, 1000), "each round starts where the last did"
    assert len(copied) == 6 and sorted(p for g in copied[:3] for p in g) == sorted(
        ["runs/lake/c/a.parquet", "runs/lake/c/b.parquet", "runs/pass/tier/001.parquet"])
    assert json.loads((tmp_path / "runs" / "copy_since.json").read_text("utf-8")) == {"since": 1600}


def test_a_failed_stream_keeps_the_round_for_the_next_copy(driver, monkeypatch, tmp_path):
    monkeypatch.setattr(driver, "HOME_DIR", tmp_path)
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "copy_since.json").write_text(json.dumps({"since": 500}), encoding="utf-8")
    monkeypatch.setattr(driver, "vm_clock", lambda ip: 900)
    monkeypatch.setattr(driver, "remote_list", lambda ip, what, since: [(1, f"f{i}") for i in range(12)])
    done = []

    def bring_list(ip, paths, timeout=0):
        if "f0" in paths:
            raise driver.subprocess.SubprocessError("the copy's connection broke")
        done.append(len(paths))
        return len(paths)

    monkeypatch.setattr(driver, "bring_list", bring_list)
    with pytest.raises(driver.subprocess.SubprocessError):
        driver.big_copy("203.0.113.9")
    assert sum(done) == 10, "the other streams still ran to their end"
    assert json.loads((tmp_path / "runs" / "copy_since.json").read_text("utf-8")) == {"since": 500}


def test_files_are_dealt_to_streams_by_size_and_listed_once(driver, monkeypatch):
    groups = driver.split_by_size([(10, "a"), (1, "b"), (6, "c"), (5, "d"), (2, "e")], 2)
    assert sorted(map(sorted, groups)) == [["a", "e"], ["b", "c", "d"]]
    assert driver.split_by_size([(3, "x")], 6) == [["x"]], "never an empty stream"

    class _Out:
        returncode = 1
        stdout = "12 runs/pass/exam_keep.json\n7 runs/lake/c/a.parquet\n12 runs/pass/exam_keep.json\n__END__\n"

    monkeypatch.setattr(driver.subprocess, "run", lambda *a, **k: _Out())
    assert driver.remote_list("203.0.113.9", "runs", 0) == [(12, "runs/pass/exam_keep.json"),
                                                            (7, "runs/lake/c/a.parquet")]
    _Out.stdout = "12 runs/pass/exam_keep.json\n"  # cut off before the marker: a broken listing, never "no files"
    with pytest.raises(driver.subprocess.SubprocessError):
        driver.remote_list("203.0.113.9", "runs", 0)


def test_session_c_lists_what_it_lacks_before_renting_a_card(driver, monkeypatch, tmp_path):
    monkeypatch.setattr(driver, "B_RUNS", tmp_path / "b")
    lack = driver.c_missing({n: (1, {}) for n in driver.B_ARTIFACTS})
    assert "artifact programs_v2" in lack and "artifact hard_labels" in lack
    assert "session B's trial/dev_votes.jsonl" in lack and "session B's reader adapter" in lack
    assert "session B's tagger/none/model.pt" in lack, "no pick home yet: the tagger is missing too"


def test_session_c_is_complete_only_with_every_file_of_the_tier_and_every_full_shard(driver, monkeypatch, tmp_path):
    monkeypatch.setattr(driver, "HOME_DIR", tmp_path)
    prod = tmp_path / "runs" / "production"
    prod.mkdir(parents=True)
    for p in driver.C_RESULTS:
        (tmp_path / p).write_text("{}", encoding="utf-8")
    (prod / "pass.json").write_text(json.dumps({"pass": {"full_shards": 2}}), encoding="utf-8")
    tier = tmp_path / "runs" / "pass" / "tier"
    tier.mkdir(parents=True)
    for f in range(578):
        (tier / f"{f:03d}.parquet").write_bytes(b"x")
    docs = tmp_path / "runs" / "lake" / "c" / "documents" / "000_00000"
    docs.mkdir(parents=True)
    (docs / "0001.parquet").write_bytes(b"x")
    assert driver.c_complete() == ["tier holds 578 of 579 files", "lake c holds 1 shards, the pass wrote 2"]
    (tier / "578.parquet").write_bytes(b"x")
    (docs / "0002.parquet").write_bytes(b"x")
    assert driver.c_complete() == []
    import pyarrow as pa
    import pyarrow.parquet as pq

    texts = tmp_path / "runs" / "pass" / "exam_texts"  # D47: every exam document's text home
    texts.mkdir(parents=True)
    (texts.parent / "exam_keep.json").write_text(json.dumps({"s/1": ["s/1:001", "s/1:002"], "s/2": ["s/2:001"]}),
                                                 encoding="utf-8")
    pq.write_table(pa.table({"key": ["s/1:001", "s/1:002"], "text": ["a", "b"]}), texts / "s_1.parquet")
    assert driver.c_complete() == ["exam texts: 2 of 3 documents home"]
    pq.write_table(pa.table({"key": ["s/2:001"], "text": ["c"]}), texts / "s_2.parquet")
    assert driver.c_complete() == []


def test_session_c_keeps_its_deadline_when_the_driver_starts_again_mid_session(driver, monkeypatch, tmp_path):
    """D43: a live session C VM's own hours are left out of the running total, so a watch or resume started later
    finds the same deadline; the pass and the page reader get it in their commands."""
    now = 1_000_000.0
    created = now - 2 * 3600  # the C VM has run two hours
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"event": "create", "vm": 77, "t": created}) + "\n", encoding="utf-8")
    monkeypatch.setattr(driver.gpu, "LEDGER", ledger)
    state = tmp_path / "vm.json"
    state.write_text(json.dumps({"id": 77, "session": "C"}), encoding="utf-8")
    monkeypatch.setattr(driver.gpu, "STATE", state)
    monkeypatch.setattr(driver.gpu, "running_hours", lambda: 4.6 + 2.0)  # 4.6 before C, plus C's own two hours
    monkeypatch.setattr(driver.time, "time", lambda: now)
    driver.use_session("C")
    try:
        want = 12.0 - 4.6 - driver.COPY_GRACE_HOURS - driver.C_MARGIN_HOURS
        assert driver.SESSION_HOURS == pytest.approx(want)
        cmds = {s["name"]: s["command"] for s in driver.plan()["steps"]}
        deadline = created + want * 3600
        assert cmds["pass"].endswith(f"--deadline {deadline:.0f}") and cmds["pages"].endswith(f"--deadline {deadline:.0f}")
        assert "--deadline" not in cmds["devpass"]
    finally:
        driver.use_session("A")


def test_session_c2_runs_only_the_pass_and_sends_what_session_c_finished_d59(driver, monkeypatch, tmp_path):
    """D59: C2 plans setup, the reader's merge, the pass and the pages under the hours left; its stage holds session
    C's step results (not its votes), its kept exam rows, and the list of the 10M shards and tier files C finished."""
    import json

    monkeypatch.setattr(driver.gpu, "running_hours", lambda: 6.31)
    monkeypatch.setattr(driver.gpu, "STATE", tmp_path / "vm.json")
    c1 = tmp_path / "c1"
    for rel in ("production/gate.json", "production/kind.bin", "production/votes/a.jsonl",
                "production/kind_train.txt", "lake/c/documents/000_00001/0053.parquet",
                "lake/c/documents/000_00002/0007.parquet", "lake/c/fields/000_00001/0053.parquet",
                "pass/tier/001.parquet", "pass/tier/072.parquet", "pass/tier/001.json",
                "pass/exam_texts/000_00001_0053.parquet"):
        (c1 / rel).parent.mkdir(parents=True, exist_ok=True)
        (c1 / rel).write_text("x", encoding="utf-8")
    driver.use_session("C2")
    try:
        assert [s["name"] for s in driver.plan()["steps"]] == ["setup", "reader", "pass", "pages"]
        assert driver.SESSION_HOURS == pytest.approx(12.0 - 6.31 - driver.COPY_GRACE_HOURS - driver.C_MARGIN_HOURS)
        assert driver.pass_done(c1) == {"shards": ["000_00001/0053", "000_00002/0007"], "tier_files": [1, 72]}
        m = driver.stage_c2(tmp_path / "stage", c1)
        assert m == {"production_files": 2, "done_shards": 2, "done_tier_files": 2}
        stage = tmp_path / "stage" / "runs"
        assert sorted(p.name for p in (stage / "production").iterdir()) == ["gate.json", "kind.bin"]
        assert (stage / "pass" / "exam_texts" / "000_00001_0053.parquet").exists()
        assert json.loads((stage / "home" / "pass_done.json").read_text("utf-8"))["tier_files"] == [1, 72]
    finally:
        driver.use_session("A")
