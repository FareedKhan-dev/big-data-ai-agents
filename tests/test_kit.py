"""tests/test_kit.py: the modules copied from earlier projects, checked again here (no network, no keys)."""

import json
import math

import pytest

from refinery import clients, config, gpu, sandbox, stats


# ---- the GPU ledger -----------------------------------------------------------------------------------------

def _ledger(tmp_path, events):
    p = tmp_path / "ledger.jsonl"
    p.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return p


def test_running_hours_sum_only_running_intervals(tmp_path):
    p = _ledger(tmp_path, [
        {"t": 0, "event": "create", "vm": 1, "usd_per_hour": 0.4},
        {"t": 3600, "event": "delete", "vm": 1},             # session A: 1 h
        {"t": 7200, "event": "create", "vm": 2, "usd_per_hour": 0.4},
        {"t": 9000, "event": "delete", "vm": 2},             # session B, cut short: 0.5 h
    ])
    assert gpu.running_hours(p, now=99999) == pytest.approx(1.5)
    assert gpu.spent(p, now=99999) == pytest.approx(1.5 * (0.4 + gpu.PUBLIC_IP_USD))


def test_check_hours_refuses_past_the_cap(tmp_path, monkeypatch):
    assert config.VM_HARD_STOP_HOURS == 12.0  # the budget the plan was approved with
    p = _ledger(tmp_path, [{"t": 0, "event": "create", "vm": 1, "usd_per_hour": 0.4},
                           {"t": 11.5 * 3600, "event": "delete", "vm": 1}])
    monkeypatch.setattr(gpu, "LEDGER", p)
    gpu.check_hours(0.4)  # 11.9 h: allowed
    with pytest.raises(gpu.GpuHoursExceeded):
        gpu.check_hours(0.6)  # 12.1 h: refused


def test_spot_first_and_only_the_card_asked_for(monkeypatch):
    hub = object.__new__(gpu.Cloud)  # no key is read
    monkeypatch.setattr(hub, "stock", lambda: {"RTX-A6000-spot": 1, "RTX-A6000": 2, "L40-spot": 3, "L40": 1})
    assert hub.choose() == ("A6000-spot", 0.40)
    assert hub.choose(spot_ok=False) == ("A6000", 0.50)


def test_every_vm_command_knows_it_runs_on_the_vm():
    line = gpu.detached_line("probe", "python3 x.py")
    assert "export PR_ON_VM=1" in line and "{ setsid nohup python3 x.py > logs/probe.log" in line
    assert gpu.HOME == "~/pr" and gpu.NAME_PREFIX == "pr-"


# ---- no big work on the laptop (D5) --------------------------------------------------------------------------

def test_the_size_guard_refuses_501_documents_off_the_vm(monkeypatch):
    monkeypatch.delenv("PR_ON_VM", raising=False)
    config.size_guard(500, "split")
    with pytest.raises(config.TooBigForThisPC):
        config.size_guard(501, "split")
    monkeypatch.setenv("PR_ON_VM", "1")
    config.size_guard(10_000_000, "split")


# ---- statistics, against cases worked on paper --------------------------------------------------------------

def test_mcnemar_by_hand():
    a = [1] * 10 + [0] * 2 + [1] * 30 + [0] * 58
    b = [0] * 10 + [1] * 2 + [1] * 30 + [0] * 58
    r = stats.mcnemar_exact(a, b)
    assert (r["a_only"], r["b_only"], r["discordant"]) == (10, 2, 12)
    assert r["p_one_sided"] == pytest.approx(sum(math.comb(12, i) for i in range(10, 13)) / 2 ** 12)
    assert r["p_two_sided"] == pytest.approx(2 * sum(math.comb(12, i) for i in range(0, 3)) / 2 ** 12)


def test_wilson_and_kappa():
    lo, hi = stats.wilson(45, 100)
    assert lo == pytest.approx(0.3561, abs=1e-3) and hi == pytest.approx(0.5476, abs=1e-3)
    assert stats.cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0


# ---- the budget guard ------------------------------------------------------------------------------------------

def test_the_plans_caps_are_the_configured_ones():
    total, subcaps = config.BUDGETS["qwen"]
    assert total == 1000.0 and sum(subcaps.values()) == pytest.approx(980.0)
    total, subcaps = config.BUDGETS["claude"]
    assert total == 12.0 and sum(subcaps.values()) <= total


def test_guard_refuses_past_caps(tmp_path, monkeypatch):
    store = clients.Store(tmp_path / "m.sqlite")
    monkeypatch.setattr(config, "STOP_FILE", tmp_path / "STOP")
    clients.guard(store, "qwen", "probe", 0.5)
    store.record(provider="qwen", role="probe", cost=config.QWEN_SUBCAPS["probe"] - 0.2)
    with pytest.raises(clients.BudgetExceeded):
        clients.guard(store, "qwen", "probe", 0.5)  # 0.3 left of the probe sub-cap
    clients.guard(store, "qwen", "kinds", 0.5)
    with pytest.raises(clients.BudgetExceeded):
        clients.guard(store, "qwen", "unknown-stage", 0.2)
    (tmp_path / "STOP").write_text("x", encoding="utf-8")
    with pytest.raises(clients.Stopped):
        clients.guard(store, "qwen", "kinds", 0.2)


def test_cache_only_never_spends(tmp_path, monkeypatch):
    store = clients.Store(tmp_path / "m.sqlite")
    monkeypatch.setattr(config, "STOP_FILE", tmp_path / "STOP")
    clients.set_cache_only(True)
    try:
        with pytest.raises(clients.CacheMiss):
            clients.guard(store, "claude", "gold", 0.001)
    finally:
        clients.set_cache_only(False)


def test_stringified_json_is_decoded_only_where_the_schema_asks_for_a_container():
    """Qwen3.8-27B sent {"documents": "[{...}]"} in the probe (D19)."""
    schema = {"type": "object", "properties": {"documents": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "string"}, "title": {"type": "object"}}}}}}
    raw = json.dumps({"documents": json.dumps([{"id": "D01", "title": json.dumps({"status": "found"})}])})
    args, err = clients._parse_arguments(raw)
    assert err == "" and isinstance(args["documents"], str)
    out = clients.coerce(args, schema)
    assert out == {"documents": [{"id": "D01", "title": {"status": "found"}}]}
    # strings the schema wants as strings stay strings, even when they look like JSON
    assert clients.coerce({"id": "[1]"}, {"type": "object", "properties": {"id": {"type": "string"}}}) == {"id": "[1]"}
    # a string that is not valid JSON, or the wrong container, is left for the caller's checks to refuse
    assert clients.coerce("[not json", {"type": "array"}) == "[not json"
    assert clients.coerce('{"a": 1}', {"type": "array"}) == '{"a": 1}'
    assert clients._tool_schemas([{"type": "function", "function": {"name": "t", "parameters": schema}}]) == {"t": schema}


def test_a_wrapped_slot_is_unwrapped_and_fields_written_inside_a_sibling_move_up():
    """27B sent "authors": [{...}]; Flash-Next left "title" open, so the next fields sat inside it (D22)."""
    slot = {"type": "object", "properties": {"status": {"type": "string"}, "value": {}, "quote": {}}}
    doc = {"type": "object", "properties": {"id": {"type": "string"}, "title": slot, "authors": slot, "date": slot}}
    schema = {"type": "object", "properties": {"documents": {"type": "array", "items": doc}}}
    a = {"status": "found", "value": ["Pankaj Kumar Salodia"], "quote": "Pankaj Kumar Salodia"}
    notes = []
    out = clients.coerce({"documents": [{"id": "D01", "authors": [a]}]}, schema, notes)
    assert out["documents"][0]["authors"] == a and notes == ["unwrapped"]
    t = {"status": "found", "value": "50 SWIM TIPS", "quote": "50 SWIM TIPS"}
    d = {"status": "found", "value": "2012", "quote": "First Published in 2012"}
    notes = []
    out = clients.coerce({"documents": [{"id": "D02", "title": {**t, "authors": a, "date": d}}]}, schema, notes)
    assert out["documents"][0] == {"id": "D02", "title": t, "authors": a, "date": d}
    assert notes == ["hoisted", "hoisted"]
    # a key the parent already holds stays where it is, and a key the parent has no place for is left alone
    out = clients.coerce({"documents": [{"id": "D03", "title": {**t, "date": d, "note": 1}, "date": t}]}, schema, [])
    assert out["documents"][0]["date"] == t and out["documents"][0]["title"]["date"] == d
    assert out["documents"][0]["title"]["note"] == 1
    # a list of two objects is not a wrapped slot
    two = clients.coerce({"documents": [{"id": "D04", "authors": [a, a]}]}, schema, [])
    assert two["documents"][0]["authors"] == [a, a]
    # a word in a one-item list ("status": ["found"]), never an author list, which is an array by its schema
    s = {"type": "object", "properties": {"status": {"type": "string"}, "value": {"type": ["array", "null"]}}}
    notes = []
    assert clients.coerce({"status": ["found"], "value": ["A B"]}, s, notes) == {"status": "found", "value": ["A B"]}
    assert notes == ["unwrapped"]


def test_brackets_out_of_order_are_repaired_and_noted():
    # 27B's probe answer ended '}]}]' where '}}]' belongs (D19)
    bad = '[{"id": "D01", "place": {"status": "found", "quote": "a ] and a } in a string"}]}]'
    assert json.loads(clients.repair_json(bad)) == [
        {"id": "D01", "place": {"status": "found", "quote": "a ] and a } in a string"}}]
    assert json.loads(clients.repair_json('{"a": [1, 2')) == {"a": [1, 2]}  # cut off: closed at the end
    assert json.loads(clients.repair_json('{"a": "cut')) == {"a": "cut"}
    assert clients.repair_json('{"a": 1}') == '{"a": 1}'
    schema = {"type": "object", "properties": {"documents": {"type": "array"}}}
    notes = []
    out = clients.coerce({"documents": "\n" + bad + "\n"}, schema, notes)
    assert out["documents"][0]["place"]["status"] == "found" and notes == ["repaired"]
    notes = []
    args, err = clients._parse_arguments('{"documents": [{"id": "D01"}}', notes)
    assert err == "" and args == {"documents": [{"id": "D01"}]} and notes == ["repaired"]
    args, err = clients._parse_arguments('not json at all', [])
    assert args == {} and "not valid JSON" in err
    # an object left open before the next element of the list (Flash-Next, D20)
    open_obj = '[{"id": "D11", "place": {"status": "found", "quote": "a, {b"}, {"id": "D12"}]'
    assert json.loads(clients.repair_json(open_obj)) == [
        {"id": "D11", "place": {"status": "found", "quote": "a, {b"}}, {"id": "D12"}]
    # a trailing comma, and text after the list has closed (27B, D20)
    assert json.loads(clients.repair_json('[{"id": "D01", "a": 1}, ]')) == [{"id": "D01", "a": 1}]
    assert json.loads(clients.repair_json('[{"id": "D01", "p": {"s": 1}], "issuers": []}')) == [{"id": "D01", "p": {"s": 1}}]


def test_a_tool_call_written_as_text_is_recovered_only_when_it_fits_the_tool():
    schema = {"type": "object", "properties": {"documents": {"type": "array", "items": {"type": "object"}}}}
    one = {"record_fields": schema}
    invoke = ('<pre>\n<invoke name="record_fields">\n<parameter name="documents">[{"id": "D01"}]</parameter>\n'
              '</invoke>\n</pre>')
    assert clients.recover_call(invoke, one) == {"name": "record_fields", "arguments": {"documents": '[{"id": "D01"}]'}}
    assert clients.recover_call('Here you are: [{"id": "D01"}, {"id": "D02"}]', one) == \
        {"name": "record_fields", "arguments": {"documents": [{"id": "D01"}, {"id": "D02"}]}}
    assert clients.recover_call('{"documents": [{"id": "D01"}]} done', one)["arguments"] == {"documents": [{"id": "D01"}]}
    # a fragment, an unrelated object, another tool's name, or two tools offered: nothing is recovered
    assert clients.recover_call('id": "D24", "title": {"status": "found"}', one) is None
    assert clients.recover_call('{"status": "found"}', one) is None
    assert clients.recover_call('<invoke name="other"><parameter name="documents">[]</parameter></invoke>', one) is None
    assert clients.recover_call('[{"id": "D01"}]', {**one, "t2": schema}) is None
    # through the reply builder: marked as recovered, and decoded by the schema
    acc = {"text": invoke, "calls": [], "stop": "stop", "reasoning": ""}
    r = clients.QwenClient._reply(acc, "m", "probe", 1.0, True, 0.0, 0, one)
    assert r.tool_calls[0]["recovered"] and r.tool_calls[0]["arguments"] == {"documents": [{"id": "D01"}]}


# ---- the sandbox -----------------------------------------------------------------------------------------------

def test_sandbox_blocks_imports_and_times_out():
    r = sandbox.run_python("import socket\nprint(1)", allow={"math"})
    assert r.blocked == "imports" and "socket" in r.stderr
    r = sandbox.run_python("while True:\n    pass\n", timeout=1.0)
    assert r.timed_out
    r = sandbox.run_python("import math\nprint(math.sqrt(16))", allow={"math"})
    assert r.returncode == 0 and r.stdout.strip() == "4.0"
