"""tests/test_kind_schemas.py: the driver from the final kinds to labelled kind fields, on a temporary Conductor and a
fake model host (no network, no keys)."""

import importlib.util
import json
import re

import httpx
import pytest

from refinery import clients, config, kinds, labelling
from refinery.conductor import Conductor
from refinery.readers import Doc


@pytest.fixture(scope="module")
def ks():
    spec = importlib.util.spec_from_file_location("kind_schemas", config.ROOT / "scripts" / "kind_schemas.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _field(name, typ="identifier"):
    return {"name": name, "type": typ, "description": f"the {name}", "cleaning": "as printed",
            "evidence": name, "not_stated": "not printed"}


ARCH = [_field("permit_number"), _field("issue_date", "date"), _field("valuation", "money"), _field("parcel_id")]


def _host(seen):
    def handler(request):
        sent = json.loads(request.content)
        seen.append(sent)
        tool = sent["tools"][0]["function"]["name"]
        user = sent["messages"][1]["content"]
        ids = re.findall(r'<document id="(D\d+)">', user)
        if tool == "merge_kinds":
            args = {"decisions": []}
        elif tool == "record_schema":
            args = {"fields": ARCH}
        elif tool == "record_gaps":
            args = {"documents": [{"id": i, "gaps": []} for i in ids]}
        else:  # record_kind_fields
            args = {"documents": [{"id": i, **{f["name"]: {"status": "not_stated", "value": None, "quote": None}
                                               for f in ARCH}} for i in ids]}
        call = {"index": 0, "id": "c", "function": {"name": tool, "arguments": json.dumps(args)}}
        chunks = [{"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
    return handler


def test_pools_schemas_and_labels_end_to_end(ks, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STOP_FILE", tmp_path / "STOP")
    c = Conductor(tmp_path / "c.sqlite", tmp_path / "art")
    store = clients.Store(tmp_path / "m.sqlite")
    seen = []
    qwen = clients.QwenClient(store, transport=httpx.MockTransport(_host(seen)))
    old = [{"name": "permit", "definition": "a building permit.", "notes": ["N0001"]},
           {"name": "permit renewal", "definition": "a renewal.", "notes": ["N0002"]},
           {"name": kinds.OTHER, "definition": "none of the others.", "notes": []}]
    training = [{"key": f"t{i:04d}", "kind": "permit" if i < 170 else ("permit renewal" if i < 180 else None)}
                for i in range(200)]
    c.put_artifact("kinds", old)
    c.put_artifact("core_training", training)
    c.put_artifact("survey_notes", [{"ok": True, "facts": ["permit number"]}, {"ok": False, "facts": ["x"]},
                                    {"ok": True, "facts": ["renewal date"]}])
    docs = {r["key"]: Doc(key=r["key"], text=f"PERMIT {r['key']}\nPermit No. B-1") for r in training}
    monkeypatch.setattr(labelling, "load_pool", lambda pool, path=None, keys=None: [docs[k] for k in sorted(keys)])

    ks.step_merge(c, store, qwen)  # 'permit renewal' has 10 < 160 documents: it is merged
    final, mapping = ks.final_kinds(c)
    assert [k["name"] for k in final] == ["permit", kinds.OTHER] and mapping["permit renewal"] == kinds.OTHER

    pools = ks.step_pools(c)
    assert list(pools) == ["permit"] and pools["permit"]["available"] == 170
    p = pools["permit"]
    assert (len(p["engineer"]), len(p["repairs"]), len(p["sealed"])) == (100, 30, 30)
    assert len(set(p["engineer"] + p["repairs"] + p["sealed"])) == 160

    ks.step_schemas(c, store, qwen)
    sch = c.artifact("schemas")[1]
    assert [s["kind"] for s in sch] == ["permit"] and [f["name"] for f in sch[0]["fields"]] == [f["name"] for f in ARCH]
    assert [r["docs"] for r in sch[0]["rounds"]] == [16, 8]
    arch = next(m for m in seen if m["tools"][0]["function"]["name"] == "record_schema")
    assert "permit number" in arch["messages"][1]["content"]  # the survey's facts of its notes (usable notes only)
    assert "renewal date" not in arch["messages"][1]["content"]

    ks.step_labels(c, store, qwen)
    lab = c.artifact("kind_labels")[1]["permit"]
    assert len(lab["a"]) == 160 and len(lab["b"]) == 30
    assert all(r["permit_number"]["status"] == "not_stated" for r in lab["a"])
    # a rerun plans nothing new and asks nothing new
    n = len(seen)
    ks.step_schemas(c, store, qwen)
    assert len(seen) == n


def test_a_step_does_not_start_when_its_worst_case_does_not_fit(ks, tmp_path):
    store = clients.Store(tmp_path / "m.sqlite")
    for _ in range(395):  # 79.0 of the 80 'kinds' credits spent
        store.record(provider="qwen", model=config.QMAX37, role="kinds", run="", status=200, cached=0, cost=0.2,
                     latency_s=0.0, attempts=1)
    with pytest.raises(SystemExit):
        ks.fits(store, "kinds", ks.schema_worst(2), "schemas")
    ks.fits(store, "kinds", 0.5, "merge")  # one Max request still fits


def test_the_contract_repair_then_my_review_drops_then_a_refill(ks, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STOP_FILE", tmp_path / "STOP")
    c = Conductor(tmp_path / "c.sqlite", tmp_path / "art")
    store = clients.Store(tmp_path / "m.sqlite")
    keys = [f"t{i:04d}" for i in range(160)]
    docs = {k: Doc(key=k, text=f"PERMIT {k}\nPermit No. B-1") for k in keys}
    monkeypatch.setattr(labelling, "load_pool", lambda pool, path=None, keys=None: [docs[k] for k in sorted(keys)])
    c.put_artifact("kinds", [{"name": "permit", "definition": "a building permit.", "notes": ["N0001"]}])
    c.put_artifact("survey_notes", [{"ok": True, "facts": ["permit number"]}])
    c.put_artifact("kinds_final", {"kinds": [{"name": "permit", "definition": "a building permit."}],
                                   "mapping": {"permit": "permit"}, "counts": {"permit": 160}})
    c.put_artifact("kind_pools", {"permit": {"available": 160, "engineer": keys[:100], "repairs": keys[100:130],
                                             "sealed": keys[130:]}})
    work = dict(_field("work_type", "enum"), values=["new", "repair"], not_stated="new")
    religion = dict(_field("owner_religion", "text"), description="the owner's religion")
    v1 = [_field("permit_number"), work, religion, _field("valuation", "money"), _field("parcel_id")]
    c.put_artifact("schemas", [{"kind": "permit", "fields": v1, "problems": [], "rounds": []}])
    fixed = dict(work, not_stated="no work type is ticked")
    seen = []

    def handler(request):
        sent = json.loads(request.content)
        system = sent["messages"][0]["content"]
        seen.append(system)
        if "fix the fields" in system:            # the repair
            args = {"fields": [fixed]}
        else:                                      # the refill
            args = {"fields": [_field("inspection_date", "date"),
                               dict(_field("item_price", "money"), description="the price of each item")]}
        call = {"index": 0, "id": "c", "function": {"name": "record_schema", "arguments": json.dumps(args)}}
        chunks = [{"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}]
        body = "".join(f"data: {json.dumps(x)}\n\n" for x in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())

    qwen = clients.QwenClient(store, transport=httpx.MockTransport(handler))
    ks.step_repair(c, store, qwen)
    v, sch = c.artifact("schemas")
    assert v == 2 and len(seen) == 1
    assert [f["name"] for f in sch[0]["fields"]] == ["permit_number", "valuation", "parcel_id", "work_type"]
    assert sch[0]["contract"]["findings"] == {"work_type": ["not_stated"], "owner_religion": ["private"]}
    assert sch[0]["contract"]["dropped"] == {"owner_religion": "left out for private"}

    monkeypatch.setattr(ks, "AFTER_REPAIR", {("permit", "valuation"): "my reason", ("permit", "parcel_id"): "mine"})
    ks.step_refill(c, store, qwen)
    v, sch = c.artifact("schemas")
    assert v == 3 and len(seen) == 2 and "this kind keeps the fields listed below" in seen[1]
    assert [f["name"] for f in sch[0]["fields"]] == ["permit_number", "work_type", "inspection_date"]
    k = sch[0]["contract"]
    assert k["review_dropped"] == {"valuation": "my reason", "parcel_id": "mine"}
    assert k["refill"]["dropped"] == {"item_price": "breaks one_value"}
    assert k["findings"] == {"work_type": ["not_stated"], "owner_religion": ["private"]}   # the repair's record kept
    with pytest.raises(SystemExit):
        ks.step_refill(c, store, qwen)            # refills once
    with pytest.raises(SystemExit):
        ks.step_repair(c, store, qwen)            # a rerun never rebuilds v2 over the review and the refill
    assert c.artifact("schemas")[0] == 3 and len(seen) == 2


def test_coverage_keeps_fields_the_labels_state_often_and_drops_rare_ones_and_core_repeats(ks, tmp_path):
    c = Conductor(tmp_path / "c.sqlite", tmp_path / "art")
    f = {"name": "x", "type": "text", "description": "d", "cleaning": "c", "evidence": "e", "not_stated": "n"}
    fields = [dict(f, name="often"), dict(f, name="rare"), dict(f, name="same_as_title"),
              dict(f, name="effective", type="date")]
    c.put_artifact("schemas", [{"kind": "permit", "fields": fields, "problems": [], "rounds": [],
                                "contract": {"refill": None}},
                               {"kind": "flyer", "fields": [], "problems": [], "rounds": [],
                                "contract": {"refill": None}}])

    def slot(found, value=None):
        return {"status": "found", "value": value} if found else {"status": "not_stated", "value": None}

    rows, core = [], []
    for i in range(100):
        key = f"k{i:03d}"
        rows.append({"key": key, "often": slot(i < 20, f"value {i}"), "rare": slot(i < 5, "r"),
                     "same_as_title": slot(i < 30, f"Permit {i}"),
                     "effective": slot(i < 20, "2024-01-01" if i % 2 else "2023-05-05")})
        core.append({"key": key, "title": slot(True, f"Permit {i}"), "date": slot(True, "2024-01-01")})
    c.put_artifact("kind_labels", {"permit": {"a": rows, "b": []}})
    c.put_artifact("core_training", core)
    ks.step_coverage(c)
    v, sch = c.artifact("schemas")
    assert v == 2 and [f["name"] for f in sch[0]["fields"]] == ["often", "effective"]
    cov = sch[0]["coverage"]["fields"]
    assert cov["rare"]["why"] == "found in 5 of 100, under 10"
    assert cov["same_as_title"]["repeats"] == {"core": "title", "same": 30, "both": 30}
    assert cov["effective"]["repeats"] is None and cov["often"]["found"] == 20
    assert sch[1]["fields"] == [] and sch[1]["coverage"]["fields"] == {}
    with pytest.raises(SystemExit):
        ks.step_coverage(c)  # once only
