"""tests/test_loop3_driver.py: loop 3's driver from session B's hard documents to version 2's programs, on a temporary
Conductor and a fake model host (no network, no keys). The programs run for real in the sandbox."""

import importlib.util
import json
import re

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from refinery import clients, config, labelling, loop2
from refinery.conductor import Conductor

from test_loop2 import FIXED_DATE, GOOD_NUMBER, KIND, SCHEMA, WRONG_DATE, _doc


@pytest.fixture(scope="module")
def l3():
    spec = importlib.util.spec_from_file_location("loop3_driver", config.ROOT / "scripts" / "loop3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text(i):
    return f"CITY BUILDING PERMIT\nPermit No. B-{2000 + i}\nIssued June {i % 28 + 1}, 2019\nWork: new\n"


def _host(seen):
    def handler(request):
        sent = json.loads(request.content)
        tool = sent["tools"][0]["function"]["name"]
        seen.append(tool)
        user = sent["messages"][-1]["content"]
        blocks = re.findall(r'<document id="(D\d+)">\n(.*?)\n</document>', user, flags=re.S)
        if tool == "record_fields":
            docs = []
            for i, t in blocks:
                m = re.search(r"June \d+, 2019", t)
                day = int(m.group(0).split()[1].rstrip(","))
                none = {"status": "not_stated", "value": None, "quote": None}
                docs.append({"id": i, "kind": "building permit", "title": none, "authors": none, "issuer": none,
                             "identifier": none, "place": none,
                             "date": {"status": "found", "value": f"2019-06-{day:02d}", "quote": m.group(0)}})
            args = {"documents": docs}
        elif tool == "record_kind_fields":
            args = {"documents": [{"id": i, "permit_number": {"status": "found", "value": re.search(
                r"B-\d+", t).group(0), "quote": re.search(r"Permit No\. B-\d+", t).group(0)}} for i, t in blocks]}
        elif tool == "record_ticket":
            args = {"type": "program_gap", "cause": "it returns a fixed year", "documents": ["F01", "F02"],
                    "action": "parse the printed date"}
        elif tool == "record_review":
            args = {"programs": [{"name": "dates", "cause": "a fixed year", "changes": "parse the date"}]}
        else:  # write_programs
            args = {"programs": [GOOD_NUMBER, FIXED_DATE]}
        call = {"index": 0, "id": "c", "function": {"name": tool, "arguments": json.dumps(args)}}
        chunks = [{"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}]
        body = "".join(f"data: {json.dumps(x)}\n\n" for x in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
    return handler


def test_hard_labels_tickets_and_repairs_end_to_end(l3, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STOP_FILE", tmp_path / "STOP")
    monkeypatch.setattr(l3, "OUT", tmp_path / "loop3")
    c = Conductor(tmp_path / "c.sqlite", tmp_path / "art")
    store = clients.Store(tmp_path / "m.sqlite")
    seen = []
    qwen = clients.QwenClient(store, transport=httpx.MockTransport(_host(seen)))
    # version 1 and what loop 2 left: one kind, its pools and labels, two programs (one returns a fixed year)
    pool = [_doc(i) for i in range(12)]
    monkeypatch.setattr(labelling, "load_pool", lambda name, path=None, keys=None:
                        [d for d, _, _ in pool if keys is None or d.key in set(keys)])
    names = [f.name for f in loop2.fields_for(SCHEMA)]
    progs, refused = loop2.to_programs({"programs": [GOOD_NUMBER, WRONG_DATE]}, KIND["name"], names, set(), 1)
    assert not refused
    c.put_artifact("kinds_final", {"kinds": [KIND], "mapping": {}, "counts": {}})
    c.put_artifact("schemas", [{**SCHEMA, "problems": [], "rounds": []}])
    c.put_artifact("programs", {KIND["name"]: {"programs": [{"program": json.loads(p.to_json())} for p in progs]}})
    c.put_artifact("kind_pools", {KIND["name"]: {"engineer": [f"p{i}" for i in range(8)],
                                                 "repairs": [f"p{i}" for i in range(8, 12)], "sealed": []}})
    c.put_artifact("core_training", [{"key": d.key, **core} for d, core, _ in pool])
    c.put_artifact("kind_labels", {KIND["name"]: {"a": [{"key": d.key, **k} for d, _, k in pool], "b": []}})
    # session B's hard documents: version 1 accepted a wrong year for every date
    hard = [{"key": f"h{i:03d}", "text": _text(i), "page_ends": None, "date": "2024-01-01", "extractor": "docling",
             "is_truncated": False, "kind": KIND["name"], "kind_p": 0.9, "failed": False,
             "v1": json.dumps({"date": {"kind_field": False, "status": "accepted", "value": "1999"}})}
            for i in range(60)]
    pq.write_table(pa.Table.from_pylist(hard), tmp_path / "hard.parquet")
    hard = l3.load_hard(tmp_path / "hard.parquet")

    l3.step_labels(c, store, qwen, hard)
    lab = c.artifact("hard_labels")[1]
    assert len(lab["core"]) == 60 and all(r["date"]["status"] == "found" for r in lab["core"])
    assert len(lab["kind"][KIND["name"]]) == l3.KIND_SAMPLE and lab["schemas"] == 1

    l3.step_tickets(c, store, qwen, hard)
    t = c.artifact("tickets")[1]
    # version 1 stored a wrong year for every date, and no permit number for the 40 with kind labels
    assert [(g["field"], g["outcome"], g["n"]) for g in t["clusters"]] == [("date", "wrong", 60),
                                                                           ("permit_number", "missed", 40)]
    assert [x["type"] for x in t["tickets"]] == ["program_gap"] * 2 and len(t["tickets"][0]["documents"]) == 2
    assert t["table"]["date"]["wrong"] == 60 and t["table"]["kind"]["right"] == 60

    l3.step_repairs(c, store, qwen, hard)
    rel = c.artifact("programs_v2")[1]
    o = rel["programs"][KIND["name"]]
    assert o["repaired"] and o["after"]["dates"] > o["before"]["dates"]
    assert {p["program"]["name"]: p["program"]["version"] for p in o["programs"]} == {"numbers": 1, "dates": 2}
    assert rel["page_priority"] == [] and rel["sub_kinds"] == []

    l3.step_report(c)
    text = (tmp_path / "loop3" / "report.md").read_text("utf-8")
    assert "program_gap" in text and "dates (version 2)" in text
    # every step resumes without asking again
    n = len(seen)
    l3.step_labels(c, store, qwen, hard)
    l3.step_tickets(c, store, qwen, hard)
    l3.step_repairs(c, store, qwen, hard)
    assert len(seen) == n


def test_a_kind_is_repaired_only_when_a_program_changed():
    import importlib.util

    from refinery import config

    spec = importlib.util.spec_from_file_location("loop3_script_r", config.ROOT / "scripts" / "loop3.py")
    l3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(l3)
    v1 = [{"program": {"name": "dates", "version": 3, "patterns": {"d": "x"}}}]
    assert not l3.repaired(v1, [{"program": {"name": "dates", "version": 3, "patterns": {"d": "x"}}}]), \
        "loop 2's version 3 kept as it was"
    assert l3.repaired(v1, [{"program": {"name": "dates", "version": 4, "patterns": {"d": "y"}}}])

