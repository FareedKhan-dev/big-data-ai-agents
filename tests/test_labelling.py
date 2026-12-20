"""tests/test_labelling.py: the reader runner against a fake model host, and the development splits."""

import json
import re
import types

import httpx

from refinery import clients, config, labelling, readers
from refinery.readers import Doc


def test_the_development_halves_are_fixed_disjoint_and_the_review_set_comes_from_the_first():
    keys = [f"{s:03d}_00000/{s:04d}:{r:03d}" for s in range(30) for r in range(50)]
    a, b = labelling.dev_halves(keys)
    assert (a, b) == labelling.dev_halves(list(reversed(keys))), "the input order does not matter"
    assert len(a) == len(b) == 750 and not set(a) & set(b) and set(a) | set(b) == set(keys)
    assert labelling.review_set(keys) == a[:150]


def _host(answer_if=lambda n: True, skip=()):
    """A fake reader: the title is each document's first line; everything else is not stated."""
    def handler(request):
        sent = json.loads(request.content)
        found = re.findall(r'<document id="(D\d+)">\n(.*?)\n', sent["messages"][1]["content"])
        if not answer_if(len(found)):
            chunks = [{"choices": [{"delta": {"content": "{\"documents\": [{\"id\": \"D01\", \"ti"},
                                    "finish_reason": "length"}]}]
        else:
            docs = []
            for i, first in found:
                if first in skip:
                    continue
                e = {f: {"status": "not_stated", "value": None, "quote": None} for f in readers.CORE_FIELDS}
                e["title"] = {"status": "found", "value": first.title(), "quote": first}
                docs.append({"id": i, **e})
            call = {"index": 0, "id": "c", "function": {"name": "record_fields",
                                                        "arguments": json.dumps({"documents": docs})}}
            chunks = [{"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
    return handler


def _docs(n):
    return [Doc(key=f"000_00001/0001:{i:03d}", text=f"REPORT NUMBER {i}\nsome text") for i in range(n)]


def _qwen(tmp_path, handler):
    return clients.QwenClient(clients.Store(tmp_path / "m.sqlite"), transport=httpx.MockTransport(handler))


def test_every_document_comes_back_in_order_from_full_packs(tmp_path):
    docs = _docs(30)
    rows, log = labelling.label(_qwen(tmp_path, _host()), config.QFLASH, docs, role="core_labels")
    assert [r["key"] for r in rows] == [d.key for d in docs] and len(log) == 2
    assert all(r["title"]["status"] == "found" for r in rows) and rows[0]["title"]["value"] == "Report Number 0"


def test_a_cut_off_pack_is_asked_again_in_halves(tmp_path):
    docs = _docs(25)
    rows, log = labelling.label(_qwen(tmp_path, _host(answer_if=lambda n: n <= 8)), config.QFLASH, docs,
                                role="core_labels")
    assert all(r["title"]["status"] == "found" for r in rows)
    assert [x["docs"] for x in log if x["depth"] == 0] == [25] and max(x["depth"] for x in log) == 2
    assert all(r["pack"] <= 8 for r in rows), "every answer came from a pack small enough to finish"


def test_a_skipped_document_is_asked_again_alone(tmp_path):
    rows, log = labelling.label(_qwen(tmp_path, _host(skip={"REPORT NUMBER 3"})), config.QFLASH, _docs(5),
                                role="core_labels")
    assert [x["docs"] for x in log] == [5, 1] and log[0]["missing"] == 1
    assert rows[3]["title"]["status"] == "unresolved", "the fake skips it every time, so it stays unresolved"
    assert all(r["title"]["status"] == "found" for i, r in enumerate(rows) if i != 3)


def test_a_reader_that_never_answers_leaves_every_document_unresolved_never_dropped(tmp_path):
    rows, _ = labelling.label(_qwen(tmp_path, _host(answer_if=lambda n: False)), config.QFLASH, _docs(4),
                              role="core_labels")
    assert len(rows) == 4 and all(r[f]["status"] == "unresolved" for r in rows for f in readers.CORE_FIELDS)


def test_core_labels_carry_a_kind_from_the_list_and_nothing_else(tmp_path):
    kinds = [{"name": "meeting minutes", "definition": "records of a meeting", "includes": "", "excludes": ""},
             {"name": "other", "definition": "anything else", "includes": "", "excludes": ""}]

    def handler(request):
        sent = json.loads(request.content)
        item = sent["tools"][0]["function"]["parameters"]["properties"]["documents"]["items"]
        assert item["properties"]["kind"]["enum"] == ["meeting minutes", "other"]
        assert "meeting minutes: records of a meeting" in sent["messages"][0]["content"]
        found = re.findall(r'<document id="(D\d+)">\n(.*?)\n', sent["messages"][1]["content"])
        docs = []
        for i, first in found:
            e = {f: {"status": "not_stated", "value": None, "quote": None} for f in readers.CORE_FIELDS}
            docs.append({"id": i, "kind": "bogus" if first.endswith("2") else "meeting minutes", **e})
        call = {"index": 0, "id": "c", "function": {"name": "record_fields", "arguments": json.dumps({"documents": docs})}}
        chunk = {"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n").encode())

    rows, _ = labelling.label(_qwen(tmp_path, handler), config.QFLASH, _docs(4), role="core_labels", kinds=kinds)
    assert [r["kind"] for r in rows] == ["meeting minutes", "meeting minutes", None, "meeting minutes"]


def test_a_broken_list_is_salvaged_without_asking_again(tmp_path):
    """27B's list, sent as a string, closed after one entry and reopened as a new key (D22)."""
    def handler(request):
        sent = json.loads(request.content)
        found = re.findall(r'<document id="(D\d+)">\n(.*?)\n', sent["messages"][1]["content"])
        ents = []
        for i, first in found:
            e = {f: {"status": "not_stated", "value": None, "quote": None} for f in readers.CORE_FIELDS}
            e["title"] = {"status": "found", "value": first.title(), "quote": first}
            ents.append({"id": i, **e})
        inner = json.dumps(ents[:1]) + ', "documents": ' + json.dumps(ents[1:])
        call = {"index": 0, "id": "c", "function": {"name": "record_fields",
                                                    "arguments": json.dumps({"documents": inner})}}
        chunks = [{"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
    docs = _docs(5)
    rows, log = labelling.label(_qwen(tmp_path, handler), config.Q27B, docs, role="core_labels")
    assert len(log) == 1 and log[0]["salvaged"] == 4 and log[0]["missing"] == 0
    assert all(r["title"]["status"] == "found" for r in rows)


def test_a_replay_that_cannot_ask_again_keeps_what_it_has(monkeypatch):
    """In a cache-only replay a re-ask the cache never saw is skipped, never paid for (D22)."""
    calls = []

    def fake_ask(qwen, model, pack, role, run, spec):
        calls.append(len(pack))
        if len(calls) > 1:
            raise clients.CacheMiss("not in the cache")
        e = {f: {"status": "not_stated", "value": None, "quote": None} for f in readers.CORE_FIELDS}
        e["title"] = {"status": "found", "value": "Report Number 0", "quote": "REPORT NUMBER 0"}
        args = {"documents": [{"id": "D01", **e}]}
        reply = types.SimpleNamespace(ok=True, stop_reason="tool_calls", cached=True)
        return reply, {"name": "record_fields", "arguments": args, "raw": json.dumps(args)}

    monkeypatch.setattr(labelling, "_ask", fake_ask)
    log = []
    rows = labelling._label_pack(None, config.QFLASH, _docs(3), "core_labels", "t", 0, log, labelling.core_spec())
    assert rows[0]["title"]["status"] == "found" and rows[1]["title"]["status"] == "unresolved"
    assert calls == [3, 2] and any(x.get("not_asked") for x in log)
