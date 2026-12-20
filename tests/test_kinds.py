"""tests/test_kinds.py: loop 1 (Surveyor, Taxonomist, critics) against a fake model host."""

import json
import re

import httpx

from refinery import clients, kinds
from refinery.readers import Doc

NAMES = [f"kind {i:02d}" for i in range(25)]


def _host(n_notes=50, critic_b_off=0.0, skip_note=None):
    """Answers whichever tool the request offers; critic B disagrees on a share of documents."""
    def handler(request):
        sent = json.loads(request.content)
        tool = sent["tools"][0]["function"]["name"]
        user = sent["messages"][1]["content"]
        docs = re.findall(r'<document id="(D\d+)">\n(.*?)\n</document>', user, flags=re.S)
        if tool == "record_notes":
            args = {"documents": [{"id": i, "kind": "minutes", "purpose": "records a meeting", "issuer_type": "a board",
                                   "facts": ["meeting date"], "layout": "plain text"}
                                  for i, t in docs if t.split()[1] != skip_note]}
        elif tool == "record_kinds":
            ks = [{"name": n.upper(), "definition": f"documents of {n}", "includes": "", "excludes": "",
                   "notes": [f"N{j + 1:04d}" for j in range(n_notes) if j % 25 == i]} for i, n in enumerate(NAMES)]
            args = {"kinds": ks}
        else:
            b = "qwen3.8-27b" in sent["model"].lower()
            out = []
            for i, t in docs:
                k = t.split("\n")[0].replace("TYPE ", "")
                n = int(k.split()[1])
                if b and (n % 100) < critic_b_off * 100:
                    k = NAMES[(n + 1) % 25]
                out.append({"id": i, "kind": k})
            args = {"documents": out}
        call = {"index": 0, "id": "c", "function": {"name": tool, "arguments": json.dumps(args)}}
        chunks = [{"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
    return handler


def _qwen(tmp_path, handler):
    return clients.QwenClient(clients.Store(tmp_path / "m.sqlite"), transport=httpx.MockTransport(handler))


def test_the_surveyor_keeps_a_note_per_document_and_marks_the_ones_it_skipped(tmp_path):
    docs = [Doc(key=f"k{i}", text=f"NOTE {i}\nbody") for i in range(12)]
    notes = kinds.survey_group(_qwen(tmp_path, _host(skip_note="3")), 5, docs)
    assert [n["key"] for n in notes] == [d.key for d in docs] and all(n["group"] == 5 for n in notes)
    assert [n["ok"] for n in notes].count(False) == 1 and notes[3]["ok"] is False
    assert notes[0]["kind"] == "minutes" and notes[0]["facts"] == ["meeting date"]


def test_the_taxonomy_is_checked_for_size_coverage_and_the_one_and_ten_percent_rules(tmp_path):
    notes = [{"kind": "minutes", "purpose": "p", "issuer_type": "b", "facts": [], "layout": "l"}] * 50
    ks, problems = kinds.taxonomist(_qwen(tmp_path, _host(n_notes=50)), notes)
    assert problems == [] and ks[-1]["name"] == kinds.OTHER and ks[0]["name"] == "kind 00", "names are lower case"
    assert len(kinds.assignments(ks)) == 50
    bad = [{"name": "a", "notes": ["N0001", "N0001"]}, {"name": kinds.OTHER, "notes": ["N0002"]}]
    p = kinds.check_taxonomy(bad, 3)
    assert any("not 24 to 30" in x for x in p) and any("listed under two kinds" in x for x in p)
    assert any("not listed" in x for x in p) and any("over 10%" in x for x in p)


def test_kappa_and_the_kind_pairs_the_critics_split_on():
    assert kinds.kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert abs(kinds.kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"])) < 1e-9
    docs = [Doc(key=f"k{i}", text=f"opening {i} " * 30) for i in range(4)]
    x = {"k0": "a", "k1": "a", "k2": "c", "k3": "c"}
    y = {"k0": "b", "k1": "b", "k2": "c", "k3": None}
    conf = kinds.confusions(docs, x, y)
    assert conf[0]["kinds"] == ["a", "b"] and conf[0]["documents"] == 2 and conf[0]["openings"][0].startswith("opening 0")


def test_the_loop_stops_at_the_first_round_when_the_critics_agree(tmp_path):
    notes = [{"kind": "m", "purpose": "p", "issuer_type": "b", "facts": [], "layout": "l"}] * 50
    tests = [Doc(key=f"t{i:03d}", text=f"TYPE {NAMES[i % 25]}\n" + "x " * 40) for i in range(900)]
    res = kinds.rounds(_qwen(tmp_path, _host(n_notes=50)), notes, tests)
    assert res["round"] == 1 and res["kappa"] == 1.0 and [x["step"] for x in res["log"]] == ["taxonomy", "round 1"]


def test_the_loop_revises_until_three_rounds_when_the_critics_keep_disagreeing(tmp_path):
    notes = [{"kind": "m", "purpose": "p", "issuer_type": "b", "facts": [], "layout": "l"}] * 50
    tests = [Doc(key=f"t{i:03d}", text=f"TYPE {NAMES[i % 25]}\n" + "x " * 40) for i in range(900)]
    res = kinds.rounds(_qwen(tmp_path, _host(n_notes=50, critic_b_off=0.6)), notes, tests)
    steps = [x["step"] for x in res["log"]]
    assert res["round"] == 3 and res["kappa"] < kinds.KAPPA_STOP
    assert steps == ["taxonomy", "round 1", "revision 1", "round 2", "revision 2", "round 3"]
    assert all(v is None or v in [k["name"] for k in res["kinds"]] for v in res["y"].values())


def test_rare_kinds_join_the_kind_the_taxonomist_names_or_other(tmp_path):
    ks = [{"name": "minutes", "definition": "records of a meeting", "includes": "", "excludes": ""},
          {"name": "agendas", "definition": "lists of meeting items", "includes": "", "excludes": ""},
          {"name": "flyers", "definition": "one-page notices", "includes": "", "excludes": ""},
          {"name": "other", "definition": "anything else", "includes": "", "excludes": ""}]

    def handler(request):
        sent = json.loads(request.content)
        item = sent["tools"][0]["function"]["parameters"]["properties"]["decisions"]["items"]
        assert item["properties"]["kind"]["enum"] == ["agendas", "flyers"]
        assert item["properties"]["into"]["enum"] == ["minutes", "other"]
        args = {"decisions": [{"kind": "agendas", "into": "minutes"}]}  # flyers left undecided
        call = {"index": 0, "id": "c", "function": {"name": "merge_kinds", "arguments": json.dumps(args)}}
        chunk = {"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())

    out, mapping = kinds.merge_rare(_qwen(tmp_path, handler), ks, {"minutes": 900, "agendas": 40, "flyers": 3})
    assert mapping == {"minutes": "minutes", "agendas": "minutes", "flyers": "other", "other": "other"}
    assert [k["name"] for k in out] == ["minutes", "other"] and "agendas (lists of meeting items)" in out[0]["includes"]
    assert ks[0]["includes"] == "", "the input list is not changed"
    same, ident = kinds.merge_rare(None, ks[:1] + ks[3:], {"minutes": 900})
    assert same == ks[:1] + ks[3:] and ident == {"minutes": "minutes", "other": "other"}
