"""scripts/probe_models.py: Stage 1's first step, what each model accepts before any agent relies on it.

  probe_models.py [--only hello,long_prompt,long_output,wall,claude]

  hello        every Qwen model once with thinking off: does it answer, does any reasoning come back, its usage
  long_prompt  the two readers, the 27B and the 3.7-Max on about 100,000 tokens of real documents (60,000 if that
               is refused); a code word sits before the first document and another after the last, and the reply
               must give both, so a model that silently cut the prompt is caught
  long_output  the two readers and the 27B asked for about 9,000 tokens: where the output stops, and why
  wall         8, then 12 small requests at once to a reader, one attempt each: how many come back busy (429)
  tools        the readers, the 27B and the 3.7-Max record the core fields of one small document with known
               answers through the readers' tool: a valid call, every quote found, every value right
  claude       Haiku 5.5 and Sonnet 5.5 once each with thinking off: the key works and the model answers

Writes runs/probes/probes.json. Every call goes through the shared cache and ledger under the 'probe' sub-caps
(35 credits, $0.50), so a rerun costs nothing. Expected: about 10 credits and well under one cent.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyarrow.parquet as pq  # noqa: E402

from refinery import clients, config, readers  # noqa: E402
from refinery.matching import same  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = config.RUNS / "probes"
QWEN_ALL = (config.Q27B, config.QFLASH, config.QPLUS, config.QMAX37, config.QMAX38, config.QOMNI)
LONG_MODELS = (config.QFLASH, config.QPLUS, config.Q27B, config.QMAX37)
OUTPUT_MODELS = (config.QFLASH, config.QPLUS, config.Q27B)
WALL_MODEL = config.QFLASH
FIRST_CODE, LAST_CODE = "MARIGOLD-4471", "HARBOUR-8235"
PROMPT_CHARS = {"100k": 420_000, "60k": 250_000}  # about 0.22 tokens a character in these documents
TOOL_MODELS = (config.QFLASH, config.QPLUS, config.Q27B, config.QMAX37)
TOOL_DOC = ("ANNUAL WATER QUALITY REPORT\nIssued by the Department of Energy, Washington, D.C.\n"
            "Report No. DOE-EA-2041\nJune 5, 2018\n\nPrepared by John A. Smith and Mary Doe\n\n"
            "Sampling at twelve stations found no exceedance of the federal limits in the reporting year.")
TOOL_ANSWERS = {"title": "Annual Water Quality Report", "issuer": "Department of Energy",
                "authors": ["John A. Smith", "Mary Doe"], "date": "2018-06-05", "identifier": "DOE-EA-2041",
                "place": "Washington, D.C."}
COUNT_TO = 2000  # "1 2 ... 2000" is about 8,900 Qwen tokens: digits are single tokens


def short(model: str) -> str:
    return model.rsplit("/", 1)[-1]


def long_prompt_text(n_chars: int, per_doc: int = 60_000) -> tuple[str, int]:
    """Real test documents, each cut to per_doc characters, between two code words; returns (text, documents)."""
    texts = pq.read_table(config.FIXTURES / "fixtures.parquet", columns=["text"])["text"].to_pylist()
    parts, used, k = [f"Code word before the documents: {FIRST_CODE}"], 0, 0
    while used < n_chars:
        t = texts[k % len(texts)][: min(per_doc, n_chars - used)]
        k += 1
        parts.append(f"=== DOC {k} ===\n{t}")
        used += len(t)
    parts.append(f"Code word after the documents: {LAST_CODE}")
    return "\n\n".join(parts), k


def both_codes(reply: str) -> bool:
    return FIRST_CODE in reply and LAST_CODE in reply


def last_number(text: str) -> int | None:
    nums = re.findall(r"\d+", text)
    return int(nums[-1]) if nums else None


def row(r: clients.Reply, **extra) -> dict:
    u = r.usage or {}
    details = u.get("completion_tokens_details") or {}
    return {"model": short(r.model), "ok": r.ok, "status": r.status, "error": r.error[:200], "cached": r.cached,
            "latency_s": round(r.latency_s, 1), "stop": r.stop_reason, "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"), "reasoning_tokens": details.get("reasoning_tokens"),
            "reasoning_chars": len(r.reasoning), "cost": r.cost, **extra}


def hello(qwen: clients.QwenClient) -> list[dict]:
    out = []
    for m in QWEN_ALL:
        try:
            r = qwen.chat(m, [{"role": "user", "content": "Reply with the single word READY and nothing else."}],
                          role="probe", max_tokens=16, max_attempts=3)
            out.append(row(r, text=r.text.strip()[:40]))
        except clients.AccessDenied as e:
            out.append({"model": short(m), "ok": False, "status": "denied", "error": str(e)[:200]})
    return out


def long_prompt(qwen: clients.QwenClient) -> list[dict]:
    out = []
    for m in LONG_MODELS:
        for size, n_chars in PROMPT_CHARS.items():
            text, n_docs = long_prompt_text(n_chars)
            ask = (f"{text}\n\nTwo code words appear above, one before the first document and one after the last. "
                   "Reply with the two code words, separated by a space, and nothing else.")
            r = qwen.chat(m, [{"role": "user", "content": ask}], role="probe", max_tokens=40, max_attempts=3)
            out.append(row(r, size=size, chars=len(ask), documents=n_docs, both_codes=both_codes(r.text),
                           text=r.text.strip()[:60]))
            if r.ok and both_codes(r.text):
                break  # the larger size works: the smaller one is not needed
    return out


def long_output(qwen: clients.QwenClient) -> list[dict]:
    ask = (f"Write the whole numbers from 1 to {COUNT_TO} in order, separated by single spaces. "
           "Write nothing else.")
    out = []
    for m in OUTPUT_MODELS:
        r = qwen.chat(m, [{"role": "user", "content": ask}], role="probe", max_tokens=12_000, max_attempts=3)
        out.append(row(r, last_number=last_number(r.text), finished=last_number(r.text) == COUNT_TO))
    return out


def wall(qwen: clients.QwenClient) -> list[dict]:
    """Requests at once, one attempt each; draws make every request a real call, never a cache hit."""
    out = []
    for n in (8, 12):
        def one(i: int, n: int = n) -> dict:
            r = qwen.chat(WALL_MODEL, [{"role": "user", "content": "Reply with the single word READY."}],
                          role="probe", max_tokens=8, draw=1000 * n + i, max_attempts=1)
            return {"ok": r.ok, "status": r.status, "cached": r.cached}
        with ThreadPoolExecutor(n) as ex:
            res = list(ex.map(one, range(n)))
        out.append({"in_flight": n, "answered": sum(x["ok"] for x in res),
                    "busy_429": sum(1 for x in res if x["status"] == 429), "cached": sum(x["cached"] for x in res)})
    return out


def tools(qwen: clients.QwenClient) -> list[dict]:
    pack = [readers.Doc(key="probe", text=TOOL_DOC)]
    msgs = [{"role": "system", "content": readers.instructions()}, {"role": "user", "content": readers.message(pack)}]
    out = []
    for m in TOOL_MODELS:
        r = qwen.chat(m, msgs, role="probe", tools=[readers.tool_schema()], max_tokens=2000, max_attempts=3)
        calls = [c for c in r.tool_calls if c["name"] == "record_fields"]
        if not calls:
            out.append(row(r, tool_call=False, text=r.text.strip()[:80]))
            continue
        labels, problems = readers.parse(calls[0]["arguments"], pack)
        vals = labels[0].values
        right = sorted(f for f, a in TOOL_ANSWERS.items() if vals[f].status == "found" and same(f, vals[f].value, a))
        out.append(row(r, tool_call=True, problems=problems, right=right,
                       statuses={f: v.status for f, v in vals.items()}))
    return out


def claude(store: clients.Store) -> list[dict]:
    cl, out = clients.ClaudeClient(store), []
    for m in (config.HAIKU, config.SONNET):
        r = cl.chat(m, "", [{"role": "user", "content": "Reply with the single word READY and nothing else."}],
                    role="probe", max_tokens=16)
        out.append({"model": m, "ok": r.ok, "status": r.status, "text": r.text.strip()[:40], "error": r.error[:200],
                    "stop": r.stop_reason, "cost_usd": round(r.cost, 6), "cached": r.cached})
    return out


STEPS = ("hello", "tools", "long_prompt", "long_output", "wall", "claude")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(STEPS), help="comma-separated steps")
    a = ap.parse_args(argv)
    steps = [s for s in a.only.split(",") if s]
    unknown = sorted(set(steps) - set(STEPS))
    if unknown:
        sys.exit(f"unknown steps {unknown}; choose from {STEPS}")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "probes.json"
    report = json.loads(path.read_text("utf-8")) if path.exists() else {}
    store = clients.Store()
    qwen = clients.QwenClient(store, max_inflight=16)  # the wall step needs more than the usual 8 in flight
    before = store.spent("qwen", "probe")
    fns = {"hello": lambda: hello(qwen), "tools": lambda: tools(qwen), "long_prompt": lambda: long_prompt(qwen),
           "long_output": lambda: long_output(qwen), "wall": lambda: wall(qwen), "claude": lambda: claude(store)}
    for s in steps:
        report[s] = fns[s]()
        path.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
        print(f"{s}:")
        for r in report[s]:
            print("  " + json.dumps(r))
    report["probe_credits_ledger"] = round(store.spent("qwen", "probe"), 2)
    report["probe_usd_ledger"] = round(store.spent("claude", "probe"), 6)
    path.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(f"credits this run {store.spent('qwen', 'probe') - before:.1f}; the probe ledger now "
          f"{report['probe_credits_ledger']} credits and ${report['probe_usd_ledger']}")


if __name__ == "__main__":
    main()
