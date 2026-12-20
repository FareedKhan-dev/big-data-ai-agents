"""vm/gpu_gates.py: session A's GPU gates, each measured on the A6000 and recorded even when it fails.

    python vm/gpu_gates.py tagger     (venv-work)  Ettin 17M and 32M, untrained, on full 512-token windows of real
                                                   documents: needs GATE_TAGGER_TPS real tokens a second
    python vm/gpu_gates.py reader     (venv-work)  Qwen3.5-0.8B in vLLM at the reader's prompt size: needs
                                                   GATE_READER_DPS documents a second; then the card shared, the
                                                   tagger running beside the server: each keeps GATE_SHARED_KEEP
                                                   of its speed alone
    python vm/gpu_gates.py page       (venv-serve) Qwen3.5-4B in vLLM answers a page image rendered from an
                                                   original PDF fetched from the crawl

A gate that cannot measure (a model that will not load, a server that will not start) writes passed: false and
its error, and the step still ends cleanly, so the session always reaches its copy home and the VM's deletion.
Attention: FlashAttention from the kernel hub when it loads, else PyTorch's own (recorded).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from refinery import config  # noqa: E402

GATE_TAGGER_TPS, GATE_READER_DPS, GATE_SHARED_KEEP = 700_000, 20.0, 0.8
TAGGERS = ("jhu-clsp/ettin-encoder-17m", "jhu-clsp/ettin-encoder-32m")
TEXT_READER, PAGE_READER = "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-4B"
VLLM = str(Path.home() / "venv-serve" / "bin" / "vllm")
PORT, READER_CHARS, READER_OUT, CONCURRENCY = 8001, 8_000, 200, 64
OUT = config.RUNS / "gates"
ATTENTION = ("kernels-community/flash-attn", "sdpa")


def _need_vm() -> None:
    if not config.on_vm():
        raise config.TooBigForThisPC("GPU gates run on the VM only (D5)")


def building_texts(n: int, pool: str = "training") -> list[str]:
    import pyarrow.parquet as pq

    t = pq.read_table(config.RUNS / "home" / "building.parquet", columns=["key", "pool", "text"])
    rows = sorted((k, x) for k, p, x in zip(t["key"].to_pylist(), t["pool"].to_pylist(), t["text"].to_pylist())
                  if p == pool)
    return [x for _, x in rows[:n]]


# ---- the tagger
def tagger_speed(name: str, texts: list[str], seconds: float = 30.0, batch: int = 256) -> dict:
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model, used, errors = None, None, {}
    for impl in ATTENTION:
        try:
            model = AutoModelForTokenClassification.from_pretrained(
                name, num_labels=32, dtype=torch.bfloat16, attn_implementation=impl).cuda().eval()
            used = impl
            break
        except Exception as exc:  # noqa: BLE001  the next attention is tried, and why this one failed is kept
            errors[impl] = f"{type(exc).__name__}: {str(exc)[:200]}"
    if model is None:
        raise RuntimeError(f"{name} did not load with any attention: {errors}")
    enc = tok(texts, truncation=True, max_length=512, padding="max_length", return_tensors="pt")
    ids, mask = enc["input_ids"].cuda(), enc["attention_mask"].cuda()
    n = ids.shape[0]
    with torch.inference_mode():
        for s in range(0, min(n, 3 * batch), batch):  # warm-up: kernels compiled, memory reserved
            model(input_ids=ids[s:s + batch], attention_mask=mask[s:s + batch])
        torch.cuda.synchronize()
        real = window = 0
        t0, i = time.perf_counter(), 0
        while time.perf_counter() - t0 < seconds:
            s = (i * batch) % max(1, n - batch)
            model(input_ids=ids[s:s + batch], attention_mask=mask[s:s + batch])
            real += int(mask[s:s + batch].sum())
            window += ids[s:s + batch].numel()
            i += 1
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return {"model": name, "attention": used, "attention_errors": errors, "batch": batch, "seconds": round(dt, 1),
            "tokens_per_s": round(real / dt), "window_tokens_per_s": round(window / dt),
            "padding_share": round(1 - int(mask.sum()) / mask.numel(), 3),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def gate_tagger() -> dict:
    _need_vm()
    texts = building_texts(2048)
    runs = [tagger_speed(m, texts) for m in TAGGERS]
    best = max(r["tokens_per_s"] for r in runs)
    return {"gate": "tagger", "runs": runs, "threshold_tps": GATE_TAGGER_TPS, "passed": best >= GATE_TAGGER_TPS,
            "pick_if_passed": [r["model"] for r in runs if r["tokens_per_s"] >= GATE_TAGGER_TPS]}


# ---- a vLLM server, started and stopped by the gate itself
def start_server(model: str, name: str, frac: float, max_len: int, extra: list[str] | None = None) -> subprocess.Popen:
    import httpx

    log = open(config.ROOT / "logs" / f"serve_{name}.log", "ab")  # noqa: SIM115  kept open for the server's life
    cmd = [VLLM, "serve", model, "--served-model-name", name, "--host", "127.0.0.1", "--port", str(PORT),
           "--max-model-len", str(max_len), "--gpu-memory-utilization", str(frac), "--max-num-seqs", str(CONCURRENCY),
           "--enable-prefix-caching", "--generation-config", "vllm", "--seed", "0", "--dtype", "bfloat16", *(extra or [])]
    # vLLM's own environment first on the path: FlashInfer builds its sampler with the ninja of venv-serve, and a
    # gate run from venv-work would not find it (session A's reader gate failed that way, D17)
    env = dict(os.environ, PATH=f"{Path(VLLM).parent}{os.pathsep}{os.environ.get('PATH', '')}")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                         env=env)
    deadline = time.time() + 900
    while time.time() < deadline:
        if p.poll() is not None:
            raise RuntimeError(f"the {name} server ended with code {p.returncode}; see logs/serve_{name}.log")
        try:
            got = [m["id"] for m in httpx.get(f"http://127.0.0.1:{PORT}/v1/models", timeout=5).json()["data"]]
            if name in got:  # ready only when it answers with its own name
                return p
        except (httpx.HTTPError, ValueError, KeyError):
            pass
        time.sleep(5)
    stop_server(p)
    raise TimeoutError(f"the {name} server did not answer within 15 minutes")


def stop_server(p: subprocess.Popen) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=60)
            return
        except subprocess.TimeoutExpired:
            continue


def reader_speed(texts: list[str], n_docs: int = 320) -> dict:
    import httpx

    instruction = ("Extract the document's title, issuer, authors, date, identifier and place as one JSON object "
                   "with those keys. Use null when a field is not stated.")

    def one(t: str) -> tuple[bool, int]:
        body = {"model": "reader", "max_tokens": READER_OUT, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": instruction}, {"role": "user", "content": t[:READER_CHARS]}]}
        r = httpx.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=body, timeout=600)
        ok = r.status_code == 200 and bool(r.json()["choices"][0]["message"].get("content"))
        return ok, (r.json().get("usage") or {}).get("prompt_tokens", 0) if r.status_code == 200 else 0

    docs = (texts * (n_docs // max(1, len(texts)) + 1))[:n_docs]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(CONCURRENCY) as ex:
        res = list(ex.map(one, docs))
    dt = time.perf_counter() - t0
    ok = sum(1 for a, _ in res if a)
    return {"documents": n_docs, "answered": ok, "seconds": round(dt, 1), "docs_per_s": round(ok / dt, 2),
            "prompt_tokens_mean": round(sum(b for _, b in res) / max(1, ok))}


def _tagger_in_background(out: str, seconds: float) -> None:
    """The tagger as its own process, so it competes with the server for the card as it would in production."""
    texts = building_texts(2048)
    Path(out).write_text(json.dumps(tagger_speed(TAGGERS[0], texts, seconds=seconds)), encoding="utf-8")


def gate_reader() -> dict:
    _need_vm()
    texts = building_texts(320, pool="kind_tests")
    server = start_server(TEXT_READER, "reader", frac=0.30, max_len=8192)
    try:
        alone = reader_speed(texts)
        solo_out = OUT / "solo_tagger.json"  # a file, never stdout: a library's warning there would break the JSON
        subprocess.run([sys.executable, __file__, "_tagger", "--seconds", "25", "--out", str(solo_out)], check=True)
        tag_alone = json.loads(solo_out.read_text("utf-8"))
        bg_out = OUT / "shared_tagger.json"
        bg = subprocess.Popen([sys.executable, __file__, "_tagger", "--seconds", "40", "--out", str(bg_out)])
        time.sleep(8)  # the tagger is past its warm-up before the reader's load starts
        together = reader_speed(texts)
        bg.wait(timeout=600)
        tag_together = json.loads(bg_out.read_text("utf-8"))
    finally:
        stop_server(server)
    keep_reader = together["docs_per_s"] / max(1e-9, alone["docs_per_s"])
    keep_tagger = tag_together["tokens_per_s"] / max(1, tag_alone["tokens_per_s"])
    return {"gate": "reader", "alone": alone, "threshold_dps": GATE_READER_DPS,
            "passed": alone["docs_per_s"] >= GATE_READER_DPS,
            "shared": {"reader": together, "tagger_alone": tag_alone, "tagger_together": tag_together,
                       "reader_keeps": round(keep_reader, 3), "tagger_keeps": round(keep_tagger, 3),
                       "passed": keep_reader >= GATE_SHARED_KEEP and keep_tagger >= GATE_SHARED_KEEP}}


# ---- the page reader
def page_image(limit: int = 5) -> tuple[str, bytes, int]:
    """(the document's key, a PNG of its first page, its pages) from the first scanned, uncut building document
    whose original PDF the crawl returns whole."""
    import pyarrow.parquet as pq
    import pypdfium2 as pdfium

    from refinery import crawl

    t = pq.read_table(config.RUNS / "home" / "building.parquet",
                      columns=["key", "extractor", "is_truncated", "file_path", "offset"]).to_pylist()
    cands = sorted((r for r in t if r["extractor"] == "rolmOCR" and not r["is_truncated"]), key=lambda r: r["key"])
    tried = []
    for r in cands[:limit]:
        try:
            pdf, whole = crawl.fetch_pdf(r["file_path"], int(r["offset"]))
            if not whole:
                tried.append(f"{r['key']}: record longer than the read")
                continue
            doc = pdfium.PdfDocument(pdf)
            buf = io.BytesIO()
            doc[0].render(scale=1.5).to_pil().save(buf, format="PNG")
            return r["key"], buf.getvalue(), len(doc)
        except Exception as exc:  # noqa: BLE001  the next candidate is tried, and why this one failed is kept
            tried.append(f"{r['key']}: {type(exc).__name__}: {str(exc)[:120]}")
    raise RuntimeError(f"no page could be rendered: {tried}")


def gate_page() -> dict:
    import httpx

    _need_vm()
    key, png, pages = page_image()
    server = start_server(PAGE_READER, "pages", frac=0.60, max_len=16384,
                          extra=["--limit-mm-per-prompt", json.dumps({"image": 1})])
    try:
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        body = {"model": "pages", "max_tokens": 120, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                          {"type": "text", "text": "What is this page's title? One line."}]}]}
        t0 = time.perf_counter()
        r = httpx.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=body, timeout=600)
        dt = time.perf_counter() - t0
        answer = r.json()["choices"][0]["message"].get("content") or "" if r.status_code == 200 else ""
    finally:
        stop_server(server)
    return {"gate": "page", "document": key, "pages": pages, "png_bytes": len(png), "http": r.status_code,
            "answer_chars": len(answer), "seconds": round(dt, 1), "passed": r.status_code == 200 and bool(answer.strip())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gate", choices=("tagger", "reader", "page", "_tagger"))
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.gate == "_tagger":  # the helper process of the shared-card measurement
        _tagger_in_background(a.out, a.seconds)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        r = {"tagger": gate_tagger, "reader": gate_reader, "page": gate_page}[a.gate]()
    except config.TooBigForThisPC:
        raise
    except Exception as exc:  # noqa: BLE001  a gate that cannot measure is recorded as not passed, never lost
        r = {"gate": a.gate, "passed": False, "error": f"{type(exc).__name__}: {exc}",
             "trace": traceback.format_exc()[-1500:]}
    (OUT / f"gate_{a.gate}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in r.items() if k != "trace"})[:2000])


if __name__ == "__main__":
    main()
