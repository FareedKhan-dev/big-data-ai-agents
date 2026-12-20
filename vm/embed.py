"""vm/embed.py: the Surveyor's 64 groups, by topic and by layout (session A, on the GPU).

    python vm/embed.py [--batch 32]

The 20,000 embed_pool documents (runs/home/building.parquet) are embedded with Qwen3-Embedding-0.6B: the first
EMBED_TOKENS tokens of each, last-token pooling, unit length (the model card's recipe; documents take no
instruction). Topics are 16 k-means clusters of the embeddings; layout is 4 classes, digital or OCR (the
dataset's extractor) by short or long (pages against the pool's median). The 64 groups are topic x layout, and
the Surveyor reads SURVEY_PER_GROUP documents drawn from each, or all of a group that holds fewer (counted).

Writes runs/pools/survey.json (each document's group, the group sizes, the survey list, the shortfall) and
runs/pools/embeddings.npy (float16, kept on the VM).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from refinery import config  # noqa: E402

TOPICS, LAYOUTS, SURVEY_PER_GROUP, EMBED_TOKENS = 16, 4, 12, 1024
MODEL = "Qwen/Qwen3-Embedding-0.6B"


def layout_class(extractor: str, pages: int, median_pages: float) -> int:
    """0 digital short, 1 digital long, 2 OCR short, 3 OCR long."""
    return (2 if extractor == "rolmOCR" else 0) + (1 if pages > median_pages else 0)


def topics(emb: np.ndarray, k: int = TOPICS, seed: int = config.SEED) -> np.ndarray:
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=k, n_init=4, random_state=seed).fit_predict(emb)


def survey(keys: list[str], topic: np.ndarray, layout: list[int], seed: int = config.DRAW_SEED,
           per_group: int = SURVEY_PER_GROUP) -> dict:
    """Group = topic * LAYOUTS + layout; per_group documents drawn from each, in a seeded order of its keys."""
    groups: dict[int, list[str]] = {}
    for k, t, lay in zip(keys, topic, layout):
        groups.setdefault(int(t) * LAYOUTS + int(lay), []).append(k)
    picked, short = [], {}
    for g in sorted(groups):
        members = sorted(groups[g])
        rng = random.Random(int(hashlib.sha256(f"{seed}:survey:{g}".encode()).hexdigest()[:16], 16))
        take = members if len(members) <= per_group else rng.sample(members, per_group)
        if len(members) < per_group:
            short[g] = per_group - len(members)
        picked += [(g, k) for k in take]
    return {"group_of": {k: int(t) * LAYOUTS + int(lay) for k, t, lay in zip(keys, topic, layout)},
            "sizes": {g: len(v) for g, v in sorted(groups.items())}, "survey": picked, "shortfall": short,
            "empty_groups": [g for g in range(TOPICS * LAYOUTS) if g not in groups]}


def embed(texts: list[str], batch: int) -> np.ndarray:
    """Qwen3-Embedding-0.6B on the GPU: last-token pooling with left padding, unit vectors."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModel.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()  # `dtype`, as vm/checks.py ran it
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths share a batch
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = tok([texts[i][:EMBED_TOKENS * 6] for i in idx], padding=True, truncation=True,
                      max_length=EMBED_TOKENS, return_tensors="pt").to("cuda")
            last = model(**enc).last_hidden_state[:, -1]
            out[idx] = torch.nn.functional.normalize(last.float(), dim=-1).cpu().numpy()
    return out


def main() -> None:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    t = pq.read_table(config.RUNS / "home" / "building.parquet", columns=["key", "pool", "text", "extractor", "page_ends"])
    rows = [r for r in t.to_pylist() if r["pool"] == "embed_pool"]
    config.size_guard(len(rows), "embed")
    emb = embed([r["text"] for r in rows], a.batch)
    np.save(config.RUNS / "pools" / "embeddings.npy", emb.astype(np.float16))
    pages = [len(r["page_ends"] or []) for r in rows]
    med = float(np.median(pages))
    out = survey([r["key"] for r in rows], topics(emb), [layout_class(r["extractor"], p, med) for r, p in zip(rows, pages)])
    out.update(model=MODEL, documents=len(rows), median_pages=med)
    (config.RUNS / "pools" / "survey.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"documents": len(rows), "survey": len(out["survey"]), "groups": len(out["sizes"]),
                      "shortfall": sum(out["shortfall"].values()), "empty_groups": len(out["empty_groups"])}))


if __name__ == "__main__":
    main()
