"""vm/train_lora.py: LoRA on Qwen3.5-0.8B's text model for the text reader (VM, one A6000).

    python vm/train_lora.py --base runs/reader/models/base --data runs/reader/data --out runs/reader/train/<name>
        [--box-min 25] [--lr 1e-4] [--rank 32] [--save-at 0.5] [--max-updates 0] [--warmup 8]

One pass over the seeded order, one example per micro-batch (no packing, so no state leaks between
sequences in the linear-attention layers), 16 examples per update, loss on the answer's tokens only.
The schedule is fixed by the box, not by any score: linear warmup over 8 updates; then the measured tokens
per second fix the last update T (90% of the remaining box, never more updates than the data holds), and
the learning rate follows a cosine from LR to LR_MIN over the rest. Adapters are saved every 30 minutes, at
each fraction of T in `--save-at` (candidates for the dev split) and at the end.

Memory at 32K tokens: bf16 weights, LoRA and AdamW in fp32, one checkpoint per decoder layer, and logits
only at supervised positions, 2,048 at a time, recomputed in the backward pass, so the 32K x 248K logits
are never held. The first update is gated: finite loss, the fla Gated DeltaNet kernel really called,
non-zero LoRA gradients, peak memory under 44 GB.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# transformers 5.27 swaps in kernels it downloads from the Hub whenever a model enters train mode, unless this says
# no. The pinned fla package is the one every check ran on, and the one the gate below can count (D24).
os.environ.setdefault("USE_HUB_KERNELS", "NO")
HUB_KERNELS = os.environ["USE_HUB_KERNELS"].upper() not in ("NO", "0", "FALSE", "OFF")
FLA_CALLS = {"n": 0}


def count_fla_calls() -> bool:
    """Wrap fla's chunked Gated DeltaNet kernel with a call counter BEFORE transformers imports it, so the
    gate can prove the fast kernel ran (transformers falls back to a slow PyTorch path with only a log line)."""
    try:
        import fla.ops.gated_delta_rule as gdr
    except ImportError:
        return False
    original = gdr.chunk_gated_delta_rule

    @functools.wraps(original)
    def counted(*args, **kwargs):
        FLA_CALLS["n"] += 1
        return original(*args, **kwargs)

    gdr.chunk_gated_delta_rule = counted
    try:
        import fla
        if getattr(fla, "chunk_gated_delta_rule", None) is original:
            fla.chunk_gated_delta_rule = counted
    except ImportError:
        pass
    return True


LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
                "out_proj", "gate_proj", "up_proj", "down_proj"]
CHUNK = 2048


def load_arrays(path: Path):
    import numpy as np
    z = np.load(path)
    ids, mask, offs = z["ids"], z["mask"], z["offsets"]  # every lookup unpacks the whole array, so look once
    return [(ids[a:b], mask[a:b]) for a, b in zip(offs, offs[1:])]


def selective_loss(decoder, weight, ids, mask, torch, checkpoint, device: str = "cuda", chunk: int = CHUNK):
    """Summed cross-entropy over supervised positions; logits made `chunk` rows at a time and recomputed later."""
    x = torch.as_tensor(ids, dtype=torch.long, device=device)[None]
    m = torch.as_tensor(mask, dtype=torch.bool, device=device)
    hidden = decoder(input_ids=x, use_cache=False).last_hidden_state[0]  # [T, H]
    targets = torch.nonzero(m[1:]).squeeze(-1) + 1  # token t is predicted from position t - 1
    h = hidden.index_select(0, targets - 1)
    y = x[0].index_select(0, targets)

    def chunk_ce(hc, yc):
        return torch.nn.functional.cross_entropy((hc @ weight.T).float(), yc, reduction="sum")

    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], chunk):
        total = total + checkpoint(chunk_ce, h[i:i + chunk], y[i:i + chunk], use_reentrant=False)
    return total, int(targets.numel())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", default=str(ROOT / "runs" / "reader" / "data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--box-min", type=float, default=25)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--per-update", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--save-at", default="0.5")
    ap.add_argument("--max-updates", type=int, default=0)
    ap.add_argument("--save-every-min", type=float, default=30)
    ap.add_argument("--smoke", action="store_true",
                    help="the longest trajectories first and no held-out loss: checks memory, kernels and speed")
    a = ap.parse_args()

    fla_ok = count_fla_calls()
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForCausalLM

    from refinery import config

    torch.manual_seed(config.SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.jsonl").open("a", encoding="utf-8")
    started = time.time()
    box_end = started + a.box_min * 60

    def say(event: str, **kw) -> None:
        rec = {"t": round(time.time() - started, 1), "event": event, **kw}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print("  " + json.dumps(rec), flush=True)

    train = load_arrays(Path(a.data) / "train.npz")
    held = load_arrays(Path(a.data) / "held_out.npz")
    if a.smoke:
        train, held = sorted(train, key=lambda x: -len(x[0]))[:a.per_update * max(1, a.max_updates)], []
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    model.to("cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lcfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, bias="none", target_modules=LORA_TARGETS)
    model = get_peft_model(model, lcfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    say("model", trainable=n_train, dtype=str(trainable[0].dtype), fla_imported=fla_ok, hub_kernels=HUB_KERNELS,
        trajectories=len(train), held_out=len(held))
    decoder = model.base_model.model.model
    weight = model.base_model.model.get_input_embeddings().weight  # tied head, frozen
    opt = torch.optim.AdamW(trainable, lr=a.lr, betas=config.BETAS, weight_decay=config.WEIGHT_DECAY, fused=True)

    def held_out_loss() -> float:
        model.eval()
        tot = n = 0
        with torch.no_grad():
            for ids, mask in held:
                s, k = selective_loss(decoder, weight, ids, mask, torch, lambda f, *x, **kw: f(*x))
                tot += float(s)
                n += k
        model.train()
        return tot / max(1, n)

    def save(tag: str) -> None:
        model.save_pretrained(out / tag)
        say("saved", tag=tag)

    if held:
        say("held_out", update=0, loss=round(held_out_loss(), 4))
    n_updates = len(train) // a.per_update
    if a.max_updates:
        n_updates = min(n_updates, a.max_updates)
    fractions = sorted(float(x) for x in a.save_at.split(",") if x.strip())
    total_updates, saved_fracs, last_save = n_updates, set(), time.time()
    rates = []
    model.train()
    torch.cuda.reset_peak_memory_stats()
    update = 0
    while update < total_updates and time.time() < box_end:
        batch = train[update * a.per_update:(update + 1) * a.per_update]
        sup = sum(int(m[1:].sum()) for _, m in batch)
        toks = sum(len(i) for i, _ in batch)
        if update < a.warmup:
            lr = a.lr * (update + 1) / a.warmup
        else:
            span = max(1, total_updates - a.warmup)
            frac = min(1.0, (update - a.warmup) / span)
            lr = a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        t0 = time.time()
        loss_sum = 0.0
        for j, (ids, mask) in enumerate(batch):
            s, _ = selective_loss(decoder, weight, ids, mask, torch, checkpoint)
            (s / sup).backward()
            loss_sum += float(s.detach())
            if a.smoke:
                torch.cuda.synchronize()
                say("trajectory", tokens=len(ids), seconds=round(time.time() - t0, 2))
            if update == 0 and j == 0:
                lora_b = [p.grad for n_, p in model.named_parameters() if "lora_B" in n_ and p.grad is not None]
                nonzero = sum(int(g.abs().sum() > 0) for g in lora_b)
                say("gate", fla_calls=FLA_CALLS["n"], lora_b_with_grad=nonzero, lora_b_total=len(lora_b),
                    loss=round(float(s) / max(1, int(mask[1:].sum())), 4))
                if (FLA_CALLS["n"] == 0 and not HUB_KERNELS) or nonzero == 0 or not math.isfinite(float(s)):
                    say("gate_failed", reason="fla kernel not called, no LoRA gradient, or a non-finite loss")
                    sys.exit(2)
        torch.nn.utils.clip_grad_norm_(trainable, config.GRAD_CLIP)
        opt.step()
        opt.zero_grad(set_to_none=True)
        dt = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 2**30
        update += 1
        rates.append(toks / dt)
        say("update", update=update, of=total_updates, lr=round(lr, 7), loss=round(loss_sum / sup, 4),
            tokens=toks, supervised=sup, seconds=round(dt, 1), tps=round(toks / dt), peak_gib=round(peak, 1))
        if update == 1 and peak > 44:
            say("gate_failed", reason=f"peak memory {peak:.1f} GiB is over 44")
            sys.exit(2)
        if update == a.warmup:  # the measured speed fixes the last update, inside the box
            tps = sum(rates[1:]) / max(1, len(rates) - 1)
            per_update = sum(len(i) for b in range(update, n_updates)
                             for i, _ in train[b * a.per_update:(b + 1) * a.per_update]) / max(1, n_updates - update)
            fits = int(0.9 * (box_end - time.time()) * tps / max(1.0, per_update))
            total_updates = min(n_updates, update + fits)
            say("schedule", tokens_per_second=round(tps), last_update=total_updates, data_updates=n_updates)
        for f in fractions:
            if update >= a.warmup and f not in saved_fracs and update >= round(f * total_updates):
                saved_fracs.add(f)
                save(f"at_{int(round(f * 100))}")
        if time.time() - last_save > a.save_every_min * 60:
            save("latest")
            last_save = time.time()
    save("final")
    if held:
        say("held_out", update=update, loss=round(held_out_loss(), 4))
    say("done", updates=update, minutes=round((time.time() - started) / 60, 1),
        stopped_by="box" if update < total_updates else "schedule")


if __name__ == "__main__":
    main()
