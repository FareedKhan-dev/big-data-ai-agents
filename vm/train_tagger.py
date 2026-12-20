"""vm/train_tagger.py: the tagger, trained, scored and run on the VM (the plan, step 6; session B).

    python vm/train_tagger.py prepare                  the windows and tags of every labelled document, the line weights
    python vm/train_tagger.py train --base NAME        one encoder fine-tuned on the training windows, scored and timed
    python vm/train_tagger.py pick                     the encoder the rule picks (below)

The model is an encoder with two heads: a token head over the BIO tags of the six core fields (refinery/tagger.py)
and a kind head over the first token. The loss is the tags' loss plus KIND_WEIGHT times the kind's; a document the
labels left without a kind teaches the tags only.

Data. Training: the core training labels (27B, `core_training`). Choices: the first development half (the readers'
merge, `core_development`), which picks the line weights, the epoch and the encoder. The second half is never read
here: it sets the accept thresholds (refinery/threshold.py), so nothing it holds has shaped the tagger.

The rule (the plan): every encoder in ENCODERS is trained the same way, and the pick is the best field score on the
choices half among those fast enough for the 10M (GATE_TAGGER_TPS real tokens a second), timed on the trained model
with real windows in calls of a shard's size as the trial runs them. Tokens are made a batch at a time (D18, change 1),
the next batch while the card runs this one (D35).

The speed the 10M needs (D35). The plan's 700,000 tokens a second gave the tagger 2.0 hours of a 3.9 hour pass. The
pass session C runs waits on the network for about PASS_HOURS (D29), and in that time the card tags the 10M and the
500 shards outside it while the text reader takes its fixed share, so the gate is the rate that tags them all in the
card time left, with SPEED_MARGIN to spare.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from refinery import config, labelling, lines, matching, tagger, vote  # noqa: E402
from refinery.matching import CORE_FIELDS  # noqa: E402

ENCODERS = ("jhu-clsp/ettin-encoder-17m", "jhu-clsp/ettin-encoder-32m", "microsoft/MiniLM-L12-H384-uncased")
PASS_HOURS, READER_PASS_HOURS = 5.7, 0.6  # D29's single pass (network-bound) and the reader's share during it
TAGGED_DOCS = 10_500_000  # the 10M and the 500 outside shards, each one window
REAL_TOKENS_PER_WINDOW = 458  # 512 tokens less the padding share session A2 measured on building documents (0.105)
SPEED_MARGIN = 1.5
GATE_TAGGER_TPS = int(round(TAGGED_DOCS * REAL_TOKENS_PER_WINDOW / ((PASS_HOURS - READER_PASS_HOURS) * 3600)
                            * SPEED_MARGIN, -4))  # 390,000 (D35)
MAX_LEN, BATCH, INFER_BATCH, EPOCHS = 512, 32, 256, 8  # 8 epochs (D35): the epoch kept is still the choices half's best
SPEED_CALL = 1024  # windows per call in the speed measure: a shard's worth, as the trial calls infer
LR_ENCODER, LR_HEADS, WARMUP, KIND_WEIGHT, CLIP = 5e-5, 1e-3, 0.06, 0.5, 1.0
OUT = config.RUNS / "tagger"
LABELS_DIR = config.RUNS / "home" / "labels"  # the artifacts the session sends up (core labels, kinds_final)
BUILDING = config.RUNS / "home" / "building.parquet"


def _need_vm() -> None:
    if not config.on_vm():
        raise config.TooBigForThisPC("the tagger is prepared, trained and run on the VM only (D5)")


def _quotes(row: dict) -> list[tuple[int, int]]:
    return [(v["start"], v["end"]) for f in CORE_FIELDS if isinstance(v := row.get(f), dict)
            and v.get("status") == "found" and v.get("start") is not None]


def final(row: dict, mapping: dict[str, str]) -> dict:
    """A label row with its kind renamed to the final kind it merged into (scripts/kind_schemas.py merge)."""
    k = row.get("kind")
    return {**row, "kind": mapping.get(k, k) if k else None}


# ---- prepare: windows, tags and the line weights
def prepare(building: Path = BUILDING, labels: Path = LABELS_DIR, out: Path = OUT) -> dict:
    _need_vm()
    mapping = json.loads((labels / "kinds_final.json").read_text("utf-8"))["mapping"]  # rare kinds merged
    train_rows = {r["key"]: final(r, mapping) for r in json.loads((labels / "core_training.json").read_text("utf-8"))}
    dev_rows = [final(r, mapping) for r in json.loads((labels / "core_development.json").read_text("utf-8"))]
    choose_keys, _ = labelling.dev_halves([r["key"] for r in dev_rows])  # the second half is never read here
    choose_rows = {r["key"]: r for r in dev_rows if r["key"] in set(choose_keys)}
    train = labelling.load_pool("training", building, keys=list(train_rows))
    choose = labelling.load_pool("development", building, keys=list(choose_rows))
    fitted = lines.fit([(d.text, d.page_ends, _quotes(train_rows[d.key])) for d in train])
    held = [(d.text, d.page_ends, _quotes(choose_rows[d.key])) for d in choose]
    cov = {"starting": lines.coverage(held, lines.WEIGHTS), "fitted": lines.coverage(held, fitted),
           "opening_only": lines.coverage(held, opening_only=True)}
    weights = fitted if cov["fitted"] > cov["starting"] else dict(lines.WEIGHTS)
    examples = []
    for split_name, docs, rows in (("train", train, train_rows), ("choose", choose, choose_rows)):
        for d in docs:
            ex = tagger.example(d, rows[d.key], weights)
            examples.append({"split": split_name, "key": d.key, "window": ex.text, "pieces": ex.pieces,
                             "spans": ex.spans, "kind": ex.kind, "not_in_view": ex.not_in_view})
    out.mkdir(parents=True, exist_ok=True)
    (out / "examples.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in examples) + "\n",
                                        encoding="utf-8")
    report = {"train": len(train), "choose": len(choose), "coverage": {k: round(v, 4) for k, v in cov.items()},
              "weights_used": "fitted" if weights is fitted else "starting", "weights": weights,
              "not_in_view": sum(len(e["not_in_view"]) for e in examples)}
    (out / "prepare.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def load_examples(out: Path = OUT) -> list[dict]:
    return [json.loads(x) for x in (out / "examples.jsonl").read_text("utf-8").splitlines() if x.strip()]


# ---- the model
def build(base: str, n_kinds: int):
    import torch
    from transformers import AutoModel

    class Tagger(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(base, attn_implementation="sdpa")
            h = self.encoder.config.hidden_size
            self.drop = torch.nn.Dropout(0.1)
            self.tokens = torch.nn.Linear(h, len(tagger.LABELS))
            self.kind = torch.nn.Linear(h, max(1, n_kinds))

        def forward(self, input_ids, attention_mask):
            hid = self.drop(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)
            return self.tokens(hid), self.kind(hid[:, 0])

    return Tagger()


def encode(tok, windows: list[str]) -> dict:
    """One batch tokenized at once, with each token's character offsets in its window."""
    return tok(windows, truncation=True, max_length=MAX_LEN, padding="longest", return_offsets_mapping=True)


def encode_np(tok, windows: list[str]) -> dict:
    """The same batch as arrays: no Python lists to turn into tensors (D35)."""
    return tok(windows, truncation=True, max_length=MAX_LEN, padding="longest", return_offsets_mapping=True,
               return_tensors="np")


def encode_one(tok, window: str) -> tuple:
    """D57: one window's token ids and character offsets, as encode_np makes them inside a batch before padding (a
    fast tokenizer encodes each text on its own). Made in session C's window workers; int32 on the way."""
    import numpy as np

    e = tok(window, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
    return np.asarray(e["input_ids"], dtype=np.int32), np.asarray(e["offset_mapping"], dtype=np.int32).reshape(-1, 2)


def pad_np(tok, encs: list[tuple]) -> dict:
    """D57: a batch of encode_one's windows padded on the right to the longest, as encode_np pads it: the pad id,
    a zero mask and (0, 0) offsets, every array int64."""
    import numpy as np

    n = max(len(ids) for ids, _ in encs)
    ids = np.full((len(encs), n), tok.pad_token_id, dtype=np.int64)
    mask = np.zeros((len(encs), n), dtype=np.int64)
    offs = np.zeros((len(encs), n, 2), dtype=np.int64)
    for j, (a, o) in enumerate(encs):
        ids[j, :len(a)], mask[j, :len(a)], offs[j, :len(a)] = a, 1, o
    return {"input_ids": ids, "attention_mask": mask, "offset_mapping": offs}


PRE_CHECK: dict = {}  # D57: whether pre-tokenized windows pad to exactly encode_np's batch, checked once a process


def pre_ok(tok, windows: list[str], pre: list[tuple], b: list[int]) -> bool:
    """D57: pre-tokenized windows are used only if, on the first batch this process sees, they give the same arrays
    (values and types) as encode_np; otherwise encode_np is used for the rest of the process's life."""
    import numpy as np

    if "ok" not in PRE_CHECK:
        if getattr(tok, "padding_side", "right") != "right":
            PRE_CHECK.update(ok=False, why="the tokenizer pads on the left")
        else:
            ref, got = encode_np(tok, [windows[i] for i in b]), pad_np(tok, [pre[i] for i in b])
            same = all(np.asarray(ref[k]).dtype == got[k].dtype and np.array_equal(np.asarray(ref[k]), got[k])
                       for k in ("input_ids", "attention_mask", "offset_mapping"))
            PRE_CHECK.update(ok=bool(same), why="" if same else "the arrays differ", windows=len(b))
    return PRE_CHECK["ok"]


def batches(idx: list[int], size: int, lengths: list[int], shuffle: bool, seed: int = 0) -> list[list[int]]:
    """Documents of similar length together (less padding), the batches themselves in a seeded order."""
    order = sorted(idx, key=lambda i: lengths[i])
    out = [order[i:i + size] for i in range(0, len(order), size)]
    if shuffle:
        random.Random(seed).shuffle(out)
    return out


def train(base: str, out: Path = OUT, epochs: int = EPOCHS, seed: int = 0) -> dict:
    _need_vm()
    import torch

    torch.manual_seed(seed)
    from transformers import AutoTokenizer

    ex = load_examples(out)
    kinds = sorted({e["kind"] for e in ex if e["kind"]})
    tok = AutoTokenizer.from_pretrained(base)
    tr = [e for e in ex if e["split"] == "train"]
    ch = [e for e in ex if e["split"] == "choose"]
    model = build(base, len(kinds)).cuda()
    best, history = run_epochs(model, tok, tr, ch, kinds, epochs, seed)
    model.load_state_dict(best[1])
    try:
        same = {**check_infer(model, tok, [e["window"] for e in ch]), "ok": True}
    except Exception as exc:  # noqa: BLE001  the faster infer differs or fails: the trial uses infer_reference (D37)
        same = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:1000]}
    speed = speed_of(model, tok, [e["window"] for e in ch], fn=infer if same["ok"] else infer_reference)
    name = base.split("/")[-1]
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    torch.save(best[1], d / "model.pt")
    report = {"base": base, "kinds": kinds, "labels": list(tagger.LABELS), "epoch": best[2], "choose": best[0],
              "history": history, "speed": speed, "fast_enough": speed["tokens_per_s"] >= GATE_TAGGER_TPS,
              "gate_tps": GATE_TAGGER_TPS, "infer_check": same,
              "weights": json.loads((out / "prepare.json").read_text("utf-8"))["weights"]}
    (d / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def run_epochs(model, tok, tr: list[dict], ch: list[dict], kinds: list[str], epochs: int, seed: int,
               lr_scale: float = 1.0, warmup: float = WARMUP) -> tuple[tuple, list[dict]]:
    """The training loop (train, and session C's topup): the epoch kept is the best field score on the choices half.
    Returns (best: (score, state, epoch), history)."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    kind_id = {k: i for i, k in enumerate(kinds)}
    lengths = [len(e["window"]) for e in tr]
    heads = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": LR_ENCODER * lr_scale},
                             {"params": heads, "lr": LR_HEADS * lr_scale}], weight_decay=0.01)
    steps = epochs * ((len(tr) + BATCH - 1) // BATCH)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * steps), steps)
    ce = torch.nn.CrossEntropyLoss(ignore_index=-100)
    best, history, t0 = None, [], time.time()
    for epoch in range(epochs):
        model.train()
        for b in batches(list(range(len(tr))), BATCH, lengths, shuffle=True, seed=seed + epoch):
            enc = encode(tok, [tr[i]["window"] for i in b])
            labs = []
            for j, i in enumerate(b):
                offs = enc["offset_mapping"][j]
                tags = tagger.align([tuple(o) for o in offs], [tuple(s) for s in tr[i]["spans"]])
                labs.append([t if o[1] > o[0] else -100 for t, o in zip(tags, offs)])
            ids = torch.tensor(enc["input_ids"]).cuda()
            mask = torch.tensor(enc["attention_mask"]).cuda()
            y = torch.tensor(labs).cuda()
            yk = torch.tensor([kind_id.get(tr[i]["kind"], -100) for i in b]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lt, lk = model(ids, mask)
                loss = ce(lt.float().reshape(-1, lt.shape[-1]), y.reshape(-1)) + KIND_WEIGHT * ce(lk.float(), yk)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        s = score(model, tok, ch, kinds)
        history.append({"epoch": epoch + 1, "loss": round(float(loss), 4), **s, "minutes": round((time.time() - t0) / 60, 2)})
        if best is None or s["field_f1"] > best[0]["field_f1"]:  # the epoch is a choice: made on the choices half
            best = (s, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch + 1)
    return best, history


# ---- session C's top-up (D29, D33)
TOPUP_EPOCHS, TOPUP_LR_SCALE = 1, 0.1
HARD = config.RUNS / "home" / "hard" / "hard.parquet"


def hard_examples(hard_core: list[dict], weights: dict, hard: Path = HARD) -> list[dict]:
    """The hard documents' windows and tags from loop 3's Reader A labels (`hard_labels` core rows), as training
    examples. Session B kept no hard document that is a near copy of an exam document (vm/trial.py hard)."""
    import pyarrow.parquet as pq

    from refinery.readers import Doc

    rows = {r["key"]: r for r in hard_core}
    out = []
    for r in pq.read_table(hard, columns=["key", "text", "page_ends"]).to_pylist():
        lab = rows.get(r["key"])
        if lab is None:
            continue
        ex = tagger.example(Doc(r["key"], r["text"], r["page_ends"]), lab, weights)
        out.append({"split": "train", "key": r["key"], "window": ex.text, "pieces": ex.pieces, "spans": ex.spans,
                    "kind": ex.kind, "not_in_view": ex.not_in_view})
    return out


def topup(pick_dir: Path, extra: list[dict], out: Path = OUT, seed: int = 1) -> dict:
    """The picked tagger trained TOPUP_EPOCHS more over its training windows plus `extra` (the hard documents'), at
    TOPUP_LR_SCALE of its learning rates and with no warmup. Used in the pass only when its field score on the
    choices half does not fall (`use`); the windows must be the ones it was trained on (the same line weights)."""
    _need_vm()
    import torch
    from transformers import AutoTokenizer

    torch.manual_seed(seed)
    rep = json.loads((pick_dir / "report.json").read_text("utf-8"))
    prep = json.loads((out / "prepare.json").read_text("utf-8"))
    if prep["weights"] != rep["weights"]:
        raise ValueError("prepare made other line weights than the picked tagger's: its windows would differ")
    kinds = rep["kinds"]
    tok = AutoTokenizer.from_pretrained(rep["base"])
    model = build(rep["base"], len(kinds)).cuda()
    model.load_state_dict(torch.load(pick_dir / "model.pt", map_location="cuda"))
    ex = load_examples(out)
    tr = [e for e in ex if e["split"] == "train"] + extra
    ch = [e for e in ex if e["split"] == "choose"]
    before = score(model, tok, ch, kinds)
    best, history = run_epochs(model, tok, tr, ch, kinds, TOPUP_EPOCHS, seed, lr_scale=TOPUP_LR_SCALE, warmup=0.0)
    model.load_state_dict(best[1])
    d = out / "topup"
    d.mkdir(parents=True, exist_ok=True)
    torch.save(best[1], d / "model.pt")
    fast = (rep.get("infer_check") or {}).get("ok", True)  # the infer train found right for this tagger (D37)
    speed = speed_of(model, tok, [e["window"] for e in ch], fn=infer if fast else infer_reference)
    use = "topup" if best[0]["field_f1"] >= before["field_f1"] and speed["tokens_per_s"] >= GATE_TAGGER_TPS \
        else "session_b"
    report = {**rep, "epoch": best[2], "choose": best[0], "before": before, "history": history, "speed": speed,
              "extra": len(extra), "use": use, "dir": str(d if use == "topup" else pick_dir)}
    (d / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


# ---- inference and scores
def infer(model, tok, windows: list[str], batch: int = INFER_BATCH, raw: bool = False,
          pre: list[tuple] | None = None) -> list[dict]:
    """Per window: each token's offsets, its tag id and that tag's chance, and the kind chances.

    The same batches and the same model calls as infer_reference, so the same answers (train checks it, D35): the next
    batch is tokenized in a second thread while the card runs this one, the tokens arrive as arrays, and each batch's
    answers come off the card in one copy instead of two a window. With raw, offsets, tags and chances stay numpy
    rows; `as_lists` turns them into exactly these lists later, in a worker process, so the trial's main process
    builds no per-token object (D41). `pre` (D57) holds each window's encode_one, made in other processes; the
    batches are then only padded here, once pre_ok has found them the same as encode_np's."""
    from concurrent.futures import ThreadPoolExecutor

    import torch

    model.eval()
    out: list[dict | None] = [None] * len(windows)
    order = batches(list(range(len(windows))), batch, [len(w) for w in windows], shuffle=False)
    if not order:
        return []
    use_pre = pre is not None and pre_ok(tok, windows, pre, order[0])

    def enc_of(b: list[int]) -> dict:
        return pad_np(tok, [pre[i] for i in b]) if use_pre else encode_np(tok, [windows[i] for i in b])

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(enc_of, order[0])
        for k, b in enumerate(order):
            enc = nxt.result()
            if k + 1 < len(order):
                nxt = pool.submit(enc_of, order[k + 1])
            lt, lk = model(torch.from_numpy(enc["input_ids"]).cuda(), torch.from_numpy(enc["attention_mask"]).cuda())
            pt, pk = lt.float().softmax(-1), lk.float().softmax(-1)
            conf, ids = pt.max(-1)
            ids, conf, pk = ids.cpu().numpy(), conf.cpu().numpy(), pk.cpu().numpy()
            ns, offs = enc["attention_mask"].sum(1), enc["offset_mapping"]
            for j, i in enumerate(b):
                n = int(ns[j])
                if raw:
                    out[i] = {"offsets": offs[j, :n].copy(), "tags": ids[j, :n].copy(), "probs": conf[j, :n].copy(),
                              "kind_probs": pk[j].tolist()}
                    continue
                out[i] = {"offsets": [tuple(o) for o in offs[j, :n].tolist()], "tags": ids[j, :n].tolist(),
                          "probs": conf[j, :n].tolist(), "kind_probs": pk[j].tolist()}
    return out


def as_lists(offsets, tags, probs) -> tuple[list, list, list]:
    """A prediction's offsets, tags and chances as infer gives them without raw (tuples, ints, floats); lists given
    as lists pass unchanged."""
    if hasattr(tags, "tolist"):
        return [tuple(o) for o in offsets.tolist()], tags.tolist(), probs.tolist()
    return offsets, tags, probs


def infer_reference(model, tok, windows: list[str], batch: int = INFER_BATCH, raw: bool = False) -> list[dict]:
    """The first version of infer (session B's first run), kept to check the faster one gives the same answers.
    `raw` is accepted and ignored: its lists pass through as_lists unchanged."""
    import torch

    model.eval()
    out: list[dict | None] = [None] * len(windows)
    lengths = [len(w) for w in windows]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in batches(list(range(len(windows))), batch, lengths, shuffle=False):
            enc = encode(tok, [windows[i] for i in b])
            lt, lk = model(torch.tensor(enc["input_ids"]).cuda(), torch.tensor(enc["attention_mask"]).cuda())
            pt, pk = lt.float().softmax(-1), lk.float().softmax(-1)
            conf, ids = pt.max(-1)
            for j, i in enumerate(b):
                n = int(sum(enc["attention_mask"][j]))
                out[i] = {"offsets": [tuple(o) for o in enc["offset_mapping"][j][:n]],
                          "tags": ids[j, :n].tolist(), "probs": conf[j, :n].tolist(), "kind_probs": pk[j].tolist()}
    return out


def window_of(e: dict) -> lines.Window:
    return lines.Window(e["window"], [tuple(p) for p in e["pieces"]])


def values_of(e: dict, pred: dict, doc_text: str | None = None) -> dict[str, object]:
    """The tagger's value per field: the best span (for authors, every span a name). In scoring, values are read off
    the window itself, where the labels' spans are; in the trial, off the document at each span's mapped place."""
    if doc_text is None:
        w, text = lines.Window(e["window"], [(0, 0, len(e["window"]))]), e["window"]
    else:
        w, text = window_of(e), doc_text
    spans = tagger.decode(w, text, pred["offsets"], pred["tags"], pred["probs"])
    return {f: vote.normalize(f, [s["value"] for s in ss] if f == "authors" else ss[0]["value"])
            for f, ss in spans.items()}


def score_preds(examples: list[dict], preds: list[dict], kinds: list[str]) -> dict:
    """Field F1 on the labels in view, and kind accuracy. A field the labels hold outside the window is skipped:
    the tagger could not have seen it, so it is neither missed nor invented."""
    counts = {f: {"right": 0, "wrong": 0, "missed": 0, "invented": 0} for f in CORE_FIELDS}
    kind_right = kind_n = 0
    for e, p in zip(examples, preds):
        ours = values_of(e, p)
        labelled: dict[str, list[str]] = {}
        for a, b, f in e["spans"]:
            labelled.setdefault(f, []).append(e["window"][a:b])
        for f in CORE_FIELDS:
            if f in e["not_in_view"]:
                continue
            gold = vote.normalize(f, labelled[f] if f == "authors" else labelled[f][0]) if f in labelled else None
            o = matching.outcome(f, ours.get(f), gold)
            if o in counts[f]:
                counts[f][o] += 1
        if e["kind"] in kinds:
            kind_n += 1
            kind_right += kinds[max(range(len(kinds)), key=lambda i: p["kind_probs"][i])] == e["kind"]
    f1 = {}
    for f, c in counts.items():
        if not any(c.values()):
            continue  # nothing labelled and nothing found: no score either way
        prec = c["right"] / max(1, c["right"] + c["wrong"] + c["invented"])
        rec = c["right"] / max(1, c["right"] + c["wrong"] + c["missed"])
        f1[f] = round(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec), 4)
    return {"field_f1": round(sum(f1.values()) / len(f1), 4) if f1 else 0.0, "per_field": f1, "counts": counts,
            "kind_accuracy": round(kind_right / kind_n, 4) if kind_n else None}


def score(model, tok, examples: list[dict], kinds: list[str]) -> dict:
    # the first infer, so training never depends on the faster one; train checks the two agree (D37)
    return score_preds(examples, infer_reference(model, tok, [e["window"] for e in examples]), kinds)


def speed_of(model, tok, windows: list[str], seconds: float = 20.0, fn=None) -> dict:
    """Real tokens a second of the trained model on real windows, tokenizing included, as the trial runs it: one call
    of SPEED_CALL windows at a time (a shard's worth), the windows reused in turn. `fn` is the infer the trial will
    use (infer, or infer_reference when the check in train failed)."""
    import torch

    fn = fn or infer
    pool = windows * (2 * SPEED_CALL // max(1, len(windows)) + 1)  # at least two calls' worth, so calls move on
    fn(model, tok, pool[:INFER_BATCH])  # warm-up: kernels chosen, memory reserved
    torch.cuda.synchronize()
    t0, real, n = time.perf_counter(), 0, 0
    while time.perf_counter() - t0 < seconds:
        s = (n * SPEED_CALL) % max(1, len(pool) - SPEED_CALL)
        preds = fn(model, tok, pool[s:s + SPEED_CALL])
        real += sum(len(p["tags"]) for p in preds)
        n += 1
    torch.cuda.synchronize()
    return {"tokens_per_s": round(real / (time.perf_counter() - t0)), "calls": n, "call": SPEED_CALL,
            "batch": INFER_BATCH}


def check_infer(model, tok, windows: list[str]) -> dict:
    """infer against infer_reference on the same windows: the tags and offsets must be equal (D35)."""
    a, b = infer(model, tok, windows), infer_reference(model, tok, windows)
    tags = all(x["tags"] == y["tags"] for x, y in zip(a, b))
    offsets = all(x["offsets"] == y["offsets"] for x, y in zip(a, b))
    diff = max((abs(p - q) for x, y in zip(a, b) for p, q in zip(x["probs"] + x["kind_probs"],
                                                                   y["probs"] + y["kind_probs"])), default=0.0)
    out = {"windows": len(windows), "tags_equal": tags, "offsets_equal": offsets, "max_prob_diff": diff}
    if not (tags and offsets and diff <= 1e-5):
        raise AssertionError(f"the faster infer differs from the reference: {out}")
    return out


def pick(out: Path = OUT) -> dict:
    """The rule: the best field F1 on the choices half among the encoders fast enough; a tie goes to the faster."""
    reports = [json.loads(p.read_text("utf-8")) for p in sorted(out.glob("*/report.json"))]
    fast = [r for r in reports if r["fast_enough"]]
    if not fast:
        return {"pick": None, "reason": "no encoder meets the speed gate", "reports": len(reports)}
    best = max(fast, key=lambda r: (r["choose"]["field_f1"], r["speed"]["tokens_per_s"]))
    result = {"pick": best["base"], "field_f1": best["choose"]["field_f1"],
              "tokens_per_s": best["speed"]["tokens_per_s"],
              "candidates": [{"base": r["base"], "field_f1": r["choose"]["field_f1"],
                              "tokens_per_s": r["speed"]["tokens_per_s"], "fast_enough": r["fast_enough"]}
                             for r in reports]}
    (out / "pick.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "train", "pick"])
    ap.add_argument("--base", default=ENCODERS[0])
    a = ap.parse_args(argv)
    if a.step == "prepare":
        print(json.dumps(prepare(), indent=1))
    elif a.step == "train":
        r = train(a.base)
        print(json.dumps({k: r[k] for k in ("base", "epoch", "choose", "speed", "fast_enough")}, indent=1))
    else:
        result = pick()
        print(json.dumps(result, indent=1))
        if result["pick"] is None:  # stop the chain here, with the VM up for a fix, not later inside the trial
            sys.exit(2)


if __name__ == "__main__":
    main()
