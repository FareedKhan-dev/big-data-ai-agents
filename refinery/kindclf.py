"""refinery/kindclf.py: the kind classifier (the plan, step 3): fastText on hashed word pairs, trained on the VM.

Its input is the document's head (the first HEAD characters, the same span the 200M tier reads), lower-cased, with
digits folded to 0 and whitespace collapsed, so a date or a page number does not become a word of its own. Its labels
are the core labels' kinds (27B on the training documents; the development labels, settled by the Adjudicator, are
held out to measure it). It gives the two likeliest kinds and their chances; the pipeline runs the second kind's
programs too when the first is under SECOND_BELOW.

Training and prediction need fastText, which only the VM has (venv-work). This PC writes the training files and
scores what comes back: accuracy, macro-F1, Cohen's kappa against the labels, and calibration error.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from .kinds import kappa
from .stats import ece

HEAD = 3_500  # the 200M tier's head (refinery/tier200.py), so both tiers classify the same text
SECOND_BELOW = 0.80  # under this chance, the second kind's programs run too (the plan, step 4)
PARAMS = {"lr": 0.5, "epoch": 25, "wordNgrams": 2, "dim": 64, "minCount": 2, "bucket": 2_000_000, "loss": "softmax",
          "thread": 8, "seed": 0}
_DIGIT = re.compile(r"\d")
_SPACE = re.compile(r"\s+")


def label_of(kind: str) -> str:
    return "__label__" + kind.strip().replace(" ", "_")


def kind_of(label: str) -> str:
    return label.removeprefix("__label__").replace("_", " ")


def prep(text: str) -> str:
    """What the classifier reads: the head, lower case, digits as 0, one space between words."""
    return _SPACE.sub(" ", _DIGIT.sub("0", text[:HEAD].casefold())).strip()


def write_train_file(path: Path, rows: list[tuple[str, str]]) -> dict[str, int]:
    """One line per (kind, text) in fastText's format; returns the count per kind. Documents with no kind are left
    out, and so is any text that is empty once prepared."""
    counts: Counter = Counter()
    lines = []
    for kind, text in rows:
        t = prep(text or "")
        if not kind or not t:
            continue
        lines.append(f"{label_of(kind)} {t}")
        counts[kind] += 1
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return dict(counts)


def train(path: Path, params: dict | None = None):
    """Train on the VM (fastText in venv-work)."""
    import fasttext  # noqa: PLC0415  (the VM only)
    return fasttext.train_supervised(input=str(path), **{**PARAMS, **(params or {})})


def predict(model, texts: list[str]) -> list[tuple[str, float, str | None, float]]:
    """The two likeliest kinds of each text with their chances: (kind1, p1, kind2, p2)."""
    labels, probs = model.predict([prep(t) for t in texts], k=2)
    out = []
    for lab, pr in zip(labels, probs):
        k1, p1 = kind_of(lab[0]), float(min(1.0, pr[0]))
        k2, p2 = (kind_of(lab[1]), float(min(1.0, pr[1]))) if len(lab) > 1 else (None, 0.0)
        out.append((k1, p1, k2, p2))
    return out


def macro_f1(truth: list[str], pred: list[str]) -> float:
    kinds = sorted(set(truth) | set(pred))
    f1s = []
    for k in kinds:
        tp = sum(t == k and p == k for t, p in zip(truth, pred))
        fp = sum(t != k and p == k for t, p in zip(truth, pred))
        fn = sum(t == k and p != k for t, p in zip(truth, pred))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s) if f1s else 0.0


def score(truth: list[str], preds: list[tuple[str, float, str | None, float]]) -> dict:
    """The kind metrics of the plan: accuracy, macro-F1, kappa, calibration error, and how often the right kind is
    among the two run (which is what decides whether the right programs see the document)."""
    top1 = [p[0] for p in preds]
    right = [t == p for t, p in zip(truth, top1)]
    second = [t == p[0] or (p[2] is not None and p[1] < SECOND_BELOW and t == p[2]) for t, p in zip(truth, preds)]
    n = len(truth)
    return {"n": n, "accuracy": round(sum(right) / n, 4) if n else None,
            "macro_f1": round(macro_f1(truth, top1), 4), "kappa": round(kappa(truth, top1), 4),
            "ece": round(ece([p[1] for p in preds], right), 4),
            "right_kind_run": round(sum(second) / n, 4) if n else None,
            "second_kind_runs": sum(p[1] < SECOND_BELOW for p in preds)}
