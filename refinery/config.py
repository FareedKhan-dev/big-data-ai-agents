"""refinery/config.py: paths, the dataset pin, model ids, prices, budgets and the shared limits.

Every other module reads its settings here, so a number changes in one place only.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
DATA = ROOT / "data"
FIXTURES = DATA / "fixtures"  # the 20 saved documents the unit tests read
NOTES = ROOT / "notes"
STOP_FILE = ROOT / "STOP"  # create it and every paid call stops before it is sent

# ---- keys: each path comes from the environment, and a key is read into memory at the first paid call, never
# written anywhere. .env.example lists every variable this package reads
CLAUDE_KEY_FILE = Path(os.environ.get("PR_CLAUDE_KEY_FILE", ROOT / "keys" / "claude_api_key.txt"))
QWEN_KEY_FILE = Path(os.environ.get("PR_QWEN_KEY_FILE", ROOT / "keys" / "qwen_api_key.txt"))
GPU_CLOUD_KEY_FILE = Path(os.environ.get("PR_GPU_CLOUD_KEY_FILE", ROOT / "keys" / "gpu_cloud_key.txt"))

# ---- the dataset, pinned to the commit the host served on Dec 16 2026 (ODC-BY)
DATASET = "HuggingFaceFW/finepdfs"
REVISION = "220bac3acbf07789502c621d2d33952f51ac7f86"
SUBSET = "data/eng_Latn/train"
N_FILES = 579
N_ROWS = 206_917_202
SHARD_ROWS = 1000  # every file is cut into row groups of exactly 1,000 rows, so a shard is one row group
TREE_FILE = DATA / "finepdfs" / "tree.json"  # the 579 files with their sizes and sha256, at REVISION
HUB = "https://huggingface.co"
USER_AGENT = "dataset-plan-check/1.0"  # a generic client name: no personal details in outside requests

# ---- the host's limits (read from its RateLimit header on Dec 16): resolver calls only
RESOLVER_LIMIT = 3000  # per window
RESOLVER_WINDOW_S = 300
RESOLVER_STOP_AT = 2500  # the governor waits for the next window before passing this many in one window
SIGNED_LINK_S = 3600  # a signed link lasts one hour; the reader asks again before LINK_MARGIN_S is left
LINK_MARGIN_S = 300

# ---- Qwen on an OpenAI-compatible API that bills credits per request. Outputs print short names only.
# Until PR_QWEN_BASE_URL is set, the address is a placeholder that never resolves.
QWEN_BASE_URL = os.environ.get("PR_QWEN_BASE_URL") or "https://qwen.invalid/v1"
_NS = os.environ.get("PR_QWEN_MODEL_PREFIX", "")  # the endpoint's model namespace, if it has one
Q27B = _NS + "Qwen3.8-27B"
QFLASH = _NS + "Qwen3.8-Flash-Next"
QPLUS = _NS + "Qwen3.7-Plus"
QMAX37 = _NS + "Qwen3.7-Max"
QMAX38 = _NS + "Qwen3.8-Max"
QOMNI = _NS + "Qwen3.8-Omni-Flash"  # not in the price list: counted as the dearest model
# The labelling readers, chosen on the review (D22): 27B labels training and development, Flash-Next is the
# second reader on development and on the sealed kind pools, and the Adjudicator (3.7-Max) settles their disputes
READER_A, READER_B = Q27B, QFLASH
QWEN_PRICE = {Q27B: 0.2, QFLASH: 0.2, QPLUS: 0.2, QMAX37: 0.5, QMAX38: 0.5, QOMNI: 0.5}


def short(model: str) -> str:
    """The model name a reader sees, without any namespace."""
    return model.split("/")[-1]


def portable(path: Path) -> str:
    """A path as printed: relative to the project, never this machine's folders."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).name


# ---- Claude: USD per million tokens (input, output); cache reads as a share of input
HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
OPUS = "claude-opus-5-5"  # the gold set's third, neutral adjudicator (D62), used nowhere else
CLAUDE_PRICE = {HAIKU: (0.10, 0.50), SONNET: (2.0, 10.0), OPUS: (4.0, 20.0)}
CLAUDE_CACHE_READ = {HAIKU: 0.10, SONNET: 0.05, OPUS: 0.10}
CLAUDE_CACHE_WRITE = 1.25
BATCH_DISCOUNT = 0.5

# ---- budgets: every one is a hard stop, with a sub-cap per stage (the `role`)
QWEN_CAP = 1000.0
QWEN_SUBCAPS = {  # the plan's credit table: the caps add to 980; 20 moved from kind_labels to probe (D20), 30 from
    "probe": 55.0, "kinds": 80.0, "core_labels": 205.0, "kind_labels": 120.0, "programs": 95.0,  # kind_labels to
    "release": 150.0, "exams": 220.0, "pdf_images": 45.0, "contracts": 10.0,  # release for loop 3's repairs (D48)
}
CLAUDE_CAP = 12.0  # approved with the plan: about 8 expected
CLAUDE_SUBCAPS = {"probe": 0.1, "gold": 7.7, "judge": 4.2}  # 0.4 of probe and 0.3 of gold moved to the judge (D62)
BUDGETS = {"qwen": (QWEN_CAP, QWEN_SUBCAPS), "claude": (CLAUDE_CAP, CLAUDE_SUBCAPS)}

# ---- the GPU: one A6000, spot first; the watchdog deletes it at 12.0 running hours
VM_PRICE_PER_HOUR = 0.40
VM_HARD_STOP_HOURS = 12.0
VM_HOME = "~/pr"

# ---- no big work on the laptop (D5). A pipeline step refuses more documents than this unless it
# runs on the VM, which marks itself with PR_ON_VM=1 (vm/setup.sh writes it into every environment it makes)
PC_DOC_LIMIT = 500
TESTER_DOC_LIMIT = 160  # the Tester runs agent-written programs on at most this many documents at a time


def on_vm() -> bool:
    return os.environ.get("PR_ON_VM") == "1"


class TooBigForThisPC(RuntimeError):
    """A step was asked to process more documents than the laptop may (D5)."""


def size_guard(n_docs: int, step: str) -> None:
    """Refuse work on more than PC_DOC_LIMIT documents unless this process runs on the VM."""
    if n_docs > PC_DOC_LIMIT and not on_vm():
        raise TooBigForThisPC(f"{step}: {n_docs:,} documents is more than the {PC_DOC_LIMIT} this PC may process; "
                              "run it on the VM")


# ---- seeds
SEED = 0
# the text reader's LoRA (vm/train_lora.py)
BETAS = (0.9, 0.98)
WEIGHT_DECAY = 0.0
GRAD_CLIP = 1.0
DRAW_SEED = 20261216  # the shard draw of session A
