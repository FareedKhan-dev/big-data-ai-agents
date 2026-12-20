"""tools/gold_verdicts.py: the reviewer's verdicts on the gold review sheets (scripts/exam_gold.py compare).

The reviewer was a Claude model (Opus 5.5) using these three commands. No person settled a label (D62).

    gold_verdicts.py add FILE          append verdict lines from FILE (one per line: ID<TAB>VALUE), where VALUE is
                                       a JSON value (a string, a list of names for authors, or null for not stated)
                                       or the word SKIP when the document cannot settle it
    gold_verdicts.py show ID [CHARS]   a document's opening (CHARS characters, default 1,500) for an item id
    gold_verdicts.py find ID WORDS     every place WORDS (a regular expression) occurs in the item's document

Every line written goes to runs/exams/gold/verdicts.jsonl; a later line for the same id replaces an earlier one.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from refinery import config, examdata  # noqa: E402

GOLD = config.RUNS / "exams" / "gold"


def key_of(item: str) -> str:
    gid = item.split(".")[0]
    ids = {v: k for k, v in __import__("exam_gold").gold_ids().items()}
    return ids[gid]


def add(path: str) -> None:
    out = []
    for line in Path(path).read_text("utf-8").splitlines():
        if not line.strip():
            continue
        iid, _, val = line.partition("\t")
        iid, val = iid.strip(), val.strip()
        if val.upper() == "SKIP":
            out.append({"id": iid, "skip": True})
        else:
            out.append({"id": iid, "truth": json.loads(val)})
    with open(GOLD / "verdicts.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        for v in out:
            fh.write(json.dumps(v, ensure_ascii=False) + "\n")
    print(f"  {len(out)} verdicts added")


def show(item: str, n: int = 1500) -> None:
    k = key_of(item)
    t = examdata.exam_rows([k])[k]["text"]
    print(f"  {item} {k} ({len(t):,} characters)\n{' '.join(t[:n].split())}")


def find(item: str, pat: str) -> None:
    k = key_of(item)
    t = examdata.exam_rows([k])[k]["text"]
    for m in list(re.finditer(pat, t, re.I))[:12]:
        print(f"  @{m.start()}: {' '.join(t[max(0, m.start() - 160):m.end() + 160].split())}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "add":
        add(sys.argv[2])
    elif cmd == "show":
        show(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1500)
    elif cmd == "find":
        find(sys.argv[2], sys.argv[3])
