"""tools/review_truth.py: the review's verdicts as truth per document key, for the fit on the VM (refinery/calibrate.py).

    review_truth.py [--out PATH]    writes {document key: {field: the right value, or null for not stated}}

Verdicts are kept by review position (R000 to R189, tools/adjudicate.py's document order); a skipped item (the
document cannot settle it) is left out, so it counts nowhere. The file holds keys and values only, no text.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import adjudicate  # noqa: E402

from refinery.matching import CORE_FIELDS  # noqa: E402


def truth(rows: dict, verdicts: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i, key in enumerate(adjudicate.doc_order(rows)):
        for f in CORE_FIELDS:
            v = verdicts.get(f"R{i:03d}.{f}")
            if v is None or v.get("skip"):
                continue
            out.setdefault(key, {})[f] = v.get("truth")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(adjudicate.REVIEW / "truth.json"))
    a = ap.parse_args(argv)
    t = truth(adjudicate.load_rows(), adjudicate.load_verdicts())
    Path(a.out).write_text(json.dumps(t, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    print(f"{len(t)} documents, {sum(len(v) for v in t.values())} values -> {a.out}")


if __name__ == "__main__":
    main()
