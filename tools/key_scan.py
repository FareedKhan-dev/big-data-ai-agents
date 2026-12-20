"""Make sure no key ever reaches an output: scan files for the actual key strings, printing only where.

The keys are read from their files and compared, never printed. Any match exits with status 1.
    python tools/key_scan.py notebook/draft.ipynb notes/ ...
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from refinery import config  # noqa: E402

KEY_FILES = (config.GPU_CLOUD_KEY_FILE, config.CLAUDE_KEY_FILE, config.QWEN_KEY_FILE)
SKIP = {".sqlite", ".safetensors", ".npy", ".png", ".gz", ".bin"}


def main(paths: list[str]) -> None:
    keys = [p.read_text(encoding="utf-8").strip() for p in KEY_FILES if p.exists()]
    keys = [k for k in keys if len(k) >= 16]
    hits = 0
    files = []
    for p in map(Path, paths):
        files += [f for f in p.rglob("*") if f.is_file()] if p.is_dir() else [p]
    for f in files:
        if f.suffix in SKIP:
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for i, k in enumerate(keys):
            if k in text or k[:20] in text:
                hits += 1
                print(f"  KEY {i} found in {config.portable(f)}")
    print(f"  scanned {len(files)} files: {hits} key matches")
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main(sys.argv[1:] or [str(config.ROOT / "runs"), str(config.ROOT / "notebook")])
