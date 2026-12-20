"""scripts/fetch_tree.py: the list of FinePDFs' English files at the pinned commit, with sizes and sha256.

    python scripts/fetch_tree.py

One request to the host's file-listing API (paged), written to data/finepdfs/tree.json. Light work: no file
contents are read.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from refinery import config  # noqa: E402


def main() -> None:
    url = f"{config.HUB}/api/datasets/{config.DATASET}/tree/{config.REVISION}/{config.SUBSET}"
    files, pages = [], 0
    with httpx.Client(headers={"User-Agent": config.USER_AGENT}, timeout=60) as c:
        nxt = url
        while nxt:
            r = c.get(nxt)
            r.raise_for_status()
            pages += 1
            for e in r.json():
                if e.get("type") == "file" and e["path"].endswith(".parquet"):
                    files.append({"path": e["path"], "size": e["size"], "sha256": (e.get("lfs") or {}).get("oid"),
                                  "xet_hash": e.get("xetHash")})
            nxt = r.links.get("next", {}).get("url")
    files.sort(key=lambda f: f["path"])
    assert len(files) == config.N_FILES, f"{len(files)} files at the pinned commit, expected {config.N_FILES}"
    out = {"dataset": config.DATASET, "revision": config.REVISION, "subset": config.SUBSET, "source": url,
           "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "pages": pages, "files": files}
    config.TREE_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.TREE_FILE.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    total = sum(f["size"] for f in files)
    print(f"  {len(files)} files, {total / 1e12:.3f} TB compressed, {pages} page(s) -> {config.portable(config.TREE_FILE)}")


if __name__ == "__main__":
    main()
