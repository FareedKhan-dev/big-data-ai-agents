"""scripts/fetch_fixtures.py: the 20 public documents that the notebook and the tests read.

    python scripts/fetch_fixtures.py

One counted request to the Hugging Face Hub, then three ranged reads of one Parquet file at the pinned commit: its
footer and two of its row groups, about 34 MB in all. Only the 20 rows named in data/fixtures/manifest.json are kept, and
each text must match the sha256 recorded there. Both row groups were left out of every pool the study drew (D1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from refinery import config, data  # noqa: E402


def main() -> None:
    manifest = json.loads((config.FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    source = manifest["source"]
    f = next(x for x in data.load_tree() if x["path"] == source["path"])
    print(f"  reading {config.DATASET} at commit {source['revision'][:8]}, file {data.file_stem(f['path'])}")
    reader = data.HubReader()
    meta, footer = reader.footer(f["path"], f["size"])
    groups = {data.shard_id(f["path"], g): reader.row_group(f["path"], f["size"], meta, g) for g in source["row_groups"]}

    kept = []
    for row in manifest["rows"]:
        one = groups[row["shard"]].slice(row["row_in_group"], 1)
        if data.text_sha(one["text"][0].as_py()) != row["text_sha256"]:
            raise SystemExit(f"{row['shard']}, row {row['row_in_group']}: not the text the manifest records")
        kept.append(one)
    table = pa.concat_tables(kept).unify_dictionaries()
    pq.write_table(table, config.FIXTURES / "fixtures.parquet", compression="zstd")
    (config.FIXTURES / f"footer_{data.file_stem(f['path'])}.bin").write_bytes(footer)
    print(f"  kept {table.num_rows} documents, every text checked ({reader.counted} counted request, {reader.ranged} "
          f"ranged reads, {reader.bytes / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
