"""scripts/wait_stock.py: wait until an RTX A6000 is free, then say so. Rents nothing.

    python scripts/wait_stock.py [--hours 3]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from refinery import gpu  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=3)
    a = ap.parse_args()
    hub, end, last = gpu.Cloud(), time.time() + a.hours * 3600, None
    while time.time() < end:
        try:
            st = hub.stock()
            now = {m: st.get(m, 0) for _, m, _ in gpu.FLAVORS}
        except Exception as exc:  # noqa: BLE001  the network may drop; ask again
            now = {"error": type(exc).__name__}
        if now != last:
            print(f"  {time.strftime('%H:%M:%S')} {now}", flush=True)
            last = now
        if any(isinstance(v, int) and v > 0 for v in now.values()):
            print("  an A6000 is free", flush=True)
            return
        time.sleep(30)
    print("  no A6000 in that time", flush=True)


if __name__ == "__main__":
    main()
