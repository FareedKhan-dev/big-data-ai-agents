"""vm/side_wait.py: wait until vm/side_readers.sh has ended (D41), then exit with its exit code.

Session B's reader steps that do not need the trial run beside it (vm/side_readers.sh); the chain's own steps that
start a reader server of their own wait here first, so two servers never share the card. Standard library only.
"""

import sys
import time
from pathlib import Path

DONE = Path(__file__).resolve().parents[1] / "logs" / "side.exit"

if __name__ == "__main__":
    while not DONE.exists():
        time.sleep(10)
    text = DONE.read_text(encoding="utf-8").strip()
    print(f"the side reader steps ended with exit {text or '?'}", flush=True)
    sys.exit(int(text) if text.isdigit() else 1)
