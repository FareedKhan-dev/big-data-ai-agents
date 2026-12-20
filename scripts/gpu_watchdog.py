"""scripts/gpu_watchdog.py: keep the A6000 inside the running-hour cap while nobody is looking.

  gpu_watchdog.py [--phase-deadline-min M] [--margin-min 15]

Every minute: when the VM's running hours come within `--margin-min` of the cap (config.VM_HARD_STOP_HOURS),
pull runs/ back and delete the VM. When the optional phase deadline passes, hibernate it (an on-demand VM
keeps its disk; a spot VM cannot hibernate, so it is pulled and deleted instead). Run it in the background
whenever the VM is up.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from refinery import config, gpu  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):  # Windows writes a redirected stdout as cp1252; remote logs hold progress bars
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def pull_all(ip: str) -> None:
    for remote in ("runs/eval", "runs/train", "runs/checks", "logs"):
        try:
            gpu.scp_from(ip, f"{gpu.HOME}/{remote}", config.RUNS / "vm" / remote.replace("/", "_"))
        except Exception as exc:  # noqa: BLE001  pull what we can; deleting must still happen
            print(f"  watchdog: pull of {remote} failed: {exc}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase-deadline-min", type=float, default=0)
    ap.add_argument("--margin-min", type=float, default=15)
    a = ap.parse_args()
    phase_deadline = time.time() + a.phase_deadline_min * 60 if a.phase_deadline_min else None
    hub = gpu.Cloud()
    while True:
        if not gpu.STATE.exists():
            time.sleep(60)
            continue
        v = json.loads(gpu.STATE.read_text(encoding="utf-8"))
        hours = gpu.running_hours()
        if hours >= config.VM_HARD_STOP_HOURS - a.margin_min / 60:
            print(f"  watchdog: {hours:.2f} running hours, at the cap; pulling and deleting", flush=True)
            if v.get("ip"):
                pull_all(v["ip"])
            s, d = hub.delete(v["id"])
            print(f"  watchdog: delete HTTP {s} {d.get('message', '')}", flush=True)
            return
        if phase_deadline and time.time() >= phase_deadline:
            if v.get("spot"):
                pull_all(v["ip"])
                s, d = hub.delete(v["id"])
            else:
                s, d = hub.power(v["id"], "hibernate")
            print(f"  watchdog: phase deadline; {'delete' if v.get('spot') else 'hibernate'} HTTP {s}", flush=True)
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
