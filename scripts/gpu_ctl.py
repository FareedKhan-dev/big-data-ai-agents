"""scripts/gpu_ctl.py: drive the A6000 from the laptop, one subcommand at a time.

  gpu_ctl.py up [--hours H] [--card A6000|L40] [--on-demand | --spot-only] [--wait-min W]
                                              create the VM (spot first), wait for SSH; with W, keep
                                              trying every 45 s until a card is free
  gpu_ctl.py push PATH [PATH ...]             copy files or folders (relative to the project) into ~/pr
  gpu_ctl.py code                             copy refinery/ and vm/ into ~/pr
  gpu_ctl.py run NAME VENV "COMMAND"          start COMMAND detached in ~/pr with ~/venv-VENV, log logs/NAME.log
  gpu_ctl.py sh "COMMAND"                     run a short command and print its output
  gpu_ctl.py tail NAME [N]                    the last N lines of logs/NAME.log
  gpu_ctl.py alive NAME                       whether the command NAME started is still running
  gpu_ctl.py serve NAME MODEL_DIR [--frac F]  vLLM for MODEL_DIR on 127.0.0.1:8000, answering as NAME
  gpu_ctl.py stop NAME | stop-all             stop the vLLM server NAME, or every vLLM server
  gpu_ctl.py pull REMOTE LOCAL                copy a file or folder back
  gpu_ctl.py hibernate | restore | down       stop compute billing, resume, or delete (spot: delete only)
  gpu_ctl.py status                           the VM, running hours and cost so far

Every state change goes to runs/gpu/ledger.jsonl; `up` and `restore` refuse to pass the running-hour cap.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from refinery import config, gpu  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):  # Windows writes a redirected stdout as cp1252; remote logs hold progress bars
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SERVE_FLAGS = ("--host 127.0.0.1 --port 8000 --max-model-len 131072 --max-num-seqs 16 --enable-prefix-caching "
               "--enable-prompt-tokens-details --generation-config vllm --seed 0 --dtype bfloat16")


def vm() -> dict:
    if not gpu.STATE.exists():
        sys.exit("no VM yet: run `gpu_ctl.py up` first")
    return json.loads(gpu.STATE.read_text(encoding="utf-8"))


def wait_ssh(ip: str, timeout: int = 600) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if gpu.ssh(ip, "echo ready", timeout=30, check=False).stdout.strip() == "ready":
                return
        except subprocess.TimeoutExpired:
            pass
        time.sleep(10)
    raise TimeoutError("SSH did not come up")


def push(paths: list[Path], base: Path = config.ROOT) -> None:
    ip = vm()["ip"]
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / "push.tar.gz"
        with tarfile.open(tar, "w:gz") as tf:
            for p in paths:
                p = (base / p).resolve() if not p.is_absolute() else p.resolve()
                tf.add(p, arcname=p.relative_to(base.resolve()).as_posix(),
                       filter=lambda ti: None if "__pycache__" in ti.name else ti)
        gpu.ssh(ip, f"mkdir -p {gpu.HOME}/logs")
        gpu.scp_to(ip, tar, f"{gpu.HOME}/push.tar.gz")
    gpu.ssh(ip, f"cd {gpu.HOME} && tar xzf push.tar.gz && rm push.tar.gz")
    print(f"  pushed {len(paths)} path(s) to {gpu.HOME}")


def run_line(name: str, venv: str, command: str) -> str:
    return gpu.detached_line(name, f"bash -c {shlex.quote(command)}", venv)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--on-demand", action="store_true", help="refuse spot cards")
    ap.add_argument("--spot-only", action="store_true", help="refuse on-demand cards")
    ap.add_argument("--card", default="A6000", choices=sorted(gpu.CARDS), help="the card to rent")
    ap.add_argument("--wait-min", type=float, default=0.0)
    ap.add_argument("--frac", type=float, default=0.55)
    a = ap.parse_args(argv)
    hub = gpu.Cloud()

    if a.cmd == "up":
        give_up = time.time() + a.wait_min * 60
        while True:
            try:
                v = hub.create(f"{gpu.NAME_PREFIX}{int(time.time()) % 10**6}", hours=a.hours, spot_ok=not a.on_demand,
                               spot_only=a.spot_only, card=a.card)
                break
            except gpu.GpuHoursExceeded:
                raise
            except RuntimeError as exc:  # no card free, or a create that lost the race for one
                left = hub.ours()
                if left:  # never start a second VM while a first may exist
                    raise RuntimeError(f"create failed but the provider lists {[x.get('id') for x in left]}: {exc}") from exc
                if time.time() > give_up:
                    raise
                print(f"  {time.strftime('%H:%M:%S')} no card yet ({str(exc)[:80]}); trying again in 45 s", flush=True)
                time.sleep(45)
            except httpx.TransportError as exc:  # this PC's network dropped (a DNS lookup, a reset): wait and look again
                if time.time() > give_up:
                    raise
                print(f"  {time.strftime('%H:%M:%S')} network error ({type(exc).__name__}); trying again in 45 s",
                      flush=True)
                time.sleep(45)
                try:
                    left = hub.ours()
                except httpx.TransportError:
                    continue
                if left:  # a create whose answer was lost: never start a second VM, and say which one to look at
                    raise RuntimeError(f"a network error during create, and the provider lists "
                                       f"{[x.get('id') for x in left]}: record or delete it yourself") from exc
        print(f"  VM {v['id']}: {v['flavor']} at {v['usd_per_hour']} USD/h; waiting for it", flush=True)
        ip = hub.wait_active(v["id"])
        wait_ssh(ip)
        print(f"  ready at {ip}; {gpu.running_hours():.2f} running hours so far", flush=True)
    elif a.cmd == "code":
        push([Path("refinery"), Path("vm")])
    elif a.cmd == "push":
        push([Path(p) for p in a.args])
    elif a.cmd == "run":
        name, venv, command = a.args[0], a.args[1], a.args[2]
        print(f"  started {name}, pid {gpu.ssh(vm()['ip'], run_line(name, venv, command)).stdout.strip()}")
    elif a.cmd == "sh":
        r = gpu.ssh(vm()["ip"], f"cd {gpu.HOME} && {a.args[0]}", check=False, timeout=600)
        print(r.stdout + r.stderr)
    elif a.cmd == "tail":
        n = a.args[1] if len(a.args) > 1 else "30"
        print(gpu.ssh(vm()["ip"], f"tail -n {n} {gpu.HOME}/logs/{a.args[0]}.log", check=False).stdout)
    elif a.cmd == "alive":
        r = gpu.ssh(vm()["ip"], f"kill -0 $(cat {gpu.HOME}/logs/{a.args[0]}.pid) 2>/dev/null && echo yes || echo no",
                    check=False)
        print(r.stdout.strip())
    elif a.cmd == "serve":
        name, model_dir = a.args[0], a.args[1]
        command = f"vllm serve {model_dir} --served-model-name {name} --gpu-memory-utilization {a.frac} {SERVE_FLAGS}"
        try:
            pid = gpu.ssh(vm()["ip"], gpu.detached_line(f"serve_{name}", command, "serve"), timeout=30,
                          check=False).stdout.strip()
        except subprocess.TimeoutExpired:
            pid = "(started; the SSH session stayed open)"
        print(f"  vLLM {name} for {model_dir} on 127.0.0.1:8000, pid {pid}")
    elif a.cmd in ("stop", "stop-all"):
        pattern = f"[-]-served-model-name {a.args[0]} " if a.cmd == "stop" else "[v]llm serve|[V]LLM::EngineCore"
        out = gpu.ssh(vm()["ip"], gpu.stop_line(pattern), check=False, timeout=90).stdout
        print(f"  stopped; GPU memory in use now: {out.strip()}")
    elif a.cmd == "pull":
        gpu.scp_from(vm()["ip"], f"{gpu.HOME}/{a.args[0]}", Path(a.args[1]))
        print(f"  pulled {a.args[0]} to {a.args[1]}")
    elif a.cmd in ("hibernate", "restore", "down"):
        v = vm()
        if a.cmd == "down":
            s, d = hub.delete(v["id"])
        else:
            s, d = hub.power(v["id"], "hibernate" if a.cmd == "hibernate" else "hibernate-restore", hours=a.hours)
        print(f"  {a.cmd}: HTTP {s} {d.get('message', '')}")
    elif a.cmd == "status":
        v = json.loads(gpu.STATE.read_text(encoding="utf-8")) if gpu.STATE.exists() else {}
        if v:
            s, d = hub.call("GET", f"/core/virtual-machines/{v['id']}")
            inst = d.get("instance") or {}
            print(f"  VM {v['id']} {v.get('flavor')} status={inst.get('status')} power={inst.get('power_state')}")
        print(f"  running hours {gpu.running_hours():.2f} of {config.VM_HARD_STOP_HOURS}; cost {gpu.spent():.2f} USD")
    else:
        sys.exit(f"unknown command {a.cmd}")


main_args = main

if __name__ == "__main__":
    main()
