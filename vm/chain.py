"""vm/chain.py: run a list of steps on the VM itself, one after the other, with no laptop in the loop.

    python3 vm/chain.py runs/chain/plan.json [--from STEP]

A laptop that goes off must not stop a session between steps. The laptop writes a plan and starts this script. The script runs the steps in order and keeps
its own record, and the laptop only watches, copies results home and deletes the VM at the end.

A step has a name, a kind and a time limit:
  run    a shell command in one of the two environments, logged to logs/<name>.log
  serve  a vLLM server: started in its own session, ready only when it answers with its own model name
  stop   every vLLM process ended, and the GPU memory checked
Finished steps are written to runs/chain/state.json, so a restart skips them. The first step that fails
stops the chain, with the end of its log in the record. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASH = os.environ.get("PR_BASH", "bash")  # the offline tests run this file with another bash
ENV_LINE = ("export PR_ON_VM=1 HF_HOME=~/pr/.hf-home TIKTOKEN_CACHE_DIR=~/pr/.hf-home/tiktoken; "
            "source ~/venv-{venv}/bin/activate && ")


class StepFailed(RuntimeError):
    """A step ended badly; the message carries the end of its log."""


class Chain:
    def __init__(self, plan: dict, root: Path = ROOT, env_line: str = ENV_LINE, poll_s: float = 5.0):
        self.plan, self.root, self.env_line, self.poll_s = plan, root, env_line, poll_s
        self.path = root / "runs" / "chain" / "state.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        (root / "logs").mkdir(exist_ok=True)
        self.state = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"steps": {}}

    def save(self, **kw) -> None:
        self.state.update(kw, saved=time.time())
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)  # a reader never sees half a file

    def log_of(self, step: dict) -> Path:
        return self.root / "logs" / f"{step.get('log', step['name'])}.log"

    def tail(self, step: dict, lines: int = 25) -> str:
        p = self.log_of(step)
        return "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]) if p.exists() else ""

    def start(self, step: dict) -> subprocess.Popen:
        venv = step.get("venv")
        line = (self.env_line.format(venv=venv) if venv else "") + step["command"]
        with open(self.log_of(step), "ab") as log:
            return subprocess.Popen([BASH, "-c", line], cwd=self.root, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)

    def run(self, step: dict) -> None:
        p = self.start(step)
        try:
            code = p.wait(timeout=step["minutes"] * 60)
        except subprocess.TimeoutExpired:
            end_group(p)
            raise StepFailed(f"ran past {step['minutes']} minutes\n{self.tail(step)}") from None
        if code != 0:
            raise StepFailed(f"exit code {code}\n{self.tail(step)}")

    def serve(self, step: dict) -> None:
        p = self.start(step)
        deadline = time.time() + step["minutes"] * 60
        while time.time() < deadline:
            if step["model"] in served(step.get("port", 8000)):
                return
            if p.poll() is not None:
                raise StepFailed(f"the server ended with code {p.returncode}\n{self.tail(step)}")
            time.sleep(self.poll_s)
        raise StepFailed(f"no answer as {step['model']} within {step['minutes']} minutes\n{self.tail(step)}")

    def execute(self, start_from: str | None = None) -> str:
        """Run every step that is not done yet; returns "done" or "failed"."""
        names = [s["name"] for s in self.plan["steps"]]
        if start_from:
            for n in names[names.index(start_from):]:
                self.state["steps"].pop(n, None)
        self.save(status="running", pid=os.getpid(), error="")
        for step in self.plan["steps"]:
            rec = self.state["steps"].get(step["name"], {})
            if rec.get("ok"):
                continue
            self.state["steps"][step["name"]] = {"start": time.time()}
            self.save(step=step["name"])
            print(f"[{time.strftime('%H:%M:%S')}] {step['name']}", flush=True)
            try:
                (self.serve if step["kind"] == "serve" else self.run)(step)
            except StepFailed as exc:
                self.state["steps"][step["name"]].update(end=time.time(), ok=False)
                self.save(status="failed", error=f"{step['name']}: {str(exc)[-3000:]}")
                print(f"[{time.strftime('%H:%M:%S')}] {step['name']} FAILED", flush=True)
                return "failed"
            self.state["steps"][step["name"]].update(end=time.time(), ok=True)
            self.save()
        self.save(status="done", step="")
        print(f"[{time.strftime('%H:%M:%S')}] every step is done", flush=True)
        return "done"


def end_group(p: subprocess.Popen) -> None:
    """End a step and everything it started."""
    for sig in ("SIGTERM", "SIGKILL"):
        try:
            os.killpg(p.pid, getattr(signal, sig))
        except (AttributeError, ProcessLookupError, PermissionError):
            p.kill()
        try:
            p.wait(timeout=20)
            return
        except subprocess.TimeoutExpired:
            continue


def served(port: int) -> list[str]:
    """The model names the server on this port answers with; [] when nothing answers."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
            return [m["id"] for m in json.loads(r.read())["data"]]
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError):
        return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--from", dest="start_from", default=None)
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    sys.exit(0 if Chain(plan).execute(a.start_from) == "done" else 1)


if __name__ == "__main__":
    main()
