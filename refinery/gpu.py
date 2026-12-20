"""refinery/gpu.py: the rented A6000: create, hibernate, restore and delete it, reach it over SSH, count its hours.

`Cloud` speaks the REST API of the GPU cloud the study rented from. Its address, region, environment and key file come
from the environment (.env.example), and its machine types from CARDS; another cloud needs the same few methods.
The cap is in running hours: every state change goes to runs/gpu/ledger.jsonl with its time and price, `running_hours()` sums the intervals the VM was running, and nothing starts or
restores when the hours asked for would pass config.VM_HARD_STOP_HOURS. The plan runs three sessions (A, B
and C), each a spot A6000 created for it and deleted at its end; a spot VM cannot hibernate.

SSH is the only way in: the firewall opens port 22 to this laptop's current address alone, and every
server on the VM binds to 127.0.0.1 and is reached through a tunnel. A server is stopped by its command
line, never by a pid file alone, and counts as up only when it answers with its own model name.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import httpx

from . import config

SSH, SCP, KEYGEN = (shutil.which(name) or name for name in ("ssh", "scp", "ssh-keygen"))
KEY = config.ROOT / ".ssh" / "pr_key"
KEY_NAME = "pdf-refinery-key"
NAME_PREFIX = "pr-"
# The GPU cloud's REST API. Until PR_GPU_CLOUD_API is set, the address is a placeholder that never resolves
CLOUD_API = os.environ.get("PR_GPU_CLOUD_API") or "https://gpu-cloud.invalid/v1"
ENV = os.environ.get("PR_GPU_CLOUD_ENVIRONMENT", "")
REGION = os.environ.get("PR_GPU_CLOUD_REGION", "")
# driver R570 (CUDA 12.8); vm/setup.sh installs CUDA 12.9 builds
IMAGES = ("Ubuntu Server 22.04 LTS R570 CUDA 12.8", "Ubuntu Server 24.04 LTS R570 CUDA 12.8")
# one 48 GB card, spot first, on demand only when no spot card is in stock: (the machine type as your cloud names it,
# its name in the cloud's stock list, US dollars an hour). The study ran on the RTX A6000
CARDS = {"A6000": [("A6000-spot", "RTX-A6000-spot", 0.40), ("A6000", "RTX-A6000", 0.50)],
         "L40": [("L40-spot", "L40-spot", 0.80), ("L40", "L40", 1.00)]}
FLAVORS = CARDS["A6000"]
PUBLIC_IP_USD = 0.00672
LEDGER = config.RUNS / "gpu" / "ledger.jsonl"
STATE = config.RUNS / "gpu" / "vm.json"
HOME = config.VM_HOME


class GpuHoursExceeded(RuntimeError):
    """Starting or keeping the VM would pass the running-hour cap."""


def _log(event: str, **kw) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), "event": event, **kw}) + "\n")


def _intervals(ledger: Path | None = None, now: float | None = None) -> list[tuple[float, float, float]]:
    """(start, end, USD per hour) of every interval a VM was running; billing counts from the create call."""
    ledger = ledger or LEDGER
    if not ledger.exists():
        return []
    now = time.time() if now is None else now
    running, out = {}, []
    for line in ledger.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        vid = e.get("vm")
        if e["event"] in ("create", "restore"):
            running[vid] = (e["t"], e.get("usd_per_hour", config.VM_PRICE_PER_HOUR))
        elif e["event"] in ("hibernate", "delete") and vid in running:
            t0, price = running.pop(vid)
            out.append((t0, e["t"], price))
    out += [(t0, now, price) for t0, price in running.values()]
    return out


def running_hours(ledger: Path | None = None, now: float | None = None) -> float:
    """Hours the VM has run so far, the figure the cap counts."""
    return sum(b - a for a, b, _ in _intervals(ledger, now)) / 3600


def spent(ledger: Path | None = None, now: float | None = None) -> float:
    """USD the VM has cost so far, its GPU price plus the public address."""
    return sum((b - a) / 3600 * (p + PUBLIC_IP_USD) for a, b, p in _intervals(ledger, now))


def check_hours(more: float) -> None:
    """Refuse to start or restore when `more` running hours would pass the cap."""
    if running_hours() + more > config.VM_HARD_STOP_HOURS:
        raise GpuHoursExceeded(f"{more:.2f} h more would bring the A6000 to {running_hours() + more:.2f} running "
                               f"hours, past the {config.VM_HARD_STOP_HOURS} h cap")


class Cloud:
    """The GPU cloud's VM API. The key is read once from a file and never printed."""

    def __init__(self, transport: httpx.BaseTransport | None = None):
        key = config.GPU_CLOUD_KEY_FILE.read_text(encoding="utf-8").strip()
        self.http = httpx.Client(base_url=CLOUD_API, transport=transport, timeout=60,
                                 headers={"api_key": key, "User-Agent": config.USER_AGENT,
                                          "Accept": "application/json", "Content-Type": "application/json"})

    def call(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        r = self.http.request(method, path, json=body)
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, {"text": r.text[:300]}

    def stock(self) -> dict[str, int]:
        _, d = self.call("GET", "/core/stocks")
        out = {}
        for g in d.get("stocks") or []:
            if g.get("region") != REGION:
                continue
            for m in g.get("models") or []:
                n = (m.get("configurations") or {}).get("1x") or 0
                out[m.get("model")] = int(n) if str(n).isdigit() else 0
        return out

    def image(self) -> str:
        _, d = self.call("GET", "/core/images")
        names = {i.get("name") for g in d.get("images") or [] for i in (g.get("images") or [])}
        for name in IMAGES:
            if name in names:
                return name
        raise RuntimeError("none of the CUDA 12.8 images is offered in this region")

    def choose(self, spot_ok: bool = True, spot_only: bool = False, card: str = "A6000") -> tuple[str, float]:
        """One `card` in stock now, spot first; spot_ok=False asks for on demand only, spot_only=True for spot only."""
        st = self.stock()
        for flavor, model, price in CARDS[card]:
            if "spot" in flavor and not spot_ok:
                continue
            if "spot" not in flavor and spot_only:
                continue
            if st.get(model, 0) > 0:
                return flavor, price
        raise RuntimeError(f"no {card} in stock in {REGION}: {st}")

    def ensure_key(self) -> None:
        if not KEY.exists():
            KEY.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([KEYGEN, "-q", "-t", "ed25519", "-N", "", "-C", "pdf-refinery", "-f", str(KEY)], check=True)
        _, d = self.call("GET", "/core/keypairs")
        if any(k.get("name") == KEY_NAME and k.get("environment", {}).get("name", ENV) == ENV
               for k in d.get("keypairs") or []):
            return
        pub = KEY.with_suffix(".pub").read_text(encoding="utf-8").strip()
        s, d = self.call("POST", "/core/keypairs", {"name": KEY_NAME, "environment_name": ENV, "public_key": pub})
        if s != 200 and "exist" not in json.dumps(d).lower():
            raise RuntimeError(f"keypair import failed: HTTP {s} {json.dumps(d)[:200]}")

    def create(self, name: str, hours: float, spot_ok: bool = True, spot_only: bool = False, card: str = "A6000") -> dict:
        check_hours(hours)
        flavor, price = self.choose(spot_ok, spot_only, card)
        self.ensure_key()
        body = {"name": name, "environment_name": ENV, "image_name": self.image(), "flavor_name": flavor,
                "key_name": KEY_NAME, "count": 1, "assign_floating_ip": True, "security_rules": [ssh_rule(my_ip())]}
        s, d = self.call("POST", "/core/virtual-machines", body)
        inst = (d.get("instances") or [{}])[0]
        if s != 200 or not inst.get("id"):
            raise RuntimeError(f"VM create failed: HTTP {s} {json.dumps(d)[:300]}")
        vm = {"id": inst["id"], "name": name, "flavor": flavor, "usd_per_hour": price, "spot": "spot" in flavor}
        _log("create", vm=vm["id"], flavor=flavor, usd_per_hour=price)
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(vm, indent=2), encoding="utf-8")
        return vm

    def wait_active(self, vm_id: int, timeout_s: int = 900) -> str:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                _, d = self.call("GET", f"/core/virtual-machines/{vm_id}")
            except httpx.TransportError:  # this PC's network dropped; the VM is already recorded, so look again
                time.sleep(10)
                continue
            inst = d.get("instance") or {}
            if inst.get("status") == "ACTIVE" and inst.get("floating_ip"):
                vm = json.loads(STATE.read_text(encoding="utf-8"))
                vm["ip"] = inst["floating_ip"]
                STATE.write_text(json.dumps(vm, indent=2), encoding="utf-8")
                return inst["floating_ip"]
            if inst.get("status") in ("ERROR", "FAILED"):
                raise RuntimeError(f"VM {vm_id} failed: {json.dumps(inst)[:300]}")
            time.sleep(10)
        raise TimeoutError(f"VM {vm_id} was not ACTIVE within {timeout_s} s")

    def power(self, vm_id: int, action: str, hours: float = 0.5) -> tuple[int, dict]:
        """hibernate or hibernate-restore (the API takes these as GET); a restore checks the cap first."""
        vm = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
        if action == "hibernate-restore":
            check_hours(hours)
        if action == "hibernate" and vm.get("spot"):
            raise RuntimeError("a spot VM cannot hibernate; pull results and delete it instead")
        s, d = self.call("GET", f"/core/virtual-machines/{vm_id}/{action}")
        if s == 200:
            _log({"hibernate": "hibernate", "hibernate-restore": "restore"}.get(action, action), vm=vm_id,
                 usd_per_hour=vm.get("usd_per_hour", config.VM_PRICE_PER_HOUR))
        return s, d

    def delete(self, vm_id: int) -> tuple[int, dict]:
        s, d = self.call("DELETE", f"/core/virtual-machines/{vm_id}")
        if s == 200:
            _log("delete", vm=vm_id)
        return s, d

    def allow_me(self, vm_id: int) -> str:
        """Open the VM's SSH rule for this laptop's address now; a home address can change in a long run."""
        s, d = self.call("POST", f"/core/virtual-machines/{vm_id}/sg-rules", ssh_rule(my_ip()))
        return f"HTTP {s} {d.get('message', '')}".strip()

    def ours(self) -> list[dict]:
        """This project's VMs the provider lists now (names start with NAME_PREFIX)."""
        _, d = self.call("GET", "/core/virtual-machines")
        return [v for v in d.get("instances") or [] if str(v.get("name", "")).startswith(NAME_PREFIX)]

    def status(self, vm_id: int) -> str | None:
        _, d = self.call("GET", f"/core/virtual-machines/{vm_id}")
        return (d.get("instance") or {}).get("status")

    def credit(self) -> float | None:
        _, d = self.call("GET", "/billing/user-credit/credit")
        return (d.get("data") or {}).get("credit")


def ssh_rule(ip: str) -> dict:
    """The firewall rule that lets one address reach port 22."""
    return {"direction": "ingress", "protocol": "tcp", "ethertype": "IPv4", "remote_ip_prefix": f"{ip}/32",
            "port_range_min": 22, "port_range_max": 22}


ADDRESS_SERVICES = ("https://api.ipify.org", "https://checkip.amazonaws.com", "https://ipv4.icanhazip.com",
                    "https://ifconfig.me/ip", "https://1.1.1.1/cdn-cgi/trace")


def my_ip() -> str:
    """This laptop's public IPv4 address, to lock the VM's SSH rule to it. Some connections block
    one address service or another, so each is asked until one answers."""
    for url in ADDRESS_SERVICES:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            with urllib.request.urlopen(req, timeout=10) as r:
                found = re.search(r"(?:^|ip=)(\d{1,3}(?:\.\d{1,3}){3})\s*$", r.read().decode(), re.M)
            if found:
                return found.group(1)
        except OSError:
            continue
    raise RuntimeError("no address service answered; is the laptop online?")


def _ssh_base(ip: str) -> list[str]:
    return [SSH, "-i", str(KEY), "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=30", "-o", "LogLevel=ERROR", f"ubuntu@{ip}"]


def ssh(ip: str, command: str, timeout: int = 3600, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(_ssh_base(ip) + [command], capture_output=True, text=True, timeout=timeout,
                          check=check, encoding="utf-8", errors="replace")


def _scp(args: list[str]) -> None:
    subprocess.run([SCP, "-r", "-i", str(KEY), "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "LogLevel=ERROR"] + args, check=True, timeout=3600)


def scp_to(ip: str, local: Path, remote: str) -> None:
    _scp([str(local), f"ubuntu@{ip}:{remote}"])


def scp_from(ip: str, remote: str, local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    _scp([f"ubuntu@{ip}:{remote}", str(local)])


def tunnel(ip: str, ports: list[int]) -> subprocess.Popen:
    """Forward each local port to the same port on the VM's 127.0.0.1. The caller ends it with terminate():
    this is the ssh process itself, not a launcher whose child could outlive it and keep the ports."""
    args = []
    for p in ports:
        args += ["-L", f"{p}:127.0.0.1:{p}"]
    return subprocess.Popen(_ssh_base(ip)[:-1] + ["-N", "-o", "ExitOnForwardFailure=yes"] + args + [_ssh_base(ip)[-1]])


def detached_line(name: str, command: str, venv: str | None = "serve") -> str:
    """The shell line that starts COMMAND in its own session, logs it, and records the command's own pid.

    The braces keep `&` to the command alone (without them the whole `cd && ...` chain goes
    to the background and the pid file names the wrapping shell)."""
    activate = f"source ~/venv-{venv}/bin/activate && " if venv else ""
    return (f"cd {HOME} && mkdir -p logs && export PR_ON_VM=1 HF_HOME={HOME}/.hf-home "
            f"TIKTOKEN_CACHE_DIR={HOME}/.hf-home/tiktoken "
            f"&& {activate}{{ setsid nohup {command} > logs/{name}.log 2>&1 < /dev/null & echo $! > logs/{name}.pid; }} "
            f"&& cat logs/{name}.pid")


def stop_line(pattern: str) -> str:
    """The shell line that stops every process group whose command line matches PATTERN (TERM, then KILL).

    PATTERN's first character should sit in brackets (for example `[v]llm serve`), so it never matches the
    shell running this line."""
    groups = f"$(ps -eo pgid=,args= | grep -E -- '{pattern}' | awk '{{print $1}}' | sort -u)"
    return (f"for g in {groups}; do kill -TERM -- -$g 2>/dev/null; done; sleep 10; "
            f"for g in {groups}; do kill -KILL -- -$g 2>/dev/null; done; sleep 2; "
            "nvidia-smi --query-gpu=memory.used --format=csv,noheader")


# Removes Hugging Face cache blobs no model folder links to any more (removing a model's
# folder alone frees nothing, and a full disk stops a server)
PRUNE_HF = rf"""cd {HOME}/.hf-home/hub 2>/dev/null || exit 0
find . -path ./blobs -prune -o -type l -print | while read -r l; do readlink -f "$l"; done | sort -u > /tmp/keep_blobs.txt
find blobs -type f 2>/dev/null | while read -r f; do
  grep -qxF "$(readlink -f "$f")" /tmp/keep_blobs.txt || rm -f "$f"
done
df -h / | tail -1"""


def served_models(ip: str, port: int) -> list[str]:
    """The model ids a server on the VM's 127.0.0.1:PORT answers with, or [] when nothing answers. A server
    is ready only when its own name is in this list: an earlier server left on the port also answers."""
    out = ssh(ip, f"curl -s -m 5 127.0.0.1:{port}/v1/models", timeout=60, check=False).stdout
    try:
        return [m["id"] for m in json.loads(out)["data"]]
    except (ValueError, KeyError, TypeError):
        return []
