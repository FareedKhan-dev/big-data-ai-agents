"""scripts/tier_fill.py: the cheap tier on the rows the pass left unread, on rented CPU machines (Dec 18).

    python scripts/tier_fill.py start --machines 3   rent the CPU machines, send the code and inputs, set them up
    python scripts/tier_fill.py plan                 once the pass's tier files are home: the unread row groups, split
    python scripts/tier_fill.py go                   send each machine its plan and start its fill
    python scripts/tier_fill.py watch --every-min 3  copy finished tier files home, delete each machine when it is done
    python scripts/tier_fill.py status               what each machine has done (counts only)

The machines are CPU only (FLAVOR, priced per vCPU and per GB of memory), so no card hour of the 12-hour stop is used.
Their ledger is runs/tier_fill/ledger.jsonl and their record runs/tier_fill/vms.json, which holds their addresses and
is never printed. A machine is deleted when its fill is done and its files are home, or at its deadline whatever else
happens (D11's rule for the cards).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from refinery import config, gpu  # noqa: E402

OUT = config.RUNS / "tier_fill"
LEDGER = OUT / "ledger.jsonl"
VMS = OUT / "vms.json"
INDEX = config.RUNS / "session_a" / "runs" / "index" / "shards.parquet"
C1, C2 = config.RUNS / "session_c" / "runs", config.RUNS / "session_c2" / "runs"
TIER_DIRS = (C1 / "pass" / "tier", C2 / "pass" / "tier", C2 / "pass" / "prelude_tier")
INPUTS = {  # served path on the machine (under ~/pr/runs/home) -> the file at home
    "index/shards.parquet": INDEX,
    "kind.bin": C2 / "production" / "kind.bin",
    "tier_programs.json": C2 / "pass" / "tier_programs.json",
    "tier_drop.json": C2 / "production" / "tier_drop.json",
}
CODE = ("refinery", "vm", "data/finepdfs/tree.json")
FLAVOR, IMAGE = "cpu-8", "Ubuntu Server 22.04 LTS (Jammy Jellyfish)"
USD_PER_HOUR = 8 * 0.05 + 8 * 0.025  # 8 vCPUs and 8 GB, priced per vCPU and per GB
DEADLINE_HOURS = 3.5  # a machine older than this is copied once and deleted, done or not
STREAMS = 4
REMOTE = f"{gpu.HOME}/runs/tier_fill"


def scrub(text: str) -> str:
    """No machine address in anything this script prints or raises."""
    return re.sub(r"\d{1,3}(?:\.\d{1,3}){3}", "<address>", text)


def say(msg: str) -> None:
    print(f"  {time.strftime('%H:%M:%S', time.gmtime())} {scrub(msg)}", flush=True)


def log(event: str, **kw) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"t": time.time(), "event": event, **kw}) + "\n")


def vms() -> list[dict]:
    return json.loads(VMS.read_text("utf-8")) if VMS.exists() else []


def save_vms(rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = VMS.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    tmp.replace(VMS)


# ---- plan

def covered(dirs=TIER_DIRS) -> set[str]:
    """Every shard (row group) some tier file at home holds rows of."""
    seen: set[str] = set()
    for d in dirs:
        for p in sorted(Path(d).glob("*.parquet")):
            t = pq.read_table(p, columns=["key"])
            if t.num_rows:
                seen.update(pc.unique(pc.utf8_slice_codeunits(t["key"], 0, 14)).to_pylist())
    return seen


def split(rows: list[dict], machines: int) -> list[dict[int, list[int]]]:
    """The unread row groups by file, files dealt to machines by bytes, largest first (each file on one machine, so
    each machine resolves its own links and writes whole tier files)."""
    by_file: dict[int, list[dict]] = {}
    for r in rows:
        by_file.setdefault(r["file"], []).append(r)
    load = [0] * machines
    plans: list[dict[int, list[int]]] = [{} for _ in range(machines)]
    for f, rs in sorted(by_file.items(), key=lambda x: (-sum(r["end"] - r["start"] for r in x[1]), x[0])):
        i = min(range(machines), key=lambda j: (load[j], j))
        plans[i][f] = sorted(r["row_group"] for r in rs)
        load[i] += sum(r["end"] - r["start"] for r in rs)
    return plans


def step_plan(machines: int) -> dict:
    index = pq.read_table(INDEX, columns=["shard", "file", "row_group", "rows", "start", "end"]).to_pylist()
    have = covered()
    left = [r for r in index if r["shard"] not in have]
    plans = split(left, machines)
    OUT.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(plans):
        (OUT / f"plan_{i}.json").write_text(json.dumps({"machine": i, "files": {str(f): g for f, g in p.items()}}),
                                           encoding="utf-8")
    rep = {"row_groups": len(index), "rows": sum(r["rows"] for r in index), "covered_row_groups": len(have),
           "left_row_groups": len(left), "left_rows": sum(r["rows"] for r in left),
           "left_gb": round(sum(r["end"] - r["start"] for r in left) / 1e9, 1),
           "machines": [{"files": len(p), "row_groups": sum(len(g) for g in p.values())} for p in plans]}
    (OUT / "plan.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


# ---- start

def create(api: gpu.Cloud, i: int) -> dict:
    api.ensure_key()
    body = {"name": f"{gpu.NAME_PREFIX}fill-{i}-{int(time.time()) % 100_000}", "environment_name": gpu.ENV, "image_name": IMAGE,
            "flavor_name": FLAVOR, "key_name": gpu.KEY_NAME, "count": 1, "assign_floating_ip": True,
            "security_rules": [gpu.ssh_rule(gpu.my_ip())]}
    s, d = api.call("POST", "/core/virtual-machines", body)
    inst = (d.get("instances") or [{}])[0]
    if s != 200 or not inst.get("id"):
        raise RuntimeError(f"machine {i}: create failed, HTTP {s} {str(d.get('message', ''))[:200]}")
    log("create", vm=inst["id"], machine=i, flavor=FLAVOR, usd_per_hour=USD_PER_HOUR)
    return {"id": inst["id"], "machine": i, "created": time.time(), "flavor": FLAVOR}


def wait_ip(api: gpu.Cloud, vm_id: int, timeout_s: int = 900) -> str:
    end = time.time() + timeout_s
    while time.time() < end:
        try:
            _, d = api.call("GET", f"/core/virtual-machines/{vm_id}")
        except Exception:  # noqa: BLE001  this PC's network dropped: look again
            time.sleep(10)
            continue
        inst = d.get("instance") or {}
        if inst.get("status") == "ACTIVE" and inst.get("floating_ip"):
            return inst["floating_ip"]
        if inst.get("status") in ("ERROR", "FAILED"):
            raise RuntimeError(f"machine {vm_id} failed to start")
        time.sleep(10)
    raise TimeoutError(f"machine {vm_id} was not ACTIVE within {timeout_s} s")


def ssh_ok(ip: str, cmd: str, timeout: int = 1800) -> str:
    """Run a command on a machine; an error message never carries the address (the command line holds it)."""
    try:
        r = gpu.ssh(ip, cmd, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"timed out after {timeout} s: {cmd[:60]}") from None
    if r.returncode != 0:
        raise RuntimeError(scrub(f"exit {r.returncode}: {cmd[:60]}: {(r.stderr or r.stdout)[-300:]}"))
    return r.stdout


def send(ip: str, tar: Path) -> None:
    for attempt in range(30):  # sshd comes up a little after the provider says ACTIVE
        try:
            ssh_ok(ip, f"mkdir -p {gpu.HOME}/runs/home {gpu.HOME}/logs", timeout=30)
            break
        except RuntimeError:
            time.sleep(10)
    else:
        raise RuntimeError("SSH never answered")
    try:
        gpu.scp_to(ip, tar, f"{gpu.HOME}/push.tar")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"a copy to the machine failed, exit {e.returncode}") from None
    ssh_ok(ip, f"cd {gpu.HOME} && tar xf push.tar && rm push.tar")


def make_tar(dest: Path) -> int:
    with tarfile.open(dest, "w") as tf:
        for p in CODE:
            tf.add(ROOT / p, arcname=p, filter=lambda ti: None if "__pycache__" in ti.name else ti)
        for rel, src in INPUTS.items():
            tf.add(src, arcname=f"runs/home/{rel}")
    return dest.stat().st_size


def prepare(api: gpu.Cloud, v: dict, tar: Path) -> None:
    ip = wait_ip(api, v["id"])
    v["ip"] = ip
    send(ip, tar)
    out = ssh_ok(ip, f"cd {gpu.HOME} && bash vm/setup_cpu.sh > logs/setup_cpu.log 2>&1; tail -4 logs/setup_cpu.log",
                 timeout=1200)
    if "setup ok" not in out:
        raise RuntimeError(f"machine {v['id']}: setup failed: {out[-300:]}")
    v["setup"] = out.strip().splitlines()[-4:]
    v["ready"] = time.time()


def launch(v: dict) -> None:
    try:
        gpu.scp_to(v["ip"], OUT / f"plan_{v['machine']}.json", f"{gpu.HOME}/runs/home/fill_plan.json")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"the plan's copy failed, exit {e.returncode}") from None
    pid = ssh_ok(v["ip"], gpu.detached_line("tierfill", "python -u -m vm.tierfill run", "work"), timeout=60).strip()
    v["pid"], v["started"] = pid, time.time()
    log("start", vm=v["id"], machine=v["machine"])


def in_parallel(fn, rows: list[dict]) -> dict[int, str]:
    errs: dict[int, str] = {}

    def one(v: dict) -> None:
        try:
            fn(v)
        except Exception as e:  # noqa: BLE001  reported by machine; the address is never in the message
            errs[v["id"]] = scrub(f"{type(e).__name__}: {str(e)[:300]}")

    ts = [threading.Thread(target=one, args=(v,)) for v in rows]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return errs


def step_start(machines: int) -> None:
    api = gpu.Cloud()
    if any(not v.get("deleted") for v in vms()):
        sys.exit("a fill machine is still alive (runs/tier_fill/vms.json): watch or delete it first")
    rows = [create(api, i) for i in range(machines)]
    save_vms(rows)
    say(f"created {len(rows)} {FLAVOR} machines: {[v['id'] for v in rows]}")
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / "push.tar"
        say(f"bundle {make_tar(tar) / 1e6:,.0f} MB (code, the index, the classifier, the programs)")
        errs = in_parallel(lambda v: prepare(api, v, tar), rows)
    save_vms(rows)
    for v in rows:
        say(f"machine {v['machine']} (VM {v['id']}): "
            + (f"FAILED {errs[v['id']]}" if v["id"] in errs else f"ready, {v['setup'][-3:]}"))


def step_go() -> None:
    rows = [v for v in vms() if not v.get("deleted")]
    plans = sorted(OUT.glob("plan_*.json"))
    if len(plans) != len(rows) or any(not v.get("ready") for v in rows):
        sys.exit(f"{len(plans)} plans for {len(rows)} live machines, ready: {[bool(v.get('ready')) for v in rows]}")
    errs = in_parallel(launch, rows)
    all_rows = vms()
    by_id = {v["id"]: v for v in rows}
    save_vms([by_id.get(v["id"], v) for v in all_rows])
    for v in rows:
        say(f"machine {v['machine']} (VM {v['id']}): "
            + (f"FAILED {errs[v['id']]}" if v["id"] in errs else f"fill started, pid {v['pid']}"))


# ---- watch

def remote_files(ip: str) -> list[tuple[int, str]]:
    out = ssh_ok(ip, f"cd {REMOTE} 2>/dev/null && find tier -maxdepth 1 \\( -name '*.parquet' -o -name '*.json' \\) "
                     f"-printf '%s %p\\n'; for f in fill.json progress.json; do [ -f $f ] && stat -c '%s %n' $f; done; "
                     f"true", timeout=120)
    rows = []
    for line in out.splitlines():
        size, _, name = line.strip().partition(" ")
        if size.isdigit() and name:
            rows.append((int(size), name))
    return rows


def bring(ip: str, names: list[str], dest: Path) -> int:
    """Copy the named files (relative to the machine's tier_fill folder) under dest, in up to STREAMS tar streams."""
    if not names:
        return 0
    groups = [names[i::STREAMS] for i in range(STREAMS)]
    counts = [0] * len(groups)

    def one(k: int, part: list[str]) -> None:
        if not part:
            return
        cmd = f"cd {REMOTE} && tar cf - {' '.join(part)}"
        with tempfile.TemporaryFile() as fh:
            subprocess.run(gpu._ssh_base(ip) + [cmd], stdout=fh, stderr=subprocess.DEVNULL, timeout=3600)
            if fh.tell() == 0:
                return
            fh.seek(0)
            counts[k] = unpack(fh, dest)

    ts = [threading.Thread(target=one, args=(k, g)) for k, g in enumerate(groups)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return sum(counts)


def unpack(fh, dest: Path) -> int:
    """Extract a tar under dest; links, rooted names and parents are refused (scripts/session_a.py's rule)."""
    n, root = 0, dest.resolve()
    with tarfile.open(fileobj=fh, mode="r:") as tf:
        for m in tf:
            rel = Path(m.name)
            if not m.isfile() or rel.is_absolute() or rel.drive or rel.root or ".." in rel.parts:
                continue
            target = dest / rel
            if not target.resolve().is_relative_to(root):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            with tf.extractfile(m) as src, open(part, "wb") as out:
                out.write(src.read())
            part.replace(target)
            n += 1
    return n


def home_of(v: dict) -> Path:
    return OUT / f"home_{v['id']}"


def copy_round(v: dict) -> dict:
    """New or changed tier files, then the progress and the final record, every round."""
    ip, dest = v["ip"], home_of(v)
    remote = remote_files(ip)
    want = []
    for size, name in remote:
        local = dest / name
        if name.endswith((".parquet", ".json")) and name.startswith("tier/"):
            if not local.exists() or local.stat().st_size != size:
                want.append(name)
    always = [n for _, n in remote if n in ("fill.json", "progress.json")]
    got = bring(ip, want + always, dest)
    return {"copied": got, "tier_files_home": sum(1 for _ in (dest / "tier").glob("*.parquet")) if (dest / "tier").exists()
            else 0, "done": (dest / "fill.json").exists()}


def delete(api: gpu.Cloud, v: dict, why: str) -> None:
    s, _ = api.call("DELETE", f"/core/virtual-machines/{v['id']}")
    if s == 200 or s == 404:
        v["deleted"] = time.time()
        log("delete", vm=v["id"], machine=v["machine"], why=why, http=s)
    say(f"machine {v['machine']} (VM {v['id']}): delete HTTP {s} ({why})")


def step_watch(every_min: float) -> None:
    api = gpu.Cloud()
    while True:
        rows = vms()
        live = [v for v in rows if not v.get("deleted")]
        if not live:
            say("every fill machine is deleted")
            return
        for v in live:
            age_h = (time.time() - v["created"]) / 3600
            if v.get("stuck"):  # a machine the provider never finished building: deleted as soon as it allows
                delete(api, v, "never started")
                continue
            try:
                r = copy_round(v)
                plan = json.loads((OUT / f"plan_{v['machine']}.json").read_text("utf-8"))
                p = {}
                if (home_of(v) / "progress.json").exists():
                    p = json.loads((home_of(v) / "progress.json").read_text("utf-8"))
                say(f"machine {v['machine']}: {r['tier_files_home']} of {len(plan['files'])} tier files home, "
                    f"{p.get('documents', 0):,} documents read, {p.get('gb_per_s', 0)} GB/s, "
                    f"failed {p.get('failed', 0)}, {age_h:.2f} h old")
                if r["done"] and r["tier_files_home"] >= len(plan["files"]):
                    delete(api, v, "done and home")
                elif age_h >= DEADLINE_HOURS:
                    delete(api, v, "deadline")
            except Exception as e:  # noqa: BLE001  a failed round is tried again; past the deadline it deletes anyway
                say(f"machine {v['machine']}: round failed: {type(e).__name__}: {str(e)[:200]}")
                if age_h >= DEADLINE_HOURS + 0.25:
                    delete(api, v, "deadline, copy failing")
        save_vms(rows)
        time.sleep(every_min * 60)


def step_status() -> None:
    for v in vms():
        p = home_of(v) / "progress.json"
        d = json.loads(p.read_text("utf-8")) if p.exists() else {}
        print(f"  machine {v['machine']} VM {v['id']}: deleted={bool(v.get('deleted'))} "
              f"documents {d.get('documents', 0):,} tier files {d.get('tier_files', 0)} failed {d.get('failed', 0)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("plan", "start", "go", "watch", "status"))
    ap.add_argument("--machines", type=int, default=3)
    ap.add_argument("--every-min", type=float, default=3.0)
    a = ap.parse_args()
    if a.step == "plan":
        live = [v for v in vms() if not v.get("deleted")]
        print(json.dumps(step_plan(len(live) or a.machines), indent=1))
    elif a.step == "start":
        step_start(a.machines)
    elif a.step == "go":
        step_go()
    elif a.step == "watch":
        step_watch(a.every_min)
    else:
        step_status()


if __name__ == "__main__":
    main()
