"""tests/test_chain.py: the on-VM step driver, with tiny shell steps and no network."""

import http.server
import importlib.util
import json
import os
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GIT_BASH = Path(r"C:\Program Files\Git\usr\bin\bash.exe")


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def chain(monkeypatch):
    if os.name == "nt":
        monkeypatch.setenv("PR_BASH", str(GIT_BASH))
    return load("chain_under_test", ROOT / "vm" / "chain.py")


def step(name, command, **kw):
    return {"name": name, "kind": "run", "command": command, "minutes": 1, **kw}


def make(chain, tmp_path, steps):
    return chain.Chain({"steps": steps}, root=tmp_path, env_line="", poll_s=0.1)


def state(tmp_path):
    return json.loads((tmp_path / "runs" / "chain" / "state.json").read_text(encoding="utf-8"))


def test_steps_run_in_order_and_are_recorded(chain, tmp_path):
    c = make(chain, tmp_path, [step("a", "echo one >> order.txt"), step("b", "echo two >> order.txt; echo said")])
    assert c.execute() == "done"
    assert (tmp_path / "order.txt").read_text().split() == ["one", "two"]
    assert "said" in (tmp_path / "logs" / "b.log").read_text()
    s = state(tmp_path)
    assert s["status"] == "done" and all(r["ok"] for r in s["steps"].values())


def test_a_failed_step_stops_the_chain_and_keeps_its_log(chain, tmp_path):
    steps = [step("a", "echo x >> order.txt"), step("b", "echo why it broke; exit 3"), step("c", "echo y >> order.txt")]
    assert make(chain, tmp_path, steps).execute() == "failed"
    s = state(tmp_path)
    assert s["status"] == "failed" and "exit code 3" in s["error"] and "why it broke" in s["error"]
    assert "c" not in s["steps"] and (tmp_path / "order.txt").read_text().split() == ["x"]


def test_a_restart_skips_finished_steps(chain, tmp_path):
    flaky = step("b", "test -f ready || { touch ready; exit 1; }")
    steps = [step("a", "echo x >> order.txt"), flaky, step("c", "echo y >> order.txt")]
    assert make(chain, tmp_path, steps).execute() == "failed"
    assert make(chain, tmp_path, steps).execute() == "done"  # a new process reads the same record
    assert (tmp_path / "order.txt").read_text().split() == ["x", "y"]
    assert make(chain, tmp_path, steps).execute(start_from="c") == "done"
    assert (tmp_path / "order.txt").read_text().split() == ["x", "y", "y"]


def test_a_step_past_its_time_limit_fails(chain, tmp_path):
    assert make(chain, tmp_path, [step("slow", "sleep 30", minutes=0.02)]).execute() == "failed"
    assert "ran past" in state(tmp_path)["error"]


def test_a_server_is_ready_only_under_its_own_name(chain, tmp_path, monkeypatch):
    names = iter([[], ["base"], ["trained"]])
    monkeypatch.setattr(chain, "served", lambda port: next(names))
    c = make(chain, tmp_path, [step("serve", "sleep 2", kind="serve", model="trained")])
    assert c.execute() == "done"
    assert next(names, "used up") == "used up"  # the answer as "base" did not count


def test_a_server_that_dies_fails_at_once(chain, tmp_path, monkeypatch):
    monkeypatch.setattr(chain, "served", lambda port: [])
    assert make(chain, tmp_path, [step("serve", "echo no memory; exit 1", kind="serve", model="m")]).execute() == "failed"
    assert "no memory" in state(tmp_path)["error"]


def test_served_reads_model_names(chain):
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = json.dumps({"data": [{"id": "base"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert chain.served(srv.server_port) == ["base"]
    finally:
        srv.shutdown()
    assert chain.served(1) == []

