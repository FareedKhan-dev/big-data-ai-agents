"""tests/test_gpu_network.py: a dropped connection on this PC never ends a wait for a card or for a new VM (D37).

Session B's restart stopped once on `getaddrinfo failed` while it polled for stock; nothing had been rented. These
fakes check that the wait rides out such errors, that it never rents a second VM when a create's answer was lost,
and that the wait for a new VM to come up looks again instead of leaving it running unwatched.
"""

import importlib.util
import json

import httpx
import pytest

from refinery import config, gpu


@pytest.fixture()
def ctl():
    spec = importlib.util.spec_from_file_location("gpu_ctl_net", config.ROOT / "scripts" / "gpu_ctl.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_hub(calls: list, create_errors: list, listed: list):
    class Hub:
        def create(self, name, hours, spot_ok, spot_only, card):
            calls.append("create")
            if create_errors:
                raise create_errors.pop(0)
            return {"id": 7, "flavor": "A6000-spot", "usd_per_hour": 0.4}

        def ours(self):
            calls.append("ours")
            return listed

        def wait_active(self, vm_id):
            return "address"

    return Hub


def test_the_wait_for_a_card_rides_out_a_network_error(ctl, monkeypatch):
    calls = []
    monkeypatch.setattr(ctl.gpu, "Cloud", fake_hub(calls, [httpx.ConnectError("getaddrinfo failed")], []))
    monkeypatch.setattr(ctl.time, "sleep", lambda s: None)
    monkeypatch.setattr(ctl, "wait_ssh", lambda ip: None)
    monkeypatch.setattr(ctl.gpu, "running_hours", lambda: 0.0)
    ctl.main(["up", "--wait-min", "5"])
    assert calls == ["create", "ours", "create"]


def test_a_lost_create_answer_never_rents_a_second_vm(ctl, monkeypatch):
    calls = []
    monkeypatch.setattr(ctl.gpu, "Cloud", fake_hub(calls, [httpx.ReadTimeout("lost")], [{"id": 9}]))
    monkeypatch.setattr(ctl.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="record or delete it yourself"):
        ctl.main(["up", "--wait-min", "5"])
    assert calls == ["create", "ours"]


def test_the_wait_for_a_new_vm_looks_again_after_a_network_error(tmp_path, monkeypatch):
    key = tmp_path / "key.txt"
    key.write_text("not-a-real-key", encoding="utf-8")
    state = tmp_path / "vm.json"
    state.write_text(json.dumps({"id": 7}), encoding="utf-8")
    monkeypatch.setattr(config, "GPU_CLOUD_KEY_FILE", key)
    monkeypatch.setattr(gpu, "STATE", state)
    monkeypatch.setattr(gpu.time, "sleep", lambda s: None)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if len(seen) == 1:
            raise httpx.ConnectError("getaddrinfo failed")
        return httpx.Response(200, json={"instance": {"status": "ACTIVE", "floating_ip": "address"}})

    hub = gpu.Cloud(transport=httpx.MockTransport(handler))
    assert hub.wait_active(7, timeout_s=60) == "address"
    assert len(seen) == 2 and json.loads(state.read_text("utf-8"))["ip"] == "address"
