"""xpustat mcp: the tool functions over a Fleet, and the server over stdio when the SDK is installed."""
import json
import sys
import time

import pytest

from xpustat import mcp_server as ms
from xpustat.history import History


class _Fleet(ms.Fleet):
    """A Fleet whose snapshot is fixed, so the tools are tested without hardware or ssh."""

    def __init__(self, hosts, **kw):
        super().__init__(["node1", "http://node2:9400"], **kw)
        self._hosts = hosts

    def snapshot(self, host=None):
        names = self.targets(host)
        return [h for h in self._hosts if h["host"] in names]


def _gpu(i, used, total, util, procs=()):
    return {"gpu_index": i, "uuid": f"GPU-{i}", "name": "Tesla T4", "mem_used_mb": used, "mem_total_mb": total,
            "util_pct": util, "temp_c": 60, "power_w": 30.0, "processes": list(procs)}


HOSTS = [
    {"host": "local", "hostname": "box", "error": None,
     "devices": {"nvidia": [_gpu(0, 14000, 15360, 99, [{"pid": 7, "username": "alice‮", "command": "python\x1b[2J",
                                                          "cmdline": "python train.py --token=" + "x" * 500,
                                                          "gpu_mem_mb": 13900, "container": None}]),
                            _gpu(1, 100, 15360, 0)]}},
    {"host": "node1", "hostname": "node1", "error": None, "devices": {"nvidia": [_gpu(0, 0, 81920, 3)]}},
    {"host": "http://node2:9400", "hostname": None, "error": "timed out", "devices": {}},
]


def test_hosts_are_only_the_configured_ones():
    f = _Fleet(HOSTS)
    assert ms.list_hosts(f)["hosts"] == [{"host": "local", "kind": "this machine"}, {"host": "node1", "kind": "ssh"},
                                         {"host": "http://node2:9400", "kind": "exporter"}]
    with pytest.raises(ValueError, match="configured hosts are: local, node1"):
        ms.list_devices(f, host="evil; rm -rf /")


def test_find_free_devices_ranks_across_hosts_with_env():
    out = ms.find_free_devices(_Fleet(HOSTS), count=2, max_util_pct=10)
    assert [(d["host"], d["index"]) for d in out["devices"]] == [("node1", "0"), ("local", "1")]
    assert out["devices"][1]["env"] == {"CUDA_VISIBLE_DEVICES": "1"}
    assert out["unreachable_hosts"] == ["http://node2:9400"]


def test_untrusted_strings_are_cleaned_and_cmdline_is_opt_in():
    f = _Fleet(HOSTS)
    p = ms.list_processes(f)["processes"][0]
    assert p["username"] == "alice?" and "\x1b" not in p["command"] and "cmdline" not in p
    p = ms.list_processes(f, include_cmdline=True)["processes"][0]
    assert p["cmdline"].startswith("python train.py") and len(p["cmdline"]) <= 400


def test_get_device_by_index_vendor_index_or_uuid():
    f = _Fleet(HOSTS)
    for key in ("1", "nvidia:1", "GPU-1"):
        assert ms.get_device(f, key)["index"] == "1"
    with pytest.raises(ValueError, match="devices: nvidia:0, nvidia:1"):
        ms.get_device(f, "7")


def test_list_devices_compact_rows_and_unreachable_host():
    out = ms.list_devices(_Fleet(HOSTS))
    assert {"host": "http://node2:9400", "hostname": None, "error": "timed out", "backend_errors": None} in out["hosts"]
    row = out["devices"][0]
    assert row["mem_free_mb"] == 1360 and row["processes"] == 1 and "uuid" not in row


def test_query_history_downsamples_one_device(tmp_path):
    path = str(tmp_path / "h.sqlite")
    h = History(path=path)
    now = time.time()
    for i in range(300):
        h.record("local", {"nvidia": [_gpu(0, i, 15360, i % 100)]}, t=now - 300 + i)
    h.record("local", {"nvidia": [_gpu(0, 1, 15360, 50)]}, t=now - 7200)  # outside the window
    h.close()
    f = _Fleet(HOSTS, history_file=path)
    out = ms.query_history(f, "nvidia:0", metric="mem_used_mb", since="10m", max_points=30)
    assert out["samples"] == 300 and len(out["points"]) == 30 and out["min"] == 0 and out["max"] == 299
    with pytest.raises(ValueError, match="metric must be"):
        ms.query_history(f, "nvidia:0", metric="fan")
    with pytest.raises(ValueError, match="no history file"):
        ms.query_history(_Fleet(HOSTS), "nvidia:0")


def test_server_over_stdio():
    pytest.importorskip("mcp")
    anyio = pytest.importorskip("anyio")
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    async def run():
        params = StdioServerParameters(command=sys.executable, args=["-m", "xpustat.cli", "mcp"])
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                if hasattr(s, "initialize"):
                    await s.initialize()
                tools = {t.name: t for t in (await s.list_tools()).tools}
                assert set(tools) == {"find_free_devices", "list_devices", "get_device", "list_processes",
                                      "get_alerts", "list_hosts", "get_capabilities", "query_history"}
                assert all(t.annotations.read_only_hint for t in tools.values())
                res = await s.call_tool("list_hosts", {})
                assert not res.is_error and "local" in json.dumps(res.structured_content)
                res = await s.call_tool("list_devices", {"host": "elsewhere"})
                assert res.is_error and "configured hosts" in res.content[0].text
    anyio.run(run)


def test_cli_parity_options():
    f = _Fleet(HOSTS)
    by_util = ms.find_free_devices(f, count=3, by="util")["devices"]
    assert [d["host"] for d in by_util][:2] == ["local", "node1"] and by_util[0]["index"] == "1"   # 0 % then 3 %
    with pytest.raises(ValueError):
        ms.find_free_devices(f, by="fastest")
    hot = [dict(h) for h in HOSTS]
    hot[1] = {**hot[1], "devices": {"nvidia": [{**_gpu(0, 0, 81920, 3), "throttled": True, "throttle_reasons": ["power_cap"]}]}}
    assert any(a["key"].endswith(":throttled") for a in ms.get_alerts(_Fleet(hot))["alerts"])
    assert not any(a["key"].endswith(":throttled") for a in ms.get_alerts(_Fleet(hot), throttled=False)["alerts"])


def test_capabilities_keep_doctor_notes(monkeypatch):
    from xpustat import doctor
    monkeypatch.setattr(doctor, "diagnose", lambda include_cpu=False: [
        {"backend": "amd", "devices": 1, "backend_path": "wddm", "error": None, "query_ms": 3, "tools": [],
         "binding": None, "notes": ["Windows: read through DXGI"]}])
    assert ms.get_capabilities(_Fleet(HOSTS))["backends"][0]["notes"] == ["Windows: read through DXGI"]


def test_ssh_command_reaches_query_ssh(monkeypatch):
    from xpustat import remote
    seen = {}
    monkeypatch.setattr(remote, "query_ssh", lambda hosts, command=None, **kw: seen.update(command=command) or [])
    ms.Fleet(["node1"], ssh_command="~/venv/bin/xpustat --json --meta").snapshot("node1")
    assert seen["command"] == "~/venv/bin/xpustat --json --meta"
