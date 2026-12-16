"""Windows: GPUs from DXGI and the WDDM counters (values recorded on an RX 7900 XTX, Windows 11)."""

import sys

import pytest

from xpustat import _wddm
from xpustat.amd import AMDGPUStatCollection
from xpustat.intel_gpu import IntelGPUStatCollection

XTX = "luid_0x00000000_0x00014B06_phys_0"
ADAPTERS = [
    {"name": "AMD Radeon RX 7900 XTX", "vendor_id": _wddm.AMD, "dedicated_bytes": 25728098304,
     "luid": "00000000_00014b06", "software": False},
    {"name": "Microsoft Basic Render Driver", "vendor_id": _wddm.MICROSOFT, "dedicated_bytes": 0,
     "luid": "00000000_00016547", "software": True},
]
COUNTERS = {
    "adapter_mem": [(XTX, 24435105792.0), ("luid_0x00000000_0x00016547_phys_0", 0.0)],
    "engine": [
        (f"pid_1200_{XTX}_eng_0_engtype_3D", 30.0), (f"pid_18324_{XTX}_eng_0_engtype_3D", 33.0),
        (f"pid_1200_{XTX}_eng_1_engtype_Copy", 5.0), (f"pid_32800_{XTX}_eng_4_engtype_Compute", 80.0),
        (f"pid_32800_{XTX}_eng_4_engtype_Compute", 40.0),   # same engine reported twice adds up, capped at 100
        ("pid_9_luid_0x00000000_0x00016547_phys_0_eng_0_engtype_3D", 99.0),
        ("garbage", 50.0),
    ],
    "process_mem": [(f"pid_32800_{XTX}", 20480131072.0), (f"pid_1200_{XTX}", 1809842176.0),
                    (f"pid_4_{XTX}", 10000.0)],   # under 1 MB: left out
}


def test_combine_memory_util_and_processes():
    (gpu,) = _wddm.combine(ADAPTERS, COUNTERS, _wddm.AMD)
    assert gpu["name"] == "AMD Radeon RX 7900 XTX" and gpu["index"] == 0
    assert (gpu["mem_total_mb"], gpu["mem_used_mb"]) == (24536, 23303)
    assert gpu["util_pct"] == 100                       # the busiest engine: 80 + 40 on eng 4
    assert gpu["processes"] == [(32800, 19531, 80.0), (1200, 1726, 30.0)]
    assert _wddm.combine(ADAPTERS, COUNTERS, _wddm.INTEL) == []
    (idle,) = _wddm.combine(ADAPTERS, {"adapter_mem": COUNTERS["adapter_mem"]}, _wddm.AMD)
    assert idle["util_pct"] is None and idle["processes"] == []


def test_luid_key_matches_counter_names():
    assert _wddm.luid_key(0, 0x14B06) == "00000000_00014b06"
    assert _wddm.luid_key(-1, 5) == "ffffffff_00000005"   # HighPart is signed


def test_backends_read_wddm_on_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(_wddm, "query", lambda vid: _wddm.combine(ADAPTERS, COUNTERS, vid))
    monkeypatch.setattr("xpustat.amd.enrich_full",
                        lambda pid, cmd, **kw: __import__("xpustat").ProcessInfo(pid, "u", "p", kw["gpu_mem_mb"]))
    col = AMDGPUStatCollection.new_query()
    assert col.backend == "wddm" and col[0].mem_used_mb == 23303 and col[0].temp_c is None
    assert [(p.pid, p.gpu_mem_mb) for p in col[0].processes] == [(32800, 19531), (1200, 1726)]
    assert len(IntelGPUStatCollection.new_query()) == 0


@pytest.mark.skipif(sys.platform != "win32", reason="DXGI and PDH exist on Windows only")
def test_real_dxgi_and_pdh_do_not_raise():
    adapters = _wddm.dxgi_adapters()
    assert all({"name", "vendor_id", "luid"} <= set(a) for a in adapters)
    assert isinstance(_wddm.pdh_counters(), dict)


def test_local_windows_account_loses_the_machine_name(monkeypatch):
    from xpustat._process import _local_user
    monkeypatch.setenv("COMPUTERNAME", "BEKHOUCHE-AMD")
    assert _local_user("BEKHOUCHE-AMD\\bekho") == "bekho"
    assert _local_user("NT AUTHORITY\\SYSTEM") == "NT AUTHORITY\\SYSTEM"
    assert _local_user("CORP\\alice") == "CORP\\alice" and _local_user("bob") == "bob" and _local_user("") == ""


@pytest.mark.parametrize("platform, shown", [("win32", {"big.exe"}), ("linux", {"big.exe", "tiny.exe"})])
def test_windows_table_hides_small_gpu_processes(monkeypatch, capsys, platform, shown):
    from xpustat import ProcessInfo, cli
    from xpustat.amd import AMDGPUStat
    procs = [ProcessInfo(1, "bekho", "big.exe", 19531), ProcessInfo(2, "bekho", "tiny.exe", 13)]
    col = AMDGPUStatCollection([AMDGPUStat(0, "AMD Radeon RX 7900 XTX", 23303, 24536, processes=procs)], backend="wddm")
    stats = type("S", (), {"amd": col, "backend_status": {}, "__getattr__": lambda self, k: []})()
    monkeypatch.setattr(cli, "query_all", lambda **kw: stats)
    monkeypatch.setattr(sys, "platform", platform)
    cli._render(show_cmd=True, no_header=True)
    out = capsys.readouterr().out
    assert {name for name in ("big.exe", "tiny.exe") if name in out} == shown
