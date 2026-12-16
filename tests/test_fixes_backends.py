"""Regression tests for vendor-backend parsing fixes (crafted tool outputs, fake bindings)."""
import json
import pathlib
from types import SimpleNamespace

import psutil

from xpustat import ProcessInfo, visible_devices_env
from xpustat import amd as amd_mod
from xpustat import cpu as cpu_mod
from xpustat import huawei as hw_mod
from xpustat import nvidia as nv_mod
from xpustat import _apple_sensors as apple_sensors
from xpustat.amd import AMDGPUStatCollection
from xpustat.furiosa import _parse_furiosa
from xpustat.huawei import HuaweiNPUStatCollection, _parse_npu_smi_info
from xpustat.neuron import _parse_neuron_ls
from xpustat.nvidia import NvidiaGPUStatCollection, _parse_extended

# A pid that never exists (odd, so never a Windows pid; above the default Linux pid_max).
_GONE_PID = 4194301
_MB = 1024 * 1024


# ---------------------------------------------------------------------------
# Huawei
# ---------------------------------------------------------------------------

_NPU_SMI_910B = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 23.0.rc3                 Version: 23.0.rc3                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B2               | OK            | 93.6        40                0    / 0             |
| 0                         | 0000:C1:00.0  | 3           0    / 0          31661/ 65536         |
+===========================+===============+====================================================+
| 1     910B2               | OK            | 91.2        42                0    / 0             |
| 0                         | 0000:01:00.0  | 0           0    / 0          3378 / 65536         |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| 0       0                 | 2865631       | python3.9                | 28000                   |
+===========================+===============+====================================================+
| 1       0                 | 2865632       | python3.9                | 0                       |
+===========================+===============+====================================================+
"""

_NPU_SMI_310 = """\
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip  Device              | Bus-Id        | AICore(%)   Memory-Usage(MB)                       |
+===========================+===============+====================================================+
| 8     310P3               | OK            | NA          42                0    / 0             |
| 0     0                   | 0000:3B:00.0  | 5           1203 / 21534                           |
+===========================+===============+====================================================+
| 9     310P3               | OK            | -           NA                0    / 0             |
| 0     1                   | 0000:3C:00.0  | NA          0    / 21534                           |
+===========================+===============+====================================================+
"""


def test_npu_smi_910b_reads_hbm_and_stops_at_process_table():
    npus = _parse_npu_smi_info(_NPU_SMI_910B)
    assert [(n.npu_id, n.chip_id) for n in npus] == [(0, 0), (1, 0)]
    a, b = npus
    assert (a.mem_used_mb, a.mem_total_mb, a.ai_core_pct, a.power_w, a.temp_c) == (31661, 65536, 3, 93.6, 40)
    assert (b.mem_used_mb, b.mem_total_mb, b.ai_core_pct, b.power_w, b.temp_c) == (3378, 65536, 0, 91.2, 42)
    assert a.name == "Ascend 910B2" and a.health == "OK" and b.health == "OK"


def test_npu_smi_310_na_power_and_memory_usage_layout():
    a, b = _parse_npu_smi_info(_NPU_SMI_310)
    assert (a.npu_id, a.power_w, a.temp_c, a.ai_core_pct) == (8, None, 42, 5)
    assert (a.mem_used_mb, a.mem_total_mb) == (1203, 21534)
    assert (b.npu_id, b.power_w, b.temp_c, b.ai_core_pct) == (9, None, None, None)
    assert (b.mem_used_mb, b.mem_total_mb) == (0, 21534)


def _fake_huawei_run(dmi_json):
    def run(cmd, timeout=10):
        if cmd == ["ascend-dmi", "-i"]:
            return "probe"
        if cmd[:1] == ["ascend-dmi"]:
            return json.dumps(dmi_json)
        if cmd == ["npu-smi", "info"]:
            return _NPU_SMI_910B
        return None
    return staticmethod(run)


def test_ascend_dmi_bad_entries_fall_back_to_npu_smi(monkeypatch):
    monkeypatch.setattr(hw_mod.shutil, "which", lambda name: "/usr/bin/" + name)
    for bad in ({"hardware_brief": {"server": None}},
                {"hardware_brief": {"server": {"devices": [{"device_id": "N/A", "chip_id": None}]}}},
                {"hardware_brief": [{"card_id": "N/A", "chip_list": [{"chip_id": 0}]}]},
                {"hardware_brief": [{"card_id": 0, "chip_list": [{"chip_id": None}, "junk"]}]},
                ["not", "a", "dict"]):
        monkeypatch.setattr(HuaweiNPUStatCollection, "_run", _fake_huawei_run(bad))
        col = HuaweiNPUStatCollection.new_query()
        assert [(n.npu_id, n.mem_used_mb) for n in col] == [(0, 31661), (1, 3378)], bad


def test_ascend_dmi_missing_temp_and_ai_core_are_none(monkeypatch):
    dmi = {"hardware_brief": [{"card_id": 3, "type": "Atlas 300T", "chip_list": [
        {"chip_id": 0, "chip_name": "910", "health": "OK",
         "memory_information": {"memory_used": 100, "memory_total": 32768}},
        {"chip_id": "N/A"},
        {"chip_id": 1, "chip_name": "910", "temperature": "51", "ai_core_information": {"ai_core_usage": "7"},
         "memory_information": None}]}]}
    monkeypatch.setattr(hw_mod.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(HuaweiNPUStatCollection, "_run", _fake_huawei_run(dmi))
    a, b = HuaweiNPUStatCollection.new_query()
    assert (a.npu_id, a.chip_id, a.temp_c, a.ai_core_pct, a.mem_used_mb, a.mem_total_mb) == (3, 0, None, None, 100, 32768)
    assert (b.chip_id, b.temp_c, b.ai_core_pct, b.mem_used_mb, b.mem_total_mb) == (1, 51, 7, 0, 0)


# ---------------------------------------------------------------------------
# NVIDIA
# ---------------------------------------------------------------------------

_GB10_LINE = "0, GPU-a1b2c3, NVIDIA GB10, 12.1, [N/A], [N/A], 3, 41, 11.20, [N/A]\n"
_R470_LINE = "0, GPU-old, Tesla K80, 120, 11441, 0, 30, 58.00, 149.00\n"


def _fake_smi(responses):
    def smi(*args, timeout=10):
        return responses(args)
    return staticmethod(smi)


def test_nvidia_smi_unified_memory_na_keeps_gpu(monkeypatch):
    monkeypatch.setattr(nv_mod.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(NvidiaGPUStatCollection, "_smi", _fake_smi(
        lambda a: _GB10_LINE if a[0].startswith("--query-gpu=index,uuid") else None))
    col = NvidiaGPUStatCollection._query_subprocess()
    assert col.backend == "subprocess" and len(col) == 1
    g = col[0]
    assert (g.name, g.mem_used_mb, g.mem_total_mb, g.cuda_cc, g.util_pct, g.temp_c, g.power_limit_w) == \
        ("NVIDIA GB10", 0, 0, "12.1", 3, 41, None)


def test_nvidia_smi_retries_without_compute_cap(monkeypatch):
    calls = []

    def respond(a):
        calls.append(a[0])
        if a[0].startswith("--query-gpu=index,uuid"):
            return None if "compute_cap" in a[0] else _R470_LINE
        return None
    monkeypatch.setattr(nv_mod.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(NvidiaGPUStatCollection, "_smi", _fake_smi(respond))
    col = NvidiaGPUStatCollection._query_subprocess()
    assert len(col) == 1
    g = col[0]
    assert (g.name, g.cuda_cc, g.mem_used_mb, g.mem_total_mb, g.util_pct, g.temp_c, g.power_w, g.power_limit_w) == \
        ("Tesla K80", None, 120, 11441, 0, 30, 58.0, 149.0)
    assert any("compute_cap" not in c and c.startswith("--query-gpu=index,uuid") for c in calls)


def test_nvidia_throttled_unknown_when_mask_not_supported():
    line = "0, 30, 1410, 1215, 1410, 0, 0, 0, 0, P0, [Not Supported], 4, 16\n"
    ext = _parse_extended(line)[0]
    g = nv_mod.NvidiaGPUStat(gpu_index=0, uuid="u", name="n", mem_used_mb=0, mem_total_mb=1, **ext)
    assert g.pstate == 0 and g.throttled is None and g.to_dict()["throttle_reasons"] == []
    ext = _parse_extended("0, 30, 1410, 1215, 1410, 0, 0, 0, 0, P0, 0x0000000000000000, 4, 16\n")[0]
    g = nv_mod.NvidiaGPUStat(gpu_index=0, uuid="u", name="n", mem_used_mb=0, mem_total_mb=1, **ext)
    assert g.throttled is False


class _NVMLError(Exception):
    pass


class _FakeNVML:
    """Just enough NVML for _query_pynvml; any other call raises NVMLError."""
    NVMLError = _NVMLError
    nvmlMemory_v2 = 2

    def __getattr__(self, name):
        def fail(*a, **k):
            raise _NVMLError(name)
        return fail

    def nvmlInit(self): pass
    def nvmlShutdown(self): pass
    def nvmlDeviceGetCount(self): return 1
    def nvmlDeviceGetHandleByIndex(self, i): return ("h", i)
    def nvmlDeviceGetName(self, h): return b"NVIDIA L4"
    def nvmlDeviceGetUUID(self, h): return "GPU-0"
    def nvmlSystemGetProcessName(self, pid): return b"/usr/bin/python3"

    def nvmlDeviceGetComputeRunningProcesses(self, h):
        return [SimpleNamespace(pid=_GONE_PID, usedGpuMemory=256 * _MB)]

    def nvmlDeviceGetMemoryInfo(self, h, version=None):
        if version == self.nvmlMemory_v2:
            return SimpleNamespace(used=1000 * _MB, total=23034 * _MB)   # excludes reserved memory
        return SimpleNamespace(used=1400 * _MB, total=23034 * _MB)


class _FakeNVMLv1(_FakeNVML):
    def nvmlDeviceGetMemoryInfo(self, h):  # older nvidia-ml-py: no version argument
        return SimpleNamespace(used=1400 * _MB, total=23034 * _MB)


class _FakeNVMLNoMemory(_FakeNVML):
    def nvmlDeviceGetMemoryInfo(self, h, version=None):
        raise _NVMLError("Not Supported")


def test_nvml_memory_v2_v1_and_not_supported(monkeypatch):
    for fake, mem in ((_FakeNVML(), (1000, 23034)), (_FakeNVMLv1(), (1400, 23034)), (_FakeNVMLNoMemory(), (0, 0))):
        monkeypatch.setattr(nv_mod, "_pynvml", fake, raising=False)
        col = NvidiaGPUStatCollection._query_pynvml()
        assert len(col) == 1, fake
        g = col[0]
        assert (g.mem_used_mb, g.mem_total_mb) == mem, fake
        assert g.name == "NVIDIA L4" and g.throttled is None


def test_nvml_process_name_used_when_psutil_cannot_read(monkeypatch):
    monkeypatch.setattr(nv_mod, "_pynvml", _FakeNVML(), raising=False)
    (p,) = NvidiaGPUStatCollection._query_pynvml()[0].processes
    assert p.pid == _GONE_PID and p.command == "/usr/bin/python3" and p.gpu_mem_mb == 256


# ---------------------------------------------------------------------------
# AMD
# ---------------------------------------------------------------------------

_AMD_STATIC_LIST = [
    {"gpu": 0, "asic": {"market_name": "AMD Instinct MI300X", "target_graphics_version": "gfx942"}},
    {"gpu": 1, "asic": {"market_name": "AMD Radeon PRO W7900", "target_graphics_version": "gfx1100"}},
    "junk",
]
_AMD_METRIC_LIST = [
    {"gpu": 0, "mem_usage": {"used_vram": {"value": 512, "unit": "MB"}, "total_vram": {"value": 196592, "unit": "MB"}},
     "temperature": {"edge": "N/A", "hotspot": {"value": 44, "unit": "C"}, "mem": {"value": 38, "unit": "C"}},
     "power": {"socket_power": {"value": 140, "unit": "W"}}},
    {"gpu": 1, "mem_usage": {"used_vram": {"value": 10, "unit": "MB"}, "total_vram": {"value": 49136, "unit": "MB"}},
     "temperature": {"edge": {"value": "N/A", "unit": "C"}, "hotspot": {"value": 51, "unit": "C"}}},
]
_AMD_PROCESS_LIST = [
    {"gpu": 0, "process_list": [
        {"process_info": {"pid": _GONE_PID, "name": "python3",
                          "memory_usage": {"vram_mem": {"value": 4 * _MB, "unit": "B"}}}},
        "junk"]},
    {"gpu": 1, "process_list": [{"process_info": "No running processes detected"}]},
]


def test_amd_smi_list_shaped_json_and_edge_na(monkeypatch):
    out = {"static": _AMD_STATIC_LIST, "metric": _AMD_METRIC_LIST, "process": _AMD_PROCESS_LIST}
    monkeypatch.setattr(amd_mod.shutil, "which", lambda name: "/opt/rocm/bin/amd-smi")
    monkeypatch.setattr(AMDGPUStatCollection, "_run_amd_smi", staticmethod(lambda args: out[args[0]]))
    col = AMDGPUStatCollection._query_subprocess()
    assert col.backend == "subprocess" and len(col) == 2
    a, b = col
    assert (a.name, a.mem_used_mb, a.mem_total_mb, a.temp_c, a.power_w) == ("AMD Instinct MI300X", 512, 196592, 44, 140.0)
    assert [p.command for p in a.processes] == ["python3"] and a.processes[0].gpu_mem_mb == 4
    assert (b.temp_c, b.processes) == (51, [])


def test_amd_smi_dict_shaped_json_still_works(monkeypatch):
    out = {"static": {"gpu_data": _AMD_STATIC_LIST}, "metric": {"gpu_data": _AMD_METRIC_LIST},
           "process": {"gpu_data": _AMD_PROCESS_LIST}}
    monkeypatch.setattr(amd_mod.shutil, "which", lambda name: "/opt/rocm/bin/amd-smi")
    monkeypatch.setattr(AMDGPUStatCollection, "_run_amd_smi", staticmethod(lambda args: out[args[0]]))
    assert [g.temp_c for g in AMDGPUStatCollection._query_subprocess()] == [44, 51]


class _FakeAmdSmi:
    """Just enough of the amdsmi bindings for _query_amdsmi; any other call raises."""
    AmdSmiMemoryType = SimpleNamespace(VRAM="vram")
    AmdSmiTemperatureType = SimpleNamespace(EDGE="edge", HOTSPOT="hotspot", VRAM="vram")
    AmdSmiTemperatureMetric = SimpleNamespace(CURRENT="current")
    AmdSmiClkType = SimpleNamespace(GFX="gfx", MEM="mem")

    def __getattr__(self, name):
        def fail(*a, **k):
            raise RuntimeError(name)
        return fail

    def amdsmi_init(self): pass
    def amdsmi_shut_down(self): pass
    def amdsmi_get_processor_handles(self): return ["h0"]
    def amdsmi_get_gpu_asic_info(self, h): return {"market_name": "AMD Instinct MI300X"}
    def amdsmi_get_gpu_memory_usage(self, h, t): return 512 * _MB
    def amdsmi_get_gpu_memory_total(self, h, t): return 196592 * _MB
    def amdsmi_get_power_info(self, h): return {"average_socket_power": "N/A", "current_socket_power": 141}
    def amdsmi_get_gpu_fan_speed(self, h, i): return 102
    def amdsmi_get_gpu_fan_speed_max(self, h, i): return 255
    def amdsmi_get_gpu_fan_rpms(self, h, i): return 1900

    def amdsmi_get_temp_metric(self, h, sensor, metric):
        if sensor == "edge":
            raise RuntimeError("AMDSMI_STATUS_NOT_SUPPORTED")
        return 47

    def amdsmi_get_gpu_process_list(self, h):
        return [{"pid": _GONE_PID, "name": "python3", "memory_usage": {"vram_mem": 8 * _MB}}]


def test_amdsmi_native_fan_temp_power_and_process_name(monkeypatch):
    monkeypatch.setattr(amd_mod, "_amdsmi", _FakeAmdSmi(), raising=False)
    (g,) = AMDGPUStatCollection._query_amdsmi()
    assert (g.fan_rpm, g.fan_pct) == (1900, 40)
    assert g.temp_c == 47 and g.power_w == 141.0
    assert (g.mem_used_mb, g.mem_total_mb) == (512, 196592)
    (p,) = g.processes
    assert p.command == "python3" and p.gpu_mem_mb == 8
    assert g.name == "AMD Instinct MI300X"   # a process name once overwrote the GPU name (MI300X, ROCm 10.2)


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------

def test_cpu_load_avg_none_on_windows(monkeypatch):
    monkeypatch.setattr(psutil, "getloadavg", lambda: (1.0, 2.0, 3.0), raising=False)
    monkeypatch.setattr(cpu_mod, "_rapl_power", lambda *a, **k: None)
    monkeypatch.setattr(cpu_mod, "sys", SimpleNamespace(platform="win32"))
    assert cpu_mod._query(psutil, top_n=0, sample=0).load_avg is None
    monkeypatch.setattr(cpu_mod, "sys", SimpleNamespace(platform="linux"))
    assert tuple(cpu_mod._query(psutil, top_n=0, sample=0).load_avg) == (1.0, 2.0, 3.0)


def test_rapl_power_sums_every_package(monkeypatch):
    # Fake the sysfs tree: the domain names hold colons, which Windows paths cannot.
    names = ["intel-rapl:0", "intel-rapl:0:0", "intel-rapl:1", "intel-rapl-mmio:0"]
    energy = {f"/rapl/{d}/energy_uj": "0" for d in names}
    after = {"intel-rapl:0": 10_000_000, "intel-rapl:1": 20_000_000, "intel-rapl:0:0": 999_000_000,
             "intel-rapl-mmio:0": 999_000_000}

    def listdir(root):
        if root != "/rapl":
            raise FileNotFoundError(root)
        return names
    monkeypatch.setattr(cpu_mod, "os", SimpleNamespace(listdir=listdir, path=SimpleNamespace(join=lambda *a: "/".join(a))))
    monkeypatch.setattr(cpu_mod, "_read", energy.get)
    clock = iter([0.0, 1.0])
    monkeypatch.setattr(cpu_mod.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(cpu_mod.time, "sleep", lambda _: energy.update(
        {f"/rapl/{d}/energy_uj": str(v) for d, v in after.items()}))
    assert cpu_mod._rapl_power(root="/rapl") == 30.0
    assert cpu_mod._rapl_power(root="/missing") is None


# ---------------------------------------------------------------------------
# FuriosaAI, Neuron
# ---------------------------------------------------------------------------

def test_furiosa_dram_sizes_with_units():
    info = json.dumps([{"dev_name": "npu0", "arch": "rngd"}, {"dev_name": "npu1", "arch": "rngd"}])
    status = json.dumps([
        {"device": "npu0", "memory": {"DRAM": {"used_size": "1.5 GiB", "total_size": "48 GiB"}}},
        {"device": "npu1", "memory": {"DRAM": {"used_size": 1073741824, "total_size": "N/A"}}},
    ])
    a, b = _parse_furiosa(info, status, None)
    assert (a.mem_used_mb, a.mem_total_mb) == (1536, 49152)
    assert (b.mem_used_mb, b.mem_total_mb) == (1024, 0)


def test_neuron_core_ids_derived_from_nc_count():
    out = json.dumps([
        {"neuron_device": 1, "nc_count": 2, "memory_size": 34359738368},
        {"neuron_device": 0, "nc_count": 2, "memory_size": 34359738368},
    ])
    devs = {d.neuron_device: d for d in _parse_neuron_ls(out)}
    assert devs[0].neuroncore_ids == [0, 1] and devs[1].neuroncore_ids == [2, 3]
    assert visible_devices_env([devs[1]]) == {"NEURON_RT_VISIBLE_CORES": "2,3"}


# ---------------------------------------------------------------------------
# Apple sensors (pure-Python parts; the CoreFoundation calls are faked)
# ---------------------------------------------------------------------------

def test_cfstr_created_once(monkeypatch):
    made = []
    fake_cf = SimpleNamespace(CFStringCreateWithCString=lambda alloc, s, enc: made.append(s) or 1000 + len(made))
    monkeypatch.setattr(apple_sensors, "_load_cf", lambda: fake_cf)
    monkeypatch.setattr(apple_sensors, "_cfstrs", {})
    a = apple_sensors._cfstr("IOReportChannels")
    assert apple_sensors._cfstr("IOReportChannels") == a
    apple_sensors._cfstr("Energy Model")
    assert made == [b"IOReportChannels", b"Energy Model"]


def test_empty_smc_key_cache_is_used(tmp_path, monkeypatch):
    cache = tmp_path / "keys.json"
    cache.write_text("[]")
    monkeypatch.setattr(apple_sensors, "_smc", {})       # no KeyData: enumerating would raise
    monkeypatch.setattr(apple_sensors, "_cache_path", lambda: str(cache))
    assert apple_sensors._temperature_keys() == []


def test_amd_vf_power_cap_from_hwmon_and_driver_version(tmp_path, monkeypatch):
    # amd-smi 27.2 on a cloud MI300X VF (ROCm 10.2): no "limit" section; hwmon has power1_cap
    hw = tmp_path / "gpu0" / "hwmon" / "hwmon0"   # real directories are named by BDF; ":" is not allowed on Windows
    hw.mkdir(parents=True)
    (hw / "power1_cap").write_text("750000000\n")
    assert amd_mod._hwmon_power_cap("gpu0", root=str(tmp_path)) == 750.0
    assert amd_mod._hwmon_power_cap("gpu1", root=str(tmp_path)) is None
    assert amd_mod._hwmon_power_cap(None) is None
    monkeypatch.setattr(amd_mod, "_hwmon_power_cap", lambda bdf: 750.0 if bdf == "0000:83:00.0" else None)
    static = {"gpu": 0, "driver": {"name": "amdgpu", "version": "7.1.3.31500000"},
              "bus": {"bdf": "0000:83:00.0", "max_pcie_width": 16}}
    extra = amd_mod._extra_fields_json(static, {"gpu": 0, "power": {"socket_power": {"value": 142, "unit": "W"}}})
    assert extra["power_limit_w"] == 750.0 and extra["driver_version"] == "7.1.3.31500000"


def test_amd_smi_recorded_on_mi300x_vf_under_load(monkeypatch):
    # amd-smi 27.2.0 / ROCm 10.2.0 on an AMD Developer Cloud MI300X VF, during an 8 GiB HIP load
    # (serial removed); the VF hides "limit" and "energy", the cap comes from hwmon
    data = json.loads((pathlib.Path(__file__).parent / "data" / "amd_mi300x_vf_rocm10.2.json").read_text())
    monkeypatch.setattr(amd_mod.shutil, "which", lambda name: "/opt/rocm/bin/amd-smi")
    monkeypatch.setattr(amd_mod.sys, "platform", "linux")
    monkeypatch.setattr(AMDGPUStatCollection, "_run_amd_smi", staticmethod(lambda args: data[args[0]]))
    monkeypatch.setattr(amd_mod, "_hwmon_power_cap", lambda bdf: 750.0 if bdf == "0000:83:00.0" else None)
    monkeypatch.setattr(amd_mod, "enrich_full", lambda pid, cmd, **kw: ProcessInfo(pid, "root", cmd, kw["gpu_mem_mb"]))
    (g,) = AMDGPUStatCollection._query_subprocess()
    assert (g.name, g.gfx_target, g.driver_version) == ("AMD Instinct MI300X VF", "gfx942", "7.1.3.31500000")
    assert (g.util_pct, g.power_w, g.power_limit_w, g.temp_c, g.temp_mem_c) == (100, 740.0, 750.0, 58, 40)
    assert g.mem_total_mb == 196288 and g.mem_used_mb > 8000 and g.energy_j is None
    assert [(p.command, p.gpu_mem_mb) for p in g.processes] == [("/work/burn", 8141)]
    assert g.identity()["compute_capability"] == "gfx942"
