"""0.8.0: energy counters and estimates, fast read(), redaction, identity(), driver version, py.typed."""

import json
import pathlib
import types

import pytest

import xpustat
from xpustat import _read, xpu
from xpustat._monitor import Monitor
from xpustat._process import ProcessInfo
from xpustat.intel_gpu import IntelGPUStatCollection, _parse_dump
from xpustat.xpu import XPUStatCollection
from xpustat.nvidia import NvidiaGPUStat, NvidiaGPUStatCollection, _parse_extended


def _gpu(i=0, **kw):
    base = dict(gpu_index=i, uuid=f"GPU-{i}", name="Tesla T4", mem_used_mb=10, mem_total_mb=15360,
                power_w=30.0, power_limit_w=70.0, cuda_cc="7.5", driver_version="560.35.03",
                processes=[ProcessInfo(12, "bob", "python", 5)])
    base.update(kw)
    return NvidiaGPUStat(**base)


def _stats(*gpus):
    from xpustat import amd, cambricon, gaudi, huawei, hygon, intel_gpu, moorethreads
    return XPUStatCollection(
        nvidia=NvidiaGPUStatCollection(list(gpus)), amd=amd.AMDGPUStatCollection([]),
        gaudi=gaudi.GaudiAIPStatCollection([]), intel=intel_gpu.IntelGPUStatCollection([]),
        huawei=huawei.HuaweiNPUStatCollection([]), hygon=hygon.HygonDCUStatCollection([]),
        cambricon=cambricon.CambriconMLUStatCollection([]), moorethreads=moorethreads.MooreThreadsGPUStatCollection([]))


# -- energy counters --------------------------------------------------------

DUMP = ("Timestamp, DeviceId, Average % utilization of all GPU Engines, GPU Power (W), "
        "GPU Core Temperature (Celsius Degree), GPU Energy Consumed (J), GPU Memory Used (MiB)\n"
        "06:14:46.000,    0, 12.50, 14.61, 41.00, 352019.34, 24\n")


def test_intel_dump_fields(monkeypatch):
    assert _parse_dump(DUMP)["GPU Power (W)"] == 14.61
    assert _parse_dump(None) == {} and _parse_dump("Timestamp, DeviceId\n") == {}
    outs = {"discovery -j": json.dumps({"device_list": [{"device_id": 0, "device_name": "Intel Arc A770"}]}),
            "dump -d 0 -m 0,1,3,8,18 -n 1": DUMP, "discovery -d 0": "Memory Physical Size: 16288.00 MiB"}
    monkeypatch.setattr("sys.platform", "linux")   # the xpu-smi path; Windows reads WDDM
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/xpu-smi")
    monkeypatch.setattr(IntelGPUStatCollection, "_run", staticmethod(lambda *a, **kw: outs.get(" ".join(a))))
    g = IntelGPUStatCollection.new_query()[0]
    assert (g.util_pct, g.power_w, g.temp_c, g.energy_j, g.mem_used_mb, g.mem_total_mb) == (
        12.5, 14.61, 41.0, 352019.34, 24, 16288)
    assert xpustat.validate_payload({"intel": [g.to_dict()]}) == []


def test_apple_energy_counter(monkeypatch):
    from xpustat import _apple_sensors, apple
    monkeypatch.setattr(_apple_sensors, "energy_watts", lambda: {"gpu": 5.0, "ane": 0.1})
    monkeypatch.setattr(_apple_sensors, "energy_joules", lambda: {"gpu": 123.4})
    monkeypatch.setattr(_apple_sensors, "temperatures", lambda: {})
    col = apple.AppleGPUStatCollection([apple.AppleGPUStat(0, "Apple M2", 100, 16384)])
    apple._attach_sensors(col)
    assert col[0].energy_j == 123.4 and col[0].to_dict()["energy_j"] == 123.4


def test_nvidia_driver_version_from_smi():
    row = "0, 30, 1410, 1215, 1410, 0, 0, 0, 0, P0, 0x0000000000000000, 4, 16"
    assert _parse_extended(row + ", 560.35.03\n")[0]["driver_version"] == "560.35.03"
    assert _parse_extended(row + "\n")[0]["driver_version"] is None   # the shorter, older form


# -- Monitor.energy_j ---------------------------------------------------------

def _monitor_with(frames):
    mon = Monitor()
    for t, stats in frames:
        mon.frames.append(stats)
        mon.times.append(t)
    return mon


def test_energy_counter_is_preferred():
    mon = _monitor_with([(0.0, _stats(_gpu(energy_j=1000.0))), (2.0, _stats(_gpu(energy_j=1100.0)))])
    assert mon.energy_j("nvidia/0") == {"joules": 100.0, "estimated": False}
    assert mon.energy_j("nvidia:0") == mon.energy_j()["nvidia/0"]


def test_energy_estimated_from_power():
    mon = _monitor_with([(0.0, _stats(_gpu(power_w=10.0))), (1.0, _stats(_gpu(power_w=30.0))),
                         (3.0, _stats(_gpu(power_w=30.0)))])
    assert mon.energy_j("nvidia/0") == {"joules": 80.0, "estimated": True}   # 20 + 60
    reset = _monitor_with([(0.0, _stats(_gpu(energy_j=50.0, power_w=10.0))),
                           (1.0, _stats(_gpu(energy_j=1.0, power_w=10.0)))])
    assert reset.energy_j("nvidia/0") == {"joules": 10.0, "estimated": True}
    assert _monitor_with([(0.0, _stats(_gpu()))]).energy_j("nvidia/0") is None


def test_monitor_device_mode_uses_read_frames(monkeypatch):
    seq = iter([{"t": 0.0, "energy_j": 5.0, "power_w": 50.0}, {"t": 0.5, "energy_j": 30.0, "power_w": 50.0}])
    monkeypatch.setattr(_read, "read", lambda device, fields: next(seq))
    mon = Monitor(interval=0.001, device="cuda:0")
    assert mon.interval == 0.01
    mon.sample(); mon.sample()
    assert mon.energy_j("cuda:0") == {"joules": 25.0, "estimated": False}
    assert mon.mean("power_w") == {"cuda:0": 50.0}


# -- read() -------------------------------------------------------------------

class _FakeNVML:
    NVML_TEMPERATURE_GPU = 0
    NVML_CLOCK_SM = 0

    def __init__(self):
        self.inits = 0

    def nvmlInit(self):
        self.inits += 1

    def nvmlShutdown(self):
        self.inits -= 1

    def nvmlDeviceGetHandleByIndex(self, i):
        if i > 1:
            raise RuntimeError("bad index")
        return i

    def nvmlDeviceGetTotalEnergyConsumption(self, h):
        return 123456 + h

    def nvmlDeviceGetPowerUsage(self, h):
        return 71500

    def nvmlDeviceGetUtilizationRates(self, h):
        return types.SimpleNamespace(gpu=97)


@pytest.fixture
def fake_nvml(monkeypatch):
    from xpustat import nvidia
    fake = _FakeNVML()
    monkeypatch.setattr(nvidia, "_HAS_PYNVML", True)
    monkeypatch.setattr(nvidia, "_pynvml", fake, raising=False)
    monkeypatch.setattr(_read, "_HANDLES", {})
    monkeypatch.setattr(_read, "_RESOLVED", {})
    monkeypatch.setattr(xpu, "query", lambda vendor: pytest.fail("the NVML path must not run a full query"))
    return fake


def test_read_keeps_nvml_open(fake_nvml):
    a = xpustat.read("nvidia:1")
    b = xpustat.read("nvidia/1", fields=("energy_j", "power_w", "util_pct"))
    assert a["energy_j"] == 123.457 and a["power_w"] == 71.5 and b["util_pct"] == 97 and "t" in a
    assert fake_nvml.inits == 1   # initialised once, not per call
    _read._shutdown()
    assert fake_nvml.inits == 0


def test_read_maps_framework_device_and_falls_back(monkeypatch):
    monkeypatch.setattr(_read, "_RESOLVED", {})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    col = NvidiaGPUStatCollection([_gpu(0, power_w=10.0), _gpu(1, power_w=20.0)])
    monkeypatch.setattr(xpu, "query", lambda vendor: col if vendor == "nvidia" else [])
    from xpustat import nvidia
    monkeypatch.setattr(nvidia, "_HAS_PYNVML", False)
    assert xpustat.read("cuda:0", fields=("power_w", "pcie_gen")) == {
        "t": pytest.approx(xpustat.read("cuda:0")["t"], abs=5), "power_w": 20.0, "pcie_gen": None}
    with pytest.raises(ValueError, match="no device"):
        xpustat.read("cuda:5")


# -- redaction and identity --------------------------------------------------------

def test_identity_is_short_and_anonymous():
    ident = _gpu().identity()
    assert ident == {"vendor": "nvidia", "name": "Tesla T4", "mem_total_mb": 15360, "driver_version": "560.35.03",
                     "power_limit_w": 70.0, "compute_capability": "7.5"}


def test_redact_drops_machine_details():
    stats = _stats(_gpu())
    raw, red = stats.to_dict(), stats.to_dict(redact=True)
    assert raw["nvidia"][0]["uuid"] and raw["nvidia"][0]["processes"]
    text = json.dumps(red)
    assert "GPU-0" not in text and "bob" not in text and "processes" not in text
    assert red["nvidia"][0]["name"] == "Tesla T4" and red["nvidia"][0]["mem_total_mb"] == 15360
    assert _gpu().to_dict(redact=True) == red["nvidia"][0]
    wrapped = json.loads(stats.to_json(metadata=True, redact=True))
    assert "hostname" not in wrapped and xpustat.validate_payload(wrapped) == []
    assert NvidiaGPUStat.to_dict.__doc__ == NvidiaGPUStat.__dict__["to_dict"].__doc__


def test_py_typed_ships():
    assert (pathlib.Path(xpustat.__file__).parent / "py.typed").exists()


class _FakeAmdSmi:
    AmdSmiMemoryType = types.SimpleNamespace(VRAM="vram")
    AmdSmiTemperatureType = types.SimpleNamespace(EDGE="edge", HOTSPOT="hotspot")
    AmdSmiTemperatureMetric = types.SimpleNamespace(CURRENT="current")

    def __init__(self):
        self.inits = 0

    def amdsmi_init(self):
        self.inits += 1

    def amdsmi_shut_down(self):
        self.inits -= 1

    def amdsmi_get_processor_handles(self):
        return ["h0"]

    def amdsmi_get_energy_count(self, h):   # MI300X VF numbers: counter_resolution in microjoules
        return {"energy_accumulator": 95774040918827, "counter_resolution": 15.3, "timestamp": 1}

    def amdsmi_get_power_info(self, h):
        return {"average_socket_power": "N/A", "current_socket_power": 742}

    def amdsmi_get_gpu_activity(self, h):
        return {"gfx_activity": 100}

    def amdsmi_get_gpu_memory_usage(self, h, kind):
        return 8978 * 1024 * 1024

    def amdsmi_get_temp_metric(self, h, sensor, metric):
        if sensor == "edge":
            raise RuntimeError("AMDSMI_STATUS_NOT_SUPPORTED")
        return 57


def test_read_keeps_amdsmi_open(monkeypatch):
    from xpustat import amd
    fake = _FakeAmdSmi()
    monkeypatch.setattr(amd, "_HAS_AMDSMI", True)
    monkeypatch.setattr(amd, "_amdsmi", fake, raising=False)
    monkeypatch.setattr(_read, "_HANDLES", {})
    monkeypatch.setattr(_read, "_RESOLVED", {})
    monkeypatch.setattr(xpu, "query", lambda vendor: pytest.fail("the amdsmi path must not run a full query"))
    a = xpustat.read("amd:0", fields=("energy_j", "power_w", "util_pct", "mem_used_mb", "temp_c"))
    b = xpustat.read("amd/0")
    assert a["energy_j"] == pytest.approx(95774040918827 * 15.3 / 1e6) and a["power_w"] == 742.0
    assert (a["util_pct"], a["mem_used_mb"], a["temp_c"]) == (100, 8978, 57) and set(b) == {"t", "energy_j", "power_w"}
    assert fake.inits == 1
    _read._shutdown()
    assert fake.inits == 0
