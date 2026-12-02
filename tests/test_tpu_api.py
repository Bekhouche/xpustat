"""TPU backend through the tpu_info Python package (fake modules shaped like tpu-info 0.14.2 on a v5e)."""
import sys
import types
from collections import namedtuple
from enum import Enum

import pytest

from xpustat import tpu

Info = namedtuple("Info", "name hbm_gib devices_per_chip")
Usage = namedtuple("Usage", "device_id memory_usage total_memory duty_cycle_pct")


class TpuChip(Enum):
    V5E = Info("v5e", 16, 1)
    V3 = Info("v3", 32, 2)


def _install(monkeypatch, chips, usage=None, owners=None, owners_raise=False, usage_raise=False):
    device = types.ModuleType("tpu_info.device")
    metrics = types.ModuleType("tpu_info.metrics")
    device.get_local_chips = lambda: chips
    device.chip_path = lambda chip_type, i: f"/dev/vfio/{i}"

    def get_owners():
        if owners_raise:
            raise RuntimeError("Unknown link pattern", "/proc/self/fd/63")
        return owners or {}
    device.get_chip_owners = get_owners

    def get_usage(chip_type):
        if usage_raise:
            raise RuntimeError("grpc _InactiveRpcError")
        return usage or []
    metrics.get_chip_usage = get_usage
    pkg = types.ModuleType("tpu_info")
    pkg.device, pkg.metrics = device, metrics
    monkeypatch.setitem(sys.modules, "tpu_info", pkg)
    monkeypatch.setitem(sys.modules, "tpu_info.device", device)
    monkeypatch.setitem(sys.modules, "tpu_info.metrics", metrics)


def test_api_under_load(monkeypatch):
    _install(monkeypatch, (TpuChip.V5E, 1),
             usage=[Usage(0, 268933632, 16909336064, 53.10556447974945)], owners={"/dev/vfio/0": 600})
    col = tpu.TPUChipStatCollection.new_query()
    assert col.backend == "tpu_info" and len(col) == 1
    c = col[0]
    assert c.name == "TPU v5e" and c.device_path == "/dev/vfio/0"
    assert c.mem_used_mb == 256 and c.mem_total_mb == 16125 and c.util_pct == 53 and c.runtime_metrics is True
    assert [p.pid for p in c.processes] == [600]


def test_api_idle_and_inside_owning_process(monkeypatch):
    # no framework: usage raises; called from the owning process: owners raise
    _install(monkeypatch, (TpuChip.V5E, 1), usage_raise=True, owners_raise=True)
    c = tpu.TPUChipStatCollection.new_query()[0]
    assert c.util_pct is None and c.runtime_metrics is False and c.processes == []
    assert c.mem_used_mb == 0 and c.mem_total_mb == 16 * 1024          # from the chip type


def test_api_two_devices_per_chip_are_summed(monkeypatch):
    _install(monkeypatch, (TpuChip.V3, 2), usage=[Usage(0, 2 * 2**30, 16 * 2**30, 40.0), Usage(1, 2**30, 16 * 2**30, 60.0),
                                                 Usage(2, 0, 16 * 2**30, 0.0), Usage(3, 0, 16 * 2**30, 0.0)])
    a, b = tpu.TPUChipStatCollection.new_query()
    assert (a.mem_used_mb, a.mem_total_mb, a.util_pct) == (3072, 32768, 50)
    assert (b.mem_used_mb, b.util_pct, b.device_path) == (0, 0, "/dev/vfio/1")


@pytest.mark.parametrize("chips", [(None, 0)])
def test_api_no_chip_returns_empty(monkeypatch, chips):
    _install(monkeypatch, chips)
    col = tpu.TPUChipStatCollection.new_query()
    assert len(col) == 0 and col.backend == "tpu_info"


def test_api_failure_falls_back_to_command(monkeypatch):
    import shutil
    import subprocess
    import test_vendors as tv
    _install(monkeypatch, None)
    sys.modules["tpu_info.device"].get_local_chips = lambda: (_ for _ in ()).throw(OSError("no sysfs"))
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/local/bin/tpu-info")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 0, tv._TPU_LOAD, ""))
    col = tpu.TPUChipStatCollection.new_query()
    assert col.backend == "tpu-info" and col[0].util_pct == 97


def test_command_rejected_returns_empty(monkeypatch):
    import shutil
    import subprocess
    monkeypatch.setitem(sys.modules, "tpu_info", None)  # import fails
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/local/bin/tpu-info")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 2, "", "usage: tpu-info"))
    assert len(tpu.TPUChipStatCollection.new_query()) == 0
