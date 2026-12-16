"""
_read.py — read a few fields of one device, fast enough to call every step.

::

    import xpustat

    e0 = xpustat.read("cuda:0")["energy_j"]
    step()
    joules = xpustat.read("cuda:0")["energy_j"] - e0

:func:`query_all` initialises every backend, reads every field of every device
and shuts down again, which takes tens to hundreds of milliseconds. ``read``
resolves the device once and, on NVIDIA with ``nvidia-ml-py`` or AMD with
``amdsmi`` installed, keeps the library initialised and the device handle open,
so a call costs a few library calls. Other vendors fall back to querying their
backend.
"""

from __future__ import annotations

import atexit
import threading
import time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from ._device import TORCH_DEVICE_TYPE

_LOCK = threading.Lock()
_RESOLVED: Dict[str, Tuple[str, str]] = {}   # device string -> (vendor, index label)
_HANDLES: Dict[Tuple[str, int], Any] = {}    # (vendor, index) -> handle, while that library stays initialised


def _nvml_fields(n: Any) -> Dict[str, Callable[[Any], Any]]:
    return {
        "energy_j": lambda h: n.nvmlDeviceGetTotalEnergyConsumption(h) / 1000.0,
        "power_w": lambda h: n.nvmlDeviceGetPowerUsage(h) / 1000.0,
        "util_pct": lambda h: int(n.nvmlDeviceGetUtilizationRates(h).gpu),
        "mem_used_mb": lambda h: n.nvmlDeviceGetMemoryInfo(h).used // (1024 * 1024),
        "temp_c": lambda h: int(n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU)),
        "clock_sm_mhz": lambda h: int(n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM)),
    }


def _amdsmi_fields(a: Any) -> Dict[str, Callable[[Any], Any]]:
    """The same calls and fallbacks as the amdsmi path of :mod:`xpustat.amd`."""
    from .amd import _float_or_none

    def energy(h: Any) -> float:
        e = a.amdsmi_get_energy_count(h)
        return e["energy_accumulator"] * e["counter_resolution"] / 1e6

    def power(h: Any) -> Optional[float]:
        p = a.amdsmi_get_power_info(h)
        return next((w for w in (_float_or_none(p.get(k)) for k in ("average_socket_power", "current_socket_power"))
                     if w is not None), None)

    def temp(h: Any) -> Optional[int]:
        for sensor in ("EDGE", "HOTSPOT"):   # MI-series parts have no edge sensor
            try:
                return int(a.amdsmi_get_temp_metric(h, getattr(a.AmdSmiTemperatureType, sensor),
                                                    a.AmdSmiTemperatureMetric.CURRENT))
            except Exception:
                pass
        return None

    return {
        "energy_j": energy,
        "power_w": power,
        "util_pct": lambda h: int(a.amdsmi_get_gpu_activity(h)["gfx_activity"]),
        "mem_used_mb": lambda h: a.amdsmi_get_gpu_memory_usage(h, a.AmdSmiMemoryType.VRAM) // (1024 * 1024),
        "temp_c": temp,
    }


def _native(vendor: str) -> Optional[Tuple[Any, Dict[str, Callable[[Any], Any]]]]:
    """``(library, field getters)`` for a vendor whose binding is importable, else None."""
    if vendor == "nvidia":
        from . import nvidia
        return (nvidia._pynvml, _nvml_fields(nvidia._pynvml)) if nvidia._HAS_PYNVML else None
    if vendor == "amd":
        from . import amd
        return (amd._amdsmi, _amdsmi_fields(amd._amdsmi)) if amd._HAS_AMDSMI else None
    return None


def _init(vendor: str, lib: Any) -> None:
    (lib.nvmlInit if vendor == "nvidia" else lib.amdsmi_init)()


def _close(vendor: str, lib: Any) -> None:
    (lib.nvmlShutdown if vendor == "nvidia" else lib.amdsmi_shut_down)()


def _shutdown() -> None:
    with _LOCK:
        for vendor in {v for v, _ in _HANDLES}:
            try:
                native = _native(vendor)
                if native:
                    _close(vendor, native[0])
            except Exception:
                pass
        _HANDLES.clear()


def _handle(vendor: str, lib: Any, index: int) -> Any:
    """The handle of *index*; the library is initialised once per process and shut down at exit
    (NVML and amdsmi count their inits, so the backends' own init/shutdown pairs are unaffected)."""
    if (vendor, index) not in _HANDLES:
        first = not any(v == vendor for v, _ in _HANDLES)
        if first:
            _init(vendor, lib)
            atexit.register(_shutdown)
        try:
            _HANDLES[(vendor, index)] = (lib.nvmlDeviceGetHandleByIndex(index) if vendor == "nvidia"
                                         else lib.amdsmi_get_processor_handles()[index])
        except Exception:
            if first:
                _close(vendor, lib)
            raise
    return _HANDLES[(vendor, index)]


def _resolve(device: str) -> Tuple[str, str]:
    """``"nvidia:0"`` / ``"nvidia/0"`` / ``"huawei:0:1"`` (physical) or ``"cuda:0"`` / ``"mps"`` (as the framework sees it)."""
    if device in _RESOLVED:
        return _RESOLVED[device]
    from .xpu import query, _BACKENDS_KEYS
    head, sep, rest = device.replace("/", ":", 1).partition(":")
    found: Optional[Tuple[str, str]] = None
    if head in _BACKENDS_KEYS and sep:
        found = (head, rest)
    else:
        for vendor, kind in TORCH_DEVICE_TYPE.items():
            if kind != head:
                continue
            for d in query(vendor):
                if d.torch_device == device:
                    found = (vendor, d.index_label)
                    break
            if found:
                break
        if found is None:
            raise ValueError(f"no device {device!r}: use a framework device such as 'cuda:0' or "
                             f"'vendor:index' such as 'nvidia:0'")
    _RESOLVED[device] = found
    return found


def read(device: str, fields: Sequence[str] = ("energy_j", "power_w")) -> Dict[str, Any]:
    """
    Read *fields* of one device now: ``{"t": unix time, field: value, ...}``.

    *device* is a framework device (``"cuda:0"``, ``"npu:1"``, ``"mps"``, mapped
    through ``*_VISIBLE_DEVICES`` like the framework does) or a physical
    ``"vendor:index"`` (``"nvidia:2"``). A field the device does not report is
    ``None``. Raises ``ValueError`` for a device that does not exist.

    On NVIDIA with ``nvidia-ml-py`` and on AMD with the ``amdsmi`` binding,
    ``energy_j``, ``power_w``, ``util_pct``, ``mem_used_mb`` and ``temp_c``
    (and ``clock_sm_mhz`` on NVIDIA) come straight from the library with the
    handle kept open; any other field, or vendor, runs that vendor's query,
    so it costs as much as ``xpustat.query(vendor)``.
    """
    vendor, label = _resolve(device)
    native = _native(vendor) if label.isdigit() else None
    if native and all(f in native[1] for f in fields):
        lib, getters = native
        with _LOCK:
            h = _handle(vendor, lib, int(label))
            out: Dict[str, Any] = {"t": time.time()}
            for f in fields:
                try:
                    out[f] = getters[f](h)
                except Exception:
                    out[f] = None
        return out
    from .xpu import query
    for d in query(vendor):
        if d.index_label == label:
            return {"t": time.time(), **{f: getattr(d, f, None) for f in fields}}
    raise ValueError(f"no device {device!r}")
