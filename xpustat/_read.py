"""
_read.py — read a few fields of one device, fast enough to call every step.

::

    import xpustat

    e0 = xpustat.read("cuda:0")["energy_j"]
    step()
    joules = xpustat.read("cuda:0")["energy_j"] - e0

:func:`query_all` initialises every backend, reads every field of every device
and shuts down again, which takes tens to hundreds of milliseconds. ``read``
resolves the device once and, on NVIDIA with ``nvidia-ml-py`` installed, keeps
NVML initialised and the device handle open, so a call costs a few NVML calls
(well under a millisecond). Other vendors fall back to querying their backend.
"""

from __future__ import annotations

import atexit
import threading
import time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from ._device import TORCH_DEVICE_TYPE

_LOCK = threading.Lock()
_RESOLVED: Dict[str, Tuple[str, str]] = {}   # device string -> (vendor, index label)
_HANDLES: Dict[int, Any] = {}                # NVML index -> handle, while NVML stays initialised


def _nvml_fields(n: Any) -> Dict[str, Callable[[Any], Any]]:
    return {
        "energy_j": lambda h: n.nvmlDeviceGetTotalEnergyConsumption(h) / 1000.0,
        "power_w": lambda h: n.nvmlDeviceGetPowerUsage(h) / 1000.0,
        "util_pct": lambda h: int(n.nvmlDeviceGetUtilizationRates(h).gpu),
        "mem_used_mb": lambda h: n.nvmlDeviceGetMemoryInfo(h).used // (1024 * 1024),
        "temp_c": lambda h: int(n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU)),
        "clock_sm_mhz": lambda h: int(n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM)),
    }


def _shutdown() -> None:
    with _LOCK:
        if _HANDLES:
            _HANDLES.clear()
            try:
                from .nvidia import _pynvml
                _pynvml.nvmlShutdown()
            except Exception:
                pass


def _nvml_handle(index: int) -> Any:
    """The NVML handle of *index*; NVML is initialised once and shut down at exit (NVML counts the inits)."""
    from .nvidia import _pynvml  # callers check _HAS_PYNVML first
    if index not in _HANDLES:
        if not _HANDLES:
            _pynvml.nvmlInit()
            atexit.register(_shutdown)
        try:
            _HANDLES[index] = _pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception:
            if not _HANDLES:
                _pynvml.nvmlShutdown()
            raise
    return _HANDLES[index]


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

    On NVIDIA with ``nvidia-ml-py``, ``energy_j``, ``power_w``, ``util_pct``,
    ``mem_used_mb``, ``temp_c`` and ``clock_sm_mhz`` come straight from NVML
    with the handle kept open; any other field, or vendor, runs that vendor's
    query, so it costs as much as ``xpustat.query(vendor)``.
    """
    vendor, label = _resolve(device)
    if vendor == "nvidia":
        from . import nvidia
        if nvidia._HAS_PYNVML:   # _pynvml exists only then
            getters = _nvml_fields(nvidia._pynvml)
            if all(f in getters for f in fields):
                with _LOCK:
                    h = _nvml_handle(int(label))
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
