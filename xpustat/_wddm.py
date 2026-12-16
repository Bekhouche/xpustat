"""
_wddm.py — any GPU on Windows, through the counters Windows itself keeps (WDDM).

AMD and Intel ship their management tools (``amd-smi``, ``xpu-smi``) for Linux
only, so on Windows their GPUs are read from:

* DXGI (``IDXGIFactory1::EnumAdapters1``): name, PCI vendor id, dedicated
  VRAM and the adapter LUID;
* the PDH performance counters ``GPU Adapter Memory``, ``GPU Engine`` and
  ``GPU Process Memory``, whose instance names carry that LUID
  (``pid_2004_luid_0x00000000_0x000129BE_phys_0_eng_0_engtype_3D``).

Utilization is the busiest engine, summed over processes, as Task Manager
shows it. WDDM has no temperature or power. Everything is ``ctypes``; the PDH
query stays open between calls because utilization is a rate (the first call
samples for 0.1 s).
"""

from __future__ import annotations

import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

AMD, INTEL, NVIDIA, MICROSOFT = 0x1002, 0x8086, 0x10DE, 0x1414
_MB = 1024 * 1024

_LUID = re.compile(r"luid_0x([0-9a-f]{8})_0x([0-9a-f]{8})", re.IGNORECASE)
_PID = re.compile(r"pid_(\d+)_", re.IGNORECASE)
_ENG = re.compile(r"_eng_(\d+)_", re.IGNORECASE)

_COUNTERS = {
    "adapter_mem": r"\GPU Adapter Memory(*)\Dedicated Usage",
    "engine": r"\GPU Engine(*)\Utilization Percentage",
    "process_mem": r"\GPU Process Memory(*)\Dedicated Usage",
}


def luid_key(high: int, low: int) -> str:
    """The LUID as the counter instance names spell it, lower case."""
    return f"{high & 0xFFFFFFFF:08x}_{low & 0xFFFFFFFF:08x}"


def _luid_of(instance: str) -> Optional[str]:
    m = _LUID.search(instance)
    return f"{m.group(1)}_{m.group(2)}".lower() if m else None


def combine(adapters: List[Dict[str, Any]], counters: Dict[str, List[Tuple[str, float]]],
            vendor_id: int) -> List[Dict[str, Any]]:
    """
    One dict per adapter of *vendor_id*: ``index, name, mem_total_mb, mem_used_mb,
    util_pct, processes`` (``[(pid, dedicated MB, util %)]``). *adapters* are DXGI
    descriptions (``name, vendor_id, dedicated_bytes, luid, software``); *counters*
    maps the keys of ``_COUNTERS`` to ``(instance, value)`` pairs.
    """
    mem: Dict[str, float] = {}
    for inst, v in counters.get("adapter_mem", []):
        k = _luid_of(inst)
        if k:
            mem[k] = mem.get(k, 0.0) + v                      # summed over phys_N of a linked adapter
    engines: Dict[Tuple[str, str], float] = {}
    proc_util: Dict[Tuple[str, int], float] = {}
    for inst, v in counters.get("engine", []):
        k, p, e = _luid_of(inst), _PID.search(inst), _ENG.search(inst)
        if not (k and p and e):
            continue
        engines[(k, e.group(1))] = engines.get((k, e.group(1)), 0.0) + v
        key = (k, int(p.group(1)))
        proc_util[key] = max(proc_util.get(key, 0.0), v)
    proc_mem: Dict[Tuple[str, int], float] = {}
    for inst, v in counters.get("process_mem", []):
        k, p = _luid_of(inst), _PID.search(inst)
        if k and p:
            proc_mem[(k, int(p.group(1)))] = proc_mem.get((k, int(p.group(1))), 0.0) + v

    out: List[Dict[str, Any]] = []
    for a in adapters:
        if a["vendor_id"] != vendor_id or a.get("software"):
            continue
        k = a["luid"]
        busiest = max((v for (lk, _), v in engines.items() if lk == k), default=None)
        procs = sorted(((pid, int(b // _MB), round(proc_util.get((k, pid), 0.0), 1))
                        for (lk, pid), b in proc_mem.items() if lk == k and b >= _MB),
                       key=lambda r: -r[1])
        out.append({"index": len(out), "name": a["name"], "luid": k,
                    "mem_total_mb": int(a["dedicated_bytes"] // _MB),
                    "mem_used_mb": int(mem[k] // _MB) if k in mem else 0,
                    "util_pct": round(min(busiest, 100.0)) if busiest is not None else None,
                    "processes": procs})
    return out


# -- DXGI ----------------------------------------------------------------------

def dxgi_adapters() -> List[Dict[str, Any]]:
    """Every adapter DXGI lists; ``[]`` when DXGI is unavailable."""
    import ctypes
    from ctypes import wintypes

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class DESC1(ctypes.Structure):
        _fields_ = [("Description", wintypes.WCHAR * 128), ("VendorId", wintypes.UINT),
                    ("DeviceId", wintypes.UINT), ("SubSysId", wintypes.UINT), ("Revision", wintypes.UINT),
                    ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                    ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", LUID), ("Flags", wintypes.UINT)]

    class GUID(ctypes.Structure):
        _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD), ("d", ctypes.c_ubyte * 8)]

    iid = GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
    factory = ctypes.c_void_p()
    if ctypes.WinDLL("dxgi").CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
        return []

    def method(obj: ctypes.c_void_p, slot: int, *argtypes: Any) -> Any:
        vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtable[slot])

    out: List[Dict[str, Any]] = []
    try:
        for i in range(64):
            adapter = ctypes.c_void_p()
            # IDXGIFactory1::EnumAdapters1 is slot 12; DXGI_ERROR_NOT_FOUND ends the list
            if method(factory, 12, wintypes.UINT, ctypes.c_void_p)(factory, i, ctypes.byref(adapter)) != 0:
                break
            try:
                d = DESC1()
                if method(adapter, 10, ctypes.c_void_p)(adapter, ctypes.byref(d)) == 0:   # IDXGIAdapter1::GetDesc1
                    out.append({"name": d.Description, "vendor_id": d.VendorId,
                                "dedicated_bytes": d.DedicatedVideoMemory,
                                "luid": luid_key(d.AdapterLuid.HighPart, d.AdapterLuid.LowPart),
                                "software": bool(d.Flags & 2) or d.VendorId == MICROSOFT})
            finally:
                method(adapter, 2)(adapter)      # Release
    finally:
        method(factory, 2)(factory)
    return out


# -- PDH -----------------------------------------------------------------------

_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {}


def _pdh() -> Any:
    import ctypes
    from ctypes import wintypes
    if "dll" in _STATE:
        return _STATE["dll"]
    dll = ctypes.WinDLL("pdh")
    dll.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    dll.PdhAddEnglishCounterW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_void_p,
                                          ctypes.POINTER(ctypes.c_void_p)]
    dll.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
    dll.PdhGetFormattedCounterArrayW.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                                 ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    for f in ("PdhOpenQueryW", "PdhAddEnglishCounterW", "PdhCollectQueryData", "PdhGetFormattedCounterArrayW"):
        getattr(dll, f).restype = wintypes.DWORD
    _STATE["dll"] = dll
    return dll


def _read_array(dll: Any, counter: Any) -> List[Tuple[str, float]]:
    import ctypes
    from ctypes import wintypes

    class VALUE(ctypes.Structure):
        _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]

    class ITEM(ctypes.Structure):
        _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", VALUE)]

    fmt = 0x00000200 | 0x00008000          # PDH_FMT_DOUBLE | PDH_FMT_NOCAP100
    size, count = wintypes.DWORD(0), wintypes.DWORD(0)
    dll.PdhGetFormattedCounterArrayW(counter, fmt, ctypes.byref(size), ctypes.byref(count), None)
    if not size.value:
        return []
    buf = ctypes.create_string_buffer(size.value)
    if dll.PdhGetFormattedCounterArrayW(counter, fmt, ctypes.byref(size), ctypes.byref(count), buf) != 0:
        return []
    items = ctypes.cast(buf, ctypes.POINTER(ITEM))
    return [(items[i].szName, items[i].FmtValue.doubleValue) for i in range(count.value)
            if items[i].FmtValue.CStatus in (0, 1)]        # PDH_CSTATUS_VALID_DATA / NEW_DATA


def pdh_counters(first_sample: float = 0.1) -> Dict[str, List[Tuple[str, float]]]:
    """The three counter arrays; the query is opened once and kept, like ``psutil.cpu_percent``."""
    import ctypes
    with _LOCK:
        dll = _pdh()
        if "query" not in _STATE:
            query = ctypes.c_void_p()
            if dll.PdhOpenQueryW(None, None, ctypes.byref(query)) != 0:
                return {}
            handles = {}
            for key, path in _COUNTERS.items():
                h = ctypes.c_void_p()
                if dll.PdhAddEnglishCounterW(query, path, None, ctypes.byref(h)) == 0:
                    handles[key] = h
            dll.PdhCollectQueryData(query)
            time.sleep(first_sample)               # a rate counter needs two samples
            _STATE.update(query=query, handles=handles)
        dll.PdhCollectQueryData(_STATE["query"])
        return {key: _read_array(dll, h) for key, h in _STATE["handles"].items()}


def query(vendor_id: int) -> List[Dict[str, Any]]:
    """Adapters of *vendor_id* with their usage; ``[]`` off Windows or when DXGI lists none."""
    if sys.platform != "win32":
        return []
    adapters = [a for a in dxgi_adapters() if a["vendor_id"] == vendor_id and not a["software"]]
    if not adapters:
        return []
    return combine(adapters, pdh_counters(), vendor_id)
