"""
schema.py — a JSON Schema for the device objects, versioned with the package.

``xpustat --schema`` prints it; ``xpustat.schema.validate(payload)`` checks a
``to_dict()`` or ``to_json(metadata=True)`` payload against it without any
dependency (a small validator covering the subset of JSON Schema used here:
``type``, ``properties``, ``required``, ``additionalProperties``, ``items``,
``enum``, ``anyOf`` for nullables).

The schema is the promise behind "keys stay stable": a test instantiates
every vendor class and asserts its ``to_dict()`` keys are exactly the
schema's properties, so a renamed field fails the suite.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

SCHEMA_URL = "https://github.com/Bekhouche/xpustat/blob/main/docs/python-api.md#json-schema"


def _n(t: str, **extra) -> dict:
    """A nullable scalar."""
    return {"type": [t, "null"], **extra}


_PROCESS = {
    "type": "object",
    "properties": {
        "pid": {"type": "integer"}, "username": _n("string"), "command": _n("string"),
        "gpu_mem_mb": _n("integer"), "sm_pct": _n("number"), "mem_pct": _n("number"),
        "enc_pct": _n("number"), "dec_pct": _n("number"), "cmdline": _n("string"),
        "rss_mb": _n("integer"), "cpu_pct": _n("number"), "container": _n("string"),
        "namespace": _n("string"), "pod": _n("string"),
    },
    "required": ["pid"],
    "additionalProperties": False,
}

_COMMON = {
    "name": {"type": "string"},
    "mem_used_mb": {"type": "integer"},
    "mem_total_mb": {"type": "integer"},
    "mem_free_mb": {"type": "integer"},
}
_PROCS = {"processes": {"type": "array", "items": _PROCESS}}
_ANY: dict = {}  # a field whose type is not pinned down until the backend has run on hardware

_HEALTH = {
    "fan_pct": _n("number"), "clock_mem_mhz": _n("integer"),
    "ecc_uncorrected": _n("integer"), "ecc_corrected": _n("integer"),
    "throttled": _n("boolean"), "healthy": _n("boolean"), "energy_j": _n("number"),
    "pcie_gen": _n("integer"), "pcie_width": _n("integer"), "power_limit_w": _n("number"),
}

#: Vendor key → properties beyond the common four. The index field is listed first.
#: Backends without a ``processes`` key do not report per-process memory.
VENDOR_FIELDS: Dict[str, Dict[str, dict]] = {
    "nvidia": {"gpu_index": {"type": "integer"}, "uuid": _n("string"), "cuda_cc": _n("string"),
               "driver_version": _n("string"),
               "util_pct": _n("number"), "temp_c": _n("number"), "power_w": _n("number"), **_PROCS,
               "mig_instances": {"type": "array", "items": {"type": "object"}},
               "clock_sm_mhz": _n("integer"), "clock_max_sm_mhz": _n("integer"),
               "enc_pct": _n("number"), "dec_pct": _n("number"), "pstate": _n("integer"),
               "throttle_reasons": {"type": "array", "items": {"type": "string"}}, **_HEALTH},
    "amd": {"gpu_index": {"type": "integer"}, "gfx_target": _n("string"), "driver_version": _n("string"), "util_pct": _n("number"),
            "temp_c": _n("number"), "power_w": _n("number"), **_PROCS, "fan_rpm": _n("integer"),
            "clock_gfx_mhz": _n("integer"), "clock_max_gfx_mhz": _n("integer"), "mem_util_pct": _n("number"),
            "temp_hotspot_c": _n("number"), "temp_mem_c": _n("number"), "perf_level": _n("string"),
            "bdf": _n("string"), **_HEALTH},
    "gaudi": {"aip_index": {"type": "integer"}},
    "intel": {"device_id": {"type": "integer"}, "util_pct": _n("number"), "temp_c": _n("number"),
              "power_w": _n("number"), "energy_j": _n("number")},
    "huawei": {"npu_id": {"type": "integer"}, "chip_id": {"type": "integer"}, "health": _n("string"),
               "temp_c": _n("number"), "power_w": _n("number"), "ai_core_pct": _n("number"), "card_type": _n("string")},
    "hygon": {"card_index": {"type": "integer"}},
    "cambricon": {"card_id": {"type": "integer"}, "chip_id": {"type": "integer"}},
    "moorethreads": {"gpu_id": {"type": "integer"}},
    "apple": {"gpu_index": {"type": "integer"}, "gpu_cores": _n("integer"), "unified_memory": {"type": "boolean"},
              "util_pct": _n("number"), "temp_c": _n("number"), "power_w": _n("number"), "ane_power_w": _n("number"), "energy_j": _n("number"), **_PROCS},
    "neuron": {"neuron_device": {"type": "integer"}, "nc_count": _n("integer"),
               "neuroncore_ids": {"type": "array", "items": {"type": "integer"}}, "bdf": _n("string"),
               "util_pct": _n("number"), **_PROCS},
    "tpu": {"device_id": {"type": "integer"}, "device_path": _n("string"), "util_pct": _n("number"),
            "hbm_bw_util_pct": _n("number"), "runtime_metrics": {"type": "boolean"}, **_PROCS},
    "tenstorrent": {"tt_device": {"type": "integer"}, "bus_id": _n("string"), "board_id": _ANY, "util_pct": _n("number"),
                    "temp_c": _n("number"), "power_w": _n("number"), "board_power_w": _n("number"),
                    "aiclk_mhz": _n("integer"), **_PROCS},
    "jetson": {"gpu_index": {"type": "integer"}, "unified_memory": {"type": "boolean"}, "util_pct": _n("number"),
               "temp_c": _n("number"), "power_w": _n("number"), "power_rail": _n("string"), "engines": {"type": "object"},
               "power_mode": _n("string"), **_PROCS},
    "rebellions": {"npu_index": {"type": "integer"}, "uuid": _n("string"), "device_node": _n("string"), "bus_id": _n("string"),
                   "fw_version": _n("string"), "location": _ANY, "util_pct": _n("number"), "temp_c": _n("number"),
                   "power_w": _n("number"), "pstate": _ANY, "status": _n("string"), "healthy": _n("boolean"), **_PROCS},
    "furiosa": {"npu_index": _n("integer"), "arch": _n("string"), "uuid": _n("string"), "serial": _n("string"),
                "firmware": _n("string"), "bus_id": _n("string"), "util_pct": _n("number"), "pe_util_pct": {"type": "array", "items": {"type": "number"}},
                "temp_c": _n("number"), "power_w": _n("number"), "clock_mhz": _n("integer"), "governor": _n("string"),
                "liveness": _ANY, "healthy": _n("boolean"), **_PROCS},
    "cpu": {"cpu_index": {"type": "integer"}, "arch": _n("string"), "cores_physical": _n("integer"),
            "cores_logical": _n("integer"), "core_layout": _n("string"), "sockets": _n("integer"),
            "numa_nodes": _n("integer"), "freq_mhz": _n("number"), "freq_max_mhz": _n("number"),
            "util_pct": _n("number"), "per_core_pct": {"type": ["array", "null"], "items": {"type": "number"}},
            "load_avg": {"type": ["array", "null"], "items": {"type": "number"}}, "temp_c": _n("number"),
            "power_w": _n("number"), "swap_used_mb": _n("integer"), "swap_total_mb": _n("integer"),
            "cgroup_cpu_limit": _n("number"), "cgroup_mem_limit_mb": _n("integer"), **_PROCS},
}


def device_schema(vendor: str) -> dict:
    props = {**_COMMON, **VENDOR_FIELDS.get(vendor, {})}
    return {"type": "object", "properties": props,
            "required": ["name", "mem_used_mb", "mem_total_mb", "mem_free_mb"],
            "additionalProperties": vendor not in VENDOR_FIELDS}


def schema() -> dict:
    """The full schema: the ``devices`` map and the metadata wrapper."""
    from . import __version__
    devices = {"type": "object",
               "properties": {v: {"type": "array", "items": device_schema(v)} for v in VENDOR_FIELDS},
               "additionalProperties": {"type": "array", "items": {"type": "object"}},  # plugin vendors
               "description": "Vendor key to device list; a vendor whose tool is absent is an empty list. "
                              "The cpu key appears only when asked for."}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"https://github.com/Bekhouche/xpustat/schema/{__version__}",
        "title": f"xpustat {__version__} device payload",
        "description": "Output of xpustat --json (the devices map) or --json --meta (the wrapper). "
                       "Keys are stable across releases: fields are added, never renamed or removed.",
        "oneOf": [devices,
                  {"type": "object",
                   "properties": {"hostname": {"type": "string"}, "query_time": {"type": "string"},
                                  "xpustat_version": {"type": "string"}, "devices": devices,
                                  "backend_errors": {
                                      "type": "object",
                                      "description": "Backends that failed or missed the deadline (stale: the "
                                                     "devices are the backend's last result). Absent when all answered.",
                                      "additionalProperties": {
                                          "type": "object",
                                          "properties": {"ok": {"type": "boolean"},
                                                         "ms": {"type": ["number", "null"]},
                                                         "error": {"type": ["string", "null"]},
                                                         "stale": {"type": "boolean"}}}}},
                   "required": ["devices"], "additionalProperties": False}],
        "$defs": {"process": _PROCESS},
    }


# -- a small validator, enough for this schema ------------------------------

_TYPES = {"object": dict, "array": list, "string": str, "integer": int, "number": (int, float),
          "boolean": bool, "null": type(None)}


def _check_type(value: Any, t) -> bool:
    types = t if isinstance(t, list) else [t]
    for name in types:
        py = _TYPES[name]
        if name == "integer" and isinstance(value, bool):
            continue
        if name == "number" and isinstance(value, bool):
            continue
        if isinstance(value, py):
            return True
    return False


def validate(payload: Any, sch: Optional[dict] = None, path: str = "$") -> List[str]:
    """Return a list of problems (empty when the payload conforms)."""
    sch = schema() if sch is None else sch
    problems: List[str] = []
    if "oneOf" in sch:
        attempts = [validate(payload, s, path) for s in sch["oneOf"]]
        if not any(not a for a in attempts):
            best = min(attempts, key=len)
            problems.extend(best)
        return problems
    if "type" in sch and not _check_type(payload, sch["type"]):
        return [f"{path}: expected {sch['type']}, got {type(payload).__name__}"]
    if "enum" in sch and payload not in sch["enum"]:
        return [f"{path}: {payload!r} not in {sch['enum']}"]
    if isinstance(payload, dict):
        props = sch.get("properties", {})
        for key in sch.get("required", []):
            if key not in payload:
                problems.append(f"{path}: missing required {key!r}")
        extra = sch.get("additionalProperties", True)
        for key, value in payload.items():
            if key in props:
                problems.extend(validate(value, props[key], f"{path}.{key}"))
            elif extra is False:
                problems.append(f"{path}: unexpected key {key!r}")
            elif isinstance(extra, dict):
                problems.extend(validate(value, extra, f"{path}.{key}"))
    elif isinstance(payload, list) and "items" in sch:
        for i, item in enumerate(payload):
            problems.extend(validate(item, sch["items"], f"{path}[{i}]"))
    return problems


def dumps(indent: int = 2) -> str:
    return json.dumps(schema(), indent=indent)
