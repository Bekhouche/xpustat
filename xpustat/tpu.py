"""
tpu.py — Google Cloud TPU chips via ``tpu-info``.

Two paths, tried in order:

1. The ``tpu_info`` Python package (``pip install tpu-info``), the library the
   ``tpu-info`` command is built on: ``device.get_local_chips()`` gives the chip
   type (with its HBM size) and count, ``device.chip_path()`` the device file,
   ``device.get_chip_owners()`` the PID holding each chip and
   ``metrics.get_chip_usage()`` per-device HBM bytes and duty cycle.
2. The ``tpu-info`` command, whose default output (0.14) is a set of markdown
   tables::

       Libtpu version: 0.0.50
       Accelerator type: v5e

       TPU Chips

       | Chip        | Type         | Devices | PID |
       |-------------|--------------|---------|-----|
       | /dev/vfio/0 | TPU v5e chip | 1       | 600 |

       TPU Runtime Utilization

       | Chip | HBM Usage (GiB)      | Duty cycle |
       |------|----------------------|------------|
       | 0    | 0.25 GiB / 15.75 GiB | 97.35%     |

Usage metrics come from libtpu inside the process running on the TPU, so they
exist only while a framework (JAX, PyTorch/XLA) holds the chip. Without one,
``tpu-info`` prints a warning box instead of the utilization table; the chip is
then reported with ``runtime_metrics = False`` and ``util_pct = None``, not 0 %.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from typing import Dict, List, Optional

from ._device import DeviceMixin
from ._process import ProcessInfo, enrich_full

_MIB = 1024 * 1024
_ACCEL_TYPE = re.compile(r"accelerator type:\s*([\w-]+)", re.IGNORECASE)
_GIB_PAIR = re.compile(r"([\d.]+)\s*GiB\s*/\s*([\d.]+)\s*GiB", re.IGNORECASE)
_PCT = re.compile(r"([\d.]+)\s*%")


class TPUChipStat(DeviceMixin):
    """Stats for a single Cloud TPU chip."""

    vendor = "tpu"
    _index_attr = "device_id"

    def __init__(
        self,
        device_id: int,
        name: str,
        mem_used_mb: int,
        mem_total_mb: int,
        util_pct: Optional[int] = None,
        hbm_bw_util_pct: Optional[float] = None,
        device_path: Optional[str] = None,
        processes: Optional[List[ProcessInfo]] = None,
        runtime_metrics: bool = False,
    ) -> None:
        self.device_id = device_id
        self.name = name
        self.mem_used_mb = mem_used_mb
        self.mem_total_mb = mem_total_mb
        #: TensorCore duty cycle (%), the closest thing to GPU utilization; None without a workload.
        self.util_pct = util_pct
        #: Not reported by tpu-info 0.14; kept for the JSON schema.
        self.hbm_bw_util_pct = hbm_bw_util_pct
        self.device_path = device_path
        self.processes: List[ProcessInfo] = processes or []
        #: True when libtpu answered, i.e. a framework is running on the TPU.
        self.runtime_metrics = runtime_metrics

    def to_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "device_path": self.device_path,
            "mem_used_mb": self.mem_used_mb,
            "mem_total_mb": self.mem_total_mb,
            "mem_free_mb": self.mem_free_mb,
            "util_pct": self.util_pct,
            "hbm_bw_util_pct": self.hbm_bw_util_pct,
            "runtime_metrics": self.runtime_metrics,
            "processes": [p.to_dict() for p in self.processes],
        }

    def __repr__(self) -> str:
        return (
            f"TPUChipStat(index={self.device_id}, name={self.name!r}, "
            f"mem_used={self.mem_used_mb}MB, mem_total={self.mem_total_mb}MB)"
        )


class TPUChipStatCollection:
    """Collects stats for all Cloud TPU chips via ``tpu_info`` or ``tpu-info``."""

    def __init__(self, chips: List[TPUChipStat], backend: str = "none") -> None:
        self.chips = chips
        #: Which path answered: ``"tpu_info"`` (Python package), ``"tpu-info"`` (command) or ``"none"``.
        self.backend = backend

    def to_dict(self) -> dict:
        return {"chips": [c.to_dict() for c in self.chips]}

    def __len__(self) -> int:
        return len(self.chips)

    def __iter__(self):
        return iter(self.chips)

    def __getitem__(self, index):
        return self.chips[index]

    def __repr__(self) -> str:
        return f"TPUChipStatCollection({self.chips!r})"

    @classmethod
    def new_query(cls) -> "TPUChipStatCollection":
        """Query the TPU chips; an empty collection when there are none or no tool is installed."""
        chips = _query_api()
        if chips is not None:
            return cls(chips, backend="tpu_info")
        if shutil.which("tpu-info") is None:
            return cls([])
        try:
            r = subprocess.run(["tpu-info"], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return cls([])
        if r.returncode != 0 or not r.stdout.strip():
            return cls([])
        return cls(_parse_tables(r.stdout), backend="tpu-info")


# ---------------------------------------------------------------------------
# Path 1: the tpu_info Python package
# ---------------------------------------------------------------------------

def _try(fn, default=None):
    try:
        return fn()
    except Exception:  # gRPC errors, owner lookup inside the owning process, missing sysfs
        return default


def _query_api() -> Optional[List[TPUChipStat]]:
    """Chips through ``tpu_info``; None when the package is missing or fails, so the command is tried."""
    try:
        from tpu_info import device as tdev, metrics as tmet  # type: ignore[import-not-found]
    except Exception:
        return None
    found = _try(tdev.get_local_chips)
    if not found:
        return None
    chip_type, count = found
    if chip_type is None or not count:
        return []
    info = getattr(chip_type, "value", None)
    accel = getattr(info, "name", None)
    hbm_gib = getattr(info, "hbm_gib", None)
    per_chip = max(int(getattr(info, "devices_per_chip", 1) or 1), 1)
    owners: Dict[str, int] = _try(tdev.get_chip_owners, {}) or {}
    usage = _try(lambda: tmet.get_chip_usage(chip_type)) or []

    used: Dict[int, int] = {}
    total: Dict[int, int] = {}
    duty: Dict[int, List[float]] = {}
    for u in usage:
        dev = getattr(u, "device_id", None)
        if not isinstance(dev, int):
            continue
        chip = dev // per_chip
        used[chip] = used.get(chip, 0) + int(getattr(u, "memory_usage", 0) or 0)
        total[chip] = total.get(chip, 0) + int(getattr(u, "total_memory", 0) or 0)
        d = getattr(u, "duty_cycle_pct", None)
        if isinstance(d, (int, float)):
            duty.setdefault(chip, []).append(float(d))

    name = f"TPU {accel}" if accel else "Cloud TPU"
    chips: List[TPUChipStat] = []
    for i in range(int(count)):
        path = _try(lambda: str(tdev.chip_path(chip_type, i)))
        has = i in used or i in duty
        if i in total and total[i] > 0:
            total_mb = total[i] // _MIB
        else:
            total_mb = int(hbm_gib * 1024) if isinstance(hbm_gib, (int, float)) else 0
        pid = owners.get(path) if path else None
        chips.append(TPUChipStat(
            device_id=i,
            name=name,
            mem_used_mb=used.get(i, 0) // _MIB,
            mem_total_mb=total_mb,
            util_pct=int(round(sum(duty[i]) / len(duty[i]))) if duty.get(i) else None,
            device_path=path,
            processes=[enrich_full(int(pid), "?", gpu_mem_mb=None)] if isinstance(pid, int) and pid > 0 else [],
            runtime_metrics=has,
        ))
    return chips


# ---------------------------------------------------------------------------
# Path 2: the tpu-info tables
# ---------------------------------------------------------------------------

def _accelerator_type(output: Optional[str]) -> Optional[str]:
    """The ``Accelerator type`` line, in ``tpu-info`` and ``tpu-info --version`` output."""
    if not output:
        return None
    m = _ACCEL_TYPE.search(output)
    return m.group(1) if m else None


def _tables(output: str) -> Dict[str, List[List[str]]]:
    """Markdown tables of ``tpu-info`` keyed by the heading line above each; header and rule rows dropped."""
    tables: Dict[str, List[List[str]]] = {}
    heading = ""
    in_table = False
    for raw in output.splitlines():
        line = raw.strip()
        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line[1:-1].split("|")]
            if not in_table:  # first row is the header
                in_table = True
                tables.setdefault(heading, [])
                continue
            if all(set(c) <= set("-: ") for c in cells):
                continue
            tables[heading].append(cells)
            continue
        in_table = False
        if line and line[0] not in "╭│╰" and ":" not in line:
            heading = line.lower()
    return tables


def _pick(tables: Dict[str, List[List[str]]], word: str) -> List[List[str]]:
    for heading, rows in tables.items():
        if word in heading:
            return rows
    return []


def _int(text: str) -> Optional[int]:
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def _parse_tables(output: str) -> List[TPUChipStat]:
    """Parse the default ``tpu-info`` output (0.14 layout)."""
    tables = _tables(output)
    chip_rows = _pick(tables, "chips")
    if not chip_rows:
        return []
    accel = _accelerator_type(output)

    usage: Dict[int, tuple] = {}
    for row in _pick(tables, "runtime utilization"):
        if len(row) < 3:
            continue
        idx = _int(row[0])
        mem = _GIB_PAIR.search(row[1])
        pct = _PCT.search(row[2])
        if idx is None:
            continue
        usage[idx] = (
            int(round(float(mem.group(1)) * 1024)) if mem else 0,
            int(round(float(mem.group(2)) * 1024)) if mem else 0,
            int(round(float(pct.group(1)))) if pct else None,
        )

    chips: List[TPUChipStat] = []
    for i, row in enumerate(chip_rows):
        path = row[0] or None
        ctype = row[1] if len(row) > 1 else ""
        name = f"TPU {accel}" if accel else (re.sub(r"\s*chip$", "", ctype, flags=re.IGNORECASE) or "Cloud TPU")
        pid = _int(row[3]) if len(row) > 3 else None
        used, total, util = usage.get(i, (0, 0, None))
        chips.append(TPUChipStat(
            device_id=i,
            name=name,
            mem_used_mb=used,
            mem_total_mb=total,
            util_pct=util,
            device_path=path,
            processes=[enrich_full(pid, "?", gpu_mem_mb=None)] if pid and pid > 0 else [],
            runtime_metrics=i in usage,
        ))
    return chips


if __name__ == "__main__":
    collection = TPUChipStatCollection.new_query()
    print(json.dumps(collection.to_dict(), indent=2))
