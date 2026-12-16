import json
import re
import shutil
import subprocess
import sys
from typing import Dict, Optional
from ._device import DeviceMixin


class IntelGPUStat(DeviceMixin):
    """Parse GPU info from xpu-smi for a single Intel Arc / Data Center GPU."""

    vendor = "intel"
    _index_attr = "device_id"

    def __init__(self, device_id: int, name: str, mem_used_mb: int, mem_total_mb: int,
                 util_pct: Optional[float] = None, temp_c: Optional[float] = None,
                 power_w: Optional[float] = None, energy_j: Optional[float] = None):
        self.device_id = device_id
        self.name = name
        self.mem_used_mb = mem_used_mb
        self.mem_total_mb = mem_total_mb
        self.util_pct = util_pct
        self.temp_c = temp_c
        self.power_w = power_w
        #: xpu-smi metric 8, "GPU Energy Consumed (J)"; a counter, so subtract two readings.
        self.energy_j = energy_j

    def to_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "mem_used_mb": self.mem_used_mb,
            "mem_total_mb": self.mem_total_mb,
            "mem_free_mb": self.mem_free_mb,
            "util_pct": self.util_pct,
            "temp_c": self.temp_c,
            "power_w": self.power_w,
            "energy_j": self.energy_j,
        }

    def __repr__(self) -> str:
        return (
            f"IntelGPUStat(device_id={self.device_id}, name={self.name!r}, "
            f"mem_used={self.mem_used_mb}MB, mem_total={self.mem_total_mb}MB)"
        )


class IntelGPUStatCollection:
    """Collects stats for all Intel GPUs via xpu-smi.

    Steps:
      1. ``xpu-smi discovery -j``  → JSON device list (device_id, device_name)
      2. ``xpu-smi dump -d <id> -m 0,1,3,8,18 -n 1``  → CSV: utilization, power (W),
         core temperature, energy consumed (J), memory used (MiB)
      3. ``xpu-smi discovery -d <id>``  → text, parse "Memory Physical Size: X MiB"
    """

    def __init__(self, gpus: list[IntelGPUStat]):
        self.gpus = gpus

    def to_dict(self) -> dict:
        return {"gpus": [gpu.to_dict() for gpu in self.gpus]}

    def __len__(self) -> int:
        return len(self.gpus)

    def __iter__(self):
        return iter(self.gpus)

    def __getitem__(self, index):
        return self.gpus[index]

    def __repr__(self) -> str:
        return f"IntelGPUStatCollection({self.gpus!r})"

    @staticmethod
    def _run(*args: str, timeout: int = 10) -> Optional[str]:
        try:
            result = subprocess.run(
                ["xpu-smi"] + list(args),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if result.returncode != 0 or not result.stdout.strip():
                return None
            return result.stdout
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return None

    @classmethod
    def new_query(cls) -> "IntelGPUStatCollection":
        """
        Query xpu-smi and return an IntelGPUStatCollection.
        Returns an empty collection if xpu-smi is not installed or fails.
        On Windows the GPUs come from the WDDM counters instead.
        """
        if sys.platform == "win32":
            from . import _wddm
            # shortcut: no processes on Intel yet (its schema has none), add them with the Intel Windows test
            return cls([IntelGPUStat(device_id=a["index"], name=a["name"], mem_used_mb=a["mem_used_mb"],
                                     mem_total_mb=a["mem_total_mb"], util_pct=a["util_pct"])
                        for a in _wddm.query(_wddm.INTEL)])
        if shutil.which("xpu-smi") is None:
            return cls([])

        discovery_out = cls._run("discovery", "-j")
        if discovery_out is None:
            return cls([])

        try:
            discovery_data = json.loads(discovery_out)
        except json.JSONDecodeError:
            return cls([])

        device_list = discovery_data.get("device_list", [])
        gpus: list[IntelGPUStat] = []

        for entry in device_list:
            device_id = entry.get("device_id")
            name = entry.get("device_name", "Unknown Intel GPU")
            if device_id is None:
                continue

            m = _parse_dump(cls._run("dump", "-d", str(device_id), "-m", "0,1,3,8,18", "-n", "1"))
            def col(word: str) -> Optional[float]:  # headers are matched by keyword; only metric names are documented
                return next((v for k, v in m.items() if word in k.lower()), None)
            mem_used = col("memory used")
            gpus.append(IntelGPUStat(
                device_id=device_id,
                name=name,
                mem_used_mb=int(mem_used) if mem_used is not None else 0,
                mem_total_mb=_query_mem_total(cls, device_id),
                util_pct=col("utilization"),
                temp_c=col("core temperature"),
                power_w=col("power"),
                energy_j=col("energy"),
            ))

        return cls(gpus)


# Matches: "Memory Physical Size: 32768.00 MiB"
_MEM_TOTAL_TEXT = re.compile(r"Memory Physical Size\s*:\s*([\d.]+)\s*MiB", re.IGNORECASE)


def _parse_dump(out: Optional[str]) -> Dict[str, float]:
    """``{column header: value}`` from the first data row of ``xpu-smi dump``; blank or "N/A" cells are left out."""
    lines = [ln for ln in (out or "").splitlines() if ln.strip()]
    header = next((i for i, ln in enumerate(lines) if ln.startswith("Timestamp")), None)
    if header is None or header + 1 >= len(lines):
        return {}
    out_: Dict[str, float] = {}
    for name, cell in zip(lines[header].split(","), lines[header + 1].split(",")):
        try:
            out_[name.strip()] = float(cell.strip())
        except ValueError:
            pass
    return out_


def _query_mem_total(cls: type[IntelGPUStatCollection], device_id: int) -> int:
    """Return total GPU memory in MiB by parsing xpu-smi discovery text output."""
    out = cls._run("discovery", "-d", str(device_id))
    if out is None:
        return 0
    m = _MEM_TOTAL_TEXT.search(out)
    if m:
        try:
            return int(float(m.group(1)))
        except ValueError:
            pass
    return 0


if __name__ == "__main__":
    collection = IntelGPUStatCollection.new_query()
    print(json.dumps(collection.to_dict(), indent=2))
