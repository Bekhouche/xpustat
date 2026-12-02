"""
monitor.py — sample the devices while your code runs.

::

    import xpustat

    with xpustat.monitor(interval=2.0) as mon:
        train()
    print(mon.peak("mem_used_mb"))         # per device, over the run
    mon.frames[-1].nvidia[0].util_pct      # the last sample

    for stats in xpustat.monitor(interval=1.0, count=10):   # as an iterator
        ...

:class:`Monitor` runs :func:`xpustat.query_all` on a daemon thread every
*interval* seconds and keeps the last *keep* collections. :func:`flatten`
turns one collection into a flat ``{"xpustat/nvidia/0/mem_used_mb": ...}``
dict, which is what the framework callbacks in :mod:`xpustat.callbacks`
log at every step.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional

#: Fields logged per device by :func:`flatten`, when the vendor reports them.
FLAT_FIELDS = ("mem_used_mb", "mem_total_mb", "mem_free_mb", "util_pct", "temp_c", "power_w",
               "clock_sm_mhz", "clock_gfx_mhz", "fan_pct", "energy_j", "ecc_uncorrected", "throttled", "healthy")


def flatten(stats: Any, prefix: str = "xpustat", vendors: Optional[List[str]] = None,
            fields: Optional[List[str]] = None) -> Dict[str, float]:
    """
    One flat metrics dict from a collection: ``prefix/vendor/index/field``.
    Booleans become 0/1; missing fields are left out, so the keys are the
    same on every step for a given machine.
    """
    out: Dict[str, float] = {}
    for vendor, devs in stats.to_dict().items():
        if vendors is not None and vendor not in vendors:
            continue
        for d in devs or []:
            if not isinstance(d, dict):
                continue
            from .cli import _index_label_from_dict
            idx = _index_label_from_dict(vendor, d)
            for f in fields or FLAT_FIELDS:
                v = d.get(f)
                if f == "util_pct" and v is None:
                    v = d.get("ai_core_pct")
                if v is None:
                    continue
                if isinstance(v, bool):
                    v = int(v)
                if isinstance(v, (int, float)):
                    out[f"{prefix}/{vendor}/{idx}/{f}"] = v
            procs = d.get("processes") or []
            out[f"{prefix}/{vendor}/{idx}/process_count"] = len(procs)
    return out


class Monitor:
    def __init__(self, interval: float = 2.0, keep: int = 1000, include_cpu: bool = False,
                 vendors: Optional[List[str]] = None, count: Optional[int] = None,
                 query: Optional[Callable[[], Any]] = None, on_frame: Optional[Callable[[Any], None]] = None) -> None:
        self.interval = max(0.05, float(interval))
        self.include_cpu = include_cpu
        self.vendors = vendors
        self.count = count
        self.frames: Deque[Any] = deque(maxlen=max(1, keep))
        self.times: Deque[float] = deque(maxlen=max(1, keep))
        self.on_frame = on_frame
        self.errors = 0
        self._query = query
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._new = threading.Condition(self._lock)
        self._seq = 0    # samples taken so far; len(frames) stops growing once it holds *keep*
        self._taken = 0  # value of _seq at the last frame the iterator yielded

    def query(self) -> Any:
        if self._query is not None:
            return self._query()
        from .xpu import query_all
        return query_all(parallel=True, vendors=self.vendors, include_cpu=self.include_cpu)

    def sample(self) -> Any:
        """Take one sample now, on the calling thread."""
        try:
            stats = self.query()
        except Exception:
            self.errors += 1
            return None
        with self._new:
            self.frames.append(stats)
            self.times.append(time.time())
            self._seq += 1
            self._new.notify_all()
        if self.on_frame is not None:
            try:
                self.on_frame(stats)
            except Exception:
                self.errors += 1
        return stats

    @property
    def latest(self) -> Any:
        with self._lock:
            return self.frames[-1] if self.frames else None

    def start(self) -> "Monitor":
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="xpustat-monitor", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval + 5)
            self._thread = None

    def _run(self) -> None:
        taken = 0
        while not self._stop.is_set():
            self.sample()
            taken += 1
            if self.count is not None and taken >= self.count:
                break
            self._stop.wait(self.interval)

    # context manager and iterator -------------------------------------------------
    def __enter__(self) -> "Monitor":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def __iter__(self) -> Iterator[Any]:
        """Yield each new sample as it is taken; stops after *count* samples or :meth:`stop`."""
        self.start()
        yielded = 0
        while True:
            with self._new:
                while self._taken >= self._seq:
                    if (self.count is not None and yielded >= self.count) or (self._stop.is_set() and self._thread is None):
                        return
                    if not self._new.wait(timeout=self.interval + 1) and self._thread is not None and not self._thread.is_alive():
                        if self._taken >= self._seq:
                            return
                frame = self.frames[-1]
                self._taken = self._seq
            yielded += 1
            yield frame
            if self.count is not None and yielded >= self.count:
                self.stop()
                return

    # summaries ----------------------------------------------------------------------
    def peak(self, field: str = "mem_used_mb") -> Dict[str, float]:
        """Maximum of *field* per device over the kept frames, keyed ``vendor/index``."""
        return self._reduce(field, max)

    def mean(self, field: str = "util_pct") -> Dict[str, float]:
        return self._reduce(field, lambda xs: sum(xs) / len(xs))

    def _reduce(self, field: str, fn) -> Dict[str, float]:
        series: Dict[str, List[float]] = {}
        with self._lock:
            frames = list(self.frames)
        for stats in frames:
            for key, value in flatten(stats, prefix="", fields=[field]).items():
                if key.endswith("/" + field):
                    series.setdefault(key.strip("/").rsplit("/", 1)[0], []).append(value)
        return {k: fn(v) for k, v in series.items() if v}

    def summary(self) -> dict:
        return {"samples": len(self.frames), "interval": self.interval, "errors": self.errors,
                "peak_mem_used_mb": self.peak("mem_used_mb"), "mean_util_pct": self.mean("util_pct"),
                "peak_temp_c": self.peak("temp_c"), "mean_power_w": self.mean("power_w")}


def monitor(interval: float = 2.0, keep: int = 1000, include_cpu: bool = False,
            vendors: Optional[List[str]] = None, count: Optional[int] = None, **kw) -> Monitor:
    """Create a :class:`Monitor`; use it as a context manager or iterate over it."""
    return Monitor(interval=interval, keep=keep, include_cpu=include_cpu, vendors=vendors, count=count, **kw)
