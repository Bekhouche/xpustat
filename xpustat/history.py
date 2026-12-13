"""
history.py — bounded, server-side history of device samples for the web UI.

:class:`History` keeps, per host and device, a ring of ``(time, util,
mem_used, mem_total, temp, power)`` samples covering ``window`` seconds. The
UI seeds its sparklines from ``/history`` so a reload or a second tab shows
the same curves. With ``path`` set, every frame is also appended to a
SQLite file (one row per host and query time holding the device JSON), which
``xpustat --replay FILE.sqlite`` can play back.

Memory bound: one sample per device per refresh, dropped after ``window``
seconds; at a 5 s refresh and a one-hour window that is 720 samples per
device, about 60 KB per device in Python objects.
"""

from __future__ import annotations

import json
import pathlib
import sqlite3
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

Sample = Tuple[float, Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]
_FIELDS = ("t", "util", "mem_used", "mem_total", "temp", "power")

_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(text: str) -> float:
    """``"90"``, ``"15m"``, ``"1h"``, ``"2d"`` → seconds."""
    text = str(text).strip().lower()
    if not text:
        raise ValueError("empty duration")
    unit = 1
    if text[-1] in _UNITS:
        unit = _UNITS[text[-1]]
        text = text[:-1]
    return float(text) * unit


def device_key(vendor: str, d: dict) -> str:
    from .cli import _index_label_from_dict
    return f"{vendor}:{_index_label_from_dict(vendor, d)}"


class History:
    def __init__(self, window: float = 900.0, path: Optional[str] = None) -> None:
        self.window = max(1.0, float(window))
        self.path = path
        self._series: Dict[str, Dict[str, Deque[Sample]]] = {}
        self._lock = threading.Lock()
        self._latest = float("-inf")  # newest sample time recorded, the reference for the window
        self._db: Optional[sqlite3.Connection] = None
        if path:
            self._db = sqlite3.connect(path, check_same_thread=False)
            self._db.execute("CREATE TABLE IF NOT EXISTS frames (t REAL, host TEXT, hostname TEXT, "
                             "query_time TEXT, version TEXT, devices TEXT)")
            self._db.execute("CREATE INDEX IF NOT EXISTS frames_t ON frames (t)")
            self._db.commit()

    def record(self, host: str, devices: Dict[str, list], t: Optional[float] = None,
               hostname: Optional[str] = None, query_time: Optional[str] = None,
               version: Optional[str] = None) -> None:
        """Append one sample per device from a ``to_dict()`` payload."""
        t = time.time() if t is None else t
        cutoff = t - self.window
        with self._lock:
            self._latest = max(self._latest, t)
            per_host = self._series.setdefault(host, {})
            for vendor, devs in (devices or {}).items():
                for d in devs or []:
                    if not isinstance(d, dict):
                        continue
                    key = device_key(vendor, d)
                    util = d.get("util_pct", d.get("ai_core_pct"))
                    ring = per_host.setdefault(key, deque())
                    ring.append((t, _num(util), _num(d.get("mem_used_mb")), _num(d.get("mem_total_mb")),
                                 _num(d.get("temp_c")), _num(d.get("power_w"))))
                    while ring and ring[0][0] < cutoff:
                        ring.popleft()
            if self._db is not None:
                self._db.execute("INSERT INTO frames VALUES (?, ?, ?, ?, ?, ?)",
                                 (t, host, hostname, query_time, version, json.dumps(devices, separators=(",", ":"))))
                self._db.commit()

    def snapshot(self, host: Optional[str] = None, since: Optional[float] = None) -> dict:
        """``{"window": s, "hosts": {host: {device_key: {"t": [...], "util": [...], ...}}}}``."""
        with self._lock:
            cutoff = self._latest - self.window
            hosts = {}
            for h, per in list(self._series.items()):
                # a host or device that stopped reporting keeps its ring; drop what fell out of the window
                for key, ring in list(per.items()):
                    while ring and ring[0][0] < cutoff:
                        ring.popleft()
                    if not ring:
                        del per[key]
                if not per:
                    del self._series[h]
                    continue
                if host is not None and h != host:
                    continue
                out = {}
                for key, ring in per.items():
                    rows = [s for s in ring if since is None or s[0] >= since]
                    out[key] = {f: [r[i] for r in rows] for i, f in enumerate(_FIELDS)}
                hosts[h] = out
        return {"window": self.window, "hosts": hosts}

    def frames(self, limit: Optional[int] = None) -> List[dict]:
        """Rows from the SQLite file, oldest first, as replay frames with a ``host`` key."""
        with self._lock:
            if self._db is None:
                return []
            return _select_frames(self._db, limit)

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None


def _select_frames(db: sqlite3.Connection, limit: Optional[int] = None) -> List[dict]:
    q = "SELECT t, host, hostname, query_time, version, devices FROM frames ORDER BY t"
    if limit:
        q += f" LIMIT {int(limit)}"
    return [{"t": t, "host": h, "hostname": hn, "query_time": qt, "xpustat_version": v, "devices": json.loads(d)}
            for t, h, hn, qt, v, d in db.execute(q)]


def read_sqlite_frames(path: str) -> List[dict]:
    """Frames from a ``--history-file`` for ``--replay``; one frame per query time with every host.

    The file is opened read-only: a replay never creates tables or takes a write lock.
    """
    db = sqlite3.connect(pathlib.Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = _select_frames(db)
    finally:
        db.close()
    # group rows of the same collector refresh (same t) into one frame per host set
    frames: List[dict] = []
    for r in rows:
        if frames and abs(frames[-1]["t"] - r["t"]) < 0.001:
            frames[-1]["hosts"].append(r)
        else:
            frames.append({"t": r["t"], "hosts": [r]})
    return frames


def _num(v: Any) -> Optional[float]:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None
