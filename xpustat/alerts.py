"""
alerts.py — thresholds over device payloads, for ``--check``, the web UI and webhooks.

:func:`evaluate` walks the ``/cluster`` host list (or one machine's
``to_dict()`` through :func:`evaluate_local`) and returns one :class:`Alert`
per condition: a device over the temperature limit, uncorrected ECC errors,
a throttled or unhealthy device, less free memory than required, and a host
that is down or stale. Alerts carry a stable ``key`` so the UI and the
webhook sender can tell a new alert from a continuing one.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional


class Thresholds:
    def __init__(self, max_temp_c: Optional[float] = 85.0, ecc: bool = True, throttled: bool = True,
                 unhealthy: bool = True, min_free_mb: Optional[int] = None, hosts: bool = True) -> None:
        self.max_temp_c = max_temp_c
        self.ecc = ecc
        self.throttled = throttled
        self.unhealthy = unhealthy
        self.min_free_mb = min_free_mb
        self.hosts = hosts

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class Alert:
    __slots__ = ("key", "level", "host", "vendor", "index", "name", "message", "value")

    def __init__(self, key: str, level: str, host: str, message: str, vendor: Optional[str] = None,
                 index: Optional[str] = None, name: Optional[str] = None, value: Any = None) -> None:
        self.key, self.level, self.host, self.message = key, level, host, message
        self.vendor, self.index, self.name, self.value = vendor, index, name, value

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}

    def __repr__(self) -> str:
        return f"Alert({self.level} {self.key}: {self.message})"


def evaluate(hosts: List[dict], thresholds: Optional[Thresholds] = None) -> List[Alert]:
    """Alerts for a ``/cluster`` host list (dicts with ``host``, ``error``, ``stale``, ``devices``)."""
    from .cli import _index_label_from_dict
    th = thresholds or Thresholds()
    out: List[Alert] = []
    for h in hosts:
        label = h.get("hostname") or h.get("host") or "?"
        if h.get("error") and not h.get("stale"):
            if th.hosts:
                out.append(Alert(f"host:{label}:down", "critical", label, f"unreachable: {h['error']}"))
            continue
        if h.get("stale") and th.hosts:
            out.append(Alert(f"host:{label}:stale", "warning", label, f"stale: {h.get('error')}"))
        for vendor, devs in (h.get("devices") or {}).items():
            for d in devs or []:
                if not isinstance(d, dict):
                    continue
                idx = _index_label_from_dict(vendor, d)
                base = f"{label}:{vendor}:{idx}"
                name = d.get("name")
                temp = d.get("temp_c")
                if th.max_temp_c is not None and temp is not None and temp >= th.max_temp_c:
                    out.append(Alert(f"{base}:temp", "critical" if temp >= th.max_temp_c + 10 else "warning", label,
                                     f"{temp:.0f} °C, limit {th.max_temp_c:.0f}", vendor, idx, name, temp))
                ecc = d.get("ecc_uncorrected")
                if th.ecc and ecc:
                    out.append(Alert(f"{base}:ecc", "critical", label, f"{ecc} uncorrected ECC error(s)", vendor, idx, name, ecc))
                if th.throttled and d.get("throttled"):
                    reasons = ", ".join(r for r in (d.get("throttle_reasons") or []) if r != "idle") or "throttled"
                    out.append(Alert(f"{base}:throttled", "warning", label, reasons, vendor, idx, name, True))
                if th.unhealthy and (d.get("healthy") is False or (d.get("health") not in (None, "OK", "ok", "Healthy"))):
                    out.append(Alert(f"{base}:health", "critical", label,
                                     f"health {d.get('health', 'fault')}", vendor, idx, name, d.get("health", False)))
                free = d.get("mem_free_mb")
                if th.min_free_mb and free is not None and vendor != "cpu" and free < th.min_free_mb:
                    out.append(Alert(f"{base}:mem", "warning", label, f"{int(free):,} MB free, minimum {th.min_free_mb:,}",
                                     vendor, idx, name, free))
    return out


def evaluate_local(stats: Any, thresholds: Optional[Thresholds] = None, host: str = "local") -> List[Alert]:
    """Alerts for one ``XPUStatCollection``."""
    return evaluate([{"host": host, "hostname": None, "error": None, "stale": False, "devices": stats.to_dict()}], thresholds)


def format_alerts(alerts: List[Alert]) -> str:
    if not alerts:
        return "ok: no alerts"
    width = max(len(a.host) for a in alerts)
    lines = []
    for a in alerts:
        where = a.host.ljust(width) + (f"  {a.vendor} #{a.index}" if a.vendor else "")
        lines.append(f"{a.level:<8} {where}  {a.message}")
    return "\n".join(lines)


class Notifier:
    """POST new alerts (by key) to a webhook; a key is re-sent after ``cooldown`` seconds."""

    def __init__(self, url: Optional[str], cooldown: float = 1800.0, timeout: float = 5.0,
                 sender=None) -> None:
        self.url = url
        self.cooldown = cooldown
        self.timeout = timeout
        self._seen: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._send = sender or self._post
        self.sent = 0
        self.last_error: Optional[str] = None

    def notify(self, alerts: List[Alert], source: str = "xpustat") -> List[Alert]:
        """Send the alerts not sent within the cooldown; return those sent."""
        now = time.time()
        fresh: List[Alert] = []
        with self._lock:
            for a in alerts:
                last = self._seen.get(a.key)
                if last is None or now - last >= self.cooldown:
                    self._seen[a.key] = now
                    fresh.append(a)
            # forget keys no longer alerting so a repeat after recovery is sent again
            active = {a.key for a in alerts}
            for k in list(self._seen):
                if k not in active:
                    del self._seen[k]
        if fresh and self.url:
            payload = {"source": source, "time": now, "alerts": [a.to_dict() for a in fresh],
                       "text": format_alerts(fresh)}
            try:
                self._send(self.url, payload)
                self.sent += len(fresh)
                self.last_error = None
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
        return fresh

    def _post(self, url: str, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout):
            pass
