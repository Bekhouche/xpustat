"""
prometheus.py — Prometheus text exposition for every detected accelerator.

Two entry points, no third-party dependencies:

* :func:`to_prometheus` renders an :class:`XPUStatCollection` as the
  Prometheus text format (``# HELP`` / ``# TYPE`` / samples).
* :func:`serve` runs a tiny HTTP server that answers ``/metrics`` with a
  fresh query on every scrape, so one process can replace per-vendor
  exporters on a mixed-vendor host.

CLI::

    xpustat --prometheus            # print metrics once and exit
    xpustat --serve-prometheus 9400 # serve http://0.0.0.0:9400/metrics

Metric names follow Prometheus conventions (base units: bytes, celsius,
watts; utilization as ``_percent`` to match dcgm-exporter).
"""

from __future__ import annotations

import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

_MIB = 1024 * 1024


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _escape(value: Any) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _labels(pairs: Dict[str, Any]) -> str:
    return "{" + ",".join(f'{k}="{_escape(v)}"' for k, v in pairs.items() if v is not None) + "}"


def _fmt(value: float) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    return repr(float(value))


def _util(dev: Any) -> Optional[int]:
    for attr in ("util_pct", "ai_core_pct"):
        v = getattr(dev, attr, None)
        if v is not None:
            return int(v)
    return None


def _arch(dev: Any) -> Optional[str]:
    for attr in ("cuda_cc", "gfx_target"):
        v = getattr(dev, attr, None)
        if v:
            return str(v)
    cores = getattr(dev, "gpu_cores", None)
    return f"{cores}-core" if cores else None


_METRICS: List[Tuple[str, str, str]] = [
    # name, type, help
    ("xpustat_device_info",         "gauge", "Static device information; value is always 1."),
    ("xpustat_memory_used_bytes",   "gauge", "Device memory in use."),
    ("xpustat_memory_total_bytes",  "gauge", "Total device memory (system RAM for unified-memory devices)."),
    ("xpustat_memory_free_bytes",   "gauge", "Device memory available."),
    ("xpustat_utilization_percent", "gauge", "Compute utilization (0-100)."),
    ("xpustat_temperature_celsius", "gauge", "Device temperature."),
    ("xpustat_power_watts",         "gauge", "Power draw."),
    ("xpustat_fan_percent",          "gauge", "Fan speed, percent of maximum."),
    ("xpustat_clock_sm_mhz",         "gauge", "SM / graphics clock, MHz."),
    ("xpustat_clock_mem_mhz",        "gauge", "Memory clock, MHz."),
    ("xpustat_encoder_percent",      "gauge", "Video encoder utilization."),
    ("xpustat_decoder_percent",      "gauge", "Video decoder utilization."),
    ("xpustat_ecc_uncorrected_total", "counter", "Uncorrected ECC errors since the driver loaded."),
    ("xpustat_ecc_corrected_total",  "counter", "Corrected ECC errors since the driver loaded."),
    ("xpustat_throttled",            "gauge", "1 when the device is throttled for a reason other than idle."),
    ("xpustat_healthy",              "gauge", "1 when no uncorrected ECC error or hardware slowdown is reported."),
    ("xpustat_pstate",               "gauge", "NVIDIA performance state, 0 (max) to 15 (idle)."),
    ("xpustat_energy_joules_total",  "counter", "Energy consumed since the driver loaded, joules."),
    ("xpustat_process_memory_bytes", "gauge", "Device memory used per process."),
    ("xpustat_process_sm_percent",   "gauge", "Device compute utilization per process."),
    ("xpustat_process_rss_bytes",    "gauge", "Host resident memory per process."),
    ("xpustat_process_count",       "gauge", "Number of processes using the device."),
    ("xpustat_pod_memory_bytes",    "gauge", "Device memory used per Kubernetes pod, summed over its processes."),
    ("xpustat_scrape_devices",      "gauge", "Number of devices seen in this scrape, per vendor."),
]


def _opt(samples: Dict[str, List[str]], name: str, lbl: str, value: Any) -> None:
    """Append a sample when *value* is known and numeric; bools become 0/1, ``"P2"`` becomes 2."""
    if value is None:
        return
    if isinstance(value, str):
        text = value.strip().lstrip("Pp")
        try:
            value = int(text) if text.lstrip("-").isdigit() else float(text)
        except ValueError:
            return  # a plugin's textual state; not a metric
    samples[name].append(f"{name}{lbl} {_fmt(value)}")


def to_prometheus(collection: Any, host: Optional[str] = None, process_metrics: bool = True) -> str:
    """
    Render *collection* (an ``XPUStatCollection``) in Prometheus text format.
    With *host*, every sample carries a ``host`` label (the cluster exporter).
    ``process_metrics=False`` leaves out the per-PID series, whose count grows
    with every process started; the process count and the per-pod sums stay.
    """
    samples: Dict[str, List[str]] = {name: [] for name, _, _ in _METRICS}
    vendor_counts: Dict[str, int] = {}
    _render_into(samples, vendor_counts, [(v, list(collection[v])) for v in collection.to_dict().keys()], host,
                 process_metrics)
    return _finish(samples, vendor_counts, host)


def to_prometheus_hosts(hosts: List[dict], process_metrics: bool = True) -> str:
    """
    Render a ``/cluster`` host list (``to_dict()`` payloads) with a ``host`` label
    on every sample, plus ``xpustat_host_up{host} 0|1`` and ``xpustat_host_stale``.
    Hosts that are down contribute only the ``up`` sample; a stale host has
    ``up`` 0 and ``stale`` 1 and still exports its last good snapshot. The
    ``host`` label is the hostname; when two entries share a hostname, the
    later ones are labelled with their address (``host`` key) instead, so no
    series is emitted twice.
    """
    from ._process import ProcessInfo
    samples: Dict[str, List[str]] = {name: [] for name, _, _ in _METRICS + _HOST_METRICS}
    vendor_counts: Dict[str, int] = {}
    up_lines: List[str] = []
    stale_lines: List[str] = []
    used = set()
    for h in hosts:
        label = h.get("hostname") or h.get("host") or "?"
        if label in used:  # same hostname twice (two addresses of one machine, or a copied image)
            alt = label = str(h.get("host") or label)
            n = 2
            while label in used:
                label, n = f"{alt}#{n}", n + 1
        used.add(label)
        down = bool(h.get("error")) and not h.get("stale")
        up_lines.append(f'xpustat_host_up{{host="{_escape(label)}"}} {0 if h.get("error") else 1}')
        stale_lines.append(f'xpustat_host_stale{{host="{_escape(label)}"}} {1 if h.get("stale") else 0}')
        if down:
            continue
        vendors = []
        for vendor, devs in (h.get("devices") or {}).items():
            objs = []
            for d in devs or []:
                if isinstance(d, dict):
                    objs.append(_DictDevice(vendor, d, ProcessInfo))
            vendors.append((vendor, objs))
        _render_into(samples, vendor_counts, vendors, label, process_metrics)
    samples["xpustat_host_up"] = up_lines
    samples["xpustat_host_stale"] = stale_lines
    return _finish(samples, vendor_counts, None, metrics=_METRICS + _HOST_METRICS)


_HOST_METRICS = [
    ("xpustat_host_up", "gauge", "1 when the host answered the last poll, 0 when it is down or stale."),
    ("xpustat_host_stale", "gauge", "1 when the host's values are its last good snapshot."),
]


class _DictDevice:
    """A ``to_dict()`` device as the attribute object the renderer expects."""

    def __init__(self, vendor: str, d: dict, proc_cls) -> None:
        from .cli import _index_label_from_dict
        from ._device import TORCH_DEVICE_TYPE
        self._d = d
        self.vendor = vendor
        self.index_label = _index_label_from_dict(vendor, d)
        self.name = d.get("name")
        self.mem_used_mb = d.get("mem_used_mb") or 0
        self.mem_total_mb = d.get("mem_total_mb") or 0
        free = d.get("mem_free_mb")
        self.mem_free_mb = free if free is not None else max(self.mem_total_mb - self.mem_used_mb, 0)
        self.util_pct = d.get("util_pct", d.get("ai_core_pct"))
        dtype = TORCH_DEVICE_TYPE.get(vendor)
        self.torch_device = f"{dtype}:{self.index_label}" if dtype and dtype not in ("mps", "cpu") else (dtype or "")
        self.processes = [proc_cls(**{k: p.get(k) for k in proc_cls.__slots__}) for p in d.get("processes") or [] if isinstance(p, dict)]
        self.mig_instances = [_DictDevice(vendor, m, proc_cls) for m in d.get("mig_instances") or [] if isinstance(m, dict)]
        if "parent_index" in d and "gpu_instance_id" in d:  # a MIG instance, labelled as the local exporter does
            gi, ci = d.get("gpu_instance_id"), d.get("compute_instance_id")
            self.index_label = f"{d['parent_index']}/{'?' if gi is None else gi}.{'?' if ci is None else ci}"
            self.name = f"MIG {d['profile']}" if d.get("profile") else "MIG instance"
            self.torch_device = None  # a MIG instance is addressed by UUID, not by index

    def __getattr__(self, name):
        return self._d.get(name)


def _render_into(samples: Dict[str, List[str]], vendor_counts: Dict[str, int], vendors, host: Optional[str],
                 process_metrics: bool = True) -> None:
    for vendor, devices in vendors:
        vendor_counts[vendor] = vendor_counts.get(vendor, 0) + len(devices)
        # MIG instances are exported as devices of their own, labelled parent/gi.ci.
        devices = devices + [m for d in devices for m in (getattr(d, "mig_instances", None) or [])]
        for dev in devices:
            base = {"vendor": vendor, "index": dev.index_label, "name": dev.name}
            uuid = getattr(dev, "uuid", None)
            if uuid:   # stable across reordering and *_VISIBLE_DEVICES, unlike index
                base["uuid"] = uuid
            if host is not None:
                base = {"host": host, **base}
            info = dict(base)
            info["arch"] = _arch(dev)
            info["torch_device"] = dev.torch_device
            samples["xpustat_device_info"].append(f"xpustat_device_info{_labels(info)} 1")

            lbl = _labels(base)
            samples["xpustat_memory_used_bytes"].append(
                f"xpustat_memory_used_bytes{lbl} {int(dev.mem_used_mb) * _MIB}")
            samples["xpustat_memory_total_bytes"].append(
                f"xpustat_memory_total_bytes{lbl} {int(dev.mem_total_mb) * _MIB}")
            samples["xpustat_memory_free_bytes"].append(
                f"xpustat_memory_free_bytes{lbl} {int(dev.mem_free_mb) * _MIB}")

            util = _util(dev)
            if util is not None:
                samples["xpustat_utilization_percent"].append(
                    f"xpustat_utilization_percent{lbl} {util}")
            temp = getattr(dev, "temp_c", None)
            if temp is not None:
                samples["xpustat_temperature_celsius"].append(
                    f"xpustat_temperature_celsius{lbl} {_fmt(temp)}")
            power = getattr(dev, "power_w", None)
            if power is not None:
                samples["xpustat_power_watts"].append(
                    f"xpustat_power_watts{lbl} {_fmt(power)}")

            _opt(samples, "xpustat_fan_percent", lbl, getattr(dev, "fan_pct", None))
            _opt(samples, "xpustat_clock_sm_mhz", lbl, getattr(dev, "clock_sm_mhz", None) if getattr(dev, "clock_sm_mhz", None) is not None else getattr(dev, "clock_gfx_mhz", None))
            _opt(samples, "xpustat_clock_mem_mhz", lbl, getattr(dev, "clock_mem_mhz", None))
            _opt(samples, "xpustat_encoder_percent", lbl, getattr(dev, "enc_pct", None))
            _opt(samples, "xpustat_decoder_percent", lbl, getattr(dev, "dec_pct", None))
            _opt(samples, "xpustat_ecc_uncorrected_total", lbl, getattr(dev, "ecc_uncorrected", None))
            _opt(samples, "xpustat_ecc_corrected_total", lbl, getattr(dev, "ecc_corrected", None))
            _opt(samples, "xpustat_throttled", lbl, getattr(dev, "throttled", None))
            _opt(samples, "xpustat_healthy", lbl, getattr(dev, "healthy", None))
            _opt(samples, "xpustat_pstate", lbl, getattr(dev, "pstate", None))
            _opt(samples, "xpustat_energy_joules_total", lbl, getattr(dev, "energy_j", None))

            procs = getattr(dev, "processes", []) or []
            samples["xpustat_process_count"].append(
                f"xpustat_process_count{lbl} {len(procs)}")
            pods: Dict[Tuple[Optional[str], str], int] = {}
            for p in procs:
                pod = getattr(p, "pod", None)
                if pod and p.gpu_mem_mb is not None:
                    key = (getattr(p, "namespace", None), pod)
                    pods[key] = pods.get(key, 0) + int(p.gpu_mem_mb)
            for (ns, pod), mb in pods.items():
                samples["xpustat_pod_memory_bytes"].append(
                    f"xpustat_pod_memory_bytes{_labels({**base, 'namespace': ns, 'pod': pod})} {mb * _MIB}")
            for p in procs if process_metrics else ():
                plbl = _labels({**base, "pid": p.pid, "user": p.username, "command": p.command,
                                "container": getattr(p, "container", None),
                                "namespace": getattr(p, "namespace", None), "pod": getattr(p, "pod", None)})
                if p.gpu_mem_mb is not None:
                    samples["xpustat_process_memory_bytes"].append(
                        f"xpustat_process_memory_bytes{plbl} {int(p.gpu_mem_mb) * _MIB}")
                _opt(samples, "xpustat_process_sm_percent", plbl, getattr(p, "sm_pct", None))
                rss = getattr(p, "rss_mb", None)
                if rss is not None:
                    samples["xpustat_process_rss_bytes"].append(
                        f"xpustat_process_rss_bytes{plbl} {int(rss) * _MIB}")



def _finish(samples: Dict[str, List[str]], vendor_counts: Dict[str, int], host: Optional[str],
            metrics=None) -> str:
    for vendor, count in vendor_counts.items():
        lbl = f'vendor="{_escape(vendor)}"' if host is None else f'host="{_escape(host)}",vendor="{_escape(vendor)}"'
        samples["xpustat_scrape_devices"].append(f"xpustat_scrape_devices{{{lbl}}} {count}")

    out: List[str] = []
    for name, mtype, help_text in (metrics or _METRICS):
        lines = samples[name]
        if not lines:
            continue
        out.append(f"# HELP {name} {help_text}")
        out.append(f"# TYPE {name} {mtype}")
        out.extend(lines)
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------

class _Handler(BaseHTTPRequestHandler):
    query = None  # set by serve()
    process_metrics = True

    def do_GET(self) -> None:  # noqa: N802  (http.server API)
        path = self.path.split("?", 1)[0]
        if path not in ("/metrics", "/", "/json"):
            self.send_response(404)
            self.end_headers()
            return
        ctype = "text/plain; version=0.0.4; charset=utf-8"
        try:
            stats = type(self).query()
            if path == "/json":
                body = stats.to_json(metadata=True).encode("utf-8")
                ctype = "application/json; charset=utf-8"
            else:
                body = to_prometheus(stats, process_metrics=type(self).process_metrics).encode("utf-8")
            status = 200
        except Exception as exc:  # never take the exporter down on a vendor hiccup
            body = f"# xpustat error: {exc}\n".encode("utf-8")
            status = 500
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet by default
        return


class _ThreadingHTTPServerV6(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def _server_class(host: str):
    """An IPv6 server for ``::`` and other IPv6 addresses, IPv4 otherwise."""
    return _ThreadingHTTPServerV6 if ":" in host else ThreadingHTTPServer


def serve(port: int = 9400, host: str = "0.0.0.0", query=None, max_age: float = 0.0,
          include_cpu: bool = False, process_metrics: bool = True) -> None:
    """
    Serve ``/metrics`` (Prometheus text) and ``/json`` (``to_json(metadata=True)``,
    read by ``xpustat --hosts``) forever. Each request triggers a fresh ``query_all()``.

    Args:
        port:  TCP port (default 9400, the dcgm-exporter convention).
        host:  bind address.
        query: callable returning an ``XPUStatCollection``; defaults to
               :func:`xpustat.query_all`.
        max_age: with the default query, serve a result up to this many
               seconds old instead of re-querying on every scrape.
        include_cpu: with the default query, also export the host CPU.
        process_metrics: False leaves out the per-PID series.
    """
    if query is None:
        from .xpu import query_all
        query = lambda: query_all(max_age=max_age if max_age > 0 else None, include_cpu=include_cpu)

    handler = type("XPUStatHandler", (_Handler,), {"query": staticmethod(query), "process_metrics": process_metrics})
    server = _server_class(host)((host, port), handler)
    sys.stderr.write(f"xpustat: serving Prometheus metrics on http://{f'[{host}]' if ':' in host else host}:{port}/metrics\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
