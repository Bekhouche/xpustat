"""
remote.py — query other hosts: through their xpustat exporter, or over SSH.

Two agentless-friendly paths:

* :func:`query_hosts` fetches ``/json`` from running ``xpustat
  --serve-prometheus`` exporters (``http://host:9400``).
* :func:`query_ssh` runs ``xpustat --json`` on each host over ``ssh`` and
  needs nothing but xpustat installed there (or a checkout and
  ``--ssh-command``).

Both return a list of :class:`RemoteHost` objects holding the parsed JSON
and an error string when the host did not answer, so one dead node never
hides the others. The CLI's ``--hosts`` and ``--ssh`` render them as the
local table with a host column.
"""

from __future__ import annotations

import http.client
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional


class RemoteHost:
    """One queried host: its label, the device JSON (``to_dict()`` shape) and metadata."""

    def __init__(self, label: str, devices: Optional[Dict[str, list]] = None,
                 hostname: Optional[str] = None, query_time: Optional[str] = None,
                 version: Optional[str] = None, error: Optional[str] = None) -> None:
        self.label = label
        self.devices = devices or {}
        self.hostname = hostname
        self.query_time = query_time
        self.version = version
        self.error = error

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict:
        return {"host": self.label, "hostname": self.hostname, "query_time": self.query_time,
                "xpustat_version": self.version, "error": self.error, "devices": self.devices}

    def __repr__(self) -> str:
        n = sum(len(v) for v in self.devices.values()) if self.devices else 0
        return f"RemoteHost({self.label!r}, devices={n}, error={self.error!r})"


def _from_payload(label: str, payload: Any) -> RemoteHost:
    """Accept both the metadata wrapper (``to_json(metadata=True)``) and the bare ``to_dict()``."""
    if not isinstance(payload, dict):
        return RemoteHost(label, error="response is not a JSON object")
    if "devices" in payload and isinstance(payload["devices"], dict):
        return RemoteHost(label, devices=payload["devices"], hostname=payload.get("hostname"),
                          query_time=payload.get("query_time"), version=payload.get("xpustat_version"))
    return RemoteHost(label, devices=payload)


def _fetch(url: str, timeout: float) -> RemoteHost:
    target = url.rstrip("/")
    if not target.startswith(("http://", "https://")):
        target = "http://" + target
    if not target.endswith("/json"):
        target += "/json"
    try:
        with urllib.request.urlopen(target, timeout=timeout) as r:
            return _from_payload(url, json.loads(r.read().decode("utf-8")))
    except urllib.error.HTTPError as exc:
        return RemoteHost(url, error=f"HTTP {exc.code}")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return RemoteHost(url, error=str(getattr(exc, "reason", exc))[:120])
    except http.client.HTTPException as exc:  # BadStatusLine, IncompleteRead, ...
        return RemoteHost(url, error=f"{type(exc).__name__}: {exc}"[:120])


def query_hosts(urls: List[str], timeout: float = 5.0, workers: int = 16) -> List[RemoteHost]:
    """Fetch the device JSON from each exporter URL concurrently, in the given order."""
    if not urls:
        return []
    with ThreadPoolExecutor(max_workers=min(workers, len(urls))) as pool:
        return list(pool.map(lambda u: _fetch(u, timeout), urls))


#: ``xpustat --json`` with metadata (0.7.0 and later) and a fallback for older
#: remotes. ``~/.local/bin`` (pipx, uv tool) is added to PATH because a
#: non-interactive ssh shell does not read the profile that adds it.
_PATH = 'PATH="$HOME/.local/bin:$PATH" '
DEFAULT_COMMAND = _PATH + "xpustat --json --meta{cpu} || " + _PATH + "xpustat --json{cpu}"
#: Streaming variant: one JSON line per frame over one ssh session.
STREAM_COMMAND = _PATH + "xpustat --json --meta -i {interval}{cpu}"


def default_command(include_cpu: bool = False, stream_interval: Optional[float] = None) -> str:
    cpu = " --cpu" if include_cpu else ""
    if stream_interval:
        return STREAM_COMMAND.format(interval=f"{stream_interval:g}", cpu=cpu)
    return DEFAULT_COMMAND.format(cpu=cpu)


def ssh_argv(host: str, command: str, timeout: float, multiplex: bool = True) -> List[str]:
    """
    ``ssh`` arguments: batch mode, a connect timeout and, on POSIX, connection
    multiplexing so repeated polls of one host reuse one TCP and key exchange
    (``ControlMaster=auto``, persisted 60 s). Keepalives make a silently dead
    connection exit instead of hanging. ``XPUSTAT_SSH_OPTS`` adds options,
    ``XPUSTAT_SSH_NO_MULTIPLEX=1`` turns multiplexing off. ``--`` ends the
    options so a host can never be parsed as one.
    """
    argv = ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={int(max(timeout, 1))}",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
    sock = _control_socket_dir()
    if multiplex and sock and not os.environ.get("XPUSTAT_SSH_NO_MULTIPLEX"):
        argv += ["-o", "ControlMaster=auto", "-o", "ControlPersist=60",
                 "-o", f"ControlPath={os.path.join(sock, 'xpustat-ssh-%C')}"]
    extra = os.environ.get("XPUSTAT_SSH_OPTS")
    if extra:
        argv += shlex.split(extra, posix=os.name != "nt")
    return argv + ["--", host, command]


def _control_socket_dir() -> Optional[str]:
    """
    A short writable directory for ssh control sockets, or ``None`` to skip
    multiplexing. Unix socket paths are limited to about 100 characters and
    the per-user temp directory on macOS alone is longer than that, so ``/tmp``
    is preferred; OpenSSH on Windows has no multiplexing.
    """
    if sys.platform == "win32":
        return None
    for d in ("/tmp", tempfile.gettempdir()):
        if len(d) + len("/xpustat-ssh-") + 40 < 100 and os.path.isdir(d) and os.access(d, os.W_OK):
            return d
    return None


def _ssh(host: str, command: str, timeout: float) -> RemoteHost:
    argv = ssh_argv(host, command, timeout)
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout + 10)
    except subprocess.TimeoutExpired:
        return RemoteHost(host, error="ssh timed out")
    except OSError as exc:
        return RemoteHost(host, error=str(exc))
    if r.returncode != 0:
        err = (r.stderr or r.stdout or "").strip().splitlines()
        return RemoteHost(host, error=(err[-1] if err else f"ssh exit {r.returncode}")[:120])
    text = r.stdout
    start = text.find("{")
    if start < 0:
        return RemoteHost(host, error="no JSON in output")
    try:
        return _from_payload(host, json.loads(text[start:]))
    except ValueError as exc:
        return RemoteHost(host, error=f"bad JSON: {exc}")


def query_ssh(hosts: List[str], command: Optional[str] = None, include_cpu: bool = False,
              timeout: float = 15.0, workers: int = 8) -> List[RemoteHost]:
    """
    Run xpustat on each host over SSH and parse its JSON.

    ``command`` defaults to ``xpustat --json --meta`` with a fallback to
    ``xpustat --json`` for remotes older than 0.7.0 (plus ``--cpu`` when
    *include_cpu*); pass another string for a checkout, e.g.
    ``"cd ~/xpustat && PYTHONPATH=. python3 -m xpustat.cli --json"``.
    """
    if not hosts:
        return []
    cmd = command or default_command(include_cpu)
    with ThreadPoolExecutor(max_workers=min(workers, len(hosts))) as pool:
        return list(pool.map(lambda h: _ssh(h, cmd, timeout), hosts))


def devices_of(host: RemoteHost) -> List[dict]:
    """Flatten a host's device JSON into ``[{"vendor": ..., **device}, ...]``."""
    out: List[dict] = []
    for vendor, devs in (host.devices or {}).items():
        for d in devs or []:
            if isinstance(d, dict):
                out.append({"vendor": vendor, **d})
    return out


def shell_quote(command: str) -> str:
    return " ".join(shlex.quote(p) for p in shlex.split(command))


# ---------------------------------------------------------------------------
# Streaming: one ssh session per host, one JSON line per frame
# ---------------------------------------------------------------------------

class StreamingSSH:
    """
    Keep one ``ssh host 'xpustat --json --meta -i N'`` process and parse each
    line it prints. :attr:`latest` is the newest :class:`RemoteHost`; a host
    whose stream dies is reported with the error and restarted with a
    backoff. A remote that does not know ``--meta`` (before 0.7.0) exits at
    once with a usage error; :attr:`unsupported` is then set so the caller
    can fall back to per-poll queries.
    """

    def __init__(self, host: str, interval: float = 5.0, include_cpu: bool = False,
                 command: Optional[str] = None, timeout: float = 15.0) -> None:
        self.host = host
        self.interval = max(0.5, float(interval))
        self.command = command or default_command(include_cpu, stream_interval=self.interval)
        self.timeout = timeout
        self.latest: Optional[RemoteHost] = None
        self.updated: float = 0.0
        self.unsupported = False
        self.frames = 0
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

    def start(self) -> "StreamingSSH":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name=f"xpustat-stream-{self.host}", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def _set(self, rh: RemoteHost) -> None:
        with self._lock:
            self.latest = rh
            self.updated = time.time()

    def _run(self) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            try:
                self._proc = subprocess.Popen(ssh_argv(self.host, self.command, self.timeout),
                                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
            except OSError as exc:
                self._set(RemoteHost(self.host, error=str(exc)))
                self._stop.wait(backoff)
                continue
            got_frame = False
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                if self._stop.is_set():
                    break
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    self._set(_from_payload(self.host, json.loads(line)))
                    self.frames += 1
                    got_frame = True
                    backoff = 2.0
                except ValueError:
                    continue
            err = ""
            try:
                err = (self._proc.stderr.read() if self._proc.stderr else "") or ""
            except Exception:
                pass
            code = self._proc.wait()
            if self._stop.is_set():
                break
            last = err.strip().splitlines()[-1] if err.strip() else f"ssh exit {code}"
            if not got_frame and ("unrecognized arguments" in err or "--meta" in err or "can't be used together" in err):
                self.unsupported = True
                self._set(RemoteHost(self.host, error="remote xpustat predates streaming (--json -i); polling instead"))
                return
            prev = self.latest
            if prev is not None and prev.ok:
                stale = RemoteHost(self.host, devices=prev.devices, hostname=prev.hostname,
                                   query_time=prev.query_time, version=prev.version, error=last[:120])
                self._set(stale)
            else:
                self._set(RemoteHost(self.host, error=last[:120]))
            self._stop.wait(backoff)
            backoff = min(backoff * 2, 60.0)
