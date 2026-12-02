"""
capture.py — save the raw output of every vendor tool, for hardware reports and tests.

``xpustat --capture [DIR]`` runs the ``--doctor`` checks while recording each
command a backend runs (arguments, exit code, stdout, stderr, time). Where a
native binding answered (``pynvml``, ``amdsmi``) it also runs the CLI fallback,
so the ``nvidia-smi`` / ``amd-smi`` text is in the capture too. Next to the raw
output it writes the parsed result, the doctor report and the platform, and
zips the folder so it can be attached to a hardware-report issue.

The hostname and the login name are replaced with ``<host>`` and ``<user>`` in
every file. In the parsed JSON, process owners become ``user1``, ``user2``, …
and each process keeps only its command name (full command lines can hold
paths and tokens). Raw tool output can still name other processes: read the
files before posting them.
"""

from __future__ import annotations

import datetime
import getpass
import json
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time
import zipfile
from typing import Any, Dict, List, Optional

#: Backends whose native binding skips the CLI; the value is the CLI fallback.
_CLI_FALLBACKS = {"nvidia": "_query_subprocess", "amd": "_query_subprocess"}


class _Recorder:
    """Wrap ``subprocess.run`` and record every call made while active."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.context = ""
        self._lock = threading.Lock()
        self._orig = subprocess.run

    def _run(self, args, *a, **kw):
        t0 = time.perf_counter()
        entry: Dict[str, Any] = {"context": self.context,
                                 "args": [str(x) for x in args] if isinstance(args, (list, tuple)) else str(args)}
        try:
            r = self._orig(args, *a, **kw)
        except BaseException as exc:
            entry.update(returncode=None, stdout="", stderr="", error=f"{type(exc).__name__}: {exc}")
            raise
        else:
            out, err = r.stdout, r.stderr
            entry.update(returncode=r.returncode,
                         stdout=out.decode("utf-8", "replace") if isinstance(out, bytes) else (out or ""),
                         stderr=err.decode("utf-8", "replace") if isinstance(err, bytes) else (err or ""))
            return r
        finally:
            entry["ms"] = round((time.perf_counter() - t0) * 1000, 1)
            with self._lock:
                self.calls.append(entry)

    def __enter__(self) -> "_Recorder":
        subprocess.run = self._run
        return self

    def __exit__(self, *exc) -> None:
        subprocess.run = self._orig


class _Redactor:
    """Replace the hostname and login name; map process owners to user1, user2, …"""

    def __init__(self) -> None:
        names = {socket.gethostname(), socket.gethostname().split(".")[0], platform.node()}
        self._host = sorted((n for n in names if n and len(n) > 2), key=len, reverse=True)
        try:
            login = getpass.getuser()
        except Exception:
            login = os.environ.get("USER") or os.environ.get("USERNAME") or ""
        self._login = login if len(login) > 2 else ""
        self._users: Dict[str, str] = {}

    def text(self, s: str) -> str:
        for h in self._host:
            s = re.sub(re.escape(h), "<host>", s, flags=re.IGNORECASE)
        if self._login:
            s = re.sub(r"(?<![\w-])" + re.escape(self._login) + r"(?![\w-])", "<user>", s, flags=re.IGNORECASE)
        return s

    def user(self, name: Optional[str]) -> Optional[str]:
        if not name:
            return name
        if name not in self._users:
            self._users[name] = f"user{len(self._users) + 1}"
        return self._users[name]

    def payload(self, obj):
        """Redact a parsed ``to_dict()`` payload in place and return it."""
        if isinstance(obj, dict):
            for k, v in list(obj.items()):
                if k == "processes" and isinstance(v, list):
                    for p in v:
                        if isinstance(p, dict):
                            p["username"] = self.user(p.get("username"))
                            if p.get("cmdline"):
                                p["cmdline"] = p.get("command")
                            if p.get("container"):
                                p["container"] = "<container>"
                else:
                    obj[k] = self.payload(v)
            return obj
        if isinstance(obj, list):
            return [self.payload(v) for v in obj]
        return self.text(obj) if isinstance(obj, str) else obj


def _platform_info() -> Dict[str, Any]:
    from . import __version__
    info: Dict[str, Any] = {
        "xpustat": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    try:
        import psutil
        info["psutil"] = psutil.__version__
    except ImportError:
        pass
    for path in ("/etc/os-release", "/proc/driver/nvidia/version", "/etc/nv_tegra_release"):
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                info[path] = f.read().strip()[:2000]
        except OSError:
            pass
    return info


def _safe_name(args) -> str:
    first = args[0] if isinstance(args, list) and args else str(args)
    return re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.basename(str(first)))[:40] or "cmd"


def capture(directory: Optional[str] = None, include_cpu: bool = True, zip_output: bool = True) -> str:
    """Run every backend, save raw tool output plus parsed results, return the folder path.

    Writes ``commands/NN-<tool>.txt`` (one per command run), ``manifest.json``
    (the command list with exit codes and times), ``parsed.json``,
    ``doctor.txt`` and ``platform.json``; with *zip_output* also ``<dir>.zip``.
    """
    from . import xpu
    from .doctor import diagnose, format_report

    if directory is None:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        directory = f"xpustat-capture-{stamp}"
    os.makedirs(os.path.join(directory, "commands"), exist_ok=True)
    red = _Redactor()

    rec = _Recorder()
    with rec:
        rec.context = "doctor"
        results = diagnose(include_cpu=include_cpu)
        for r in results:
            method = _CLI_FALLBACKS.get(r["backend"])
            if method and r.get("backend_path") not in (None, "none", "subprocess"):
                cls = dict(xpu._BACKENDS).get(r["backend"])
                if cls is not None and hasattr(cls, method):
                    rec.context = f"{r['backend']} CLI fallback"
                    try:
                        getattr(cls, method)()
                    except Exception as exc:  # the capture must not stop on one backend
                        r.setdefault("notes", []).append(f"CLI fallback raised {type(exc).__name__}: {exc}")
    stats = xpu.query_all(parallel=False, include_cpu=include_cpu)

    manifest = []
    for i, c in enumerate(rec.calls, 1):
        fname = f"{i:02d}-{_safe_name(c['args'])}.txt"
        cmd = " ".join(c["args"]) if isinstance(c["args"], list) else c["args"]
        body = [f"$ {cmd}", f"# context: {c['context']}", f"# exit: {c['returncode']}  time: {c['ms']} ms"]
        if c.get("error"):
            body.append(f"# error: {c['error']}")
        body += ["", "## stdout", c["stdout"], "", "## stderr", c["stderr"]]
        with open(os.path.join(directory, "commands", fname), "w", encoding="utf-8", newline="\n") as f:
            f.write(red.text("\n".join(body)))
        manifest.append({"file": f"commands/{fname}", "command": red.text(cmd), "context": c["context"],
                         "returncode": c["returncode"], "ms": c["ms"], "error": c.get("error")})

    def dump(name: str, data) -> None:
        with open(os.path.join(directory, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(data if isinstance(data, str) else json.dumps(data, indent=2))
            f.write("\n")

    dump("manifest.json", manifest)
    dump("parsed.json", red.payload(json.loads(stats.to_json(metadata=True))))
    dump("doctor.txt", red.text(format_report(results)))
    dump("platform.json", red.payload(_platform_info()))

    if zip_output:
        path = directory.rstrip("/\\") + ".zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for root, _, files in os.walk(directory):
                for fn in sorted(files):
                    full = os.path.join(root, fn)
                    z.write(full, os.path.relpath(full, os.path.dirname(os.path.abspath(directory))))
    return directory
