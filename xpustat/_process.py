"""
Shared process info helpers across all vendors.
"""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Any, Dict, Optional, Tuple

import psutil  # type: ignore[import-untyped]

_MIB = 1024 * 1024

# cgroup paths that identify a container or a scheduler job, cgroup v1 and v2.
_DOCKER = re.compile(r"docker[-/]([0-9a-f]{12,64})")
_CONTAINERD = re.compile(r"(?:cri-containerd[-:]|containerd[-/])([0-9a-f]{12,64})")
_PODMAN = re.compile(r"libpod-([0-9a-f]{12,64})")
# "/pod<uid>/" with the cgroupfs driver, "-pod<uid_with_underscores>.slice" with the systemd driver.
_K8S_POD = re.compile(r"kubepods[^\n]*?pod([0-9a-f]{8}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{12})")
_SLURM = re.compile(r"slurm[^/]*/uid_\d+/job_(\d+)")
_SLURM_V2 = re.compile(r"slurmstepd\.scope/job_(\d+)")
_CONTAINER_ID = re.compile(r"[0-9a-f]{64}")

#: Where the kubelet keeps its log links: ``containers/<pod>_<namespace>_<container>-<id>.log``
#: and ``pods/<namespace>_<pod>_<uid>/``. Kubernetes names cannot contain ``_``.
K8S_LOG_ROOT = "/var/log"
# container id or pod uid -> (namespace, pod, container); replaced whole, so backend threads never see it half-built
_K8S: Dict[str, Any] = {"names": {}, "loaded": float("-inf")}

# psutil.Process objects kept between calls: cpu_percent(interval=None) measures
# since the previous call on the same object, so a fresh object always reads 0.
_PROCS: Dict[int, "psutil.Process"] = {}
_PROCS_LOCK = threading.Lock()
_PROCS_MAX = 4096


class ProcessInfo:
    """One running process using accelerator memory."""

    __slots__ = ("pid", "username", "command", "gpu_mem_mb",
                 "sm_pct", "mem_pct", "enc_pct", "dec_pct",
                 "cmdline", "rss_mb", "cpu_pct", "container", "namespace", "pod")

    def __init__(
        self,
        pid: int,
        username: str,
        command: str,
        gpu_mem_mb: Optional[int],
        sm_pct: Optional[int] = None,
        mem_pct: Optional[int] = None,
        enc_pct: Optional[int] = None,
        dec_pct: Optional[int] = None,
        cmdline: Optional[str] = None,
        rss_mb: Optional[int] = None,
        cpu_pct: Optional[float] = None,
        container: Optional[str] = None,
        namespace: Optional[str] = None,
        pod: Optional[str] = None,
    ) -> None:
        self.pid = pid
        self.username = username
        self.command = command
        self.gpu_mem_mb = gpu_mem_mb
        #: Device compute (SM) utilization of this process, percent; NVIDIA.
        self.sm_pct = sm_pct
        #: Device memory-bandwidth utilization of this process, percent; NVIDIA.
        self.mem_pct = mem_pct
        self.enc_pct = enc_pct
        self.dec_pct = dec_pct
        #: Full command line, when readable.
        self.cmdline = cmdline
        #: Host resident memory, MB.
        self.rss_mb = rss_mb
        #: Host CPU usage of the process, percent of one core.
        self.cpu_pct = cpu_pct
        #: ``docker:<12 hex>``, ``containerd:<id>``, ``pod:<uid>``, ``slurm:<jobid>``
        #: or ``None`` when the process runs on the bare host. In a Kubernetes pod
        #: whose names are readable from ``/var/log``, the container's name.
        self.container = container
        #: Kubernetes namespace of the pod, when known.
        self.namespace = namespace
        #: Kubernetes pod name, or the pod UID when the name is not readable.
        self.pod = pod

    def to_dict(self) -> dict:
        return {
            "pid": self.pid,
            "username": self.username,
            "command": self.command,
            "gpu_mem_mb": self.gpu_mem_mb,
            "sm_pct": self.sm_pct,
            "mem_pct": self.mem_pct,
            "enc_pct": self.enc_pct,
            "dec_pct": self.dec_pct,
            "cmdline": self.cmdline,
            "rss_mb": self.rss_mb,
            "cpu_pct": self.cpu_pct,
            "container": self.container,
            "namespace": self.namespace,
            "pod": self.pod,
        }

    def __repr__(self) -> str:
        mem = f"{self.gpu_mem_mb}M" if self.gpu_mem_mb is not None else "?"
        return f"{self.username}:{self.command}/{self.pid}({mem})"


def _local_user(name: str) -> str:
    """``MACHINE\\user`` -> ``user`` for this machine's own accounts (Windows); domain and service accounts keep theirs."""
    domain, sep, user = (name or "").rpartition("\\")
    return user if sep and domain.lower() == (os.environ.get("COMPUTERNAME") or "").lower() else name


def enrich_process(pid: int, fallback_cmd: str) -> Tuple[str, str]:
    """
    Return (username, command) for a PID.
    Falls back to ('?', fallback_cmd) if the process has already exited
    or access is denied.
    """
    try:
        p = psutil.Process(pid)
        username = _local_user(p.username())
        try:
            cmdline = p.cmdline()
            command = os.path.basename(cmdline[0]) if cmdline else fallback_cmd
        except psutil.AccessDenied:
            command = fallback_cmd
        return username, command
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        return "?", fallback_cmd


def _cached_process(pid: int) -> Tuple["psutil.Process", bool]:
    """The kept ``psutil.Process`` for *pid* and whether it is new (no CPU baseline yet)."""
    p = psutil.Process(pid)
    with _PROCS_LOCK:
        old = _PROCS.get(pid)
        try:
            if old is not None and old.create_time() == p.create_time():
                return old, False  # same process; a reused PID has another create time
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            pass
        if len(_PROCS) >= _PROCS_MAX:
            for k in [k for k, q in _PROCS.items() if not q.is_running()]:
                del _PROCS[k]
            if len(_PROCS) >= _PROCS_MAX:
                _PROCS.clear()
        _PROCS[pid] = p
        return p, True


def _prune_processes() -> None:
    with _PROCS_LOCK:
        for k in [k for k, q in _PROCS.items() if not q.is_running()]:
            del _PROCS[k]


def host_details(pid: int) -> Tuple[Optional[str], Optional[int], Optional[float], Optional[str]]:
    """
    Return (cmdline, rss_mb, cpu_pct, container) for a PID, each ``None`` when
    unreadable. Cheap: one ``psutil.Process`` and one ``/proc/<pid>/cgroup`` read.
    ``cpu_pct`` is measured since the previous call for that PID in this
    process (the ``psutil.Process`` is kept between calls), so the first
    reading for a PID is ``None``.
    """
    cmdline = None
    rss_mb = None
    cpu_pct = None
    try:
        p, new = _cached_process(pid)
        with p.oneshot():
            try:
                args = p.cmdline()
                cmdline = " ".join(args) if args else None
            except (psutil.AccessDenied, psutil.ZombieProcess):
                pass
            try:
                rss_mb = int(p.memory_info().rss) // _MIB
            except (psutil.AccessDenied, psutil.ZombieProcess):
                pass
            try:
                pct = p.cpu_percent(interval=None)
                cpu_pct = None if new else round(pct, 1)
            except (psutil.AccessDenied, psutil.ZombieProcess):
                pass
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        _prune_processes()
    return cmdline, rss_mb, cpu_pct, container_of(pid)


def _cgroup_text(pid: int) -> Optional[str]:
    try:
        with open(f"/proc/{pid}/cgroup", "r") as f:
            return f.read()
    except OSError:
        return None


def container_of(pid: int) -> Optional[str]:
    """Identify the container or scheduler job of *pid* from its cgroup (Linux only)."""
    text = _cgroup_text(pid)
    return parse_cgroup(text) if text else None


def parse_k8s(text: str) -> Optional[Tuple[str, Optional[str]]]:
    """(pod uid, container id or None) from a cgroup in a Kubernetes pod, both kept; ``None`` outside one."""
    m = _K8S_POD.search(text)
    if not m:
        return None
    line = text[m.start():].split("\n", 1)[0]
    ids = _CONTAINER_ID.findall(line)
    return m.group(1).replace("_", "-"), (ids[-1] if ids else None)


def _k8s_index(root: str) -> Dict[str, Tuple[str, str, Optional[str]]]:
    names: Dict[str, Tuple[str, str, Optional[str]]] = {}
    for sub in ("pods", "containers"):
        try:
            entries = os.listdir(os.path.join(root, sub))
        except OSError:
            continue
        for e in entries:
            if sub == "pods":
                parts = e.split("_")
                if len(parts) == 3:
                    names[parts[2]] = (parts[0], parts[1], None)
            elif e.endswith(".log"):
                parts = e[:-4].split("_")
                if len(parts) == 3 and len(parts[2]) > 65 and parts[2][-65] == "-":
                    names[parts[2][-64:]] = (parts[1], parts[0], parts[2][:-65])
    return names


def k8s_names(uid: str, cid: Optional[str], root: Optional[str] = None) -> Tuple[Optional[str], str, Optional[str]]:
    """
    (namespace, pod, container) for a pod UID and container ID from the kubelet's
    log links; (None, uid, None) when they are not readable. The listing is
    re-read on a miss, at most every 5 s.
    """
    def look():
        names = _K8S["names"]
        return (names.get(cid) if cid else None) or names.get(uid)
    hit = look()
    if (not hit or (cid and not hit[2])) and time.monotonic() - _K8S["loaded"] >= 5.0:
        _K8S["loaded"] = time.monotonic()
        _K8S["names"] = _k8s_index(root or K8S_LOG_ROOT)
        hit = look()
    return hit or (None, uid, None)


def parse_cgroup(text: str) -> Optional[str]:
    """``parse_cgroup("0::/system.slice/docker-35dc31c3...scope")`` -> ``"docker:35dc31c32251"``."""
    for pattern, kind in ((_DOCKER, "docker"), (_CONTAINERD, "containerd"), (_PODMAN, "podman")):
        m = pattern.search(text)
        if m:
            return f"{kind}:{m.group(1)[:12]}"
    m = _K8S_POD.search(text)
    if m:
        return f"pod:{m.group(1).replace('_', '-')}"
    m = _SLURM.search(text) or _SLURM_V2.search(text)
    if m:
        return f"slurm:{m.group(1)}"
    return None


def enrich_full(pid: int, fallback_cmd: str, **kw) -> ProcessInfo:
    """Build a ProcessInfo with user, command and the host details in one go."""
    username, command = enrich_process(pid, fallback_cmd)
    cmdline, rss_mb, cpu_pct, container = host_details(pid)
    namespace = pod = None
    k8s = parse_k8s(_cgroup_text(pid) or "") if container else None
    if k8s:
        namespace, pod, name = k8s_names(*k8s)
        container = name or container
    return ProcessInfo(pid=pid, username=username, command=command, cmdline=cmdline, rss_mb=rss_mb,
                       cpu_pct=cpu_pct, container=container, namespace=namespace, pod=pod, **kw)
