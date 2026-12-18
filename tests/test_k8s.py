"""Kubernetes pod attribution: cgroup parsing, names from the kubelet's log links, Prometheus labels."""
import collections

from xpustat import _process
from xpustat._process import ProcessInfo, parse_cgroup, parse_k8s, k8s_names
from xpustat.nvidia import NvidiaGPUStat
from xpustat.prometheus import _render_into

UID = "0f3c1a2b-1111-2222-3333-444455556666"
CID = "3f" * 32
SYSTEMD = ("0::/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod0f3c1a2b_1111_2222_3333_444455556666"
           f".slice/cri-containerd-{CID}.scope")
CGROUPFS = f"12:memory:/kubepods/burstable/pod{UID}/{CID}\n11:cpu:/kubepods/burstable/pod{UID}/{CID}"
CRIO = f"0::/kubepods.slice/kubepods-pod0f3c1a2b_1111_2222_3333_444455556666.slice/crio-{CID}.scope"


def test_parse_k8s_keeps_pod_uid_and_container_id_for_every_driver():
    for text in (SYSTEMD, CGROUPFS, CRIO):
        assert parse_k8s(text) == (UID, CID)
    assert parse_cgroup(CRIO) == f"pod:{UID}"            # systemd uid underscores normalised
    assert parse_k8s("0::/system.slice/docker-" + CID + ".scope") is None
    assert parse_k8s(f"0::/kubepods/besteffort/pod{UID}/") == (UID, None)


def _logs(tmp_path):
    (tmp_path / "containers").mkdir()
    (tmp_path / "pods" / f"ml_trainer-7d9f_{UID}" / "worker").mkdir(parents=True)
    (tmp_path / "containers" / f"trainer-7d9f_ml_worker-{CID}.log").write_text("")
    (tmp_path / "containers" / "junk.log").write_text("")
    return str(tmp_path)


def test_k8s_names_from_log_links(tmp_path, monkeypatch):
    monkeypatch.setattr(_process, "_K8S", {"names": {}, "loaded": float("-inf")})
    root = _logs(tmp_path)
    assert k8s_names(UID, CID, root) == ("ml", "trainer-7d9f", "worker")
    assert k8s_names(UID, "ab" * 32, root) == ("ml", "trainer-7d9f", None)   # container unknown, pod known
    other = "11111111-2222-3333-4444-555555555555"
    assert k8s_names(other, None, root) == (None, other, None)               # not readable: the uid stays


def test_k8s_names_rereads_at_most_every_5_s(tmp_path, monkeypatch):
    monkeypatch.setattr(_process, "_K8S", {"names": {}, "loaded": float("-inf")})
    calls = []
    monkeypatch.setattr(_process, "_k8s_index", lambda root: calls.append(root) or {})
    for _ in range(3):
        k8s_names(UID, CID, "/nowhere")
    assert len(calls) == 1


def test_enrich_full_names_the_pod(tmp_path, monkeypatch):
    monkeypatch.setattr(_process, "_K8S", {"names": {}, "loaded": float("-inf")})
    monkeypatch.setattr(_process, "K8S_LOG_ROOT", _logs(tmp_path))
    monkeypatch.setattr(_process, "enrich_process", lambda pid, cmd: ("root", "python"))
    monkeypatch.setattr(_process, "host_details", lambda pid: (None, None, None, parse_cgroup(SYSTEMD)))
    monkeypatch.setattr(_process, "_cgroup_text", lambda pid: SYSTEMD)
    p = _process.enrich_full(7, "", gpu_mem_mb=100)
    assert (p.namespace, p.pod, p.container) == ("ml", "trainer-7d9f", "worker")
    assert p.to_dict()["namespace"] == "ml"


def _render(procs, process_metrics=True):
    g = NvidiaGPUStat(gpu_index=0, uuid="GPU-1", name="L4", mem_used_mb=1, mem_total_mb=2, processes=procs)
    samples = collections.defaultdict(list)
    _render_into(samples, {}, [("nvidia", [g])], None, process_metrics)
    return samples


def test_prometheus_pod_labels_and_per_pod_memory():
    procs = [ProcessInfo(1, "root", "python", 100, container="worker", namespace="ml", pod="trainer"),
             ProcessInfo(2, "root", "python", 50, container="worker", namespace="ml", pod="trainer"),
             ProcessInfo(3, "bob", "bash", 10)]
    s = _render(procs)
    assert s["xpustat_pod_memory_bytes"] == [
        f'xpustat_pod_memory_bytes{{vendor="nvidia",index="0",name="L4",uuid="GPU-1",namespace="ml",pod="trainer"}} {150 * 2**20}']
    assert any('pid="1"' in l and 'container="worker",namespace="ml",pod="trainer"' in l for l in s["xpustat_process_memory_bytes"])
    quiet = _render(procs, process_metrics=False)
    assert not quiet["xpustat_process_memory_bytes"] and quiet["xpustat_pod_memory_bytes"]
    assert quiet["xpustat_process_count"][0].endswith(" 3")
