"""Regression tests for the monitor, process, alerts, device, schema, exporter, history and callback fixes."""
import inspect
import os
import socket
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import xpustat  # noqa: E402
from xpustat import _monitor as mon, _process as proc, alerts as al, callbacks as cb, history as hist  # noqa: E402
from xpustat import schema as sch, xpu, prometheus as prom  # noqa: E402
from xpustat._device import framework_index, pick_device, pick_remote  # noqa: E402
from xpustat.nvidia import NvidiaGPUStat, NvidiaGPUStatCollection, MIGInstanceStat  # noqa: E402
from xpustat.cpu import CPUStat, CPUStatCollection  # noqa: E402
from test_ui import _collection  # noqa: E402


# -- 1. Monitor iterator once the frame ring is full ---------------------------------

def test_monitor_iterator_keeps_going_once_keep_is_reached():
    m = mon.Monitor(interval=0.05, keep=2, count=6, query=lambda: object())
    got = []
    t = threading.Thread(target=lambda: got.extend(m), daemon=True)
    t.start()
    t.join(timeout=10)
    m.stop()
    assert not t.is_alive() and len(got) == 6 and len(m.frames) == 2


# -- 2. host_details keeps psutil.Process objects so cpu_pct is measured ------------

def test_host_details_measures_cpu_between_calls():
    proc._PROCS.clear()
    pid = os.getpid()
    assert proc.host_details(pid)[2] is None          # first reading: no baseline yet
    end = time.time() + 0.3
    while time.time() < end:
        pass
    cpu = proc.host_details(pid)[2]
    assert isinstance(cpu, float) and cpu > 0
    assert proc.host_details(4194303) == (None, None, None, None)


class _Stub:
    def __init__(self, ctime=0.0, running=False):
        self.ctime, self.running = ctime, running

    def create_time(self):
        return self.ctime

    def is_running(self):
        return self.running


def test_host_details_guards_pid_reuse_and_bounds_the_cache(monkeypatch):
    proc._PROCS.clear()
    pid = os.getpid()
    proc._PROCS[pid] = _Stub(ctime=1.0)               # another process that once had this PID
    assert proc.host_details(pid)[2] is None and not isinstance(proc._PROCS[pid], _Stub)
    monkeypatch.setattr(proc, "_PROCS_MAX", 3)
    proc._PROCS.clear()
    for k in (10 ** 7, 10 ** 7 + 1, 10 ** 7 + 2):
        proc._PROCS[k] = _Stub()                      # dead entries
    proc.host_details(pid)
    assert list(proc._PROCS) == [pid]


# -- 3. Slurm cgroup v2 ---------------------------------------------------------------

def test_parse_cgroup_slurm_v2():
    assert proc.parse_cgroup("0::/system.slice/slurmstepd.scope/job_1234/step_0/user/task_0\n") == "slurm:1234"
    assert proc.parse_cgroup("4:cpu:/slurm/uid_1000/job_77/step_0\n") == "slurm:77"


# -- 4, 14, 15. cluster exporter ------------------------------------------------------

GPU = {"gpu_index": 0, "name": "L4", "mem_used_mb": 1, "mem_total_mb": 2, "mem_free_mb": 1, "util_pct": 5,
       "mig_instances": [{"parent_index": 0, "uuid": "MIG-1", "gpu_instance_id": 3, "compute_instance_id": 0,
                          "profile": "1g.10gb", "mem_used_mb": 100, "mem_total_mb": 10240, "mem_free_mb": 10140,
                          "processes": []}]}


def _series(text):
    return [line.rsplit(" ", 1)[0] for line in text.splitlines() if line and not line.startswith("#")]


def test_cluster_exporter_up_stale_mig_and_duplicate_hostnames():
    hosts = [{"host": "10.0.0.1", "hostname": "node", "error": None, "stale": False, "devices": {"nvidia": [GPU]}},
             {"host": "10.0.0.2", "hostname": "node", "error": None, "stale": False, "devices": {"nvidia": [GPU]}},
             {"host": "s", "hostname": "old", "error": "timeout", "stale": True, "devices": {"nvidia": [GPU]}},
             {"host": "d", "hostname": None, "error": "refused", "stale": False, "devices": {}}]
    text = prom.to_prometheus_hosts(hosts)
    lines = text.splitlines()
    assert 'xpustat_host_up{host="node"} 1' in lines and 'xpustat_host_up{host="10.0.0.2"} 1' in lines
    assert 'xpustat_host_up{host="old"} 0' in lines and 'xpustat_host_stale{host="old"} 1' in lines
    assert 'xpustat_host_up{host="d"} 0' in lines
    assert 'xpustat_memory_used_bytes{host="old",vendor="nvidia",index="0",name="L4"} 1048576' in lines  # stale snapshot kept
    assert 'xpustat_memory_total_bytes{host="node",vendor="nvidia",index="0/3.0",name="MIG 1g.10gb",uuid="MIG-1"} 10737418240' in lines
    info = [line for line in lines if line.startswith("xpustat_device_info") and 'index="0/3.0"' in line]
    assert info and all('uuid="MIG-1"' in line and "torch_device" not in line for line in info)
    series = _series(text)
    assert len(series) == len(set(series))


def test_cluster_exporter_mig_labels_match_local_exporter():
    col = _collection()
    col.nvidia[0].mig_instances = [MIGInstanceStat(parent_index=0, uuid="MIG-1", mem_used_mb=100, mem_total_mb=10240,
                                                   gpu_instance_id=3, compute_instance_id=0, profile="1g.10gb")]
    local = [s for s in _series(prom.to_prometheus(col)) if "MIG" in s or "0/3.0" in s]
    cluster = _series(prom.to_prometheus_hosts([{"host": "h", "hostname": None, "error": None, "stale": False,
                                                 "devices": col.to_dict()}]))
    assert local and all(s.replace("{", '{host="h",', 1) in cluster for s in local)


# -- 16. IPv6 bind ----------------------------------------------------------------------

def test_serve_picks_an_ipv6_server_for_ipv6_hosts():
    assert prom._server_class("::").address_family == socket.AF_INET6
    assert prom._server_class("0.0.0.0").address_family == socket.AF_INET
    if not socket.has_ipv6:
        pytest.skip("no IPv6")
    try:
        server = prom._server_class("::1")(("::1", 0), prom._Handler)
    except OSError:
        pytest.skip("IPv6 loopback unavailable")
    server.server_close()


# -- 5, 6. webhook notifier -------------------------------------------------------------

def test_notifier_retries_after_a_failed_post():
    calls = {"fail": True, "sent": []}

    def sender(url, payload):
        if calls["fail"]:
            raise OSError("down")
        calls["sent"].append(payload)

    n = al.Notifier("http://hook", cooldown=100, sender=sender)
    a = al.Alert("k", "warning", "h", "hot")
    assert n.notify([a]) == [] and "OSError" in n.last_error and n.sent == 0
    calls["fail"] = False
    assert n.notify([a]) == [a] and n.sent == 1 and n.last_error is None
    assert n.notify([a]) == []


def test_notifier_cooldown_survives_flapping_and_escalation_is_sent():
    sent = []
    n = al.Notifier("http://hook", cooldown=100, sender=lambda u, p: sent.append(p))
    warn, crit = al.Alert("k", "warning", "h", "hot"), al.Alert("k", "critical", "h", "very hot")
    assert n.notify([warn]) == [warn]
    assert n.notify([]) == [] and n.notify([warn]) == []      # flapped back within the cooldown
    assert n.notify([crit]) == [crit]                          # level rose: sent at once
    assert n.notify([crit]) == [] and n.notify([warn]) == []
    assert len(sent) == 2
    assert n.notify([]) == [] and "k" in n._seen               # cleared, not yet for the grace period
    n._cleared["k"] -= n.grace                                 # clear for the whole grace period
    assert n.notify([]) == [] and "k" not in n._seen and n.notify([warn]) == [warn]


# -- 7. pick_remote index fields ------------------------------------------------------

def test_pick_remote_uses_the_primary_index_and_neuron_cores():
    hosts = [{"host": "h", "hostname": "h", "error": None, "stale": False, "devices": {
        "huawei": [{"npu_id": 3, "chip_id": 1, "name": "910B", "mem_used_mb": 0, "mem_total_mb": 300}],
        "cambricon": [{"card_id": 2, "chip_id": 0, "name": "MLU", "mem_used_mb": 0, "mem_total_mb": 200}],
        "neuron": [{"neuron_device": 1, "neuroncore_ids": [4, 5, 6, 7], "name": "Trn", "mem_used_mb": 0, "mem_total_mb": 100}],
    }}]
    rows = {r["vendor"]: r for r in pick_remote(hosts, n=10)}
    assert rows["huawei"]["index"] == "3:1" and rows["huawei"]["torch_device"] == "npu:3"
    assert rows["huawei"]["env"] == {"ASCEND_RT_VISIBLE_DEVICES": "3"}
    assert rows["cambricon"]["torch_device"] == "mlu:2" and rows["cambricon"]["env"] == {"MLU_VISIBLE_DEVICES": "2"}
    assert rows["neuron"]["env"] == {"NEURON_RT_VISIBLE_CORES": "4,5,6,7"}


# -- 8. UUIDs in CUDA_VISIBLE_DEVICES without siblings ----------------------------------

def _gpu(i, uuid):
    return NvidiaGPUStat(gpu_index=i, uuid=uuid, name="L4", mem_used_mb=0, mem_total_mb=100)


def test_torch_device_resolves_uuid_entries(monkeypatch):
    a, b = _gpu(0, "GPU-a"), _gpu(1, "GPU-b")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-b,GPU-a")
    assert b.torch_device == "cuda:0" and a.torch_device == "cuda:1" and a.framework_index == 1
    assert framework_index(a, siblings=[a, b]) == 1
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-b")
    assert a.torch_device is None and b.torch_device == "cuda:0"


# -- 9. pick_device never prefers host RAM over an accelerator --------------------------

def test_pick_device_ranks_the_cpu_last():
    cpu = CPUStat(cpu_index=0, name="cpu", mem_used_mb=0, mem_total_mb=10 ** 6)
    col = _collection()
    col.cpu = CPUStatCollection([cpu])
    assert [d.vendor for d in pick_device(n=2, stats=col, env={})] == ["nvidia"]
    assert pick_device(stats=col, vendor="cpu", env={})[0] is cpu
    col.nvidia = NvidiaGPUStatCollection([])
    assert pick_device(stats=col, env={})[0] is cpu        # no accelerator: the CPU is the fallback


# -- 10. schema covers what every backend emits -----------------------------------------

def _dummy(cls, **over):
    kw = {}
    for name, p in inspect.signature(cls.__init__).parameters.items():
        if name == "self" or p.default is not inspect.Parameter.empty or name in over:
            continue
        ann = str(p.annotation)                       # a string under "from __future__ import annotations"
        kw[name] = True if "bool" in ann else 1 if "int" in ann else 1.5 if "float" in ann else "x"
    return cls(**kw, **over)


def test_schema_validates_every_backend():
    import test_vendors as tv
    devices = {}
    for key, col in list(xpu._BACKENDS) + [("cpu", CPUStatCollection)]:
        mod = sys.modules[col.__module__]
        stat_cls = [v for n, v in vars(mod).items() if n.endswith("Stat") and isinstance(v, type) and not n.startswith("MIG")]
        devices[key] = [_dummy(stat_cls[0]).to_dict()]
    parsed = {"neuron": tv._parse_neuron_ls(tv._NEURON_LS), "tpu": tv._parse_tables(tv._TPU_LOAD),
              "tenstorrent": tv._parse_snapshot(tv._TT_SNAP), "jetson": [tv._parse_tegrastats(tv._TEGRA_ORIN, "Orin")],
              "rebellions": tv._parse_rbln_stat(tv._RBLN),
              "furiosa": tv._parse_furiosa(tv._FURIOSA_INFO, tv._FURIOSA_STATUS, tv._FURIOSA_PS),
              "apple": tv._parse_ioreg(tv._IOREG_APPLE_SILICON, system_memory_bytes=34359738368)}
    for key, objs in parsed.items():
        assert objs, key
        devices[key] += [o.to_dict() for o in objs]
    assert any(d["pe_util_pct"] for d in devices["furiosa"])
    gpu = _collection().nvidia[0]
    gpu.mig_instances = [MIGInstanceStat(parent_index=0, uuid="MIG-1", mem_used_mb=1, mem_total_mb=2)]
    devices["nvidia"].append(gpu.to_dict())
    devices["cpu"] += [CPUStat(cpu_index=0, name="c", mem_used_mb=1, mem_total_mb=2, per_core_pct=None).to_dict(),
                       CPUStat(cpu_index=0, name="c", mem_used_mb=1, mem_total_mb=2, per_core_pct=[1, 2]).to_dict(),
                       xpustat.query("cpu")[0].to_dict()]
    for key, devs in devices.items():
        for d in devs:
            assert sch.validate(d, sch.device_schema(key)) == [], (key, sch.validate(d, sch.device_schema(key)))
    assert sch.validate(devices) == []


# -- 12. history pruning and close ------------------------------------------------------

def test_history_prunes_devices_and_hosts_that_stopped_reporting(tmp_path):
    h = hist.History(window=20, path=str(tmp_path / "h.sqlite"))
    dev = {"gpu_index": 0, "name": "L4", "mem_used_mb": 1, "mem_total_mb": 2}
    h.record("gone", {"nvidia": [dev]}, t=100)
    h.record("a", {"nvidia": [dev, {**dev, "gpu_index": 1}]}, t=100)
    h.record("a", {"nvidia": [dev]}, t=130)
    s = h.snapshot()["hosts"]
    assert list(s) == ["a"] and list(s["a"]) == ["nvidia:0"] and s["a"]["nvidia:0"]["t"] == [130]
    h.close(); h.close()
    assert h.frames() == []


# -- 13. reserved backend names ---------------------------------------------------------

def test_register_backend_rejects_reserved_names():
    for name in ("cpu", "nvidia", "to_dict", "all_devices"):
        with pytest.raises(ValueError):
            xpu.register_backend(name, CPUStatCollection)
    assert "cpu" not in xpu._PLUGIN_BACKENDS and "to_dict" not in xpu._PLUGIN_BACKENDS


# -- 17. every_n_batches validation -----------------------------------------------------

@pytest.mark.parametrize("cls", [cb.LightningCallback, cb.KerasCallback])
def test_callbacks_reject_every_n_batches_below_one(cls):
    with pytest.raises(ValueError):
        cls(every_n_batches=0)
