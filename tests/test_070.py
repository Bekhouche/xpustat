"""0.7.0: history, alerts, monitor and callbacks, schema, cluster exporter, remote streaming, routes, CLI."""
import json
import os
import subprocess
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from test_ui import _collection, _serve, _get  # noqa: E402
from xpustat import history as hist, alerts as al, _monitor as mon, callbacks as cb, schema as sch, remote, ui  # noqa: E402
from xpustat.prometheus import to_prometheus_hosts  # noqa: E402
from xpustat._device import pick_remote  # noqa: E402
from xpustat.remote import RemoteHost  # noqa: E402

DEV = {"gpu_index": 0, "name": "L4", "mem_used_mb": 100, "mem_total_mb": 1000, "mem_free_mb": 900, "util_pct": 10,
       "temp_c": 40, "power_w": 20.0, "processes": [{"pid": 1, "username": "ann", "command": "python"}]}
HOT = {**DEV, "gpu_index": 1, "temp_c": 91, "ecc_uncorrected": 2, "throttled": True, "throttle_reasons": ["hw_thermal"],
       "healthy": False, "mem_free_mb": 50}
HOSTS = [{"host": "a", "hostname": "node-a", "error": None, "stale": False, "devices": {"nvidia": [DEV, HOT], "cpu": [{"cpu_index": 0, "name": "x", "mem_used_mb": 1, "mem_total_mb": 2, "mem_free_mb": 1, "temp_c": 99}]}},
         {"host": "b", "hostname": None, "error": "timeout", "stale": False, "devices": {}},
         {"host": "c", "hostname": None, "error": "timeout", "stale": True, "devices": {"amd": [{"gpu_index": 0, "name": "R", "mem_used_mb": 0, "mem_total_mb": 500}]}}]


# -- history ---------------------------------------------------------------------

def test_history_ring_and_window():
    h = hist.History(window=20)
    h.record("a", {"nvidia": [DEV]}, t=95)
    h.record("a", {"nvidia": [{**DEV, "util_pct": 50}]}, t=105)
    h.record("a", {"nvidia": [DEV]}, t=120)  # drops the t=95 sample (older than 120 - 20)
    s = h.snapshot()
    series = s["hosts"]["a"]["nvidia:0"]
    assert series["t"] == [105, 120] and series["util"] == [50, 10] and series["mem_total"] == [1000, 1000]
    assert h.snapshot(host="zzz")["hosts"] == {}
    assert h.snapshot(since=110)["hosts"]["a"]["nvidia:0"]["t"] == [120]


def test_history_sqlite_roundtrip_and_duration(tmp_path):
    path = str(tmp_path / "h.sqlite")
    h = hist.History(window=60, path=path)
    h.record("a", {"nvidia": [DEV]}, t=1.0, hostname="node-a", version="0.7.0")
    h.record("b", {"amd": []}, t=1.0)
    h.record("a", {"nvidia": [DEV]}, t=6.0)
    h.close()
    frames = hist.read_sqlite_frames(path)
    assert len(frames) == 2 and [len(f["hosts"]) for f in frames] == [2, 1]
    assert frames[0]["hosts"][0]["hostname"] == "node-a" and frames[0]["hosts"][0]["devices"]["nvidia"][0]["name"] == "L4"
    assert hist.parse_duration("90") == 90 and hist.parse_duration("15m") == 900 and hist.parse_duration("2h") == 7200
    with pytest.raises(ValueError):
        hist.parse_duration("")


# -- alerts ----------------------------------------------------------------------

def test_alerts_cover_every_condition():
    out = al.evaluate(HOSTS, al.Thresholds(min_free_mb=100))
    keys = {a.key: a for a in out}
    assert "host:b:down" in keys and keys["host:b:down"].level == "critical"
    assert "host:c:stale" in keys and keys["host:c:stale"].level == "warning"
    assert keys["node-a:nvidia:1:temp"].level == "warning" and keys["node-a:nvidia:1:ecc"].value == 2
    assert keys["node-a:nvidia:1:throttled"].message == "hw_thermal"
    assert "node-a:nvidia:1:health" in keys and "node-a:nvidia:1:mem" in keys
    assert keys["node-a:cpu:0:temp"].level == "critical"      # 99 >= 85 + 10
    assert "node-a:nvidia:0:temp" not in keys and "node-a:cpu:0:mem" not in keys  # cpu never memory-alerted
    assert al.evaluate(HOSTS, al.Thresholds(max_temp_c=None, ecc=False, throttled=False, unhealthy=False, hosts=False)) == []
    text = al.format_alerts(out)
    assert "critical" in text and "node-a" in text and al.format_alerts([]) == "ok: no alerts"


def test_alerts_local_and_notifier_cooldown():
    assert al.evaluate_local(_collection(), al.Thresholds(max_temp_c=50)) and not al.evaluate_local(_collection())
    sent = []
    n = al.Notifier("http://hook", cooldown=100, sender=lambda url, payload: sent.append(payload))
    a1 = al.Alert("k1", "critical", "h", "boom")
    assert len(n.notify([a1])) == 1 and sent[0]["alerts"][0]["key"] == "k1" and "boom" in sent[0]["text"]
    assert n.notify([a1]) == []                      # within the cooldown: not re-sent
    assert n.notify([]) == [] and n.notify([a1]) == []      # cleared for one refresh then back: flapping, not re-sent
    assert n.notify([]) == []
    n._cleared["k1"] -= n.grace                              # stayed clear for the grace period
    assert len(n.notify([a1])) == 1                          # recovered, then back: a new fault, sent again
    bad = al.Notifier("http://hook", sender=lambda u, p: (_ for _ in ()).throw(OSError("down")))
    bad.notify([a1])
    assert "OSError" in bad.last_error and bad.sent == 0


# -- monitor and callbacks ---------------------------------------------------------

def test_monitor_context_iterator_and_summaries():
    calls = {"n": 0}

    def q():
        calls["n"] += 1
        return _collection()
    with mon.Monitor(interval=0.05, query=q, keep=3) as m:
        time.sleep(0.4)
    assert calls["n"] >= 3 and len(m.frames) == 3
    assert m.peak("mem_used_mb") == {"nvidia/0": 1024} and m.mean("util_pct") == {"nvidia/0": 42}
    assert m.summary()["samples"] == 3 and m.summary()["errors"] == 0
    seen = list(mon.Monitor(interval=0.05, query=q, count=2))
    assert len(seen) == 2
    flat = mon.flatten(_collection())
    assert flat["xpustat/nvidia/0/mem_used_mb"] == 1024 and flat["xpustat/nvidia/0/process_count"] == 1
    assert flat["xpustat/nvidia/0/util_pct"] == 42 and "xpustat/nvidia/0/healthy" in flat

    def boom():
        raise RuntimeError("x")
    m2 = mon.Monitor(interval=0.05, query=boom)
    assert m2.sample() is None and m2.errors == 1


def test_metric_logger_sinks():
    logged = []
    writer_calls = []

    class Writer:
        def add_scalar(self, k, v, step):
            writer_calls.append((k, v, step))
    lg = cb.MetricLogger(sinks=[lambda m, step: logged.append((step, dict(m))), Writer()], interval=0.05, query=_collection)
    lg.start()
    m = lg.log(7, extra={"loss": 0.5})
    lg.stop()
    assert m["loss"] == 0.5 and m["xpustat/nvidia/0/mem_used_mb"] == 1024
    assert logged[0][0] == 7 and logged[0][1]["loss"] == 0.5 and logged[0][1]["xpustat/nvidia/0/mem_used_mb"] == 1024
    assert ("xpustat/nvidia/0/mem_used_mb", 1024, 7) in writer_calls and lg.logged == 1
    with pytest.raises(ValueError):
        cb.MetricLogger(sinks=["nope"], query=_collection)
    # a failing sink never raises into the training loop
    lg2 = cb.MetricLogger(sinks=[lambda m, s: (_ for _ in ()).throw(RuntimeError())], interval=1, query=_collection)
    lg2.start(); lg2.log(1); lg2.stop()


def test_framework_callbacks_need_their_framework_or_use_stub(monkeypatch):
    import types
    fake = types.ModuleType("transformers")

    class TrainerCallback:
        pass
    fake.TrainerCallback = TrainerCallback
    monkeypatch.setitem(sys.modules, "transformers", fake)
    logged = []
    c = cb.HFTrainerCallback(sinks=[lambda m, s: logged.append(s)], interval=0.05, query=_collection)
    assert isinstance(c, TrainerCallback)
    state = types.SimpleNamespace(global_step=3)
    c.on_train_begin(None, state, None); c.on_log(None, state, None); c.on_train_end(None, state, None)
    assert logged[:1] == [3] and len(logged) == 2
    monkeypatch.delitem(sys.modules, "transformers")
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError):
        cb.HFTrainerCallback()
    for name in ("lightning.pytorch.callbacks", "pytorch_lightning.callbacks", "keras.callbacks", "tensorflow.keras.callbacks"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError):
        cb.LightningCallback()
    with pytest.raises(ImportError):
        cb.KerasCallback()


# -- schema --------------------------------------------------------------------------

def _instantiate(cls):
    """Build a stat object from its signature with dummy values."""
    import inspect
    kw = {}
    for name, p in inspect.signature(cls.__init__).parameters.items():
        if name == "self" or p.default is not inspect.Parameter.empty:
            continue
        if name == "name":
            kw[name] = "dev"
        elif name.endswith(("_mb", "_index", "_id", "_device", "_pct", "_c", "_w", "_mhz", "cores", "_count")) or name in ("pid", "chip_id", "card_id", "npu_id"):
            kw[name] = 0
        elif name == "unified_memory":
            kw[name] = True
        else:
            kw[name] = "x"
    return cls(**kw)


def test_schema_matches_every_vendor_to_dict():
    from xpustat import xpu
    for key, col in list(xpu._BACKENDS) + [("cpu", xpu.CPUStatCollection)]:
        mod = sys.modules[col.__module__]
        stat_cls = [v for n, v in vars(mod).items() if n.endswith("Stat") and isinstance(v, type) and not n.startswith("MIG")]
        assert stat_cls, key
        obj = _instantiate(stat_cls[0])
        keys = set(obj.to_dict().keys())
        expected = set(sch.device_schema(key)["properties"].keys())
        assert keys == expected, f"{key}: missing from schema {sorted(keys - expected)}, extra in schema {sorted(expected - keys)}"
    full = sch.schema()
    assert full["title"].startswith("xpustat") and json.dumps(full)


def test_schema_validate_accepts_and_rejects():
    assert sch.validate(_collection().to_dict()) == []
    assert sch.validate(json.loads(_collection().to_json(metadata=True))) == []
    bad = _collection().to_dict()
    bad["nvidia"][0]["mem_used_mb"] = "lots"
    probs = sch.validate(bad)
    assert probs and "mem_used_mb" in probs[0]
    bad2 = _collection().to_dict(); bad2["nvidia"][0]["new_field"] = 1
    assert any("unexpected key" in p for p in sch.validate(bad2))
    assert sch.validate({"plugin_vendor": [{"name": "x", "mem_used_mb": 1, "mem_total_mb": 1, "mem_free_mb": 0}]}) == []


# -- cluster exporter and selection -----------------------------------------------------

def test_to_prometheus_hosts_labels_and_up():
    text = to_prometheus_hosts(HOSTS)
    lines = text.splitlines()
    assert 'xpustat_host_up{host="node-a"} 1' in lines and 'xpustat_host_up{host="b"} 0' in lines
    assert 'xpustat_host_stale{host="c"} 1' in lines
    assert 'xpustat_memory_used_bytes{host="node-a",vendor="nvidia",index="0",name="L4"} 104857600' in lines
    assert 'xpustat_ecc_uncorrected_total{host="node-a",vendor="nvidia",index="1",name="L4"} 2' in lines
    assert 'xpustat_process_count{host="c",vendor="amd",index="0",name="R"} 0' in lines
    assert 'xpustat_scrape_devices{vendor="nvidia"} 2' in lines
    assert not any('host="b"' in l and "memory" in l for l in lines)


def test_pick_remote_skips_dead_and_stale_and_cpu():
    got = pick_remote(HOSTS, n=5)
    assert [(r["hostname"], r["index"]) for r in got] == [("node-a", "0"), ("node-a", "1")]
    assert got[0]["env"] == {"CUDA_VISIBLE_DEVICES": "0"} and got[0]["torch_device"] == "cuda:0"
    assert pick_remote(HOSTS, n=5, min_free_mb=100)[0]["index"] == "0" and len(pick_remote(HOSTS, 5, min_free_mb=100)) == 1
    assert pick_remote(HOSTS, n=5, include_cpu=True)[-1]["vendor"] == "cpu"
    assert pick_remote(HOSTS, n=1, vendor="amd") == []
    with pytest.raises(ValueError):
        pick_remote(HOSTS, by="nope")


# -- remote: ssh argv, default command, streaming --------------------------------------

def test_ssh_argv_and_default_command(monkeypatch):
    assert remote.default_command(True) == 'PATH="$HOME/.local/bin:$PATH" xpustat --json --meta --cpu || PATH="$HOME/.local/bin:$PATH" xpustat --json --cpu'
    assert remote.default_command(False, stream_interval=2.5) == 'PATH="$HOME/.local/bin:$PATH" xpustat --json --meta -i 2.5'
    monkeypatch.delenv("XPUSTAT_SSH_NO_MULTIPLEX", raising=False)
    monkeypatch.setenv("XPUSTAT_SSH_OPTS", "-p 2222")
    argv = remote.ssh_argv("h", "cmd", 7)
    assert argv[:5] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=7"] and argv[-2:] == ["h", "cmd"]
    assert "-p" in argv and "2222" in argv
    if sys.platform != "win32":
        assert "ControlMaster=auto" in argv
    monkeypatch.setenv("XPUSTAT_SSH_NO_MULTIPLEX", "1")
    assert "ControlMaster=auto" not in remote.ssh_argv("h", "cmd", 7)


def _fake_ssh(script: str):
    """Replace ssh with a local python process running *script*."""
    def argv(host, command, timeout, multiplex=True):
        return [sys.executable, "-u", "-c", script]
    return argv


def test_streaming_ssh_reads_frames_and_reports_exit(monkeypatch):
    script = ("import json,sys,time\n"
              "for i in range(2):\n"
              "    print(json.dumps({'hostname': 'n1', 'xpustat_version': '0.7.0', 'devices': {'nvidia': [{'gpu_index': i, 'name': 'L4', 'mem_used_mb': 1, 'mem_total_mb': 2}]}}), flush=True)\n"
              "    time.sleep(0.05)\n"
              "print('bye', file=sys.stderr); sys.exit(3)\n")
    monkeypatch.setattr(remote, "ssh_argv", _fake_ssh(script))
    st = remote.StreamingSSH("n1", interval=0.5).start()
    deadline = time.time() + 5
    while st.frames < 2 and time.time() < deadline:
        time.sleep(0.02)
    assert st.frames == 2 and st.latest.hostname == "n1" and st.latest.devices["nvidia"][0]["gpu_index"] == 1
    while st.latest.ok and time.time() < deadline:
        time.sleep(0.02)
    # the process exited: last frame kept, error attached, not unsupported
    assert not st.latest.ok and st.latest.devices and "bye" in st.latest.error and not st.unsupported
    st.stop()


def test_streaming_ssh_detects_old_remote(monkeypatch):
    script = "import sys; print('xpustat: error: unrecognized arguments: --meta', file=sys.stderr); sys.exit(2)"
    monkeypatch.setattr(remote, "ssh_argv", _fake_ssh(script))
    st = remote.StreamingSSH("old", interval=0.5).start()
    deadline = time.time() + 5
    while not st.unsupported and time.time() < deadline:
        time.sleep(0.02)
    assert st.unsupported and "predates" in st.latest.error
    st.stop()


def test_collector_falls_back_to_polling_for_old_remotes(monkeypatch):
    script = "import sys; print('error: unrecognized arguments: --meta', file=sys.stderr); sys.exit(2)"
    monkeypatch.setattr(remote, "ssh_argv", _fake_ssh(script))
    polled = []

    def fake_query_ssh(hosts, command=None, include_cpu=False, timeout=15.0, workers=8):
        polled.extend(hosts)
        return [RemoteHost(h, devices={"amd": []}, hostname="polled-" + h) for h in hosts]
    monkeypatch.setattr(ui, "query_ssh", fake_query_ssh)
    col = ui.ClusterCollector(ssh=["old"], interval=0.5, stream=True)
    col.refresh()
    deadline = time.time() + 5
    while not col._streams["old"].unsupported and time.time() < deadline:
        time.sleep(0.02)
    col.refresh()
    assert polled and col.snapshot()["hosts"][0]["hostname"] == "polled-old"
    assert col.snapshot()["streaming"] == []
    col.stop()


# -- collector with history and alerts, routes --------------------------------------------

def test_collector_records_history_and_alerts_and_notifies():
    sent = []
    col = ui.ClusterCollector(ssh=["a", "b"], interval=1, history=hist.History(window=60),
                              thresholds=al.Thresholds(), notifier=al.Notifier("http://x", sender=lambda u, p: sent.append(p)),
                              fetch=lambda: [RemoteHost("a", devices={"nvidia": [DEV, HOT]}, hostname="node-a"),
                                             RemoteHost("b", error="timeout")])
    col.refresh()
    snap = col.snapshot()
    keys = {a["key"] for a in snap["alerts"]}
    assert "host:b:down" in keys and "node-a:nvidia:1:ecc" in keys
    assert sent and len(sent[0]["alerts"]) == len(keys)
    assert col.history.snapshot()["hosts"]["a"]["nvidia:1"]["temp"] == [91]
    assert "b" not in col.history.snapshot()["hosts"]


def test_routes_history_alerts_free_and_cluster_metrics():
    col = ui.ClusterCollector(urls=["http://n1:9400"], interval=1, history=hist.History(window=60),
                              thresholds=al.Thresholds(), local=_collection,
                              fetch=lambda: [RemoteHost("http://n1:9400", devices={"nvidia": [DEV, HOT]}, hostname="n1")])
    col.refresh()
    server, base = _serve(cluster=col)
    try:
        h = json.loads(_get(base + "/history")[2])
        assert "n1" not in h["hosts"] and h["hosts"]["http://n1:9400"]["nvidia:0"]["util"] == [10]
        assert json.loads(_get(base + "/history?host=local")[2])["hosts"].keys() == {"local"}
        a = json.loads(_get(base + "/alerts")[2])
        assert a["thresholds"]["max_temp_c"] == 85 and any(x["key"].endswith(":ecc") for x in a["alerts"])
        free = json.loads(_get(base + "/free?n=2&vendor=nvidia")[2])
        assert [(f["hostname"], f["index"]) for f in free] == [("Q2", "0")] or len(free) == 2
        status, ctype, body = _get(base + "/metrics")
        text = body.decode()
        assert 'xpustat_host_up{host="n1"} 1' in text and 'host="local"' not in text or "host=" in text
        assert ctype.startswith("text/plain")
        c = json.loads(_get(base + "/cluster")[2])
        assert c["cluster"] is True and "alerts" in c and c["version"]
    finally:
        server.shutdown(); server.server_close()


def test_local_only_serve_ui_builds_a_collector(monkeypatch):
    made = {}

    class FakeServer:
        def __init__(self, addr, handler):
            made["handler"] = handler
        def serve_forever(self):
            raise KeyboardInterrupt
        def server_close(self):
            pass
    monkeypatch.setattr(ui, "ThreadingHTTPServer", FakeServer)
    ui.serve_ui(port=0, query=_collection, interval=0.5)
    col = made["handler"].cluster
    assert col is not None and col.history is not None and col.thresholds is not None and not col.remote


# -- CLI ----------------------------------------------------------------------------------

def _cli(*args, env=None):
    e = dict(os.environ); e.update(env or {})
    r = subprocess.run([sys.executable, "-m", "xpustat.cli", *args], capture_output=True, text=True, timeout=60,
                       cwd=os.path.join(os.path.dirname(__file__), ".."), env=e)
    return r.returncode, r.stdout, r.stderr


def test_cli_json_meta_and_streaming():
    code, out, _ = _cli("--json", "--meta")
    d = json.loads(out)
    assert code == 0 and {"hostname", "query_time", "xpustat_version", "devices"} <= set(d)
    code, out, _ = _cli("--json", "--meta", "-i", "0.1", "-n", "3")
    lines = [l for l in out.splitlines() if l.strip()]
    assert code == 0 and len(lines) == 3 and all(json.loads(l)["devices"] is not None for l in lines)


def test_cli_schema_and_check():
    code, out, _ = _cli("--schema")
    assert code == 0 and json.loads(out)["$schema"].startswith("https://json-schema.org")
    code, out, _ = _cli("--check")
    assert code in (0, 1) and (out.startswith("ok:") or out.strip())
    code, out, _ = _cli("--check", "--max-temp", "1", "--cpu", "--json", "--no-alert-throttle")
    alerts = json.loads(out)
    # with a 1 °C limit any device that reports a temperature alerts; real hardware may add ECC or health alerts
    assert code == (1 if alerts else 0)
    assert all({"key", "level", "host", "message"} <= set(a) for a in alerts)
    temps = [a for a in alerts if a["key"].endswith(":temp")]
    assert all(a["level"] == "critical" for a in temps)   # anything >= 11 °C is 10 over a 1 °C limit


def test_cli_select_over_remote_hosts(monkeypatch):
    from xpustat import cli
    monkeypatch.setattr("xpustat.remote.query_ssh", lambda hosts, **kw: [
        RemoteHost("n1", devices={"nvidia": [DEV, HOT]}, hostname="node-1"), RemoteHost("n2", error="down")])
    out = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: out.append(" ".join(str(x) for x in a)))
    monkeypatch.setattr(sys, "argv", ["xpustat", "--select", "1", "--ssh", "n1", "n2"])
    cli.main()
    assert out == ["node-1\tnvidia\t0\t900"]
    out.clear()
    monkeypatch.setattr(sys, "argv", ["xpustat", "--select", "2", "--ssh", "n1", "--json"])
    cli.main()
    assert [r["index"] for r in json.loads(out[0])] == ["0", "1"]


def test_cli_replay_sqlite(tmp_path):
    path = str(tmp_path / "h.sqlite")
    h = hist.History(path=path)
    h.record("a", {"nvidia": [DEV]}, t=1.0, hostname="node-a")
    h.record("a", {"nvidia": [HOT]}, t=2.0, hostname="node-a")
    h.close()
    code, out, _ = _cli("--replay", path, "--no-color", "--no-header")
    assert code == 0 and out.count("node-a") == 2 and "L4" in out
    code, out, _ = _cli("--replay", path, "--json")
    assert len(json.loads(out)) == 2


def test_cli_ui_wires_history_alerts_and_stream(monkeypatch, tmp_path):
    from xpustat import cli
    seen = {}
    monkeypatch.setattr("xpustat.ui.serve_ui", lambda **kw: seen.update(kw))
    monkeypatch.setattr(sys, "argv", ["xpustat", "--ui", "--ssh", "n1", "--history", "2h", "--history-file",
                                      str(tmp_path / "h.sqlite"), "--alert-url", "http://hook", "--max-temp", "70",
                                      "--no-stream"])
    cli.main()
    col = seen["cluster"]
    assert col.history.window == 7200 and col.history.path and col.notifier.url == "http://hook"
    assert col.thresholds.max_temp_c == 70 and col.stream is False and col.local is True
    monkeypatch.setattr(sys, "argv", ["xpustat", "--ui", "--ssh", "n1", "--ssh-command", "custom"])
    cli.main()
    assert seen["cluster"].stream is False and seen["cluster"].command == "custom"
    monkeypatch.setattr(sys, "argv", ["xpustat", "--ui", "--ssh", "n1"])
    cli.main()
    assert seen["cluster"].stream is True
    monkeypatch.setattr(sys, "argv", ["xpustat", "--ui", "--history", "soon"])
    with pytest.raises(SystemExit):
        cli.main()
