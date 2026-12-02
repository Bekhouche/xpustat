"""Regression tests for the CLI, web UI and remote-host fixes (escaping, rebinding, colour, pacing, ssh)."""
import http.client
import json
import os
import signal
import socket
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from xpustat import cli, remote, ui  # noqa: E402
from xpustat._process import ProcessInfo  # noqa: E402
from xpustat.remote import RemoteHost  # noqa: E402


# ---------------------------------------------------------------------------
# web UI
# ---------------------------------------------------------------------------

def test_page_escapes_ecc_count():
    assert "ECC '+d.ecc_uncorrected" not in ui.PAGE
    assert "ECC '+esc(d.ecc_uncorrected)" in ui.PAGE


def _serve_local():
    handler = ui.make_handler(lambda: None, ui.ClusterCollector(fetch=lambda: []), 2.0)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _status(port, host_header):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("GET", "/cluster", skip_host=True)
        conn.putheader("Host", host_header)
        conn.endheaders()
        r = conn.getresponse()
        r.read()
        return r.status
    finally:
        conn.close()


def test_loopback_bind_rejects_foreign_host_header():
    server = _serve_local()
    port = server.server_address[1]
    try:
        assert _status(port, "attacker.example") == 403
        assert _status(port, f"attacker.example:{port}") == 403
        for ok in (f"127.0.0.1:{port}", f"localhost:{port}", "localhost", f"[::1]:{port}", "::1"):
            assert _status(port, ok) == 200, ok
    finally:
        server.shutdown()
        server.server_close()


def test_non_loopback_bind_accepts_any_host_header():
    h = ui._UIHandler.__new__(ui._UIHandler)
    h.server = SimpleNamespace(server_address=("0.0.0.0", 9400))
    h.headers = {"Host": "gpu-box.lab:9400"}
    assert h._host_ok()
    h.server = SimpleNamespace(server_address=("127.0.0.1", 9400))
    assert not h._host_ok()


class _FakeStream:
    started = []

    def __init__(self, host, interval=5.0, include_cpu=False, timeout=15.0, command=None):
        self.host, self.latest, self.updated, self.unsupported = host, None, 0.0, False

    def start(self):
        _FakeStream.started.append(self)
        return self

    def stop(self):
        pass


def test_ssh_streams_start_together_and_share_one_wait(monkeypatch):
    _FakeStream.started = []

    class Stream(_FakeStream):
        @property
        def latest(self):  # a frame arrives only once every session has been started
            if len(_FakeStream.started) == 3:
                return RemoteHost(self.host, devices={"cpu": []})
            return None

        @latest.setter
        def latest(self, v):
            pass

        @property
        def updated(self):
            return time.time()

        @updated.setter
        def updated(self, v):
            pass

    monkeypatch.setattr(ui, "StreamingSSH", Stream)
    col = ui.ClusterCollector(ssh=["a", "b", "c"], timeout=1.0)
    t0 = time.time()
    out = col._ssh_hosts()
    assert [h.label for h in out] == ["a", "b", "c"] and all(h.ok for h in out)
    assert time.time() - t0 < 1.0


def test_silent_stream_is_reported_stale(monkeypatch):
    class Stream(_FakeStream):
        def __init__(self, host, **kw):
            super().__init__(host, **kw)
            self.latest = RemoteHost(host, devices={"cpu": [{"cpu_index": 0, "name": "x"}]}, hostname="n1")
            self.updated = time.time() - 120

    monkeypatch.setattr(ui, "StreamingSSH", Stream)
    col = ui.ClusterCollector(ssh=["n1"], interval=2.0, timeout=5.0)
    col.refresh()
    h = col.hosts()[0]
    assert h["stale"] is True and "no frame for" in h["error"] and h["devices"]["cpu"]
    snap = col.snapshot()
    assert snap["hosts"][0]["stale"] and snap["streaming"] == ["n1"]


def test_serve_ui_uses_ipv6_server_for_ipv6_hosts(monkeypatch):
    made = []

    class Fake:
        def __init__(self, addr, handler):
            made.append((type(self).__name__, addr))

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            pass

    monkeypatch.setattr(ui, "ThreadingHTTPServer", type("V4", (Fake,), {}))
    monkeypatch.setattr(ui, "_ServerV6", type("V6", (Fake,), {}))
    for host in ("::", "[::1]", "127.0.0.1"):
        ui.serve_ui(port=0, host=host, query=lambda: None, cluster=ui.ClusterCollector(fetch=lambda: []))
    assert made == [("V6", ("::", 0)), ("V6", ("::1", 0)), ("V4", ("127.0.0.1", 0))]


@pytest.mark.skipif(not socket.has_ipv6, reason="no IPv6")
def test_ipv6_server_binds_loopback():
    try:
        server = ui._ServerV6(("::1", 0), ui.make_handler(lambda: None))
    except OSError:
        pytest.skip("IPv6 loopback unavailable")
    assert server.address_family == socket.AF_INET6
    server.server_close()


# ---------------------------------------------------------------------------
# remote
# ---------------------------------------------------------------------------

def test_ssh_argv_ends_options_and_keeps_alive(monkeypatch):
    monkeypatch.setenv("XPUSTAT_SSH_NO_MULTIPLEX", "1")
    monkeypatch.delenv("XPUSTAT_SSH_OPTS", raising=False)
    argv = remote.ssh_argv("-oProxyCommand=touch /tmp/x", "cmd", 5)
    assert argv[-3:] == ["--", "-oProxyCommand=touch /tmp/x", "cmd"]
    assert "ServerAliveInterval=15" in argv and "ServerAliveCountMax=3" in argv


def test_ssh_opts_keep_windows_backslashes(monkeypatch):
    monkeypatch.setenv("XPUSTAT_SSH_NO_MULTIPLEX", "1")
    monkeypatch.setenv("XPUSTAT_SSH_OPTS", r"-i C:\Users\me\.ssh\id_ed25519")
    monkeypatch.setattr(remote.os, "name", "nt")
    assert r"C:\Users\me\.ssh\id_ed25519" in remote.ssh_argv("h", "cmd", 5)


@pytest.mark.parametrize("exc", [http.client.IncompleteRead(b"{"), http.client.BadStatusLine("garbage")])
def test_http_protocol_errors_mark_one_host_down(monkeypatch, exc):
    def urlopen(url, timeout):
        if "bad" in url:
            raise exc
        raise OSError("refused")
    monkeypatch.setattr(remote.urllib.request, "urlopen", urlopen)
    hosts = remote.query_hosts(["http://bad:9400", "http://other:9400"])
    assert hosts[0].error and type(exc).__name__ in hosts[0].error and hosts[1].error == "refused"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_colour_is_left_to_auto_detection(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "print_xpustat", lambda **kw: seen.update(kw))
    monkeypatch.setattr(sys, "argv", ["xpustat"])
    cli.main()
    assert seen["use_color"] is None
    monkeypatch.setattr(sys, "argv", ["xpustat", "--no-color"])
    cli.main()
    assert seen["use_color"] is False


def _record(path, frames):
    with open(path, "w", encoding="utf-8") as f:
        for fr in frames:
            f.write(json.dumps(fr) + "\n")


_FRAME = {"hostname": "n\x1b]0;pwned\x07", "query_time": "t", "xpustat_version": "0.7.0",
          "devices": {"nvidia": [{"gpu_index": 0, "name": "L4\x1b[2J", "mem_used_mb": 1, "mem_total_mb": 2,
                                  "processes": [{"pid": 7, "username": "u\x9b", "command": "evil\x1b[31m",
                                                 "gpu_mem_mb": 1}]}]}}


def test_no_color_applies_to_replay_and_strips_escapes(tmp_path, monkeypatch, capsys):
    rec = tmp_path / "r.ndjson"
    _record(rec, [_FRAME])
    monkeypatch.setattr(cli, "_USE_COLOR", True)
    monkeypatch.setattr(sys, "argv", ["xpustat", "--replay", str(rec), "--no-color", "-puc"])
    cli.main()
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\x07" not in out and "\x9b" not in out
    assert "L4?[2J" in out and "evil?[31m" in out


def test_proc_repr_strips_control_characters(monkeypatch):
    monkeypatch.setattr(cli, "_USE_COLOR", False)
    p = ProcessInfo(pid=1, username="root", command="x\x1b[2Jy", gpu_mem_mb=None, cmdline="a\nb", container="c\rd")
    s = cli._proc_repr(p, True, True, True, full_cmd=True, show_container=True)
    assert s == "[c?d] root:a?b/1"


def test_bare_interval_paces_record_and_replay(tmp_path, monkeypatch, capsys):
    sleeps = []
    monkeypatch.setattr(cli.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(cli, "query_all", lambda **kw: SimpleNamespace(to_json=lambda **k: "{}"))
    rec = tmp_path / "r.ndjson"
    monkeypatch.setattr(sys, "argv", ["xpustat", "--record", str(rec), "-n", "3", "-i"])
    cli.main()
    assert len(rec.read_text().splitlines()) == 3 and sleeps == [1.0, 1.0]
    sleeps.clear()
    _record(rec, [_FRAME, _FRAME])
    monkeypatch.setattr(sys, "argv", ["xpustat", "--replay", str(rec), "-i"])
    cli.main()
    assert sleeps == [1.0]
    capsys.readouterr()


def test_replay_missing_file_errors_without_creating_it(tmp_path, monkeypatch, capsys):
    for name in ("nope.ndjson", "typo.sqlite"):
        path = tmp_path / name
        monkeypatch.setattr(sys, "argv", ["xpustat", "--replay", str(path)])
        with pytest.raises(SystemExit) as e:
            cli.main()
        assert e.value.code == 1 and "cannot read" in capsys.readouterr().err
        assert not path.exists()


def test_ui_unwritable_history_file_is_reported(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["xpustat", "--ui", "--history-file", str(tmp_path / "no" / "dir" / "x.db")])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 1 and "cannot open" in capsys.readouterr().err


def test_watch_requeries_all_vendors_while_nothing_is_visible(monkeypatch, capsys):
    calls = []

    def render(**kw):
        calls.append(kw["active_vendors"])
        return ([], 1) if len(calls) < 3 else (["nvidia"], 1)

    monkeypatch.setattr(cli, "_render", render)
    cli.print_xpustat(interval=0.01, count=4)
    assert calls == [None, None, None, ["nvidia"]]


def test_watch_does_not_clear_a_pipe_and_restores_sigint(monkeypatch, capsys):
    cleared = []
    monkeypatch.setattr(cli.os, "system", lambda c: cleared.append(c))
    monkeypatch.setattr(cli, "_render", lambda **kw: (["nvidia"], 1))
    before = signal.getsignal(signal.SIGINT)
    cli.print_xpustat(interval=0.01, count=3)
    assert cleared == [] and signal.getsignal(signal.SIGINT) == before


def test_watch_runs_off_the_main_thread(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_render", lambda **kw: (["nvidia"], 1))
    errors = []

    def run():
        try:
            cli.print_xpustat(interval=0.01, count=2)
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=run)
    t.start()
    t.join(5)
    assert errors == []


def test_remote_loop_exits_cleanly_on_ctrl_c_during_fetch(monkeypatch, capsys):
    def interrupted(*a, **kw):
        raise KeyboardInterrupt
    monkeypatch.setattr(remote, "query_hosts", interrupted)
    monkeypatch.setattr(sys, "argv", ["xpustat", "--hosts", "http://n1:9400", "-i", "1"])
    cli.main()
