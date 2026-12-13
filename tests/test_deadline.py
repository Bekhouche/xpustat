"""Backends that hang or raise: query_all keeps a deadline and says which backend failed."""
import json
import os
import sqlite3
import stat
import threading
import time

import pytest

import xpustat
from xpustat import doctor, xpu
from xpustat.cli import _backend_warnings
from xpustat.history import History, read_sqlite_frames
from xpustat import validate_payload


class _Dev:
    def __init__(self, i):
        self.i = i

    def to_dict(self):
        return {"idx": self.i, "name": f"Dev {self.i}", "mem_used_mb": 1, "mem_total_mb": 8}


def _backend(behaviour):
    """A plugin collection class whose new_query calls *behaviour*()."""
    class Col:
        def __init__(self, devs): self.devs = devs
        def __len__(self): return len(self.devs)
        def __iter__(self): return iter(self.devs)
        def __getitem__(self, i): return self.devs[i]
        def to_dict(self): return {"devs": [d.to_dict() for d in self.devs]}

        @classmethod
        def new_query(cls):
            return cls(behaviour())
    return Col


@pytest.fixture
def plugin():
    names = []

    def add(name, behaviour):
        xpustat.register_backend(name, _backend(behaviour))
        names.append(name)
    yield add
    for n in names:
        xpustat.unregister_backend(n)
        xpu._LAST_GOOD.pop(n, None)
        xpu._INFLIGHT.pop(n, None)


def test_hung_backend_misses_deadline_and_is_not_started_twice(plugin):
    release = threading.Event()
    calls = []

    def hang():
        calls.append(1)
        release.wait(10)
        return [_Dev(0)]
    plugin("hangs", hang)

    t0 = time.monotonic()
    s = xpustat.query_all(vendors=["hangs"], timeout=0.3)
    assert time.monotonic() - t0 < 2
    st = s.backend_status["hangs"]
    assert st["ok"] is False and st["stale"] is False and "0.3 s" in st["error"]
    assert len(s.hangs) == 0

    t0 = time.monotonic()
    s = xpustat.query_all(vendors=["hangs"], timeout=5)  # still hung: answered at once, not queued again
    assert time.monotonic() - t0 < 1 and len(calls) == 1
    assert "still busy" in s.backend_status["hangs"]["error"]

    release.set()
    for _ in range(50):  # the late answer becomes the last result
        if "hangs" not in xpu._INFLIGHT:
            break
        time.sleep(0.05)
    s = xpustat.query_all(vendors=["hangs"], timeout=5)
    assert s.backend_status["hangs"]["ok"] and len(s.hangs) == 1


def test_stale_result_after_a_good_one(plugin):
    gate = {"hang": False}
    release = threading.Event()

    def flaky():
        if gate["hang"]:
            release.wait(10)
        return [_Dev(0), _Dev(1)]
    plugin("flaky", flaky)
    assert len(xpustat.query_all(vendors=["flaky"], timeout=5).flaky) == 2

    gate["hang"] = True
    s = xpustat.query_all(vendors=["flaky"], timeout=0.2)
    assert len(s.flaky) == 2 and s.backend_status["flaky"]["stale"] is True
    meta = json.loads(s.to_json(metadata=True))
    assert meta["backend_errors"]["flaky"]["stale"] is True
    assert "showing its last result" in _backend_warnings(s)[0]
    release.set()


def test_raising_backend_is_reported_and_payload_valid(plugin):
    def boom():
        raise RuntimeError("driver/library version mismatch")
    plugin("boom", boom)
    s = xpustat.query_all(vendors=["boom"])
    assert s.backend_status["boom"] == {"ok": False, "ms": s.backend_status["boom"]["ms"],
                                        "error": "RuntimeError: driver/library version mismatch", "stale": False}
    payload = json.loads(s.to_json(metadata=True))
    assert "driver/library" in payload["backend_errors"]["boom"]["error"]
    assert validate_payload(payload) == []
    assert "no devices shown" in _backend_warnings(s)[0]

    s = xpustat.query_all(vendors=["boom"], parallel=False)  # the sequential path reports it too
    assert s.backend_status["boom"]["ok"] is False


def test_no_backend_errors_key_when_all_answer(plugin):
    plugin("fine", lambda: [_Dev(0)])
    s = xpustat.query_all(vendors=["fine"])
    assert "backend_errors" not in json.loads(s.to_json(metadata=True))
    assert _backend_warnings(s) == []


def test_doctor_keeps_the_deadline(plugin, monkeypatch):
    release = threading.Event()
    plugin("stuck", lambda: release.wait(10) and [])
    monkeypatch.setattr(xpu, "_BACKENDS", [])
    monkeypatch.setattr(xpu, "DEFAULT_TIMEOUT", 0.3)
    t0 = time.monotonic()
    entry = [r for r in doctor.diagnose(include_cpu=False) if r["backend"] == "stuck"][0]
    assert time.monotonic() - t0 < 3
    assert entry["devices"] == 0 and "no answer" in entry["error"]
    release.set()


def test_replay_opens_history_read_only(tmp_path):
    path = str(tmp_path / "h.sqlite")
    h = History(path=path)
    h.record("local", {"nvidia": [{"gpu_index": 0, "mem_used_mb": 1, "mem_total_mb": 8}]}, t=100.0)
    h.close()
    os.chmod(path, stat.S_IREAD)
    try:
        frames = read_sqlite_frames(path)
    finally:
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    assert len(frames) == 1 and frames[0]["hosts"][0]["devices"]["nvidia"][0]["mem_used_mb"] == 1

    other = str(tmp_path / "other.sqlite")
    sqlite3.connect(other).close()
    with pytest.raises(sqlite3.Error):
        read_sqlite_frames(other)  # no table, and none is created
    with sqlite3.connect(other) as db:
        assert db.execute("SELECT name FROM sqlite_master").fetchall() == []
