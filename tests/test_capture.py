"""xpustat --capture: raw tool output is recorded, redacted and zipped."""
import getpass
import json
import os
import socket
import subprocess
import sys
import zipfile

import pytest

import xpustat
from xpustat import capture as cap
from xpustat import xpu
from xpustat._device import DeviceMixin
from xpustat.nvidia import NvidiaGPUStatCollection


class _Dev(DeviceMixin):
    vendor = "acme"; _index_attr = "idx"

    def __init__(self):
        self.idx = 0; self.name = "Acme 0"; self.mem_used_mb = 1; self.mem_total_mb = 8; self.processes = []

    def to_dict(self):
        return {"idx": 0, "name": self.name, "mem_used_mb": 1, "mem_total_mb": 8,
                "processes": [{"pid": 7, "username": "carol", "command": "python",
                               "cmdline": "python train.py --token=SECRET", "container": "docker:abc"},
                              {"pid": 8, "username": "dave", "command": "vllm", "cmdline": None, "container": None}]}


class _Acme:
    def __init__(self, devs): self.devs = devs
    def __len__(self): return len(self.devs)
    def __iter__(self): return iter(self.devs)
    def __getitem__(self, i): return self.devs[i]
    def to_dict(self): return {"acme": [d.to_dict() for d in self.devs]}

    @classmethod
    def new_query(cls):
        # stands in for a vendor tool: prints the hostname and login so redaction is visible
        subprocess.run([sys.executable, "-c", "import sys; print(sys.argv[1], sys.argv[2])",
                        socket.gethostname(), getpass.getuser()], capture_output=True, text=True)
        return cls([_Dev()])


@pytest.fixture
def acme(monkeypatch):
    for _, cls in xpu._BACKENDS:
        monkeypatch.setattr(cls, "new_query", classmethod(lambda c: c([])))
    xpustat.register_backend("acme", _Acme)
    yield
    xpustat.unregister_backend("acme")


def _read_all(folder):
    out = {}
    for root, _, files in os.walk(folder):
        for fn in files:
            with open(os.path.join(root, fn), encoding="utf-8") as f:
                out[os.path.relpath(os.path.join(root, fn), folder)] = f.read()
    return out


def test_capture_records_redacts_and_zips(acme, tmp_path):
    folder = cap.capture(str(tmp_path / "cap"), include_cpu=False)
    manifest = json.loads((tmp_path / "cap" / "manifest.json").read_text(encoding="utf-8"))
    mine = [m for m in manifest if "sys.argv[1]" in m["command"]]
    assert len(mine) == 1 and mine[0]["returncode"] == 0 and mine[0]["context"] == "doctor"
    body = (tmp_path / "cap" / mine[0]["file"]).read_text(encoding="utf-8")
    assert "<host> <user>" in body and "## stdout" in body

    files = _read_all(folder)
    assert {"manifest.json", "parsed.json", "doctor.txt", "platform.json"} <= set(files)
    host, login = socket.gethostname(), getpass.getuser()
    for name, text in files.items():
        assert host.lower() not in text.lower(), name
        if len(login) > 2:
            assert login not in text, name

    procs = json.loads(files["parsed.json"])["devices"]["acme"][0]["processes"]
    assert [p["username"] for p in procs] == ["user1", "user2"]
    assert procs[0]["cmdline"] == "python" and "SECRET" not in files["parsed.json"]
    assert procs[0]["container"] == "<container>" and procs[1]["container"] is None

    with zipfile.ZipFile(str(tmp_path / "cap.zip")) as z:
        assert "cap/manifest.json" in [n.replace("\\", "/") for n in z.namelist()]


def test_capture_runs_cli_fallback_after_native_binding(monkeypatch, tmp_path):
    for _, cls in xpu._BACKENDS:
        monkeypatch.setattr(cls, "new_query", classmethod(lambda c: c([])))
    monkeypatch.setattr(NvidiaGPUStatCollection, "new_query", classmethod(lambda c: c([], backend="pynvml")))

    def fallback(c):
        subprocess.run([sys.executable, "-c", "print('nvidia-smi says hi')"], capture_output=True, text=True)
        return c([], backend="subprocess")
    monkeypatch.setattr(NvidiaGPUStatCollection, "_query_subprocess", classmethod(fallback))

    cap.capture(str(tmp_path / "c"), include_cpu=False, zip_output=False)
    manifest = json.loads((tmp_path / "c" / "manifest.json").read_text(encoding="utf-8"))
    assert [m["context"] for m in manifest if "nvidia-smi says hi" in m["command"]] == ["nvidia CLI fallback"]
    assert not (tmp_path / "c.zip").exists()


def test_recorder_restores_subprocess_run_after_error():
    orig = subprocess.run
    with pytest.raises(RuntimeError):
        with cap._Recorder():
            raise RuntimeError("boom")
    assert subprocess.run is orig


def test_recorder_keeps_failed_command():
    rec = cap._Recorder()
    with rec:
        with pytest.raises(OSError):
            subprocess.run(["definitely-not-a-real-tool-xyz"], capture_output=True)
    assert rec.calls[0]["returncode"] is None and "definitely-not-a-real-tool-xyz" in rec.calls[0]["args"]


def test_cli_capture_flag(acme, tmp_path, capsys):
    from xpustat.cli import main
    out = str(tmp_path / "cli")
    sys_argv = sys.argv
    sys.argv = ["xpustat", "--capture", out]
    try:
        main()
    finally:
        sys.argv = sys_argv
    text = capsys.readouterr().out
    assert "command(s) recorded" in text and "read the files before you post them" in text
    assert os.path.isfile(out + ".zip")
