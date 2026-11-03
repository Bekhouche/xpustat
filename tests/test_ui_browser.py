"""Render the page in headless Chrome and check what it drew; skipped when no Chrome is installed."""
import os
import re
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from test_ui import _collection, _serve  # noqa: E402
from xpustat import ui, alerts as al, history as hist  # noqa: E402
from xpustat.remote import RemoteHost  # noqa: E402

CANDIDATES = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome",
              "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"]


def _chrome():
    for c in CANDIDATES:
        path = shutil.which(c) or (c if os.path.exists(c) else None)
        if path:
            return path
    return None


def _dump(url, chrome, budget=6000):
    r = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-sandbox", f"--virtual-time-budget={budget}",
                        "--dump-dom", url], capture_output=True, text=True, timeout=120)
    return r.stdout


@pytest.mark.skipif(_chrome() is None, reason="no Chrome or Chromium on this machine")
def test_page_renders_hosts_devices_alerts_and_history():
    hot = {"gpu_index": 1, "name": "L4", "mem_used_mb": 500, "mem_total_mb": 1000, "util_pct": 90, "temp_c": 92,
           "ecc_uncorrected": 1, "throttled": True, "throttle_reasons": ["hw_thermal"], "healthy": False,
           "processes": [{"pid": 7, "username": "ann", "command": "python", "cmdline": "python train.py", "gpu_mem_mb": 400}]}
    ok = {"gpu_index": 0, "name": "L4", "mem_used_mb": 10, "mem_total_mb": 1000, "util_pct": 1, "temp_c": 40, "processes": []}
    import time
    h = hist.History(window=600)
    for k in range(5, 0, -1):
        h.record("n1", {"nvidia": [ok, hot]}, t=time.time() - 5 * k)
    col = ui.ClusterCollector(ssh=["n1", "n2"], interval=5, history=h, thresholds=al.Thresholds(), local=_collection,
                              fetch=lambda: [RemoteHost("n1", devices={"nvidia": [ok, hot]}, hostname="node-1", version="0.1.0"),
                                             RemoteHost("n2", error="ssh timed out")])
    col.refresh()
    server, base = _serve(cluster=col)
    try:
        dom = _dump(base + "/?expand", _chrome())
    finally:
        server.shutdown(); server.server_close()
    body = dom.split("<body>", 1)[1].split("<script>", 1)[0]
    assert "node-1" in body and "unreachable: ssh timed out" in body
    assert body.count('class="dev"') == 3                      # local L4 + node-1 two devices
    assert "older xpustat" in body                             # node-1 reports 0.1.0
    tiles = dict(re.findall(r'<div class="k">([^<]*)</div><div class="v">(.*?)</div>', body))
    assert tiles["hosts"].startswith("2") and "1 down" in tiles["hosts"] and tiles["throttled"] == "1"
    assert "hw_thermal" in body and ">fault<" in body and "ECC 1" in body
    alerts = re.search(r'<div id="alerts" class="alerts">(.*?)</div>', body, re.S).group(1)
    assert "critical" in alerts and "n2" in alerts and "node-1" in alerts
    assert body.count("<polyline") >= 2                        # sparklines seeded from /history (5 samples)
    assert "python train.py" in body and "ann" in body         # detail rows open with ?expand
    assert 'value="ann"' in body                               # the user filter learned the user
