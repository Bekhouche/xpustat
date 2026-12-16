# xpustat

[![GitHub](https://img.shields.io/badge/GitHub-Bekhouche%2Fxpustat-blue?logo=github)](https://github.com/Bekhouche/xpustat)
**Author:** Salah Eddine Bekhouche

A unified accelerator stat tool: `gpustat`, but for every vendor.

Here **XPU** means any accelerator (GPU, NPU, TPU or AI chip), not Intel's XPU line: xpustat reads NVIDIA, AMD, Intel, Huawei Ascend, Apple Silicon, Tenstorrent and nine other backends through one table, one JSON schema and one Python API.

![xpustat watching five hosts over ssh: NVIDIA, AMD, Huawei Ascend, Tenstorrent and Apple devices in one table](https://raw.githubusercontent.com/Bekhouche/xpustat/main/assets/demo.gif)

<sub>Cluster view rendered by xpustat's own table code on simulated values; device names and memory sizes are those of the tested hardware below. [`scripts/make_demo_gif.py`](scripts/make_demo_gif.py) rebuilds it, or renders a real `--record` file.</sub>

## Supported backends

| Status | Vendor | Device | CLI tool | Filter key |
|:---:|---|---|---|---|
| ✅ Tested | AMD | Radeon RX 7900 XTX (gfx1100), Instinct MI300X (gfx942); Windows via WDDM | `amd-smi` | `amd` |
| ✅ Tested | NVIDIA | NVIDIA L4 (cc8.9), TITAN V (cc7.0), 2× Tesla T4 (cc7.5) | `nvidia-smi` | `nvidia` |
| 🔲 Untested | Intel | Gaudi / Gaudi 2 / Gaudi 3 | `hl-smi` | `gaudi` |
| 🔲 Untested | Intel | Arc / Data Center GPU | `xpu-smi` | `intel` |
| ✅ Tested | Huawei | Ascend 910B2 | `ascend-dmi` / `npu-smi` | `huawei` |
| 🔲 Untested | Hygon | DCU | `hy-smi` | `hygon` |
| 🔲 Untested | Cambricon | MLU | `cnmon` | `cambricon` |
| 🔲 Untested | Moore Threads | MTT GPU | `mthreads-gmi` | `moorethreads` |
| ✅ Tested | Apple | Apple M5 (10-core GPU) | IOKit (built into macOS) | `apple` |
| 🔲 Untested | AWS | Neuron (Inferentia / Trainium) | `neuron-ls` | `neuron` |
| ✅ Tested | Google | Cloud TPU v5e (other generations untested) | `tpu_info` / `tpu-info` | `tpu` |
| ✅ Tested | Tenstorrent | Blackhole p300c (Wormhole untested) | `tt-smi` | `tenstorrent` |
| 🔲 Untested | NVIDIA | Jetson Nano / Xavier / Orin | `tegrastats` | `jetson` |
| 🔲 Untested | Rebellions | ATOM / REBEL | `rbln-stat --json` | `rebellions` |
| 🔲 Untested | FuriosaAI | RNGD / Warboy | `furiosa-smi` | `furiosa` |

> **Legend:** ✅ tested on real hardware; 🔲 implemented, awaiting a hardware test
>
> Backends whose management tool is not installed are silently skipped.
>
> **Platforms:** Linux for every backend, macOS for Apple.
>
> On Windows:
> - **AMD and Intel GPUs** are read from the counters Windows itself keeps (WDDM): name, memory, utilization and per-process memory, but no temperature or power. This is tested on an RX 7900 XTX under Windows 11.
> - **NVIDIA** should work, because the driver ships `nvidia-smi` and NVML, but it has not been tested on a Windows GPU yet.
> - **The CLI, the web UI and the CPU row** are tested, and CI runs the test suite there.
> - **The other vendors' tools** are Linux-only.
>
> **Apple Silicon note:** the GPU shares unified memory with the CPU, so `mem_total_mb` is the
> machine's total RAM and `mem_used_mb` is the slice currently held by the GPU driver.
> GPU temperature and power are read in-process from the SMC and IOReport counters, no sudo needed;
> per-process GPU usage stays root-only on macOS. Discrete GPUs in Intel Macs report real VRAM.
>
> **Plugins:** any package can add a vendor through the `xpustat.backends` entry point, or at runtime with `xpustat.register_backend()`; see [docs/contributing.md](docs/contributing.md).
>
> **Neuron / Tenstorrent note:** `neuron-ls` and `tt-smi` report inventory, processes and telemetry
> but not live memory usage, so those backends show memory as `0` / `N/A`.

### Running Vendor Hardware Tests

If you have access to specific hardware, you can help us verify the implementation by running the standalone test scripts found in the `vendor_devices_tests/` directory:

```bash
# Example: Testing the Huawei backend on a machine with Ascend NPUs
python vendor_devices_tests/test_huawei.py

# Example: Testing the NVIDIA backend
python vendor_devices_tests/test_nvidia.py
```
If the test successfully outputs your hardware metrics, please let us know so we can update the backend status to **✅ Tested**!

## How it compares

Each column is read from that project's own README or release notes (December 2026); "—" means the project does not document the feature.

| | **xpustat** | [gpustat](https://github.com/wookayin/gpustat) 1.1.1 | [nvitop](https://github.com/XuehaiPan/nvitop) | [nvtop](https://github.com/Syllo/nvtop) | [all-smi](https://github.com/lablup/all-smi) |
|---|---|---|---|---|---|
| Language, install | Python, `pip` / conda, psutil only | Python, `pip` | Python, `pip` | C, distro packages, AppImage, conda | Rust, Homebrew, apt PPA |
| Vendors | 15 backends + host CPU | NVIDIA (multi-vendor on unreleased `master`) | NVIDIA | NVIDIA, AMD, Intel, Apple, Ascend, TPU, Tenstorrent, MetaX, Enflame, Iluvatar, mobile SoCs | NVIDIA, AMD, Intel, Apple, TPU, Neuron, Tenstorrent, Rebellions, Furiosa |
| Huawei Ascend | ✅ | unreleased | — | ✅ | — |
| Hygon, Cambricon, Moore Threads | ✅ | — | — | — | — |
| Interface | table, watch mode, browser UI | table, watch mode | interactive TUI | interactive TUI | interactive TUI |
| Process sort, filter, kill | — | — | ✅ | ✅ | sort, filter |
| Several hosts in one view | ssh or HTTP, terminal and browser | `gpustat-web` (separate, alpha) | — | — | ssh or HTTP, terminal |
| Prometheus exporter | ✅ | — | `nvitop-exporter` | — | ✅ |
| Record and replay | ✅ | — | — | — | ✅ |
| Python API | ✅ | ✅ | ✅ | — | Rust library |
| Device picking for frameworks | `pick_device`, `--select` | — | `nvisel` | — | — |
| Alerts and webhooks | ✅ | — | — | — | — |
| Training callbacks (HF, Lightning, Keras) | ✅ | — | — | — | — |

If you want an interactive, keyboard-driven monitor, nvtop or all-smi serve better today; on NVIDIA-only machines nvitop has the richest process view. xpustat is for the cases where a pip install, a Python API, a browser view of several hosts or the less common vendors matter more.

## Documentation

The full documentation is published at [salah.bekhouche.com/xpustat](https://salah.bekhouche.com/xpustat/) and kept in [`docs/`](docs/index.md): [installation](docs/installation.md), [command line](docs/cli.md), [Python API](docs/python-api.md), [device selection](docs/device-selection.md), [Prometheus](docs/prometheus.md), [backends](docs/backends.md) and [deployment](docs/deployment.md) and [contributing](docs/contributing.md). `mkdocs serve` renders it locally.

## Install

**pip**
```bash
pip install xpustat
```

**conda**
```bash
conda install -c conda-forge xpustat
```

## CLI usage

```
xpustat                      # coloured table of all detected devices
xpustat -pui                 # watch mode, showing processes (-p), users (-u), refreshing every 1.0s (-i)
xpustat -pui --cpu           # same, plus the host CPU and memory (opt-in; also for --json and --prometheus)
xpustat -i 2                 # watch mode, refresh every 2 seconds
xpustat -i 1 -n 10           # 10 refreshes then exit
xpustat -a                   # every column: util, temp, power, arch, fan, clocks, codec, health, user, pid, cmd, container
xpustat -H -C -F             # health (P-state, throttling, ECC), clocks, fan
xpustat -puck --full-cmd     # processes with container/job and full command line
xpustat --id 0,2 -f nvidia   # only GPUs 0 and 2
xpustat -f nvidia amd        # show only NVIDIA and AMD
xpustat --no-color           # plain text, no ANSI codes
xpustat --json               # raw JSON output
export $(xpustat --select 2) # restrict a job to the 2 freest devices (CUDA_VISIBLE_DEVICES=..., HIP_..., ...)
xpustat --doctor             # why is a vendor missing? tools, bindings, env vars, errors
xpustat --capture            # raw vendor-tool output + parsed JSON in a .zip, for a hardware report
xpustat --hosts http://n1:9400 http://n2:9400   # cluster view over the exporters' /json
xpustat --ssh n1 n2 -a       # agentless cluster view over ssh
xpustat --ui                 # browser page at http://127.0.0.1:9400/ (plus /json and /metrics)
xpustat --ui --ssh n1 n2 --cpu -i 5 --port 8080   # one page for the whole cluster, one streaming ssh session per host
xpustat --check --max-temp 80  # exit 1 when a device is hot, throttled, faulty, or a host is down
xpustat --select 2 --ssh n1 n2 # the 2 freest devices across the cluster
xpustat --json --meta -i 5     # one JSON line per refresh, with hostname and time
xpustat --record run.ndjson.gz -i 1 -n 60; xpustat --replay run.ndjson.gz -i 0.2
xpustat --prometheus         # Prometheus text format, once
xpustat --serve-prometheus 9400   # serve http://0.0.0.0:9400/metrics (fresh query per scrape)
xpustat --version
```

Example output:

```
xpustat 0.1.0  ·  myhost  ·  Fri May 22  11:24:00  2026
──────────────────────────────────────────────────────────────────────────
[NVIDIA] #0    Tesla V100                          │   1,024 / 32,768 MB   ███░░░░░░░░░░░░░    3%
[AMD   ] #0    Radeon RX 7900 XTX                  │      26 / 24,560 MB   ░░░░░░░░░░░░░░░░    0%
[APPLE ] #0    Apple M5                            │     375 / 32,768 MB   ░░░░░░░░░░░░░░░░    1%
[HUAWEI] #0:0  Ascend 310                          │   2,703 /  8,192 MB   █████░░░░░░░░░░░   33%
```

Example output with processes, users, and watch mode (`xpustat -pui`):

```
xpustat 0.1.0  ·  salah-amd  ·  Fri May 29  10:07:57  2026
──────────────────────────────────────────────────────────
[AMD   ] #0    Radeon RX 7900 XTX              │  17,918 / 24,560 MB  ████████████░░░░   72%
              └─ salah/348504(17480M)
  refreshing every 1.0s  ·  Ctrl+C to quit
```

## Python API

```python
import xpustat

# Query everything at once (parallel by default)
stats = xpustat.query_all()

print(stats)                      # XPUStatCollection(nvidia=0, amd=1, ...)
print(stats.amd[0].name)          # "Radeon RX 7900 XTX"
print(stats.amd[0].mem_used_mb)   # 26

# As a dict (JSON-serialisable)
import json
print(json.dumps(stats.to_dict(), indent=2))

# Query a single vendor
from xpustat import NvidiaGPUStatCollection
gpus = NvidiaGPUStatCollection.new_query()

# Host CPU and memory, on request (cores, frequency, load, RAM, swap, cgroup limits, top processes)
cpu = xpustat.query_all(include_cpu=True).cpu[0]
print(cpu.name, cpu.core_layout or cpu.cores_logical, cpu.mem_free_mb)
```

### Picking a device for training / inference

Every device object carries vendor-neutral fields on top of the vendor ones:

| Field | Meaning |
|---|---|
| `vendor` | vendor key, e.g. `"nvidia"` |
| `device_index` | physical index as the vendor tool reports it |
| `mem_free_mb` | free memory (for Apple unified memory: what the OS can still give the GPU) |
| `framework_index` | index the ML framework will see after `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` / `ASCEND_RT_VISIBLE_DEVICES` / … (`None` if hidden) |
| `torch_device` | `torch.device` string: `cuda:N` (NVIDIA, AMD, Hygon), `mps`, `npu:N`, `hpu:N`, `xpu:N`, `mlu:N`, `musa:N`, `xla:N` |
| `ray_resource`, `k8s_resource` | the Ray resource name (`GPU`, `NPU`, `TPU`, `neuron_cores`, ...) and the Kubernetes extended-resource name (`nvidia.com/gpu`, `amd.com/gpu`, ...) |

```python
import xpustat

dev = xpustat.pick_device()[0]            # most free memory first, honours *_VISIBLE_DEVICES
model.to(dev.torch_device)                # "cuda:2", "npu:0", "mps", ...

xpustat.pick_device(n=2, by="util")       # two least-busy devices
xpustat.pick_device(vendor="amd", min_free_mb=8000)
xpustat.visible_indices("nvidia")         # parsed CUDA_VISIBLE_DEVICES, or None when unset
xpustat.visible_devices_env(devs)         # {"CUDA_VISIBLE_DEVICES": "2,0"} for a chosen list
xpustat.query_all(max_age=1.0)            # reuse a result younger than 1 s
```

### Prometheus / Grafana

```bash
xpustat --serve-prometheus 9400           # then scrape http://host:9400/metrics
```

Exposes `xpustat_memory_{used,total,free}_bytes`, `xpustat_utilization_percent`,
`xpustat_temperature_celsius`, `xpustat_power_watts`, `xpustat_process_memory_bytes` and
`xpustat_device_info` (with `arch` and `torch_device` labels) for every vendor from one process.
`xpustat.to_prometheus(stats)` returns the same text for embedding in your own exporter.

### Web UI

```bash
xpustat --ui --cpu                        # this machine, http://127.0.0.1:9400/
xpustat --ui --ssh node1 node2 node3 -i 5  # every node on one page, polled over ssh
xpustat --ui --hosts-file lab.txt          # host list from a file
```

One self-contained page, nothing loaded from the network: every `-a` column, health badges, processes with container or job on click, MIG instances, the CPU row, sparklines from the server's `--history`, host, vendor and user filters, CSV export, a compact mode, an alerts bar with desktop notifications, and a summary bar across hosts. Dead hosts keep their last snapshot and are marked. Each ssh host is one streaming session, so many browser tabs and many nodes cost one connection each; `/metrics` then covers the whole cluster with a `host` label and `/free` ranks devices across it. `--alert-url` posts alerts to a webhook; `--history-file` keeps a replayable SQLite log. Binds to localhost unless `--host 0.0.0.0`.

### In a training loop

```python
with xpustat.monitor(interval=2) as mon:
    train()
mon.peak("mem_used_mb")                      # per device, over the run

from xpustat.callbacks import HFTrainerCallback  # also LightningCallback, KerasCallback
Trainer(..., callbacks=[HFTrainerCallback(sinks=["tensorboard"])])   # or wandb, mlflow, print
```

### Energy and published run records

```python
e0 = xpustat.read("cuda:0")["energy_j"]      # one device, NVML handle kept open: cheap enough per step
bench()
joules = xpustat.read("cuda:0")["energy_j"] - e0

with xpustat.monitor(interval=0.01, device="cuda:0") as mon:
    bench()
mon.energy_j("cuda:0")                       # {"joules": ..., "estimated": False}; power integrated when there is no counter

dev.identity()                               # vendor, name, memory, driver, power limit, compute capability
stats.to_dict(redact=True)                   # no hostname, processes, UUIDs, serials or bus IDs
```

Energy counters: NVIDIA (NVML), AMD, Intel GPU (`xpu-smi`) and Apple Silicon; every other vendor that reports power gets an estimate. See [Python API](https://salah.bekhouche.com/xpustat/python-api/#energy).

### AI agents (MCP)

```bash
pip install "xpustat[mcp]"                   # Python 3.10+
claude mcp add xpustat -- xpustat mcp --ssh node1 node2
```

A read-only [Model Context Protocol](https://modelcontextprotocol.io) server over stdio. An agent can find free devices, with the environment variable to set for each one; list devices, processes and alerts; and read a metric's history, on this machine and on the hosts you name. See [AI agents (MCP)](https://salah.bekhouche.com/xpustat/mcp/).

## Acknowledgements

Hichem Telli tested some devices and reported the results.

Taylor Singletary (Tenstorrent) verified the Tenstorrent backend on Blackhole p300c and fixed `tt-smi` listing its own process under every device ([#1](https://github.com/Bekhouche/xpustat/issues/1), [#2](https://github.com/Bekhouche/xpustat/pull/2)).

## Changelog

See [CHANGELOG.md](https://github.com/Bekhouche/xpustat/blob/main/CHANGELOG.md).
