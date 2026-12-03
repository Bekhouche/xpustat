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
| ✅ Tested | AMD | Radeon RX 7900 XTX (gfx1100) | `amd-smi` | `amd` |
| ✅ Tested | NVIDIA | NVIDIA L4 (cc8.9), TITAN V (cc7.0) | `nvidia-smi` | `nvidia` |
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

## Acknowledgements

Hichem Telli tested some devices and reported the results.

Taylor Singletary (Tenstorrent) verified the Tenstorrent backend on Blackhole p300c and fixed `tt-smi` listing its own process under every device ([#1](https://github.com/Bekhouche/xpustat/issues/1), [#2](https://github.com/Bekhouche/xpustat/pull/2)).

## Version history

### 0.7.2
- Google TPU works with `tpu-info` 0.14: the backend reads the `tpu_info` Python package first and the `tpu-info` tables as a fallback (the JSON mode it used is gone); tested on a Cloud TPU v5e. Without a framework on the chip, utilization is unknown (`runtime_metrics: false`), not 0 %
- `xpustat --capture [DIR]` saves the raw output of every vendor tool, the parsed result, the doctor report and the platform in a zip for hardware reports; hostname, login and process owners are redacted
- README: a demo GIF, a comparison table with gpustat, nvitop, nvtop and all-smi, and what "XPU" means here

### 0.7.1
- Bug-fix release from a line-by-line review of the whole code base; every fix has a regression test (199 tests)
- Security: the web UI escapes the ECC count from remote JSON (stored XSS), a loopback UI rejects foreign `Host` headers (DNS rebinding), `ssh` gets `--` before the host, and untrusted names are stripped of control characters in the terminal
- Per-process CPU was always 0 %; `xpustat.monitor()` stopped after 1000 samples; a silent ssh session showed its host as live, and `xpustat_host_up` was 1 for a stale host
- Huawei `npu-smi` fallback: no phantom devices from the process table, HBM instead of the empty DDR column on 910B, `NA` power handled; NVIDIA GPUs with `[N/A]` memory (GB10) and R470 drivers; AMD ROCm 6.0–6.3 JSON, native fan rpm, hotspot fallback; no Windows load average; RAPL over every socket
- Alerts: a failed webhook POST is retried, warning to critical is sent at once, and a cleared alert is re-sent only after five minutes clear; `pick_remote` and `torch_device` fixes for Huawei, Neuron and UUID `CUDA_VISIBLE_DEVICES`
- Tenstorrent tested on Blackhole p300c, by Taylor Singletary; issue forms and a pull-request template; `ruff` in CI

### 0.7.0
- `xpustat.monitor()` samples the devices on a thread while your code runs (context manager or iterator, peaks and means per device); `xpustat.callbacks` adds `HFTrainerCallback`, `LightningCallback` and `KerasCallback` logging to TensorBoard, W&B, MLflow, print or any callable
- Cluster page over one streaming ssh session per host (`xpustat --json --meta -i N` on the remote, read line by line), with multiplexed connections and a fallback to a command per refresh for older remotes; `--no-stream`
- Alerts: `xpustat --check` (exit 1 on any alert; `--max-temp`, `--min-free`, `--no-alert-throttle`, works with `--hosts`/`--ssh`), an alerts bar and desktop notifications on the page, `--alert-url` webhook with `--alert-cooldown`
- Server-side history: `--history 15m|2h` behind `/history` seeds the sparklines for every tab; `--history-file FILE.sqlite` keeps a replayable log (`--replay FILE.sqlite`)
- Cluster-wide selection: `xpustat --select N --ssh ...` and `/free`, through `xpustat.pick_remote`; cluster-wide `/metrics` with a `host` label and `xpustat_host_up`, through `xpustat.to_prometheus_hosts`
- Page: fixed column widths so host tables align, a user filter, CSV export, an `older xpustat` badge, a headless-Chrome test of the page in CI
- `xpustat --json --meta` wraps the devices in hostname, time and version; `--json -i N` streams one line per refresh; `--ssh` uses them so hosts show their real hostname
- `xpustat --schema` prints a JSON Schema for the payload; `xpustat.validate_payload`; a test holds every vendor's keys to it
- Deployment material in `deploy/`: Dockerfile, systemd unit, Kubernetes DaemonSet, Grafana dashboard; the docs are published to GitHub Pages by CI
- Fixes: the ssh control socket path on macOS was longer than a Unix socket allows; `~/.local/bin` is on the PATH for remote commands

### 0.6.0
- Web UI: `xpustat --ui` serves a browser page (plus `/json`, `/metrics` and `/cluster`) for this machine or for many hosts with `--ssh`, `--hosts` or `--hosts-file`; `--port`, `--host`, `--no-local`; the server polls the hosts on its own timer and keeps the last snapshot of hosts that stop answering
- Continuous integration: GitHub Actions runs the tests on Ubuntu, macOS and Windows with Python 3.9 and 3.13, builds the sdist and wheel and the docs on every push
- Prometheus: a textual P-state such as `P2` is exported as 2 and other textual states are skipped instead of raising

### 0.5.0
- Host CPU and memory as an opt-in device: `xpustat --cpu`, `query_all(include_cpu=True)`, `stats.cpu`; the `cpu` JSON key appears only when asked, so existing output is unchanged
- Per-process compute utilization (`sm_pct`, from NVML or `nvidia-smi pmon`), full command line, host RSS and CPU, and container or job attribution (`docker`, `containerd`, `podman`, Kubernetes pod, SLURM job) on every process
- NVIDIA and AMD: fan, SM/graphics and memory clocks, encoder/decoder load, ECC counts, P-state or perf level, throttle reasons, PCIe link, power limit and energy (NVML, MI series); `throttled` and `healthy` on every device
- New columns `-F` fan, `-C` clocks, `-E` codec, `-H` health, `-k` container, plus `--full-cmd`, `--id 0,2` and `--print-completion bash|zsh|fish`
- MIG inventory on the `nvidia-smi` path from `nvidia-smi -L`; Jetson engines (NVENC, NVDEC, DLA, ...) and the `nvpmodel` power mode
- Prometheus: fan, clocks, codec, ECC, throttled, healthy, P-state, energy, per-process SM and RSS, `container` label
- The optional `amdsmi` and `nvidia-ml-py` bindings are skipped when they fail to load against the installed driver, instead of breaking `import xpustat`
- New backends: Rebellions (`rbln-stat --json`) and FuriosaAI (`furiosa-smi info/status/ps`), with `RBLN_DEVICES` and `FURIOSA_DEVICES` honoured; written from the tools' JSON schemas, awaiting a hardware run
- Sole author: Salah Eddine Bekhouche; Hichem Telli is acknowledged for testing the Ascend backend
- Apple Silicon GPU temperature, GPU power and ANE power without sudo (SMC and IOReport, in-process); the CPU row gets temperature and power on macOS too
- `xpustat --doctor` explains every backend: tool path, probe answer, native binding, env vars, device count, errors
- Cluster view: `--hosts` reads other exporters' new `/json` endpoint, `--ssh` runs xpustat over ssh; both render one table with a host column and support `--json` and `-i`
- `--record FILE` writes one JSON frame per line (gzip optional); `--replay FILE` renders a recording
- Windows: verified natively on Windows 11 (CPU row, JSON, doctor); the CPU model comes from the registry and the console is switched to UTF-8 for the table glyphs

### 0.4.0
- NVIDIA Jetson backend (`jetson`) via `tegrastats`; MIG instances on the NVML path (`gpu.mig_instances`)
- `xpustat --select N` prints the vendor's visible-devices assignment; `visible_devices_env()` is the library form
- `TPU_VISIBLE_CHIPS`, `TT_VISIBLE_DEVICES` and `NEURON_RT_VISIBLE_CORES` (core ranges) are honoured
- `ray_resource` and `k8s_resource` on every device
- Plugin backends through the `xpustat.backends` entry point and `register_backend()`
- `query_all(max_age=...)` and `--cache-ttl` for the Prometheus exporter

### 0.3.0
- Apple Silicon GPU support (`apple` backend) read in-process from IOKit (~2 ms, `ioreg` fallback), no root required; tested on Apple M5
- `-A` shows the GPU core count for Apple devices (e.g. `10-core`)
- Fix: vendor collections now support index access (`stats.amd[0]`), as documented
- Faster subprocess fallbacks: the `nvidia-smi` and `amd-smi` invocations now run concurrently
- Watch mode no longer swallows errors silently
- Fix: process lines now render as `user:command/pid` instead of running user and command together
- The `nvidia` / `fast` extras now pull `nvidia-ml-py` (the official NVML bindings) instead of the deprecated `pynvml` package
- New backends: AWS Neuron (`neuron-ls`), Google Cloud TPU (`tpu-info`), Tenstorrent (`tt-smi`)
- Vendor-neutral device fields: `vendor`, `device_index`, `mem_free_mb`, `framework_index`, `torch_device`
- `xpustat.pick_device()` picks the least-loaded device(s), honouring `*_VISIBLE_DEVICES`
- Prometheus export: `--prometheus`, `--serve-prometheus PORT`, and `xpustat.to_prometheus()`

### 0.2.0
- Fix AMD GPUs not being detected when `amd-smi` reports `"N/A"` sections or idle GPUs (e.g. ROCm 10 with an iGPU present)
- Flicker-free watch mode: frames are redrawn in place on the alternate screen

### 0.1.0
- Initial release
- Support for NVIDIA, AMD, Intel Gaudi, Intel Arc/GPU, Huawei Ascend, Hygon DCU, Cambricon MLU, Moore Threads
