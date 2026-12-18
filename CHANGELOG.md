# Changelog

## Unreleased
- `xpustat mcp`: `find_free_devices` takes `by` (as `--select --by`), `get_alerts` takes `throttled=false` (as `--no-alert-throttle`), `get_capabilities` returns the `--doctor` notes, process rows carry the Kubernetes namespace and pod, and the server takes `--ssh-command`. `docs/mcp.md` named a `--web` flag that does not exist; it is `--ui`
- Kubernetes: processes carry `namespace`, `pod` and the container name, read from the cgroup and the kubelet's `/var/log` links (no API access); Prometheus adds them as labels and a per-pod `xpustat_pod_memory_bytes`; `--no-process-metrics` leaves out the per-PID series. The pod of a process was not found with the systemd cgroup driver or CRI-O, and with containerd the pod UID was dropped. The DaemonSet mounts `/var/log/pods` and `/var/log/containers` read-only
- Prometheus: `uuid` is a label on every device series, not only on `xpustat_device_info`; `xpustat_ecc_uncorrected_total` and `xpustat_ecc_corrected_total` are typed `counter` instead of `gauge`
- Windows: AMD and Intel GPUs are listed through DXGI and the WDDM performance counters (`backend = "wddm"`): name, memory, utilization and, on AMD, processes with their GPU memory; no temperature or power. Before, a Windows PC with an AMD or Intel GPU showed "no accelerators detected"
- AMD: on the `amdsmi` path, a GPU with a running process was named after that process
- AMD: `power_limit_w` falls back to the hwmon `power1_cap` when `amd-smi` hides its limit (MI300X VF); `driver_version` on AMD
- `xpustat.read()` on AMD keeps amdsmi initialised and the device handle open, like NVML on NVIDIA, instead of running the full AMD query each call
- Tested on an AMD Instinct MI300X VF with ROCm 10.2.0 and amd-smi 27.2.0 (its recorded output is a test fixture) and on 2× Tesla T4 (Kaggle)

## 0.8.0
- `xpustat mcp`: a read-only Model Context Protocol server over stdio, so AI agents can find free devices, list devices, processes and alerts, and read history, locally and on the hosts given at start-up; `pip install "xpustat[mcp]"` (Python 3.10+)
- Energy counters on more vendors: `energy_j` on Intel GPUs (`xpu-smi` metric 8, with utilization, power and temperature from the same call) and on Apple Silicon (IOReport, counted from the first reading in the process), besides NVIDIA and AMD
- `Monitor.energy_j()`: energy per device over a run, from the counter when the device has one, otherwise power integrated over the samples (trapezoid rule) and marked `estimated`
- `xpustat.read("cuda:0", fields=...)` reads a few fields of one device; on NVIDIA it keeps NVML open between calls. `monitor(device=...)` samples through it down to 10 ms
- `to_dict(redact=True)` and `to_json(redact=True)` drop the hostname, processes (PIDs, users, command lines, containers), UUIDs, serials and bus IDs; `device.identity()` gives vendor, name, memory, driver version, power limit and compute capability
- NVIDIA reports `driver_version`
- The package ships `py.typed`, so type checkers read its annotations; `to_json(indent=None)` and the optional `XPUStatCollection` arguments are typed as such

## 0.7.3
- A hung or slow backend no longer freezes xpustat: `query_all()` waits at most `timeout` seconds (new parameter, 30 by default) and a backend that misses it gives its last result marked stale; a backend still hung is not started again until it returns. `--doctor` keeps the same deadline
- A backend that raises is no longer silent: `stats.backend_status` holds `ok`, `ms`, `error` and `stale` per backend, `--json --meta` adds `backend_errors` (in the schema) when a backend failed, and the table prints one line per failed backend
- `--replay FILE.sqlite` opens the file read-only
- The version history moved from the README to this file
- Releases are uploaded to PyPI by a GitHub workflow (trusted publishing) from the files attached to the GitHub release

## 0.7.2
- Google TPU works with `tpu-info` 0.14: the backend reads the `tpu_info` Python package first and the `tpu-info` tables as a fallback (the JSON mode it used is gone); tested on a Cloud TPU v5e. Without a framework on the chip, utilization is unknown (`runtime_metrics: false`), not 0 %
- `xpustat --capture [DIR]` saves the raw output of every vendor tool, the parsed result, the doctor report and the platform in a zip for hardware reports; hostname, login and process owners are redacted
- README: a demo GIF, a comparison table with gpustat, nvitop, nvtop and all-smi, and what "XPU" means here

## 0.7.1
- Bug-fix release from a line-by-line review of the whole code base; every fix has a regression test (199 tests)
- Security: the web UI escapes the ECC count from remote JSON (stored XSS), a loopback UI rejects foreign `Host` headers (DNS rebinding), `ssh` gets `--` before the host, and untrusted names are stripped of control characters in the terminal
- Per-process CPU was always 0 %; `xpustat.monitor()` stopped after 1000 samples; a silent ssh session showed its host as live, and `xpustat_host_up` was 1 for a stale host
- Huawei `npu-smi` fallback: no phantom devices from the process table, HBM instead of the empty DDR column on 910B, `NA` power handled; NVIDIA GPUs with `[N/A]` memory (GB10) and R470 drivers; AMD ROCm 6.0–6.3 JSON, native fan rpm, hotspot fallback; no Windows load average; RAPL over every socket
- Alerts: a failed webhook POST is retried, warning to critical is sent at once, and a cleared alert is re-sent only after five minutes clear; `pick_remote` and `torch_device` fixes for Huawei, Neuron and UUID `CUDA_VISIBLE_DEVICES`
- Tenstorrent tested on Blackhole p300c, by Taylor Singletary; issue forms and a pull-request template; `ruff` in CI

## 0.7.0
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

## 0.6.0
- Web UI: `xpustat --ui` serves a browser page (plus `/json`, `/metrics` and `/cluster`) for this machine or for many hosts with `--ssh`, `--hosts` or `--hosts-file`; `--port`, `--host`, `--no-local`; the server polls the hosts on its own timer and keeps the last snapshot of hosts that stop answering
- Continuous integration: GitHub Actions runs the tests on Ubuntu, macOS and Windows with Python 3.9 and 3.13, builds the sdist and wheel and the docs on every push
- Prometheus: a textual P-state such as `P2` is exported as 2 and other textual states are skipped instead of raising

## 0.5.0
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

## 0.4.0
- NVIDIA Jetson backend (`jetson`) via `tegrastats`; MIG instances on the NVML path (`gpu.mig_instances`)
- `xpustat --select N` prints the vendor's visible-devices assignment; `visible_devices_env()` is the library form
- `TPU_VISIBLE_CHIPS`, `TT_VISIBLE_DEVICES` and `NEURON_RT_VISIBLE_CORES` (core ranges) are honoured
- `ray_resource` and `k8s_resource` on every device
- Plugin backends through the `xpustat.backends` entry point and `register_backend()`
- `query_all(max_age=...)` and `--cache-ttl` for the Prometheus exporter

## 0.3.0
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

## 0.2.0
- Fix AMD GPUs not being detected when `amd-smi` reports `"N/A"` sections or idle GPUs (e.g. ROCm 10 with an iGPU present)
- Flicker-free watch mode: frames are redrawn in place on the alternate screen

## 0.1.0
- Initial release
- Support for NVIDIA, AMD, Intel Gaudi, Intel Arc/GPU, Huawei Ascend, Hygon DCU, Cambricon MLU, Moore Threads
