# Backends

One section per vendor: the command xpustat runs, the fields it fills, what it cannot report, and whether it has been run on real hardware. Every backend follows the same contract: `new_query()` returns an empty collection when the tool is absent or fails, and never raises.

Status legend: **tested** means run on the named hardware by the authors; **untested** means implemented from the tool's documented output and waiting for a hardware report. Run the matching script in `vendor_devices_tests/` and open an issue with its output to move a backend to tested.

## NVIDIA

| | |
|---|---|
| Key | `nvidia` |
| Status | tested on NVIDIA L4 (compute capability 8.9), TITAN V (7.0) and 2× Tesla T4 (7.5, driver 580.178, Kaggle) |
| Fast path | `nvidia-ml-py` (NVML) when importable |
| Fallback | `nvidia-smi --query-gpu=index,uuid,name,compute_cap,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit --format=csv,noheader,nounits` and `nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader,nounits`, run concurrently |
| Fields | `uuid`, `cuda_cc`, `util_pct`, `temp_c`, `power_w`, `power_limit_w`, fan, SM and memory clocks, encoder/decoder load, ECC counts, P-state, throttle reasons, PCIe link, energy (NVML only); per process: memory, SM/memory/codec utilization, command line, RSS, container |

On a seven-GPU host, the two `nvidia-smi` calls take about 154 ms and 97 ms; running them concurrently brought the query from 246 ms to 172 ms. The NVML path took 123 ms on the same host. The extended fields come from a third `nvidia-smi --query-gpu` call kept separate from the base one, so a driver that rejects a newer field loses only those columns, and per-process utilization from `nvidia-smi pmon -c 1`; both run in the same concurrent batch. A driver that rejects `compute_cap` in the base query (R470 and older) gets the query again without it, and `cuda_cc` is then `None`. Memory that `nvidia-smi` prints as `[N/A]` (unified-memory parts such as the DGX Spark GB10) reads 0 and the GPU is still listed. NVML memory uses `nvmlMemory_v2` when the binding and driver support it, so `mem_used_mb` excludes driver-reserved memory as `nvidia-smi` does; older bindings fall back to the v1 call. `throttled` is `None` when the driver does not report throttle reasons. On the NVML path, `nvmlDeviceGetProcessUtilization` returns samples only for recently active processes, so `sm_pct` can be `None` for an idle one.

On 2× Tesla T4 (Kaggle, NVML path), one process spanning both GPUs shows under each with its own memory, utilization and the container's PIDs; xpustat and `nvidia-smi` differ by 1 MiB on memory used because xpustat floors bytes to MiB. Under load the T4 shows the `power_cap` throttle reason at 67 of 70 W.

On the NVML path, a GPU in MIG mode also lists its compute instances in `mig_instances`, each with its `MIG-` UUID, GPU-instance and compute-instance ids, memory and processes. The `nvidia-smi` path lists them from `nvidia-smi -L` with the profile name and UUID only; memory used is 0 and the total is read from the profile name. This was written from the NVML API and has not been run on a MIG-enabled GPU; the L4 used for testing does not support MIG.

## NVIDIA Jetson

| | |
|---|---|
| Key | `jetson` |
| Status | untested; parsers written from published `tegrastats` lines of Nano, Xavier and Orin |
| Command | `tegrastats --interval 200`, first line, then stopped |
| Fields | shared RAM used/total, `util_pct` from `GR3D_FREQ`, `temp_c` from `gpu@..C`, `power_w` from the first of `VDD_GPU_SOC`, `VDD_CPU_GPU_CV`, `POM_5V_GPU`, `GPU` present, recorded in `power_rail`; `engines` from the NVENC, NVDEC, NVJPG, DLA, PVA and EMC tokens; `power_mode` from `nvpmodel -q` |

The module name is read from `/proc/device-tree/model`. The backend only runs on a host with `/etc/nv_tegra_release` or a Jetson model string, and never when `nvidia-smi` exists, so a GPU is listed once. There is no per-process memory. On Orin Nano the GPU shares its rail with the CPU, so `power_w` is the combined figure and `power_rail` says so.

## AMD

| | |
|---|---|
| Key | `amd` |
| Status | tested on Radeon RX 7900 XTX (gfx1100) and Radeon AI PRO R9700 (gfx1201) with amd-smi 27.0.0 on ROCm 10.0.0, and on an Instinct MI300X VF (gfx942) with amd-smi 27.2.0 on ROCm 10.2.0; on Windows, tested through WDDM on the RX 7900 XTX (Windows 11) |
| Fast path | `amdsmi` Python bindings when importable |
| Fallback | `amd-smi static --json`, `amd-smi metric --json` and `amd-smi process --json`, run concurrently |
| Windows | DXGI and the WDDM performance counters (`backend = "wddm"`), see [Windows](#windows) |
| Fields | `gfx_target`, `util_pct`, `temp_c` (edge, else hotspot), `power_w` (socket power), fan percent and rpm, graphics and memory clocks, memory-controller activity, hotspot and VRAM temperatures, ECC counts, `throttled` from `power.throttle_status`, perf level, PCIe generation and width, power limit, energy on cards that report it, BDF; per-process VRAM, command line, RSS, container |

On the MI300X VF (AMD Developer Cloud), `amd-smi` 27.2 hides `--limit` and `--energy`. The power limit then comes from hwmon `power1_cap`, and `energy_j` is available only through the `amdsmi` binding. Over a 25 s load, the counter's difference agreed with integrated power to within 0.4 %. The recorded output is a test fixture, `tests/data/amd_mi300x_vf_rocm10.2.json`.

Both JSON shapes of `amd-smi` are read: `{"gpu_data": [...]}` and the top-level list printed by ROCm 6.0 to 6.3. On the `amdsmi` path, `fan_rpm` comes from `amdsmi_get_gpu_fan_rpms` and `fan_pct` from the relative fan speed over its maximum. Each `amd-smi` call takes about 150 to 165 ms on ROCm 10; concurrent execution brought the query from 460 ms to 167 ms. Sections that `amd-smi` reports as `"N/A"` (for example `usage` on an integrated GPU) are tolerated, which is why an APU shows `N/A` for utilization rather than being dropped.

## Intel Gaudi

| | |
|---|---|
| Key | `gaudi` |
| Status | untested |
| Command | `hl-smi -Q index,name,memory.used,memory.total -f csv,noheader,nounits` |
| Fields | memory only |

## Intel Arc and Data Center GPU

| | |
|---|---|
| Key | `intel` |
| Status | untested |
| Command | `xpu-smi discovery -j` to list devices, then one sample per device with `xpu-smi dump -d <id> -m 0,1,3,8,18 -n 1` (utilization, power, core temperature, energy consumed, memory used), and `xpu-smi discovery -d <id>` for the total memory |
| Windows | DXGI and the WDDM performance counters, see [Windows](#windows); untested |
| Fields | memory, `util_pct`, `power_w`, `temp_c`, `energy_j` (on Windows: memory and `util_pct`) |

Intel released XPU Manager 2.0 in 2026 with the same `xpu-smi` command name; the backend was written against the 1.x output and has not been checked against 2.0.

## Windows

AMD and Intel ship `amd-smi`, `amdsmi` and `xpu-smi` for Linux only. On Windows, the `amd` and `intel` backends read what Windows itself keeps for every GPU:

- **DXGI** (`IDXGIFactory1::EnumAdapters1`) gives the name, PCI vendor id, dedicated VRAM and the adapter LUID.
- **The PDH counters** `GPU Adapter Memory`, `GPU Engine` and `GPU Process Memory` give memory used, utilization and per-process memory. Their instance names carry the same LUID.

How the values are computed:
- **Utilization** is the busiest engine, summed over processes, as Task Manager shows it.
- **Processes** using at least 1 MB of dedicated memory are listed (AMD only for now), with their busiest engine as `sm_pct`. Every app that draws on screen counts as a GPU process on Windows, so the terminal table leaves out those under 64 MB (`WIN_MIN_PROC_MB` in `xpustat.cli`). `--json` keeps all of them.
- **Temperature, power and energy are missing.** WDDM has none of them, so they are `None`.

Which GPUs are read:
- NVIDIA GPUs are left to NVML.
- The Microsoft Basic Render Driver is skipped.

Everything goes through `ctypes`, with no extra dependency. The counter query stays open between calls: the first query in a process takes about 1.1 s while Windows sets up the counters, and later ones about 3 ms. Do not use `Win32_VideoController.AdapterRAM` for the total: it is a 32-bit field and reports 4 GB for a 24 GB card.

## Huawei Ascend

| | |
|---|---|
| Key | `huawei` |
| Status | tested on Ascend 910B2 |
| Preferred | `ascend-dmi -i --format json` when `ascend-dmi` is present |
| Fallback | `npu-smi info`, then `npu-smi info -t <type> -i <id>` per NPU for the detail tables |
| Fields | `npu_id`, `chip_id`, `health`, `temp_c`, `power_w`, `ai_core_pct`, `card_type` |

The `npu-smi info` fallback reads memory from the last used/total pair of the second device row: HBM on 910 and 910B, `Memory-Usage` on 310 cards. Parsing stops at the process table. A power column printed as `NA` or `-` (310P) gives `power_w` `None`; a temperature or AI Core value that is missing is `None`, not 0. An `ascend-dmi` entry with an unreadable id is skipped, and when none is left the `npu-smi` fallback runs.

Devices are addressed as `npu:chip` in the CLI and in `index_label`. A `health` value other than `OK` is shown in red next to the device line.

## Hygon DCU

| | |
|---|---|
| Key | `hygon` |
| Status | untested |
| Command | `hy-smi --showproductname --showmeminfo vram --json`; several candidate paths are searched when `hy-smi` is not on `PATH` |
| Fields | memory only |

## Cambricon MLU

| | |
|---|---|
| Key | `cambricon` |
| Status | untested |
| Command | `cnmon info` (also looked for at `/usr/local/neuware/bin/cnmon`) |
| Fields | `card_id`, `chip_id`, memory |

## Moore Threads

| | |
|---|---|
| Key | `moorethreads` |
| Status | untested |
| Command | `mthreads-gmi` |
| Fields | memory, parsed from the `UsedMiB(TotalMiB)` column |

## Apple

| | |
|---|---|
| Key | `apple` |
| Status | tested on Apple M5 (10-core GPU), macOS 26 |
| Fast path | IOKit through `ctypes`: `IOServiceGetMatchingServices` on the `IOAccelerator` class, properties read with `IORegistryEntryCreateCFProperties` |
| Fallback | `ioreg -r -c IOAccelerator -a -d 1` |
| Fields | `gpu_cores`, `unified_memory`, `util_pct` (`Device Utilization %`), `temp_c` (SMC), `power_w` and `ane_power_w` (IOReport) |

The in-process read takes about 2 ms against 25 ms for `ioreg`; a loop of 5,000 queries showed no memory growth, so the CoreFoundation objects are released correctly. Apple Silicon shares memory with the CPU: `mem_total_mb` is the machine's RAM, `mem_used_mb` is the `In use system memory` figure of the GPU driver, and `mem_free_mb` is the memory the OS can still allocate (`psutil.virtual_memory().available`). A discrete GPU in an Intel Mac reports its VRAM from `vramUsedBytes` and `vramFreeBytes` instead. Temperature and power are read in-process without root: GPU temperature is the mean of the SMC `Tg..` sensors, GPU and ANE power come from the IOReport `Energy Model` energy counters sampled over a short interval (the first call in a process samples for 0.1 s; later calls use the delta since the previous call). The matching SMC key names are enumerated once (about 0.4 s) and cached under `~/Library/Caches/xpustat/`. The CPU row uses the same sources for its temperature and power on macOS. Per-process GPU usage remains root-only. The backend returns empty on any platform other than macOS.

## AWS Neuron

| | |
|---|---|
| Key | `neuron` |
| Status | untested; written from the `neuron-ls --json-output` schema in the Neuron documentation |
| Command | `neuron-ls --json-output` (also looked for at `/opt/aws/neuron/bin/neuron-ls`) |
| Fields | `neuron_device`, `nc_count`, `bdf`, `mem_total_mb` from `memory_size`, processes from `neuron_processes` |

`neuron-ls` reports inventory and attached processes, not live memory usage; that comes only from the streaming `neuron-monitor` daemon. `mem_used_mb` is therefore 0 and `util_pct` is `None`. The device name is built as `AWS Neuron (<n> NeuronCores)` because `neuron-ls` does not include the chip generation in its JSON. When `neuroncore_ids` is absent, the global core ids are derived from `nc_count` as consecutive ranges in device order, so `NEURON_RT_VISIBLE_CORES` still lists them.

## Google Cloud TPU

| | |
|---|---|
| Key | `tpu` |
| Status | tested on TPU v5e (Colab, `tpu-info` 0.14.2, libtpu 0.0.50) |
| Source | the `tpu_info` Python package when it imports, otherwise the tables printed by `tpu-info` |
| Fields | `device_id`, `device_path`, `mem_used_mb` / `mem_total_mb` (HBM), `util_pct` (duty cycle), `runtime_metrics`, one process per chip |

`tpu_info` is the library behind the `tpu-info` command (`pip install tpu-info`). Through it the backend reads the chip type and count (`device.get_local_chips`), the device file (`device.chip_path`), the PID holding each chip (`device.get_chip_owners`) and per-device HBM bytes and duty cycle (`metrics.get_chip_usage`); devices of a chip with several (v2, v3) are summed. When the package does not import, it runs `tpu-info` and parses its `TPU Chips` and `TPU Runtime Utilization` tables. Earlier `tpu-info` releases printed different output; the old `--format json dashboard` call does not exist in 0.14.

The usage numbers come from libtpu inside the process that runs on the TPU, so they exist only while a framework (JAX, PyTorch/XLA) holds the chip. Without one the chip is still listed, with `runtime_metrics: false`, `util_pct: null` and no memory in use; through `tpu_info` the HBM size still comes from the chip type. The process that owns the chip cannot look up its own PID through `tpu_info`, so a monitor inside the training process lists no process. The name is `TPU <type>` (`TPU v5e`), or `Cloud TPU` when the type is unknown.

## CPU

| | |
|---|---|
| Key | `cpu` |
| Status | tested on Apple M5 (macOS), AMD Ryzen and Intel Xeon hosts (Linux) |
| Source | `psutil`, plus `/proc/cpuinfo`, `sysctl`, `/sys/class/powercap` (RAPL), `/sys/fs/cgroup` and `/sys/devices/system/node` where present |
| Fields | model, ISA, physical and logical cores, `4P+6E` layout on Apple Silicon, sockets, NUMA nodes, frequency, utilization total and per core, load average (not on Windows, where `psutil` only emulates one), RAM used/total/available, swap, temperature (Linux sensors), package power (Linux RAPL when the counter is readable, summed over every socket), cgroup v2 CPU and memory limits, top processes by resident memory |

Opt-in only: `query_all(include_cpu=True)` or `xpustat --cpu`. The first utilization reading in a process samples for 0.1 s; later readings use the delta since the previous call. Temperature and power are `None` on macOS and on hosts whose RAPL counter is root-only. On Linux the backend never needs root.

## Rebellions

| | |
|---|---|
| Key | `rebellions` |
| Status | untested; written from the `rbln-stat --json` schema as consumed by the all-smi project |
| Command | `rbln-stat --json` (`rbln-smi` on older SDKs) |
| Fields | name, UUID, device node, bus id, firmware, memory from `memory.used` / `memory.total` (bytes), `util`, temperature, card power (from microwatts), P-state, status; processes from `contexts` with allocation and utilization |

ATOM Max boards list one entry per die; each repeats the card's power figure. Values arrive as strings with units and are parsed numerically.

## FuriosaAI

| | |
|---|---|
| Key | `furiosa` |
| Status | untested; written from the `furiosa-smi` JSON schema as consumed by the all-smi project |
| Command | `furiosa-smi info`, `status` and `ps`, with `--format json` (RNGD) or `--output json` (Warboy), run concurrently |
| Fields | arch, UUID, serial, firmware, bus id, temperature, power, core clock, governor from `info`; DRAM used/total, liveness and per-processing-element utilization from `status`; processes from `ps` |

`util_pct` is the mean over the processing elements; `pe_util_pct` keeps the individual values.

## Plugin backends

Any package can add a vendor by exposing a collection class through the `xpustat.backends` entry point, or at runtime with `xpustat.register_backend(name, cls)`. The class follows the same contract as the built-ins; see [Contributing](contributing.md#plugin-backends). A plugin vendor appears in `query_all`, `to_dict`, the CLI (with a generic label) and the Prometheus exporter without further wiring.

## Tenstorrent

| | |
|---|---|
| Key | `tenstorrent` |
| Status | tested on Blackhole (4 × p300c, `tt-smi` 6.7.0); Wormhole untested |
| Command | `tt-smi -s --snapshot_no_tty` |
| Fields | `tt_device`, `bus_id`, `board_id`, `temp_c` from `asic_temperature`, `power_w`, `board_power_w`, `aiclk_mhz`, processes matched by their `device` field |

`tt-smi` reports telemetry and processes, not DRAM usage, so the memory fields are 0 and the CLI shows the memory column as `N/A`. `tt-smi` lists its own snapshot process under every device; xpustat drops any `tt-smi` process. The device name is `Tenstorrent <board_type>`, for example `Tenstorrent n150 L`.
