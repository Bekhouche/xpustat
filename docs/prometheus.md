# Prometheus

xpustat can act as a Prometheus exporter for every vendor from one process, which avoids running `dcgm-exporter` for NVIDIA and a second exporter for AMD on a mixed host. There are no extra dependencies; the server is the standard library's `http.server`.

## Running it

```bash
xpustat --serve-prometheus 9400
```

This serves `http://0.0.0.0:9400/metrics` until interrupted. Every scrape runs a fresh `query_all()` unless `--cache-ttl SECS` is given, in which case a result up to that old is reused, so the values are as current as the vendor tools allow; on the machines used for testing a query takes between 4 ms (Apple, in-process) and 170 ms (AMD or NVIDIA through the vendor command). A vendor query that raises produces an HTTP 500 with the error in the body, and the server stays up.

Port 9400 is the dcgm-exporter convention; any port works, and `--host ADDR` changes the bind address. `/json` returns `to_json(metadata=True)`, which `xpustat --hosts` reads for the cluster view. Any other path returns 404. `xpustat --ui` serves the same `/metrics` and `/json` plus the [browser page](web-ui.md), so a node needs only one of the two.

```bash
xpustat --prometheus          # print the same text once and exit
```

From Python:

```python
import xpustat

text = xpustat.to_prometheus(xpustat.query_all())   # the exposition text
xpustat.prometheus.serve(port=9400, host="0.0.0.0")  # blocks
```

`serve` accepts a `query` callable for embedding in a larger exporter. An IPv6 `host` such as `::` binds an IPv6 socket.

## One scrape for a cluster

`xpustat --ui --ssh node1 node2 ...` (or `--hosts`, `--hosts-file`) exports every host on its `/metrics` with a `host` label on each sample, plus `xpustat_host_up{host}` and `xpustat_host_stale{host}`. `xpustat_host_up` is 0 for a host whose last poll failed, stale or not; a stale host still exports its last good snapshot, with `xpustat_host_stale` 1. When two entries report the same hostname, the later ones are labelled with the address they were reached at, so no series is exported twice. The collector polls the hosts on its own timer, so Prometheus scrapes one target and the nodes need only xpustat and ssh access. `deploy/grafana-dashboard.json` uses that `host` label.

## Scrape configuration

```yaml
scrape_configs:
  - job_name: xpustat
    scrape_interval: 15s
    static_configs:
      - targets: ["gpu-host-1:9400", "gpu-host-2:9400"]
```

## Metrics

The metrics ending in `_total` (ECC errors, energy) are counters; all the others are gauges. The device labels are `vendor`, `index`, `name` and, when the backend reports one (NVIDIA, Rebellions, FuriosaAI), `uuid`; `index` is the display index, `0:1` for vendors addressed as card:chip, and it changes when devices are hidden or reordered, so join or alert on `uuid` where it exists. MIG instances are exported as devices of their own with `index` of the form `parent/gi.ci`, `name` of the form `MIG 1g.10gb` and their `MIG-` UUID as `uuid`, by the local and the cluster exporter alike; `xpustat_scrape_devices` counts parent GPUs only.

| Metric | Labels | Meaning |
|---|---|---|
| `xpustat_device_info` | device labels plus `arch`, `torch_device` | always 1; carries the static labels |
| `xpustat_memory_used_bytes` | device | memory in use |
| `xpustat_memory_total_bytes` | device | total memory; system RAM for Apple unified memory |
| `xpustat_memory_free_bytes` | device | free memory |
| `xpustat_utilization_percent` | device | compute utilization, 0 to 100; omitted when the vendor does not report it |
| `xpustat_temperature_celsius` | device | omitted when not reported |
| `xpustat_power_watts` | device | omitted when not reported |
| `xpustat_fan_percent` | device | fan speed; omitted when not reported |
| `xpustat_clock_sm_mhz`, `xpustat_clock_mem_mhz` | device | SM/graphics and memory clocks |
| `xpustat_encoder_percent`, `xpustat_decoder_percent` | device | video codec utilization |
| `xpustat_ecc_uncorrected_total`, `xpustat_ecc_corrected_total` | device | volatile ECC counts since the driver loaded |
| `xpustat_throttled`, `xpustat_healthy` | device | 0 or 1; `healthy` is 0 on uncorrected ECC errors or a hardware slowdown |
| `xpustat_pstate` | device | NVIDIA performance state, 0 busy to 15 idle |
| `xpustat_energy_joules_total` | device | counter; NVIDIA through NVML, AMD MI series |
| `xpustat_process_memory_bytes` | device plus `pid`, `user`, `command`, `container`, `namespace`, `pod` | per-process device memory; only processes with a known memory figure |
| `xpustat_process_sm_percent` | process labels | per-process compute utilization (NVIDIA) |
| `xpustat_process_rss_bytes` | process labels | per-process host resident memory |
| `xpustat_process_count` | device | number of processes on the device, including those without a memory figure |
| `xpustat_pod_memory_bytes` | device plus `namespace`, `pod` | device memory of a Kubernetes pod, summed over its processes |
| `xpustat_scrape_devices` | `vendor` | devices seen per vendor, including 0 for vendors not present |

Memory is converted from the MB values of the API to bytes. Utilization, fan, encoder and decoder are percentages (0-100), and clocks are in MHz. dcgm-exporter moved to ratios and hertz in 4.9.0, so its utilization is not on the same scale as `xpustat_utilization_percent`.

Example output from an NVIDIA host:

```
# HELP xpustat_device_info Static device information; value is always 1.
# TYPE xpustat_device_info gauge
xpustat_device_info{vendor="nvidia",index="0",name="NVIDIA L4",arch="8.9",torch_device="cuda:0",uuid="GPU-33e0a3e4-1cd8-aa3c-bbfc-2718461c2a32"} 1
# HELP xpustat_memory_used_bytes Device memory in use.
# TYPE xpustat_memory_used_bytes gauge
xpustat_memory_used_bytes{vendor="nvidia",index="0",name="NVIDIA L4",uuid="GPU-33e0a3e4-1cd8-aa3c-bbfc-2718461c2a32"} 6173163520
```

## Kubernetes

On a Kubernetes node, xpustat reads the pod UID and the container ID of each process from `/proc/<pid>/cgroup` (cgroupfs and systemd drivers, containerd and CRI-O) and their names from the kubelet's log links: `/var/log/containers/<pod>_<namespace>_<container>-<id>.log` and `/var/log/pods/<namespace>_<pod>_<uid>/`. The process series then carry `namespace`, `pod` and `container` (the Kubernetes container name), and `xpustat_pod_memory_bytes` sums the device memory per pod. No Kubernetes API access is needed. The exporter needs `hostPID: true` and read-only mounts of `/var/log/pods` and `/var/log/containers`, as in `deploy/k8s-daemonset.yaml`. Without the mounts, `pod` is the pod UID, `namespace` is absent and `container` keeps the runtime ID (`containerd:<id>`). The listing is read again when an unknown container appears, at most every 5 s.

## Grafana

A per-device memory panel is `xpustat_memory_used_bytes / xpustat_memory_total_bytes`. A per-user panel is `sum by (user) (xpustat_process_memory_bytes)`; a per-container panel is the same with `by (container)`, and a per-pod panel is `sum by (namespace, pod) (xpustat_pod_memory_bytes)`. An alert on `xpustat_healthy == 0` or `increase(xpustat_ecc_uncorrected_total[1h]) > 0` catches failing memory; `rate(xpustat_energy_joules_total[5m])` is average power. Join `xpustat_device_info` on `vendor, index, name` (and `uuid` where present) to display the architecture or the `torch_device` string next to a series.

## Limitations

- Every process gets its own series, so on a busy node the per-process series grow without bound over time. `--no-process-metrics` leaves them out and keeps `xpustat_process_count` and `xpustat_pod_memory_bytes`.
- The exporter is a snapshot per scrape unless `--cache-ttl` is set, so a very short `scrape_interval` on a host where the vendor command is slow adds that much load to the vendor tool.
- There is no TLS and no authentication. Put the port behind a reverse proxy or a firewall rule if the host is reachable from outside the monitoring network.
- The `name` label is the vendor's device string and can contain spaces; it is escaped per the exposition format.
