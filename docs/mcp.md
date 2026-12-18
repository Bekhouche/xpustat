# AI agents (MCP)

`xpustat mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server. An AI agent such as Claude Code, Claude Desktop, VS Code or Cursor can use it to ask:
- which accelerators exist and which are free;
- who is using them;
- how they behaved over time.

It covers this machine and any hosts you name when the server starts.

## Install and connect

The MCP SDK needs Python 3.10 or later.

```bash
pip install "xpustat[mcp]"
claude mcp add xpustat -- xpustat mcp
claude mcp add xpustat -- xpustat mcp --ssh node1 node2 --history-file ~/xpustat.sqlite
```

For other clients, run `xpustat mcp` as a stdio server. In a JSON client config it looks like this:

```json
{"mcpServers": {"xpustat": {"command": "xpustat", "args": ["mcp"]}}}
```

| Option | Meaning |
|---|---|
| `--ssh HOST ...` | hosts reached over ssh (`xpustat --json --meta` runs there) |
| `--hosts URL ...` | hosts running `xpustat --ui` or `--serve-prometheus` |
| `--hosts-file FILE` | more hosts, one per line |
| `--history-file FILE` | the SQLite file written by `xpustat --ui --history-file`, for `query_history` |
| `--cpu` | include the host CPU and memory as a device |
| `--ssh-command CMD` | command to run over ssh instead of `xpustat --json --meta`, e.g. `~/venv/bin/xpustat --json --meta` |
| `--timeout S` | seconds per remote host (15 by default) |

## Tools

| Tool | Returns |
|---|---|
| `find_free_devices` | devices ranked by free memory (`by`: `mem_free`, `mem_used`, `util` or `index`, as `--select --by`), optionally filtered by `count`, `min_free_mb`, `max_util_pct`, `vendor` and `host`. Each comes with the environment variable to set (`CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `ASCEND_RT_VISIBLE_DEVICES`, ... per vendor) and the torch device |
| `list_devices` | one compact row per accelerator; `detail=true` for every field, the UUID included |
| `get_device` | every field of one device and its processes |
| `list_processes` | processes using accelerators, largest device memory first, with the container and, on Kubernetes, the namespace and pod |
| `get_alerts` | active alerts: temperature, ECC errors, throttling (`throttled=false` leaves it out, as `--no-alert-throttle`), unhealthy devices, low free memory, unreachable or stale hosts |
| `list_hosts` | the configured hosts |
| `get_capabilities` | which vendor tools and bindings are installed, with the `--doctor` notes (such as what the Windows backend cannot read) |
| `query_history` | one metric of one device over a time window, downsampled, with min, max and mean |

The resource `xpustat://schema` is the JSON Schema of the device payload.

## Safety

- **Read-only.** Every tool only reads: nothing kills a process, resets a device or runs a shell command.
- **Fixed hosts.** The model can only name hosts given on the command line.
- **Checked devices.** Device ids are matched against the devices that were found.
- **Untrusted text is cleaned.** Process, user, container and host names come from other users, so they are stripped of control and bidi characters and cut to a fixed length.
- **Command lines on request.** Full command lines are returned only when asked for.
- **Bounded output.** Lists are capped, and history is downsampled on the server.
- **No network listener.** The server runs over stdio, so nothing listens on the network.
