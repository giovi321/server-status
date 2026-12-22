<p align="center">
  <img src="docs/public/assets/logo.svg" alt="server-status" width="120" />
</p>

<h1 align="center">server-status</h1>

<p align="center">
  <a href="https://github.com/giovi321/server-status/actions/workflows/release.yml"><img src="https://github.com/giovi321/server-status/actions/workflows/release.yml/badge.svg" alt="Release"></a>
  <a href="https://github.com/giovi321/server-status/actions/workflows/docs.yml"><img src="https://github.com/giovi321/server-status/actions/workflows/docs.yml/badge.svg" alt="Docs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/go-1.26%2B-blue" alt="Go 1.26+">
</p>

<p align="center">
  <a href="https://giovi321.github.io/server-status/"><img src="https://img.shields.io/badge/Read_the_docs-2563eb?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Read the documentation"></a>
</p>

<div align="center">
<table>
  <tr>
    <td align="center"><a href="https://github.com/giovi321/panopticon"><img src="https://img.shields.io/badge/Panopticon-1f2937?style=for-the-badge&amp;logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNTYgMjU2IiByb2xlPSJpbWciIGFyaWEtbGFiZWw9IlBhbm9wdGljb24iPjxwYXRoIGZpbGw9IiNmY2NhMjEiIGZpbGwtcnVsZT0iZXZlbm9kZCIgZD0iTTE2LjU2IDE1OC41NyBMMTI4IDk0LjIzIEwyMzkuNDQgMTU4LjU3IEwxMjggMjIyLjkxIFogTTYwLjY3IDE1OC41NyBMMTI4IDE5Ny40NCBMMTk1LjMzIDE1OC41NyBMMTI4IDExOS43IFogTTExMC4wMSAxNTguNTcgTDEyOCAxNDAuNTggTDE0NS45OSAxNTguNTcgTDEyOCAxNzYuNTcgWiBNMTM5LjAzIDc0Ljg4IEwxMzkuMDMgMzMuMDkgTDExNi45NyAzMy4wOSBMMTE2Ljk3IDc0Ljg4IFogTTYzLjIyIDEwOC40NCBMMjcuMDMgODcuNTQgTDE2IDEwNi42NCBMNTIuMTkgMTI3LjU0IFogTTIwMy44MSAxMjcuNTQgTDI0MCAxMDYuNjQgTDIyOC45NyA4Ny41NCBMMTkyLjc4IDEwOC40NCBaIi8%2BPC9zdmc%2B" alt="Panopticon"></a><br><sub>The monitoring core it feeds</sub></td>
  </tr>
</table>
</div>

Formerly server-status-go; GitHub redirects the old URLs. Agents on v1.5.1 or earlier still update through that redirect.

If you run more than a couple of Linux boxes, you know the routine: install a monitoring agent on each one, wire up dashboards, and still find out a disk filled up because nobody set an alert for that machine.

server-status is a single static Go binary that ends most of that. Drop it on a host, point it at your MQTT broker, and the server shows up in Home Assistant as its own device with entities for whatever that machine can actually report. A VPS never gets temperature, GPU, or RAID entities it has no data for; a storage box with ZFS and SMART-capable disks gets all of them. Thresholds and notifications live in Home Assistant (or n8n, via the webhook sink), so the agent itself stays a pure state publisher with nothing to tune per host.

It runs on Debian and Ubuntu, amd64 and arm64, with no runtime dependencies.

## Quick start

```bash
curl -fsSL https://raw.githubusercontent.com/giovi321/server-status/main/scripts/install.sh | sudo bash
```

The installer downloads the right release binary for the host's architecture (checksum-verified), asks for the node name and MQTT broker details, writes `/etc/server-status/config.yaml`, installs the systemd unit, and starts the service. Skip the prompts with `--non-interactive`, preset answers via `NODE_NAME`/`MQTT_HOST`/`MQTT_PORT`/`MQTT_USERNAME`/`MQTT_PASSWORD`, or re-prompt later with `... | sudo bash -s -- --reconfigure`.

Want to see what a host would publish before connecting it to a broker?

```bash
./server-status -c /etc/server-status/config.yaml --dump-detected
```

## What it does

From a minimal YAML config, the agent detects what a host can report and publishes only the metrics that have data. Each host becomes one MQTT device in Home Assistant with short, human-readable entity names.

Collectors, all auto-detected:

- CPU usage, memory and swap, load average (1/5/15m), and uptime
- Filesystems per real mount: usage, used and total bytes, inode usage, type, and a read-only flag
- Network per interface: rx/tx throughput and link state
- Temperatures from `/sys/class/hwmon` (no lm-sensors dependency)
- APT upgradable and security-update counts, and reboot-required
- systemd failed-unit count and list
- SMART per disk: health, temperature, wear, latest self-test result, and identity (ATA and NVMe)
- Kernel log per disk: ATA exceptions, link resets and disabled devices, as boot totals and counts over a window
- mdadm arrays, ZFS pools, and NVIDIA GPUs
- Docker inventory plus a non-destructive registry-digest update scan
- Agent last-seen heartbeat and version

On top of that:

- **Device hierarchy.** Disks, GPUs, RAID arrays, pools, and Docker appear as sub-devices, with optional host-to-host nesting so a VM shows up under its physical machine.
- **MQTT and webhook parity.** The same snapshot is POSTed to a webhook, so you can drive n8n instead of Home Assistant.
- **Self-update.** A Home Assistant button (or a control command) pulls the latest release, verifies its checksum, and swaps the binary atomically.
- **Control surface.** Refresh, restart, and update over HTTP or MQTT, plus a read-only HTTP snapshot endpoint.
- **Panopticon agent.** An opt-in `panopticon` config section makes the agent report to the [Panopticon](https://giovi321.github.io/server-status/integrations/panopticon/) monitoring core: a retained manifest, start and shutdown events, a retained container inventory, a retained storage topology (disks, md arrays, ZFS pools, mounts; `server-status storage` prints it) and a `maintenance on|off` command. Off by default; Home Assistant users see no change.
- **Peer watch.** Off-site observers watch a site and send Telegram messages directly when the site's own alerting is dark: a primary sends, and a backup speaks only when the primary does not answer. Off by default; see [Peer watch](https://giovi321.github.io/server-status/integrations/peer-watch/).
- **Reliability.** Per-collector timeouts and panic isolation, a systemd sd_notify watchdog, and a `--purge` uninstall that removes the host from Home Assistant cleanly.

## How it works

Collectors produce a normalized in-memory snapshot of metrics, and one or more sinks render that snapshot to a transport. The MQTT sink publishes retained Home Assistant discovery, per-metric state, and an availability LWT, with auto-reconnect. The webhook sink POSTs the same snapshot as JSON. Each collector splits a pure parser (fixture-tested, cross-platform) from a thin Linux reader.

## Requirements

- Debian or Ubuntu Linux (systemd), amd64 or arm64
- The binary is static, with no runtime dependencies. Optional tools are used when present (`smartctl`, `nvidia-smi`, `docker`, `zpool`, and similar)

## Configuration

Minimal config (everything else autodetects):

```yaml
node:                    # short device name; defaults to the hostname
sinks:
  - type: mqtt
    host: 192.0.2.10
    username: mqtt
    password: ${MQTT_PASSWORD}   # interpolated from the environment
```

See the [documentation](https://giovi321.github.io/server-status) for the full configuration reference, the metrics catalog, and the Home Assistant, control, and reliability guides.

## Building from source

Requires Go 1.26+, per the `go` directive in `go.mod`.

```bash
git clone https://github.com/giovi321/server-status.git
cd server-status
go build -o server-status ./cmd/server-status
sudo ./scripts/install.sh
```

## Development

The documentation site source is under `docs/`. Parsers are unit-tested with fixtures and run on any OS; the collectors that read `/proc` and `/sys` are exercised on Linux.

```bash
go test ./...
go vet ./...
```

## License

Released under the [MIT License](LICENSE).
