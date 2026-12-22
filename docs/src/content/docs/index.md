---
title: "server-status"
description: "Single-binary host metrics agent for MQTT and Home Assistant"
---

<div style="text-align: center; margin-bottom: 1rem;">
  <img src="assets/logo.svg" alt="server-status" width="96" height="96" style="border-radius: 12px;" />
</div>

**Single-binary host metrics agent for MQTT and Home Assistant**

Formerly server-status-go; GitHub redirects the old URLs. Agents on v1.5.1 or earlier still update through that redirect.

server-status runs on each of your Linux hosts, detects what hardware and software is present, and publishes the metrics that make sense for that host to an MQTT broker using Home Assistant discovery. Every host shows up in Home Assistant as its own device, with no manual entity configuration. The same snapshot can be POSTed to a webhook so a second consumer (for example n8n) sees exactly the same data.

It is a pure state publisher. Thresholds, alerts, and automations live in Home Assistant (or whatever consumes the webhook), not in the agent.

<div class="diagram-frame">
<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 896 488" role="img" aria-label="server-status overview: a Linux host is read by the collectors, each cycle's snapshot goes to the MQTT and webhook sinks, and Home Assistant, Panopticon and HTTP consumers receive it">
  <defs>
    <pattern id="ov-dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle class="dots" cx="1" cy="1" r="0.9"/></pattern>
    <marker id="ov-a" viewBox="0 0 8 6" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto" markerUnits="userSpaceOnUse"><polygon class="head" points="0 0, 8 3, 0 6"/></marker>
    <marker id="ov-aa" viewBox="0 0 8 6" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto" markerUnits="userSpaceOnUse"><polygon class="head-accent" points="0 0, 8 3, 0 6"/></marker>
    <marker id="ov-al" viewBox="0 0 8 6" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto" markerUnits="userSpaceOnUse"><polygon class="head-link" points="0 0, 8 3, 0 6"/></marker>
  </defs>
  <rect class="bg" width="100%" height="100%"/>
  <rect width="100%" height="100%" fill="url(#ov-dots)"/>
  <text class="t-eyebrow" x="32" y="36">SERVER-STATUS · OVERVIEW</text>
  <text class="t-title" x="32" y="68">One snapshot per cycle, sent to every sink</text>
  <path class="a dashed" d="M800 148 L800 100 L412 100 L412 118" marker-end="url(#ov-a)"/>
  <path class="a" d="M144 268 L214 268" marker-end="url(#ov-a)"/>
  <path class="a" d="M408 268 L440 268 M440 184 L440 352"/>
  <path class="a" d="M440 184 L470 184" marker-end="url(#ov-a)"/>
  <path class="a" d="M440 352 L470 352" marker-end="url(#ov-a)"/>
  <path class="a-accent" d="M616 184 L726 184" marker-end="url(#ov-aa)"/>
  <path class="a" d="M616 208 L664 208 L664 272 L726 272" marker-end="url(#ov-a)"/>
  <path class="a-link" d="M616 352 L726 352" marker-end="url(#ov-al)"/>
  <circle class="dot" cx="440" cy="268" r="3"/>
  <rect class="mask" x="568" y="92" width="72" height="16" rx="2"/>
  <text class="t-label" x="604" y="104" text-anchor="middle">COMMANDS</text>
  <rect class="mask" x="160" y="248" width="40" height="16" rx="2"/>
  <text class="t-label" x="180" y="260" text-anchor="middle">READ</text>
  <rect class="mask" x="632" y="164" width="80" height="16" rx="2"/>
  <text class="t-label-accent" x="672" y="176" text-anchor="middle">DISCOVERY</text>
  <rect class="mask" x="652" y="332" width="40" height="16" rx="2"/>
  <text class="t-label-link" x="672" y="344" text-anchor="middle">POST</text>
  <rect class="boundary" x="192" y="120" width="448" height="296" rx="8"/>
  <rect class="mask" x="204" y="112" width="148" height="16" rx="2"/>
  <text class="t-sub" x="208" y="124">server-status agent</text>
  <rect class="n-input" x="32" y="224" width="112" height="88" rx="6"/>
  <text class="t-name" x="88" y="264" text-anchor="middle">Linux host</text>
  <text class="t-sub" x="88" y="288" text-anchor="middle">/proc · /sys</text>
  <rect class="n-focal" x="216" y="144" width="192" height="248" rx="6"/>
  <rect class="tag-accent" x="224" y="152" width="72" height="16" rx="2"/>
  <text class="t-tag-accent" x="260" y="163" text-anchor="middle">COLLECTORS</text>
  <text class="t-name" x="312" y="204" text-anchor="middle">18 collectors</text>
  <text class="t-sub" x="312" y="232" text-anchor="middle">cpu memory load swap</text>
  <text class="t-sub" x="312" y="252" text-anchor="middle">smart kernel mdadm zfs</text>
  <text class="t-sub" x="312" y="272" text-anchor="middle">docker apt systemd gpu</text>
  <text class="t-sub" x="312" y="292" text-anchor="middle">and 6 more</text>
  <text class="t-callout" x="312" y="344" text-anchor="middle">only what the host has</text>
  <rect class="n-backend" x="472" y="144" width="144" height="80" rx="6"/>
  <text class="t-name" x="544" y="180" text-anchor="middle">MQTT</text>
  <text class="t-sub" x="544" y="204" text-anchor="middle">retained · LWT</text>
  <rect class="n-backend" x="472" y="312" width="144" height="80" rx="6"/>
  <text class="t-name" x="544" y="348" text-anchor="middle">Webhook</text>
  <text class="t-sub" x="544" y="372" text-anchor="middle">JSON over HTTP</text>
  <rect class="n-external" x="728" y="148" width="144" height="72" rx="6"/>
  <text class="t-name" x="800" y="180" text-anchor="middle">Home Assistant</text>
  <text class="t-sub" x="800" y="204" text-anchor="middle">device per host</text>
  <rect class="n-optional" x="728" y="240" width="144" height="64" rx="6"/>
  <text class="t-name" x="800" y="268" text-anchor="middle">Panopticon</text>
  <text class="t-sub" x="800" y="288" text-anchor="middle">same topics</text>
  <rect class="n-external" x="728" y="320" width="144" height="64" rx="6"/>
  <text class="t-name" x="800" y="348" text-anchor="middle">HTTP consumer</text>
  <text class="t-sub" x="800" y="368" text-anchor="middle">n8n, scripts</text>
  <line class="rule" x1="32" y1="436" x2="864" y2="436"/>
  <text class="t-legend-head" x="32" y="468">LEGEND</text>
  <rect class="n-input" x="128" y="456" width="20" height="12" rx="2"/>
  <text class="t-legend" x="156" y="468">host</text>
  <rect class="n-focal" x="200" y="456" width="20" height="12" rx="2"/>
  <text class="t-legend" x="228" y="468">highlight</text>
  <rect class="n-backend" x="304" y="456" width="20" height="12" rx="2"/>
  <text class="t-legend" x="332" y="468">sink</text>
  <rect class="n-external" x="376" y="456" width="20" height="12" rx="2"/>
  <text class="t-legend" x="404" y="468">consumer</text>
  <rect class="n-optional" x="480" y="456" width="20" height="12" rx="2"/>
  <text class="t-legend" x="508" y="468">optional</text>
  <line class="a" x1="584" y1="464" x2="604" y2="464"/>
  <text class="t-legend" x="612" y="468">data</text>
  <line class="a-link" x1="656" y1="464" x2="676" y2="464"/>
  <text class="t-legend" x="684" y="468">HTTP</text>
  <line class="a dashed" x1="728" y1="464" x2="748" y2="464"/>
  <text class="t-legend" x="756" y="468">command</text>
</svg>
</div>

## Key features

- **Autodetection**. Each collector reports only if the host actually has the thing it measures, so a VPS gets no temperature sensors and a machine without disks gets no SMART entities.
- **One Home Assistant device per host**. Every host publishes MQTT discovery for its own device; no manual entity YAML.
- **Device hierarchy**. Disks, RAID arrays, GPUs, and docker attach as sub-devices via `via_device`, and a host can be nested under a parent host (a VM under its hypervisor).
- **Broad hardware and software coverage**. CPU, memory, swap, load, uptime, filesystems, network, temperatures, APT updates, systemd failed units, SMART, mdadm, ZFS, GPU, and docker inventory plus update availability.
- **MQTT and webhook parity**. The same snapshot is published to MQTT and POSTed to a webhook, so a second consumer such as n8n sees identical data.
- **Self-update**. A control command pulls the latest release from GitHub, verifies it against the published sha256, and swaps the binary atomically.
- **Control surface**. Refresh, restart, and update on demand over HTTP or MQTT, plus a read-only HTTP snapshot endpoint.
- **Reliable by default**. Per-collector timeouts and panic isolation, a systemd sd_notify watchdog, and a `--purge` uninstall that removes the host from Home Assistant cleanly.
- **Single static binary**. No runtime dependencies, no agent-side database. Built for Debian and Ubuntu, amd64 and arm64.

## Quick start

```bash
# Build (Go 1.26+), or download a release binary
go build -o server-status ./cmd/server-status

# Point it at your broker and run one cycle
cat > config.yaml <<'YAML'
node:            # defaults to the hostname
sinks:
  - type: mqtt
    host: 192.0.2.10
    username: mqtt
    password: ${MQTT_PASSWORD}
YAML

MQTT_PASSWORD=secret ./server-status -c config.yaml --once
```

The host appears in Home Assistant as a device named after its node. For a permanent install as a systemd service, see [Installation](getting-started/installation/).

:::tip[See what a host would publish]
Run `server-status -c config.yaml --dump-detected` to print, as JSON, every collector, whether it is available on this host, and the exact metrics it would send. No broker connection required.
:::

## What it publishes

| Area | Examples |
|------|----------|
| Core | CPU usage, memory, swap, load, uptime |
| Storage | Per-mount filesystem usage and inodes, SMART attributes, mdadm arrays, ZFS pools |
| Network | Per-interface throughput and link state |
| Software | APT updates and security updates, reboot-required, systemd failed units |
| Hardware | Temperatures (hwmon), GPU utilization and memory |
| Docker | Running/stopped/unhealthy counts, containers with updates available |
| Agent | Last-seen heartbeat and agent version |

See the [Metrics reference](metrics/reference/) for every metric key, unit, and entity type.

## Architecture at a glance

server-status is a single Go binary. On each cycle it builds one **snapshot** by running every available **collector**, then hands that snapshot to each configured **sink** (MQTT and/or webhook). Collectors are pure readers of `/proc`, `/sys`, and a few standard CLIs; sinks own transport concerns such as Home Assistant discovery, retained topics, and the webhook POST.

See [Collectors](metrics/collectors/) and [MQTT topics](reference/topics/) for the full picture.
