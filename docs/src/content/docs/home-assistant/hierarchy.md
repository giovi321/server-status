---
title: "Device hierarchy"
description: "Sub-devices for disks and docker, and nesting a VM under its host"
---

server-status models two independent kinds of parent-child relationship in Home Assistant, both through the `via_device` link.

<div class="diagram-frame">
<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 472" role="img" aria-label="Device hierarchy: host1 is nested under its parent hv1, and host1's disks, arrays or pools, GPUs, docker and backup configs are sub-devices of host1, every link a via_device">
  <defs>
    <pattern id="hi-dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle class="dots" cx="1" cy="1" r="0.9"/></pattern>
  </defs>
  <rect class="bg" width="100%" height="100%"/>
  <rect width="100%" height="100%" fill="url(#hi-dots)"/>
  <text class="t-eyebrow" x="32" y="36">DEVICE HIERARCHY</text>
  <text class="t-title" x="32" y="68">Every link is a via_device</text>
  <path class="a" d="M440 160 L440 200 M440 256 L440 284 M104 284 L776 284 M104 284 L104 312 M272 284 L272 312 M440 284 L440 312 M608 284 L608 312 M776 284 L776 312"/>
  <rect class="mask" x="448" y="172" width="56" height="16" rx="2"/>
  <text class="t-label" x="452" y="184">PARENT</text>
  <rect class="mask" x="156" y="276" width="64" height="16" rx="2"/>
  <text class="t-label" x="188" y="288" text-anchor="middle">GROUPED</text>
  <rect class="n-backend" x="368" y="104" width="144" height="56" rx="6"/>
  <text class="t-name" x="440" y="128" text-anchor="middle">hv1</text>
  <text class="t-sub" x="440" y="148" text-anchor="middle">parent host</text>
  <rect class="n-focal" x="368" y="200" width="144" height="56" rx="6"/>
  <text class="t-name" x="440" y="224" text-anchor="middle">host1</text>
  <text class="t-sub" x="440" y="244" text-anchor="middle">this host</text>
  <rect class="n-leaf" x="32" y="312" width="144" height="64" rx="6"/>
  <text class="t-name" x="104" y="340" text-anchor="middle">Disk</text>
  <text class="t-sub" x="104" y="360" text-anchor="middle">smart · kernel</text>
  <rect class="n-leaf" x="200" y="312" width="144" height="64" rx="6"/>
  <text class="t-name" x="272" y="340" text-anchor="middle">Array or pool</text>
  <text class="t-sub" x="272" y="360" text-anchor="middle">mdadm · zfs</text>
  <rect class="n-leaf" x="368" y="312" width="144" height="64" rx="6"/>
  <text class="t-name" x="440" y="340" text-anchor="middle">GPU</text>
  <text class="t-sub" x="440" y="360" text-anchor="middle">nvidia-smi</text>
  <rect class="n-leaf" x="536" y="312" width="144" height="64" rx="6"/>
  <text class="t-name" x="608" y="340" text-anchor="middle">Docker</text>
  <text class="t-sub" x="608" y="360" text-anchor="middle">containers</text>
  <rect class="n-leaf" x="704" y="312" width="144" height="64" rx="6"/>
  <text class="t-name" x="776" y="340" text-anchor="middle">Backup config</text>
  <text class="t-sub" x="776" y="360" text-anchor="middle">rsnapshot</text>
  <text class="t-callout" x="440" y="408" text-anchor="middle">with hierarchy: flat, the sub-devices fold onto host1</text>
  <line class="rule" x1="32" y1="428" x2="848" y2="428"/>
  <text class="t-legend-head" x="32" y="456">LEGEND</text>
  <rect class="n-focal" x="128" y="444" width="20" height="12" rx="2"/>
  <text class="t-legend" x="156" y="456">this host</text>
  <rect class="n-backend" x="256" y="444" width="20" height="12" rx="2"/>
  <text class="t-legend" x="284" y="456">host device</text>
  <rect class="n-leaf" x="400" y="444" width="20" height="12" rx="2"/>
  <text class="t-legend" x="428" y="456">sub-device</text>
  <line class="a" x1="536" y1="452" x2="556" y2="452"/>
  <text class="t-legend" x="564" y="456">via_device link</text>
</svg>
</div>

## Sub-devices (things inside a host)

Metrics for disks, RAID arrays, GPUs, ZFS pools, docker, and rsnapshot configs are attached to their own Home Assistant device, linked back to the host with `via_device`. So a disk shows up as a device "Host 1 Disk data-1" nested under the host "Host 1", grouping all of that disk's SMART and kernel log entities together.

This is controlled by `hierarchy`:

```yaml
hierarchy: grouped   # default: sub-devices get their own HA device
# hierarchy: flat    # everything folds onto the single host device
```

- `grouped` (default) creates a sub-device per disk/array/GPU/pool/rsnapshot config plus one `Docker` sub-device
- `flat` suppresses the split, so every SMART, kernel log, RAID, GPU, pool, rsnapshot, and docker entity lives directly on the host device

A sub-device's `via_device` always points at its immediate host, never at a grandparent.

## Host under host (a VM under its hypervisor)

Set `parent` to another host's node to nest this host's device under that host's device:

```yaml
# on the VM
node: host1
parent: hv1
```

The VM's device links `via_device` to `server-status-hv1`. This is independent of `hierarchy`; it always applies when `parent` is set.

:::note[The parent must also run server-status]
`via_device` links to a device identifier of the form `server-status-<parent-node>`. For the nesting to render as a real parent in Home Assistant, that parent device must exist, which means the parent host should also run server-status. If it does not, Home Assistant keeps the VM as a top-level device.
:::

## Choosing a layout

- Leave `hierarchy: grouped` if you want disks and docker to have their own tidy device pages. This is the recommended default
- Use `flat` if you prefer a single flat device per host with every entity in one place
- Set `parent` only where the physical-to-virtual relationship is useful to see in Home Assistant
