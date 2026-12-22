---
title: "Collectors"
description: "The 18 collectors, when each is available, and what it reports"
---

A collector is a pure reader of one data source (`/proc`, `/sys`, or a standard CLI). On each cycle the agent runs every **available** collector and merges their metrics into one snapshot. A collector is available only when the host actually has the thing it measures, which is what keeps a VPS from sprouting temperature sensors and a diskless host from showing SMART entities.

## How collection works

- **Autodetection**. `Available()` decides per host. `server-status --dump-detected` shows exactly which collectors are available and what they would publish
- **Serial with a timeout**. Collectors run one after another in a fixed order. Each `Collect` is bounded by a 20 second timeout, and a panicking collector is isolated (it yields no metrics that cycle instead of crashing the agent). See [systemd and watchdog](../../reliability/systemd/)
- **Some collectors are stateful**. Network rates need two samples, so the network collector emits nothing on its first cycle

## The collectors

| Collector | Available when | Publishes | Sub-device |
|-----------|----------------|-----------|------------|
| `cpu` | `/proc/stat` readable | CPU usage % (samples twice, 1s apart) | host |
| `memory` | `/proc/meminfo` has `MemTotal` | Used and available % | host |
| `swap` | swap is configured (`SwapTotal > 0`) | Swap used % | host |
| `uptime` | `/proc/uptime` readable | Uptime in days | host |
| `load` | `/proc/loadavg` readable | Load 1m/5m/15m | host |
| `filesystem` | at least one real mount | Per-mount usage, size, inodes, type, read-only. From v1.5.1, `nfsd`, lxcfs and pmxcfs (`/etc/pve`) mounts are not reported, so after an upgrade their old Home Assistant filesystem sensors stop updating and can be deleted in HA | host, per mount |
| `network` | at least one real interface | Per-interface rx/tx rate and link state | host, per interface |
| `temperature` | a hwmon `tempN_input` exists | Per-sensor temperature | host, per sensor |
| `apt` | `apt-get` present | Updates, security updates, reboot-required | host |
| `systemd` | `systemctl` present | Failed unit count and list. `systemd.exclude` patterns leave matching units out of the count (see [config](../../reference/config/#systemd)) | host |
| `smart` | `smartctl` present and ≥1 physical disk | Per-disk health, temperature, wear, identity | one per disk |
| `kernel` | `kernel_log.enabled` is not `false` and `journalctl` is present. An unreadable journal does not switch it off: it publishes `kernel_log/readable` as `false` | Per-disk ATA exceptions, link resets and disabled devices, boot totals and counts over a window; host `kernel_log/readable` | one per disk, shared with `smart` |
| `mdadm` | `/proc/mdstat` has an array | Per-array state, device counts, resync | one per array |
| `gpu` | `nvidia-smi` present | Per-GPU temperature, utilization, memory, power, fan | one per GPU |
| `zfs` | `zpool` present | Per-pool health, capacity, fragmentation | one per pool |
| `docker` | `docker` CLI present | Container counts, unhealthy, updates available, inventory (as entity attributes) | one `Docker` sub-device |
| `rsnapshot` | an `/etc/rsnapshot*.conf` exists (or a path listed under `rsnapshot.configs`) | Per-config backup status: problem, state, last result, staleness, interval ages, and schedule coverage from systemd timers or cron | one per config file |
| `agent` | always | Last-seen heartbeat and agent version | host |

See the [Metrics reference](../reference/) for every key, unit, and entity type.

## Notes on detection

- **`smart`** caches results for 30 minutes so drives are not woken every cycle. With `smart_tests` enabled the agent also starts scheduled self-tests, and the `disk_self_test_*` sensors then show those runs too (see [SMART self-tests](../smart-tests/)). The collector itself still only reads. Disk aliases come from the `disks:` config; without an alias a disk uses a fallback name. `smart_attributes: full` adds a raw diagnostic
- **`kernel`** reads the journal of the current boot with `journalctl -k -b 0 -o json`, whole on the first cycle and after a cursor on later ones, so a cycle costs only the lines written since the last. The output is streamed line by line, so memory does not grow with the journal, and a read that is cut off or fails partway resumes from the last line it saw. It matches the lines `ataN: exception`, `ataN: hard resetting link` and `ataN: disable device`, and maps each port to its disk through sysfs and `/dev/disk/by-id`, so the items sit on the same sub-device as the `smart` items of that disk. A port that never mapped in this boot publishes under the component `ata-<port>`. Devices that are not `sd*` disks, such as optical drives, are skipped. Counts are "this boot as far as the journal holds": a journal vacuum can lower them. The `_recent` items count only lines newer than `kernel_log.window`, so a restart of the agent, a first start on a host and a vacuum never turn an old burst into a new alert. A read that fails publishes `kernel_log/readable` as `false` and keeps the counts it already holds. If the stored cursor is lost (the journal was rotated or vacuumed), the next cycle reads the whole boot again and replaces the counts, so they are never doubled. A change of boot id also resets the counts
- **Testing `kernel`** by writing a test line to the kernel log: `echo '<3>kernel: ata99: exception Emask 0x0' | sudo tee /dev/kmsg`. The `kernel: ` prefix matters. Without it journald takes the first word as the syslog identifier of the line, so the line is not a kernel message of the journal and the collector never sees it. The port `ata99` maps to no disk, so the line appears on the component `ata-ata99` and counts until the next boot. Use a port that does not exist on the host
- **`docker`** counts `docker ps -a` every cycle, but the registry update scan (which images have a newer digest) is cached for 6 hours. It never pulls images; it compares digests using `skopeo` if present, otherwise `docker manifest inspect`. A locally-built image with no registry digest counts as "no update"
- **`zfs` and `docker` availability track the tool, not the workload**. A host with `zpool` installed but no pools, or the `docker` CLI installed but the daemon stopped, reports the collector as available and simply publishes no items. This is by design; it avoids flapping when a pool or the daemon comes and goes
- **`rsnapshot`** never executes rsnapshot: everything comes from file reads (the config file, the log tail, the lockfile, the snapshot directories, the systemd `.timer`/`.service` units, and the crontabs). The schedule for each interval, and the staleness bound derived from it, come from the systemd timers first (the mechanism this fleet now uses) and fall back to cron on hosts not yet migrated. It reads the unit files under `/etc/systemd/system` and friends, never `systemctl`, so it stays a pure reader. Auto-discovery picks up `/etc/rsnapshot.conf` and `/etc/rsnapshot-*.conf`, skipping packaging and editor leftovers (`.dpkg-dist`, `.dpkg-old`, `~`, `.bak`); an explicit `rsnapshot.configs` list in the config replaces discovery
- **`temperature`, `network`, `filesystem`** are multi-instance: they emit one set of metrics per sensor, interface, or mount, distinguished by an instance label

## GPU support

Only NVIDIA GPUs are read today, via `nvidia-smi`. AMD GPU support is a possible future addition.

## MQTT is plaintext

The MQTT sink connects over plain TCP; there is no TLS/`mqtts` support. Run the broker on a trusted network or reach it over a VPN.
