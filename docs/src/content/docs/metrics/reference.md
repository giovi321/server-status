---
title: "Metrics reference"
description: "Every metric key, its unit, entity type, and category"
---

This is the complete catalog: 18 collectors, 88 distinct metric keys. Column meanings:

- **kind** is the entity type. `sensor` and `binary_sensor` map to those Home Assistant domains. `text` is published as a plain `sensor` (there is no separate text domain in the discovery)
- **category** `primary` entities show as normal controls; `diagnostic` entities are grouped under the device's diagnostic section in Home Assistant
- **instance** marks multi-instance metrics (one per mount, interface, or sensor)

Values are published as strings on MQTT; binary sensors use `ON`/`OFF`.

## State length and attributes

Home Assistant rejects any state longer than 255 characters outright: the update is discarded and the entity falls back to `unknown`. Every string state is therefore clipped to 255 characters on publish, with `...` marking the cut.

Detail that must survive intact is published as entity attributes instead, which carry no such limit. A metric with attributes gets a `json_attributes_topic` in its discovery config pointing at `<state topic>/attributes`, where the agent publishes a JSON object. The metrics that use it are noted in the tables below.

Attributes are not unbounded either: Home Assistant's recorder refuses to store an attribute object over 16384 bytes, so lists are trimmed to fit and the number of dropped entries is reported as an `omitted` attribute.

## Core

| key | name | unit | kind | category |
|-----|------|------|------|----------|
| `cpu_usage` | CPU usage | % | sensor | primary |
| `memory_used` | Memory used | % | sensor | primary |
| `memory_available` | Memory available | % | sensor | primary |
| `swap_used` | Swap used | % | sensor | primary |
| `uptime` | Uptime | d | sensor | primary |
| `load_1m` | Load 1m | | sensor | primary |
| `load_5m` | Load 5m | | sensor | primary |
| `load_15m` | Load 15m | | sensor | primary |

## Filesystem (per mount)

One set per real mount. Instance is the mount path (`/` slugifies to `root`).

| key | name | unit | kind | category |
|-----|------|------|------|----------|
| `fs_usage` | `<mount> usage` | % | sensor | primary |
| `fs_used_bytes` | `<mount> used` | B | sensor | diagnostic |
| `fs_total_bytes` | `<mount> size` | B | sensor | diagnostic |
| `fs_inode_usage` | `<mount> inode usage` | % | sensor | diagnostic |
| `fs_type` | `<mount> filesystem` | | text | diagnostic |
| `fs_read_only` | `<mount> read only` | | binary_sensor | diagnostic |

## Network (per interface)

Loopback and virtual interfaces (`docker`, `veth`, `br-`, `virbr`, `tun`, `tap`, and similar) are excluded. Rates need two samples, so nothing is emitted on the first cycle.

| key | name | unit | kind | category |
|-----|------|------|------|----------|
| `net_rx_rate` | `<iface> rx rate` | MB/s | sensor | primary |
| `net_tx_rate` | `<iface> tx rate` | MB/s | sensor | primary |
| `net_operstate` | `<iface> link` | | binary_sensor | diagnostic |

## Temperature (per sensor)

Read from hwmon. Instance is `<chip>-<sensor>` so identically named chips do not collide.

| key | name | unit | kind | category |
|-----|------|------|------|----------|
| `temperature` | `<label> temperature` | °C | sensor | primary |

## Software

| key | name | unit | kind | category |
|-----|------|------|------|----------|
| `apt_updates` | APT updates | | sensor | primary |
| `apt_security_updates` | APT security updates | | sensor | primary |
| `reboot_required` | Reboot required | | binary_sensor | primary |
| `systemd_failed_units` | Failed units | | sensor | primary |
| `systemd_failed_list` | Failed units list | | text | diagnostic |

`systemd_failed_list` is `none` or the comma-joined unit names, clipped to 255 characters. The complete set is always available as its `units` attribute.

## SMART (per disk sub-device)

Each physical disk is a sub-device. A metric appears only when the value is present in the `smartctl` output, so ATA and NVMe disks expose different subsets. Virtual block devices (`loop`, `ram`, `dm-`, `md`, `sr`, `zram`, `nbd`) and any device for which `smartctl` returns no SMART data are not published as disks (from v1.4.1).

| key | name | unit | kind | category | notes |
|-----|------|------|------|----------|-------|
| `disk_health` | Health | | binary_sensor | primary | `problem` when SMART status is not "passed" |
| `disk_temperature` | Temperature | °C | sensor | primary | |
| `disk_power_on_hours` | Power on hours | h | sensor | primary | |
| `disk_power_cycles` | Power cycles | | sensor | primary | |
| `disk_reallocated_sectors` | Reallocated sectors | | sensor | primary | ATA |
| `disk_pending_sectors` | Pending sectors | | sensor | primary | ATA |
| `disk_offline_uncorrectable` | Offline uncorrectable | | sensor | primary | ATA |
| `disk_crc_errors` | CRC errors | | sensor | primary | ATA |
| `disk_percentage_used` | Percentage used | % | sensor | primary | NVMe |
| `disk_available_spare` | Available spare | % | sensor | primary | NVMe |
| `disk_media_errors` | Media errors | | sensor | primary | NVMe |
| `disk_unsafe_shutdowns` | Unsafe shutdowns | | sensor | primary | NVMe |
| `disk_data_written` | Data written | B | sensor | primary | NVMe |
| `disk_self_test_status` | Self-test status | | text | primary | `passed`, `failed`, `aborted`, `in progress` or `none`; see below |
| `disk_self_test_type` | Self-test type | | text | diagnostic | `short`, `extended`, `conveyance`, `offline`, `vendor` or `none` |
| `disk_self_test_power_on_hours` | Self-test power on hours | h | sensor | diagnostic | drive power-on hours when the latest test finished |
| `disk_self_test_age_hours` | Self-test age | h | sensor | primary | `disk_power_on_hours` minus the test's power-on hours, never below 0 |
| `disk_model` | Model | | text | diagnostic | |
| `disk_serial` | Serial | | text | diagnostic | |
| `disk_firmware` | Firmware | | text | diagnostic | |
| `disk_capacity` | Capacity | B | sensor | diagnostic | |
| `disk_rotation` | Rotation | | text | diagnostic | `SSD` or `<N> rpm` |
| `disk_smart_raw` | SMART raw | | text | diagnostic | only with `smart_attributes: full`; the parsed output is in the `smart` attribute, the state is a clipped preview |

### Self-test result

The self-test entities report the newest entry of the drive's self-test log (ATA `ata_smart_self_test_log`, NVMe `nvme_self_test_log`). The collector only reads the log. Tests are started only by the scheduled runner, when `smart_tests` is enabled (see [SMART self-tests](../smart-tests/)); the sensors show a scheduled test like any other.

- `passed`: the newest test completed without error
- `failed`: the newest test ended with a read, electrical, servo, handling or unknown failure, or (NVMe) with failed segments
- `aborted`: the newest test was aborted or interrupted by the host, a reset or a command
- `in progress`: a test is running now. Type is published for NVMe only, and the hours and age entities are absent until it finishes
- `none`: the drive supports the log and it is empty. Type is `none` too
- A drive that reports no self-test log (some USB bridges, virtual disks) publishes none of these entities

Selective tests report as `offline`, and unrecognised vendor test codes as `vendor`. The age entity needs both the test's power-on hours and the current power-on hours. Values are cached with the rest of the SMART data, so they refresh at most every 30 minutes.

## Kernel log (per disk sub-device)

Published by the `kernel` collector (from v1.8.0). The sub-device is the one of the `smart` items of the same disk. A mapped disk on an ATA port (kernel name `sd*`) always has all five items, at 0 when the journal has no lines for it. A port that never mapped in this boot publishes under the component `ata-<port>`, for example `ata-ata99`.

| key | name | kind | state class | notes |
|-----|------|------|-------------|-------|
| `ata_exceptions` | ATA exceptions | sensor | `total_increasing` | `ataN: exception` lines this boot |
| `ata_link_resets` | ATA link resets | sensor | `total_increasing` | `ataN: hard resetting link` lines this boot |
| `ata_disabled` | ATA disabled | sensor | `total_increasing` | `ataN: disable device` lines this boot |
| `ata_link_errors_recent` | ATA link errors recent | sensor | `measurement` | exceptions plus link resets within `kernel_log.window` |
| `ata_disabled_recent` | ATA disabled recent | sensor | `measurement` | disabled lines within `kernel_log.window` |

Attributes on both `_recent` items: `port`, `device`, `boot_id`, `exceptions`, `link_resets`, `disabled` (boot totals), `window` and `title`. The title reads like `Disk sde: +1 exception, +1 link reset in 1h (ata5, this boot: exc 1, rst 1, dead 0)`, with `Disk ata99` when the port has no disk.

Host item:

| key | instance | name | kind | notes |
|-----|----------|------|------|-------|
| `kernel_log` | `readable` | Kernel log readable | binary_sensor | `true` after a good journal read, `false` after a failed one. No `problem` class: `true` is the good state. Topic `<base>/<node>/kernel_log/readable` |

The `_recent` items are what rules watch. The boot totals only grow until the next boot, except that a journal vacuum can lower them.

## mdadm (per array sub-device)

| key | name | unit | kind | category | notes |
|-----|------|------|------|----------|-------|
| `raid_state` | State | | text | primary | |
| `raid_degraded` | Degraded | | binary_sensor | primary | `problem` when failed or not active/clean |
| `raid_active_devices` | Active devices | | sensor | primary | |
| `raid_total_devices` | Total devices | | sensor | diagnostic | |
| `raid_failed_devices` | Failed devices | | sensor | primary | |
| `raid_resync_progress` | Resync progress | % | sensor | primary | 0 when no resync, recovery, reshape or check is running |

## GPU (per GPU sub-device, NVIDIA)

| key | name | unit | kind | category | notes |
|-----|------|------|------|----------|-------|
| `gpu_temperature` | Temperature | °C | sensor | primary | |
| `gpu_utilization` | Utilization | % | sensor | primary | |
| `gpu_memory_used` | Memory used | % | sensor | primary | |
| `gpu_power` | Power | W | sensor | primary | |
| `gpu_power_limit` | Power limit | W | sensor | diagnostic | |
| `gpu_fan` | Fan | % | sensor | primary | if reported |
| `gpu_name` | Name | | text | diagnostic | |
| `gpu_driver` | Driver | | text | diagnostic | |

## ZFS (per pool sub-device)

| key | name | unit | kind | category | notes |
|-----|------|------|------|----------|-------|
| `pool_health` | Health | | text | primary | |
| `pool_degraded` | Degraded | | binary_sensor | primary | `problem` when not ONLINE |
| `pool_capacity` | Capacity | % | sensor | primary | |
| `pool_fragmentation` | Fragmentation | % | sensor | diagnostic | when reported |

## Docker (one Docker sub-device)

| key | name | unit | kind | category | notes |
|-----|------|------|------|----------|-------|
| `docker_running` | Running | | sensor | primary | |
| `docker_stopped` | Stopped | | sensor | primary | exited + created + dead |
| `docker_restarting` | Restarting | | sensor | primary | |
| `docker_unhealthy` | Unhealthy | | sensor | primary | |
| `docker_updates_available` | Updates available | | sensor | primary | distinct images with a newer registry digest |
| `docker_containers` | Containers | | sensor | diagnostic | total containers; the inventory is in the entity's attributes |

`docker_containers` carries the full inventory under its `containers` attribute, one object per container with `name`, `image`, `state`, `health`, `project`, and `update`. Per-container health and update flags are exposed nowhere else, so this is the only way to see that one container is `unhealthy` or that a specific image has a newer registry digest.

Example template sensor for the unhealthy container names:

```yaml
{{ state_attr('sensor.<host>_docker_containers', 'containers')
   | selectattr('health', 'eq', 'unhealthy') | map(attribute='name') | list }}
```

## Rsnapshot (per config sub-device)

Each monitored rsnapshot config file is a sub-device (`main` for `/etc/rsnapshot.conf`, otherwise the filename minus the `rsnapshot-` prefix and `.conf` suffix). All values come from file reads; the collector never runs rsnapshot.

The schedule that drives each interval, and the staleness bound derived from it, are read from the systemd timers that start `rsnapshot@<interval>.service`, falling back to the crontab on hosts still triggered that way. On a timer-driven host `rsnapshot_cron_jobs` is `0` and `rsnapshot_timer_jobs` carries the coverage; on a cron host it is the reverse.

`rsnapshot_state` is an enum: `error`, `stuck`, `stale`, `running`, `pending`, `warning`, `unknown`, `ok`. `pending` means the first snapshot has not appeared yet and nothing else is wrong. `rsnapshot_last_result` is `success`, `warnings`, `errors`, `running`, `died`, or `unknown`.

`rsnapshot_interval_age` is multi-instance: one sensor per retain interval, with the interval name (`hoursago`, `daily`, ...) as the instance.

| key | name | unit | kind | category | notes |
|-----|------|------|------|----------|-------|
| `rsnapshot_problem` | Problem | | binary_sensor | primary | `problem` when state is `error`, `stale`, or `stuck` |
| `rsnapshot_state` | State | | text | primary | see the enum above |
| `rsnapshot_last_result` | Last result | | text | primary | outcome of the last run seen in the log |
| `rsnapshot_last_success` | Last success | | sensor | primary | `timestamp` device class, RFC3339; omitted until a first success exists |
| `rsnapshot_stale` | Stale | | binary_sensor | primary | `problem`; only emitted when a staleness bound is known (`max_age`, else derived from the systemd timer or cron schedule) |
| `rsnapshot_stuck` | Stuck | | binary_sensor | primary | `problem` when a live run holds the lock longer than `stuck_after` |
| `rsnapshot_interval_age` | `<interval> age` | h | sensor | primary | one per retain interval |
| `rsnapshot_running` | Running | | binary_sensor | diagnostic | `running` device class; a live rsnapshot process holds the lock |
| `rsnapshot_stale_lock` | Stale lock | | binary_sensor | diagnostic | `problem`; lockfile exists but the pid is dead or the content unparseable |
| `rsnapshot_root_missing` | Root missing | | binary_sensor | diagnostic | `problem`; snapshot root is not a readable directory |
| `rsnapshot_root_readonly` | Root read-only | | binary_sensor | diagnostic | `problem`; snapshot root filesystem is mounted read-only |
| `rsnapshot_config_error` | Config error | | binary_sensor | diagnostic | `problem`; conf unreadable, no `snapshot_root`, or no retain intervals |
| `rsnapshot_cron_jobs` | Cron jobs | | sensor | diagnostic | cron entries matched to this config across all intervals (`0` on a timer-driven host) |
| `rsnapshot_cron_list` | Cron list | | text | diagnostic | matched `<interval> <spec>` pairs |
| `rsnapshot_timer_jobs` | Timer jobs | | sensor | diagnostic | enabled systemd timers matched to this config across all intervals |
| `rsnapshot_timer_list` | Timer list | | text | diagnostic | matched `<interval> <OnCalendar>` pairs |
| `rsnapshot_intervals` | Intervals | | text | diagnostic | like `hoursago:6 daysago:7 weeksago:4 monthsago:4` |
| `rsnapshot_stray_items` | Stray items | | sensor | diagnostic | leftover `_delete.*` and `*.sync` entries in the snapshot root |
| `rsnapshot_details` | Details | | text | diagnostic | like `mount:ok rw:ok conf:ok cron:0 timer:4 lock:idle stray:0` |

One host-level metric counts the monitored configs:

| key | name | unit | kind | category | notes |
|-----|------|------|------|----------|-------|
| `rsnapshot_configs` | Rsnapshot configs | | sensor | diagnostic | number of monitored config files |

## Peer watch

Published by hosts with `peers.enabled`. Component `peer`, named Peer watch, so the metrics form one sub-device. The first part of a key is a target name from `peers.targets`, so a topic reads `<base>/<node>/peer/home/reachable`.

| key | name | unit | kind | category | notes |
|-----|------|------|------|----------|-------|
| `<target>/reachable` | `<name> reachable` | | binary_sensor | primary | `ON` when this host reaches the target, `OFF` after 3 consecutive failed cycles. Not published while the state is unknown |
| `<target>/since` | `<name> since` | | text | diagnostic | RFC 3339 UTC time the current state began. Empty while unknown |
| `<target>/verdict` | `<name> verdict` | | text | diagnostic | Published only on observers: this observer's verdict, one of `up`, `down`, `cut_off`, `unknown` |
| `controls` | Controls reachable | | binary_sensor | diagnostic | `ON` when at least one control probe answers, and always `ON` on a host with no controls. `OFF` means this observer abstains |
| `primary` | Primary observer reachable | | binary_sensor | diagnostic | Published only on a backup observer: `ON` when at least one `primary_probe` answered in the last cycle. While `ON` the backup sends nothing except the recovery of a page it sent itself |

The values are this host's own view: observers do not exchange views.

## Agent

| key | name | unit | kind | category | notes |
|-----|------|------|------|----------|-------|
| `last_seen` | Last seen | | sensor | diagnostic | RFC3339 timestamp, refreshed every cycle |
| `agent_version` | Agent version | | text | diagnostic | the running build version |

Use `last_seen` as a liveness signal in Home Assistant: an automation can alert if the timestamp goes stale.
