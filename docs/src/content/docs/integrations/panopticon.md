---
title: "Panopticon integration"
description: "The opt-in agent contract between server-status and the Panopticon monitoring core"
---

server-status is a Home Assistant agent first. It can also act as the agent of [Panopticon](https://github.com/giovi321/panopticon), a self-hosted monitoring core that reads the same MQTT topics directly, the way a Wazuh agent reports to its manager. This page is the agent's half of the contract, and Panopticon documents its half in `docs/PLAN.md` (A3, "server-status agent contract") and `docs/API.md`.

Everything on this page is off by default. Without a `panopticon` section in the config the agent publishes exactly what it published before, and Home Assistant never reads any of these topics.

## What the integration adds

| Feature | Topic | Retained | Panopticon uses it to |
|---------|-------|----------|-----------------------|
| Manifest | `<base>/<node>/panopticon/manifest` | yes | Fill the map node (kind, parent link, address, tags, doc) and set this host's stale time from its publish interval |
| Lifecycle events | `<base>/<node>/panopticon/event` | no | Know when the host booted and when an `offline` is a planned stop rather than an outage |
| Maintenance | `<base>/<node>/panopticon/maintenance` | yes | Hold paging for this host while you work on it |
| Containers | `<base>/<node>/panopticon/containers` | yes | Build one node per container and compose stack, with restart policy, restart count and exit code |
| Storage layout | `<base>/<node>/panopticon/storage` | yes | Draw the disk, array, volume and mount graph of this host, and map each disk to its SMART component |
| Config | `<base>/<node>/panopticon/config` | yes | Show the agent's effective config, secrets removed, and warn when the file on disk no longer matches what the agent loaded |
| SMART self-tests | `<base>/<node>/panopticon/smart/result/<component>`, `.../smart/event`, `.../smart/state` | result and state yes, event no | Show scheduled self-test results per disk, the run in progress and the next run. Only with `smart_tests.enabled` |
| Kernel log items | `<base>/<node>/<disk component>/ata_link_errors_recent`, `.../ata_disabled_recent`, `<base>/<node>/kernel_log/readable` | as `retain` | Raise on ATA link errors and dropped disks within the window, titled from the item's `title` attribute, and on an unreadable kernel log. See [Kernel log](../../metrics/reference/#kernel-log-per-disk-sub-device) |
| Peer watch items | `<base>/<node>/peer/<name>/reachable`, `.../since`, `.../verdict`, `<base>/<node>/peer/controls`, `<base>/<node>/peer/primary` | as `retain` | Show off-site observer views of a site as items like any other metric, with no Panopticon change. See [Peer watch](../peer-watch/) |
| Refresh on demand | `<base>/<node>/cmd/refresh` (existing) | no | Ask for a fresh snapshot during triage or to confirm a recovery |
| Issue detail | `.../attributes` (existing) | as `retain` | Show which units failed, which containers are listed, and so on |

The last two existed before the integration and work for every agent; Panopticon simply uses them.

## Configuration

```yaml
node: web-vm
parent: hv1          # the host this one runs on (also Home Assistant's via_device)
sinks:
  - type: mqtt
    host: broker.example
panopticon:
  enabled: true
  kind: vm                  # host (default), vm or container
  address: 192.0.2.10       # how Panopticon reaches the host
  tags: [web, edge]
  doc: docs/hosts/web-vm.md # path of the documentation note for this host
  container_labels: ["org.example.team"]  # extra container labels to publish (optional)
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | bool | `false` | Switches the integration on |
| `kind` | string | `host` | `host`, `vm` or `container`. Anything else is a config error |
| `address` | string | (none) | IP or DNS name Panopticon should probe |
| `tags` | list | (none) | Free labels copied to the map node |
| `doc` | string | (none) | Documentation note path, used for the triage context |
| `container_labels` | list | (none) | Extra container labels allowed into the containers topic. Exact names, or a prefix ending in `*`. Labels starting with `panopticon.` are always allowed |

The parent is the top-level `parent`, the same field that nests the device in Home Assistant. The publish interval is the `--interval` flag.

## Payloads

Every payload is a small JSON object with `"v": 1`. Times are RFC 3339 in UTC. Fields that are not set are left out rather than sent empty.

Versioning rules, which both sides follow:

- A consumer ignores fields it does not know
- Adding an optional field does not change `v`
- Removing a field or changing its meaning raises `v`; a consumer ignores a payload whose `v` is higher than it understands

### Manifest

Published retained on every broker (re)connect.

```json
{
  "v": 1,
  "agent": "server-status",
  "version": "v1.5.0",
  "node": "web-vm",
  "hostname": "web-vm",
  "kind": "vm",
  "parent": "hv1",
  "address": "192.0.2.10",
  "tags": ["web", "edge"],
  "doc": "docs/hosts/web-vm.md",
  "interval": 60,
  "boot": "2026-12-07T08:12:40Z",
  "started": "2026-12-07T08:13:05Z",
  "commands": ["refresh", "restart", "update"],
  "features": ["containers"],
  "at": "2026-12-07T08:13:06Z"
}
```

- `interval` is seconds between publish cycles
- `boot` is the host's boot time from `/proc/stat`; `started` is when this agent process started
- `commands` lists what the [command topics](../../control/mqtt/) accept
- `features` is optional and lists optional topics this agent publishes. `containers` is present when the containers topic is active, `storage` when the storage topic is active, `config` when the config topic is active, and `smart-tests` when `smart_tests.enabled` is true and `smartctl` is installed (the runner exists then). The schedule is not in the manifest: it is the `smart_tests` block of the `config` topic
- `commands` also lists `smart-test-run` and `smart-test-abort` in the same case

### Lifecycle events

Published non-retained. A retained event would replay to every new subscriber as if it had just happened.

`start`, once per agent start, after the broker connection is up:

```json
{"v": 1, "event": "start", "at": "2026-12-07T08:13:05Z", "version": "v1.5.0",
 "boot": "2026-12-07T08:12:40Z", "started": "2026-12-07T08:13:05Z"}
```

`shutdown`, on a clean stop (`SIGTERM`, `SIGINT`), sent before the retained `offline` on the availability topic:

```json
{"v": 1, "event": "shutdown", "at": "2026-12-07T09:00:00Z", "system": true}
```

`system` is `true` when systemd reports the whole host stopping (`systemctl is-system-running` answers `stopping`), so a reboot or power-off, and `false` when only the agent stops. A crash or a lost connection sends no `shutdown`; the broker publishes the last-will `offline` instead, which Panopticon treats as an outage.

`--once` sends no events.

### Maintenance

Set by the `maintenance` command (below) and published retained, so the request survives a Panopticon restart:

```json
{"v": 1, "on": true, "at": "2026-12-07T09:00:00Z", "until": "2026-12-07T10:00:00Z", "reason": "kernel upgrade"}
```

```json
{"v": 1, "on": false, "at": "2026-12-07T09:40:00Z"}
```

`until` is always set, so a forgotten window ends on its own.

### Containers

Available from v1.3.0. Published retained, only when the `panopticon` section is enabled and the Docker CLI is present. The agent runs `docker ps -a` and one batched `docker inspect` per cycle, publishes when the list changed, and publishes again after 10 unchanged cycles, so the retained `at` shows the agent is alive.

```json
{"v": 1, "at": "2026-12-07T10:00:00Z", "complete": true, "engine": "27.3.1",
 "containers": [
  {"id": "3f2a9c1e7b4d", "name": "nextcloud-app-1", "image": "nextcloud:30",
   "state": "running", "health": "healthy", "exit_code": 0,
   "restart_policy": "unless-stopped", "restart_count": 0,
   "created": "2026-12-01T09:00:00Z", "started": "2026-12-07T08:13:10Z",
   "project": "nextcloud", "service": "app", "oneoff": false,
   "working_dir": "/root/nextcloud", "update": false,
   "labels": {"panopticon.watch": "true"}}]}
```

- `id` is the 12-character container id. A recreate keeps the name and changes the id; a restart keeps both and raises `restart_count`
- `state` is the Docker state (`running`, `exited`, `restarting`, `paused`, `created`, `dead`). `health` is `healthy`, `unhealthy`, `starting` or `none`
- `restart_policy` is `no`, `always`, `unless-stopped` or `on-failure`
- `created`, `started` and `finished` are RFC 3339 in UTC. `finished` is left out for a container that never stopped
- `project`, `service`, `oneoff` and `working_dir` come from the standard `com.docker.compose.*` labels
- `update` is the result of the image-update scan, and is left out until the first scan has finished
- `complete` is `true` only when Docker listed every container and every one could be inspected. When `docker ps` or `docker inspect` fails, the agent publishes `"complete": false` with a short `error` and no list, never an empty list that reads as "all containers gone". A consumer marks nothing gone from an incomplete payload
- At most 1000 containers are sent. The rest are counted in `omitted` and `complete` is `false`
- Only allowlisted labels leave the host: every label starting with `panopticon.` plus those named in `container_labels`. Environment variables and all other labels are never read into the payload
- Label keys are cut at 128 characters, values at 256, and each container keeps at most 20 labels

Compatibility: an agent without this feature sends no containers topic, and Panopticon falls back to the container list in the `docker/docker_containers` attributes. A Panopticon that does not know the topic ignores it. Home Assistant never reads it.

### Config

Available from v1.6.0. Published retained, only when the `panopticon` section is enabled, on start and on every reconnect.

```json
{
  "v": 1,
  "agent": "server-status",
  "version": "v1.6.0",
  "config_path": "/etc/server-status/config.yaml",
  "loaded_at": "2026-12-11T10:00:00Z",
  "file_sha256": "9f2c...",
  "file_changed": false,
  "config": {
    "node": "host1",
    "hierarchy": "grouped",
    "sinks": [{"type": "mqtt", "host": "192.0.2.5", "port": 1883, "base_topic": "server-status", "discovery_prefix": "homeassistant", "retain": true, "qos": 0, "on_change": false}],
    "smart_attributes": "curated",
    "control": {"http": {"enabled": false, "bind": "", "port": 0}},
    "update": {"repo": "giovi321/server-status", "check_interval_seconds": 21600},
    "rsnapshot": {"configs": [], "stuck_after": "12h", "margin": "8h"},
    "panopticon": {"enabled": true, "kind": "host"},
    "smart_tests": {"enabled": true, "type": "long", "schedule": {"every": "monthly", "day": "15", "window": "01:00-05:00"}, "disks": "all", "max_parallel": 0, "stagger": "30s", "poll_interval": "10m", "run_limit": "7d", "limit_factor": 2, "limit_extra": "1h"},
    "kernel_log": {"enabled": true, "window": "1h"},
    "state_dir": "/var/lib/server-status"
  },
  "flags": {"interval": "60s"}
}
```

- `config` is built field by field from an allowlist. Sink `username`, `password` and `token`, and `control.http.token`, are never published. A sink URL is published as scheme, host and port only, without user info, path, query and fragment; a URL that cannot be parsed is left out. Values are published after `${VAR}` expansion; keep secrets in `password`, `token` or a URL's user info, path or query, none of which is published
- `smart_tests` is the schedule block with durations as text (`30s`, `10m`, `7d`); `arrays` and `exclude` appear only when set. Panopticon reads the schedule from here
- `kernel_log` is `{"enabled": true, "window": "1h"}`, with `enabled` as the effective state
- `flags` carries the command-line values that shape behaviour. Today that is `interval`
- `file_sha256` is the hash of the config file as the agent loaded it. The agent hashes the file every cycle. When the file on disk differs, it publishes again with `file_changed: true`, and again with `false` if the file returns to the loaded content. The agent has no reload, so a changed file takes effect after a restart
- A payload with `v` above 1 is ignored as a whole

Compatibility: an agent without this feature sends no config topic. A Panopticon that does not know the topic ignores it. Home Assistant never reads it.

### Storage

Available from v1.5.0. Published retained, only when the `panopticon` section is enabled and `lsblk` is found. There is no separate switch. The agent collects it every cycle within the 20 second collector timeout, publishes when it changed (ignoring `at`), and publishes again after 10 unchanged cycles, so the retained `at` shows the agent is alive. A forced refresh (`cmd/refresh`) publishes it whatever changed.

```json
{"v": 1, "at": "2026-12-07T10:00:00Z", "complete": true,
 "devices": [
  {"id": "sda", "type": "disk", "size": 2000398934016, "model": "EXAMPLE HDD 2TB",
   "serial": "SER0001", "wwn": "0x5000c500aaaa0001", "rota": true, "tran": "sata",
   "component": "disk-ser0001"},
  {"id": "sda1", "type": "part", "parents": ["sda"], "size": 2000397795328,
   "fstype": "linux_raid_member", "uuid": "11111111-2222-3333-4444-555555555555"},
  {"id": "sdb", "type": "disk", "size": 2000398934016, "model": "EXAMPLE HDD 2TB",
   "serial": "SER0002", "wwn": "0x5000c500aaaa0002", "rota": true, "tran": "sata",
   "component": "disk-ser0002"},
  {"id": "sdb1", "type": "part", "parents": ["sdb"], "size": 2000397795328,
   "fstype": "linux_raid_member"},
  {"id": "md0", "type": "raid1", "parents": ["sda1", "sdb1"], "size": 2000263577600,
   "fstype": "ext4",
   "md": {"level": "raid1", "state": "active", "degraded": false,
          "members": [{"id": "sda1", "slot": 0, "role": "active"},
                      {"id": "sdb1", "slot": 1, "role": "active"}]}},
  {"id": "sdc", "type": "disk", "size": 2000398934016, "model": "EXAMPLE HDD 2TB",
   "serial": "SER0003", "wwn": "0x5000c500aaaa0003", "rota": true, "tran": "sata",
   "component": "disk-ser0003"},
  {"id": "sdc1", "type": "part", "parents": ["sdc"], "size": 2000397795328,
   "fstype": "zfs_member"},
  {"id": "sdd", "type": "disk", "size": 2000398934016, "model": "EXAMPLE HDD 2TB",
   "serial": "SER0004", "wwn": "0x5000c500aaaa0004", "rota": true, "tran": "sata",
   "component": "disk-ser0004"},
  {"id": "sdd1", "type": "part", "parents": ["sdd"], "size": 2000397795328,
   "fstype": "zfs_member"},
  {"id": "zfs:tank", "type": "zpool", "parents": ["zfs:tank/mirror-0"], "size": 1995112529920,
   "zfs": {"state": "ONLINE"}},
  {"id": "zfs:tank/mirror-0", "type": "vdev", "vdev": "mirror", "parents": ["sdc1", "sdd1"],
   "zfs": {"state": "ONLINE"}},
  {"id": "zfs:tank/data", "type": "dataset", "parents": ["zfs:tank"], "mountpoint": "/tank/data"}],
 "zfs_devices": [
  {"vdev": "zfs:tank/mirror-0", "id": "sdc1", "path": "/dev/sdc1", "state": "ONLINE",
   "read": 0, "write": 0, "cksum": 0},
  {"vdev": "zfs:tank/mirror-0", "id": "sdd1", "path": "/dev/sdd1", "state": "ONLINE",
   "read": 0, "write": 0, "cksum": 0}],
 "mounts": [
  {"target": "/", "device": "md0", "fstype": "ext4", "ro": false},
  {"target": "/srv/share", "source": "host2:/export/share", "fstype": "nfs4", "ro": false}]}
```

Field rules:

- `id` names a device inside this payload and is unique within it. It is the kernel name for block devices (`sda`, `md0`), `zfs:<pool>` for a pool, `zfs:<pool>/<vdev name>` for a vdev and `zfs:<dataset>` for a dataset or zvol. A kernel name such as `sda` can change across reboots, so `id` is not stable across reboots: `serial`, `wwn` and `uuid` are the stable keys, and a consumer matches devices on those
- `type` is the `lsblk` type (`disk`, `part`, `raid1`, `lvm`, `crypt`, and so on) plus `zpool`, `vdev`, `dataset` and `zvol`. A consumer shows a `type` it does not know by its name
- `parents` lists the ids a device is built from, for example both partitions under an md array. A device without `parents` is a root. Each device appears once, with all its parents, even when `lsblk` repeats it under each parent
- All sizes are in bytes. `rota` is `true` for a rotational disk. Every string is cut at 256 bytes, on a character boundary
- `parents` follows the build direction in ZFS too: a pool's parents are its top-level vdevs, a vdev's parents are its leaf devices, and a dataset or zvol has the pool as parent
- `label` and `partlabel` are the filesystem and partition labels, `ro` is set for a read-only device, and a zvol's `kname` is its `zd*` kernel name, which joins the zvol to the `zd*` device and its partitions
- `name` is set only when the `lsblk` name differs from the kernel name, which is the case for device-mapper devices
- A disk carries `component`: the SMART collector's component for that kernel name when it has one, else `disk-<slug>` of the serial, else of the WWN, else of the kernel name. This is the rule the SMART metrics use, so a consumer can join a disk to its SMART items
- `md` is present on an md array. `state` is the state word from `/proc/mdstat` (for example `active`, `inactive`) and `degraded` is a separate flag, set when a member is missing or failed, or the array is inactive. `level` is read even when `/proc/mdstat` shows `(auto-read-only)` before it
- `zfs.state` is the pool or vdev state as `zpool status` prints it. A vdev has `vdev`, its kind: `mirror`, `raidz1` to `raidz3`, `draid`, `spare`, `replacing`, `indirect`, and so on. A pool carries `size` from `zpool list`
- `zfs_devices` is a separate list of the leaf devices of each pool. `vdev` is the id of the enclosing vdev, or of the pool for a plain-disk vdev. `id` is the kernel name when the path resolved to a block device listed in `devices`, and is left out otherwise (file vdevs, devices dropped as virtual). `role` is left out for a data device and is `spare`, `cache`, `log`, `special` or `dedup` otherwise. `read`, `write` and `cksum` are the error counters, with unit suffixes such as `1.2K` expanded to rounded numbers (powers of 1000)
- `mounts` lists real mounts only. `device` is the id of the device in this payload, found by major and minor number, or by name for btrfs and `/dev/mapper` sources. A mount of a pool's root dataset links to `zfs:<pool>`. A mount whose device is not in the payload (network, 9p, virtiofs) carries `source` instead. A mount whose device was cut by a limit keeps the cut id in `source` and has no `device`. `root` is set when it is not `/`. `squashfs` and `overlay` mounts are not reported. From v1.5.1, `nfsd` and `fuse.lxcfs` (lxcfs) mounts are not reported either, nor `fuse` mounts whose source is not `host:path` or `//host/share` (or `\\host\share`), such as pmxcfs on `/etc/pve`. The same filter applies to the filesystem sensors, so these mounts have no usage sensors either
- `loop`, `ram`, `zram`, `rom` and `nbd` devices are left out unless something is mounted from them. Snap loop devices are dropped because they are squashfs mounts

Limits and failures:

- At most 1000 `devices`, 500 `mounts` and 256 KiB of JSON. Past a count limit the agent cuts the device list (`zvol` entries first, then `dataset`, then other devices, from the end) or the mount list (from the end) on its own. Only when the JSON is still over 256 KiB does it keep cutting in the order `zvol`, `dataset`, other devices, mounts, `zfs_devices`. A mount whose device was cut keeps the device id in `source`. An md member naming a cut device is dropped, a `zfs_devices` entry of a cut vdev is dropped, and a `zfs_devices` `id` naming a cut device is cleared. It sets `complete` to `false` and counts every cut entry in `omitted`, including `zfs_devices` entries dropped with their vdev. A dataset or zvol whose id is already taken (a vdev of that name, or two names equal after the 256 byte cut) is skipped and counted in `omitted` too
- A list is present (possibly `[]`) when its source was read, and absent when it was not
- `complete` is `true` only when every source was read and nothing was cut. When a source failed, `complete` is `false` and `error` holds a short reason. A limit cut alone sets only `complete: false` and `omitted`, with no `error`. The reasons are `lsblk failed`, `zpool status failed`, `zpool list failed`, `zfs list failed`, `mdstat failed` or `mountinfo failed`
- When `lsblk` fails, the payload has `complete: false`, `error` and no lists at all
- When `zpool` or `zfs` fails, the block devices and mounts are published as usual, with `complete: false`, `error` and `"missing": ["zfs"]`
- `missing` names the sections that were not read: `zfs`, `md` (`/proc/mdstat` unreadable) and `mounts` (`/proc/self/mountinfo` unreadable, in which case `mounts` is absent)
- An incomplete payload never means "gone". A consumer marks nothing gone from it, and keeps what it knew for any section the payload does not carry

Choices made in the agent, which a consumer can rely on:

- `zpool status -P` is parsed as text. `-j` is not used, so the result does not depend on the OpenZFS release. The parser is tested against output from several releases
- `zfs list` runs every cycle, and never lists snapshots. Datasets are listed only while mounted: a dataset appears as a `dataset` device only when `/proc/self/mountinfo` has a mount with filesystem type `zfs` and the dataset name as its source. Zvols are always listed. When `/proc/self/mountinfo` could not be read (`missing` has `mounts`), mounted and unmounted datasets cannot be told apart, so every dataset is listed
- `zfs_devices` stays a separate list from the pool and vdev entries in `devices`
- `md.state` is the `/proc/mdstat` state word, with `degraded` as its own flag
- A pool's root dataset is not a separate device: it is the `zpool` device itself
- Nested vdevs, such as a spare or a replacement in progress: a top-level vdev id is `zfs:<pool>/<name>`, and a nested one is the id of its enclosing vdev plus `/<name>` (for example `zfs:tank/mirror-0/replacing-1`). Leaves under a `dedup` group carry the role `dedup`
- A zvol's partitions (`zd0p1`) name the zvol id as their parent. An `lsblk` `zd*` device that matches no zvol carries no `component`
- The device and mount counts are applied on their own lists first (zvols, then datasets, then other devices from the end; mounts from the end). The 256 KiB limit then cuts in the combined order

Compatibility: an agent without this feature sends no storage topic, and its manifest has no `storage` in `features`. A Panopticon that does not know the topic ignores it. Home Assistant never reads it, and no Home Assistant topic or discovery changes: the md, ZFS and filesystem metrics stay as they are.

## The storage command

```bash
sudo server-status -c /etc/server-status/config.yaml storage
```

Prints the same payload to stdout as indented JSON. It does not need the `panopticon` section, never publishes, and fails when `lsblk` is not found. When `smartctl` is present it runs one SMART collect first, so `component` matches what the agent publishes.

## The maintenance command

```bash
sudo server-status -c /etc/server-status/config.yaml maintenance on --for 2h --reason "kernel upgrade"
sudo server-status -c /etc/server-status/config.yaml maintenance off
```

`--for` takes a duration (`30m`, `2h`) or a number of minutes and defaults to 1 hour. `--reason` is limited to 200 characters. The command publishes to every MQTT sink in the config on its own short-lived connection, with client id `server-status-<node>-cli` and no last will, so it neither displaces the running agent nor marks the host offline. It refuses to run when the `panopticon` section is not enabled.

## SMART self-tests

Available from v1.7.0, off unless `smart_tests.enabled` is true. The agent starts self-tests on a schedule and publishes three topics: a retained result per disk, live run events and a retained run state. Layouts are in [MQTT topics](../../reference/topics/#smart-self-tests); how a run is ordered, gated and timed is on [SMART self-tests](../../metrics/smart-tests/).

Compatibility: an agent without this feature sends no `smart` topics and has no `smart-tests` in `features`. A Panopticon that does not know the topics ignores them, as it ignores unknown manifest fields. The topic version is 1; a breaking change raises `v`. With the `panopticon` section off the tests still run and the Home Assistant self-test sensors show the outcome.

The commands `smart-test-run` and `smart-test-abort` are listed in the manifest only when the runner exists. See [MQTT commands](../../control/mqtt/#smart-self-test-commands).

## Refresh on demand

Panopticon publishes `1` to `<base>/<node>/cmd/refresh`, the same command the Home Assistant Refresh button sends. The agent runs a collect-and-publish cycle at once and answers on `.../cmd/refresh/result`. No configuration is needed; the command exists whether or not the integration is on.

## Issue detail

Metrics whose detail does not fit a state publish it on their `attributes` topic, for example `systemd_failed_list` with `{"units": ["backup.service"]}`. Panopticon stores the latest attribute object with its item, so an issue on the host (for example on `systemd_failed_units`) can show the unit names next to it. See [MQTT topics](../../reference/topics/#attributes).

## Clean uninstall

With the integration on, `--purge` also clears the retained manifest, maintenance, containers, storage and config topics, and the retained SMART state topic and the result topics of the disks present at that moment. See [Clean uninstall](../../reliability/purge/).

## Panopticon

<div style="text-align: center;">
<table>
  <tr>
    <td align="center"><a href="https://github.com/giovi321/panopticon"><img src="https://img.shields.io/badge/Panopticon-1f2937?style=for-the-badge&amp;logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNTYgMjU2IiByb2xlPSJpbWciIGFyaWEtbGFiZWw9IlBhbm9wdGljb24iPjxwYXRoIGZpbGw9IiNmY2NhMjEiIGZpbGwtcnVsZT0iZXZlbm9kZCIgZD0iTTE2LjU2IDE1OC41NyBMMTI4IDk0LjIzIEwyMzkuNDQgMTU4LjU3IEwxMjggMjIyLjkxIFogTTYwLjY3IDE1OC41NyBMMTI4IDE5Ny40NCBMMTk1LjMzIDE1OC41NyBMMTI4IDExOS43IFogTTExMC4wMSAxNTguNTcgTDEyOCAxNDAuNTggTDE0NS45OSAxNTguNTcgTDEyOCAxNzYuNTcgWiBNMTM5LjAzIDc0Ljg4IEwxMzkuMDMgMzMuMDkgTDExNi45NyAzMy4wOSBMMTE2Ljk3IDc0Ljg4IFogTTYzLjIyIDEwOC40NCBMMjcuMDMgODcuNTQgTDE2IDEwNi42NCBMNTIuMTkgMTI3LjU0IFogTTIwMy44MSAxMjcuNTQgTDI0MCAxMDYuNjQgTDIyOC45NyA4Ny41NCBMMTkyLjc4IDEwOC40NCBaIi8%2BPC9zdmc%2B" alt="Panopticon"></a><br><sub>The monitoring core it feeds</sub></td>
  </tr>
</table>
</div>

[Panopticon](https://github.com/giovi321/panopticon) is the monitoring core this agent feeds. Its documentation is at [giovi321.github.io/panopticon](https://giovi321.github.io/panopticon/).
