---
title: "Configuration reference"
description: "Every configuration field, its type, and its default"
---

The config is a single YAML file passed with `-c`. Any `${VAR}` is expanded from the environment before parsing. This page lists every field. For a guided setup see [Configuration](../../getting-started/configuration/).

## Top level

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `node` | string | hostname | Stable identity used in MQTT topics and entity ids. Sanitized to `[a-z0-9-]` |
| `friendly_name` | string | `node` | Display name of the device in Home Assistant |
| `parent` | string | (none) | Node of a parent host. This device links to it via `via_device`. Sanitized |
| `hierarchy` | string | `grouped` | `grouped` puts disks/GPU/arrays/docker on their own sub-devices; `flat` puts everything on the host device |
| `sinks` | list | (none) | One or more output sinks (see below). At least one is required |
| `disks` | map | (none) | Maps a disk serial (as reported by `smartctl`) to a short alias used in the sub-device name |
| `smart_attributes` | string | `curated` | `curated` publishes a hand-picked set of SMART attributes; `full` additionally emits a `disk_smart_raw` diagnostic containing the whole parsed smartctl output as JSON |
| `control` | object | (none) | The inbound control surface (see below) |
| `update` | object | defaults below | Self-update source (see below) |
| `rsnapshot` | object | defaults below | Rsnapshot backup monitoring (see below) |
| `state_dir` | string | `/var/lib/server-status` | Directory for the agent's own state files. Today it holds the SMART self-test run state and unpublished results (see [SMART self-tests](../../metrics/smart-tests/)). The systemd unit creates it through `StateDirectory=server-status` |
| `smart_tests` | object | off | Scheduled SMART self-tests (see below) |
| `kernel_log` | object | on, window `1h` | ATA link errors from the kernel log (see below) |
| `systemd` | object | no exclusions | Failed-unit count exclusions (see below) |
| `peers` | object | off | Peer watch: off-site observers that agree before alerting and send Telegram messages directly. See [Peers](#peers) and [Peer watch](../../integrations/peer-watch/) |
| `panopticon` | object | off | Opt-in agent contract for the Panopticon monitoring core: `enabled`, `kind`, `address`, `tags`, `doc`, `container_labels`. See [Panopticon integration](../../integrations/panopticon/) |

## Sinks

Each entry in `sinks` has a `type` of `mqtt` or `webhook`. Fields apply to the type shown.

| Field | Type | Default | Applies to | Description |
|-------|------|---------|-----------|-------------|
| `type` | string | (required) | both | `mqtt` or `webhook` |
| `host` | string | (required) | mqtt | Broker hostname or IP |
| `port` | int | `1883` | mqtt | Broker port |
| `username` | string | (none) | mqtt | Broker username (omit for anonymous) |
| `password` | string | (none) | mqtt | Broker password (use `${MQTT_PASSWORD}`) |
| `base_topic` | string | `server-status` | mqtt | Root of the state/availability/command topics |
| `discovery_prefix` | string | `homeassistant` | mqtt | Home Assistant discovery prefix |
| `retain` | bool | `false` | mqtt | Retain state values. Discovery configs are always retained regardless |
| `qos` | int | `0` | mqtt | MQTT QoS for published messages |
| `url` | string | (required) | webhook | Endpoint the snapshot JSON is POSTed to |
| `token` | string | (none) | webhook | Sent as `Authorization: Bearer <token>` |
| `on_change` | bool | `false` | webhook | POST only when the metrics changed since the last successful delivery |

## Control

```yaml
control:
  http:
    enabled: true
    bind: 127.0.0.1
    port: 9099
    token: ${CONTROL_TOKEN}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `control.http.enabled` | bool | `false` | Start the HTTP control server |
| `control.http.bind` | string | (none) | Bind address. Use `127.0.0.1` unless a remote consumer needs it |
| `control.http.port` | int | (none) | TCP port to listen on |
| `control.http.token` | string | (none) | Bearer token. `/snapshot` is open when unset; commands are refused unless a token is set |

See [HTTP control API](../../control/http/) for endpoint behavior.

## Update

```yaml
update:
  repo: giovi321/server-status
  check_interval_seconds: 21600
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `update.repo` | string | `giovi321/server-status` | GitHub `owner/name` the self-update pulls its latest release from |
| `update.check_interval_seconds` | int | `21600` | How often the agent resolves the latest release to populate the Home Assistant update entity (6 hours). Also a rate-limit budget: GitHub allows 60 unauthenticated API requests per hour per source address, shared by every host behind it |

## Rsnapshot

```yaml
rsnapshot:
  stuck_after: 12h
  margin: 8h
  configs:
    - path: /etc/rsnapshot-host1.conf
      name: host1
      max_age:
        daily: 26h
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `rsnapshot.configs` | list | (none) | Config files to monitor. When empty, `/etc/rsnapshot.conf` and `/etc/rsnapshot-*.conf` are auto-discovered (packaging and editor leftovers like `.dpkg-dist` or `.bak` are skipped) |
| `rsnapshot.configs[].path` | string | (required) | Path of the rsnapshot config file |
| `rsnapshot.configs[].name` | string | derived | Sub-device name. Defaults to `main` for `/etc/rsnapshot.conf`, otherwise the filename minus the `rsnapshot-` prefix and `.conf` suffix |
| `rsnapshot.configs[].max_age` | map | (none) | Per-interval staleness bound, keyed by retain interval name. Overrides the cron-derived bound for that interval |
| `rsnapshot.stuck_after` | string | `12h` | A run whose lock has been held longer than this counts as stuck |
| `rsnapshot.margin` | string | `8h` | Slack added to the cron-derived staleness bound, covering run duration and serialization delays |

Durations use Go syntax (`12h`, `90m`). An empty, invalid, or non-positive `stuck_after` or `margin` falls back to its default; an invalid `max_age` value is dropped, so that interval keeps the cron-derived bound.

## SMART self-tests

```yaml
smart_tests:
  enabled: true
  type: long
  schedule:
    every: monthly
    day: 15
    window: "01:00-05:00"
  disks: all
  exclude: []
  max_parallel: 0
  stagger: 30s
  poll_interval: 10m
  run_limit: 7d
  limit_factor: 2
  limit_extra: 1h
```

The block is off unless `enabled: true`. An absent block, or a block without `enabled: true`, runs nothing, publishes no topic and adds no manifest feature, so an upgrade changes nothing on a host that does not set it. The whole block is still validated when it is present, also with `enabled: false`. How a run works is on [SMART self-tests](../../metrics/smart-tests/).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `smart_tests.enabled` | bool | `false` | Run scheduled self-tests |
| `smart_tests.type` | string | `long` | `long` or `short` |
| `smart_tests.schedule.every` | string | `monthly` | `monthly` or `weekly` |
| `smart_tests.schedule.day` | string | `1` (monthly), `sun` (weekly) | Monthly: day of the month, 1 to 28. Weekly: `mon`, `tue`, `wed`, `thu`, `fri`, `sat` or `sun` |
| `smart_tests.schedule.window` | string | `01:00-05:00` | Local time of the agent's host, `HH:MM-HH:MM`. A run starts only inside it. A window that crosses midnight (`22:00-02:30`) belongs to the day it starts on. Start and end must differ |
| `smart_tests.disks` | string | `all` | `all` tests every disk the SMART collector publishes. `arrays` tests the current members of the listed arrays and pools |
| `smart_tests.arrays` | list | (none) | With `disks: arrays`: md names (`md0`) or ZFS pool names (`tank`). Required and non-empty in that mode. A name that matches nothing is reported by `smart-tests plan` |
| `smart_tests.exclude` | list | (none) | Serials or WWNs that are never tested |
| `smart_tests.max_parallel` | int | `0` | Cap on disks under test at once. `0` means no cap beyond the group rule |
| `smart_tests.stagger` | duration | `30s` | Gap between two test starts on this host |
| `smart_tests.poll_interval` | duration | `10m` | How often a running test is read |
| `smart_tests.run_limit` | duration | `7d` | Disks not started this long after the run began are reported as `skipped` |
| `smart_tests.limit_factor` | float | `2` | A test is stopped as `timeout` after `limit_factor` times the drive's own estimate plus `limit_extra`. From 1 to 10. Without an estimate it also stretches the fallback limits by `limit_factor / 2` |
| `smart_tests.limit_extra` | duration | `1h` | Added on top of the scaled estimate. `0` or more |

`stagger`, `poll_interval`, `run_limit` and `limit_extra` accept Go durations (`30s`, `10m`, `36h`) and whole days with a `d` suffix (`7d`). All but `limit_extra` must be positive; `limit_extra` may be `0`. The agent loads no config with an unknown `type`, `every` or `disks`, a day out of range, a window that does not parse, a negative `max_parallel`, a `limit_factor` outside 1 to 10, a negative `limit_extra`, or `disks: arrays` with an empty list.

The default weekly day, `sun`, can fall on the first Sunday of the month, when Debian's `checkarray` runs md checks. The busy check covers that: a disk of an array that is checking waits until the check ends (see [SMART self-tests](../../metrics/smart-tests/#busy-checks)).

The schedule is published in the `config` topic as `smart_tests` (durations as text, for example `7d`, `30s`, `10m`), so Panopticon can show it.

## Kernel log

The `kernel` collector counts ATA exceptions, link resets and disabled devices per disk from the kernel log. It is on by default on any host where `journalctl -k` is readable. See [Kernel log](../../metrics/reference/#kernel-log-per-disk-sub-device) for the items.

```yaml
kernel_log:
  enabled: true
  window: 1h
```

| Key | Type | Default | Meaning |
|-----|------|---------|---------|
| `kernel_log.enabled` | bool | `true` | `false` turns the collector off. A missing key means on |
| `kernel_log.window` | duration | `1h` | How far back the `_recent` items count lines. Between `5m` and `24h`. Accepts Go durations (`30m`) and whole days (`1d`). The agent refuses to load a config with any other value |

The setting is published in the `config` topic as `kernel_log`, with `enabled` as the effective state.

## systemd

```yaml
systemd:
  exclude:
    - "backup-job@*.service"
```

| Key | Type | Default | Meaning |
|-----|------|---------|---------|
| `systemd.exclude` | list of strings | empty | Unit name patterns (`path.Match` globs: `*`, `?`, `[a-z]`) left out of the `systemd_failed_units` count. Matching failed units are still listed in `systemd_failed_list`, marked `(excluded)`. The agent refuses to load a config with an invalid pattern and names the key and the pattern |

:::caution
Do not use a pattern that also matches an alert handler unit. For example `backup-*@*` would also hide `backup-notify-fail@`, the unit that reports the failure, so a broken handler would never raise the count.
:::

The setting is published in the `config` topic as `systemd`.

## Peers

Peer watch: hosts that watch a site and each other from outside, agree before alerting, and send Telegram messages directly. Off unless `peers.enabled` is `true`; the other keys are validated only when it is. Concepts, the agreement table and setup are on [Peer watch](../../integrations/peer-watch/).

```yaml
peers:
  enabled: true
  observer: true
  name: observer-a
  rank: [observer-a, observer-b]
  listen: 198.51.100.1:9480
  secret: ${PEER_SECRET}
  telegram:
    token: ${PEER_TELEGRAM_TOKEN}
    chat_id: ${PEER_TELEGRAM_CHAT}
  controls:
    - {type: tcp, address: "192.0.2.53:443"}
  observers:
    - name: observer-b
  targets:
    - name: home
      alert: always
      probes:
        - {type: tcp, address: "203.0.113.10:443"}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | bool | `false` | Switches peer watch on |
| `observer` | bool | `false` | This host is an observer: it votes and sends messages. Without it the host only probes and publishes metrics |
| `name` | string | `node` | This host's name in views and messages. Defaults to the top-level `node`; set one of the two, or the config is refused. Must not contain `/`, `+`, `#` or whitespace |
| `interval` | duration | `60s` | Probe and exchange cycle. Between `15s` and `5m`. Use the same value on every observer |
| `dry_run` | bool | `false` | Log the messages instead of sending them |
| `rank` | list | (none) | Observer names in sending order, the same on every observer. An observer must list its own name, every name must match this observer or a configured observer exactly, case included, and none may repeat (ignoring case) |
| `listen` | string | (none) | `ip:port` of the view listener. A specific IP address, no wildcard and no host name. Empty: this host does not listen |
| `secret` | string | (none) | Mesh signing key, at least 32 bytes. Required for an observer. Use `${VAR}` |
| `previous_secret` | string | (none) | Old key, accepted for verification only, during rotation. At least 32 bytes when set |
| `resolvers` | list | system | DNS servers as `ip:port` (specific IP, no wildcard) used by probes and the Telegram client |
| `panopticon_target` | string | (none) | Name of a target. While it is up, `fallback` targets and all path notices are held back. Must name a configured target |
| `controls` | list of probes | (none) | Probes to places that always answer. An observer needs at least one |
| `observers` | list | (none) | The other observers (below) |
| `targets` | list | (none) | What to judge (below) |
| `telegram` | object | (none) | The bot (below). An observer that is not in `dry_run` needs `token` and `chat_id` |

An observer with `peers.secret` missing, no `controls`, or no Telegram settings outside `dry_run` fails to start with a config error.

### Peers observers

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `name` | string | (required) | The other observer's name. No `/`, `+`, `#` or whitespace. Unique among observers, ignoring case, and different from this host's name. `controls` is reserved |
| `url` | string | (none) | `http://` or `https://` URL of its listener. Set: this host dials it once per cycle. Empty: it dials this host |
| `probe` | probe | (none) | Only on a host that is not an observer: a probe that tells whether the observer is reachable |

### Peers targets

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `name` | string | (required) | Lower case letters, digits and `-`, starting with a letter or digit. Unique among targets and observers. `controls` is reserved |
| `after` | list | (none) | Targets that must be up for this one to be judged. Each must be listed earlier in `targets` |
| `alert` | string | `fallback` | `always` or `fallback` |
| `probes` | list | (required) | At least one probe. The target is down when all fail |

### Peers probes

Used in `controls`, `targets[].probes` and `observers[].probe`.

| Field | Type | Default | Applies to | Description |
|-------|------|---------|-----------|-------------|
| `name` | string | derived | all | Label in logs |
| `type` | string | (required) | all | `tcp`, `http` or `wg_handshake` |
| `address` | string | (required) | tcp | `host:port`, port 1 to 65535 |
| `url` | string | (required) | http | `http://` or `https://` URL |
| `connect` | string | (none) | http | `ip:port` dialled instead of the URL's host. The URL host is kept for TLS and the `Host` header, so no DNS lookup is needed |
| `expect` | string | `any` | http | `any` (a response below 500) or `2xx` |
| `interface` | string | (required) | wg_handshake | WireGuard interface name, read with `wg show` |
| `peer_key` | string | (required) | wg_handshake | The peer's public key |
| `max_age` | duration | `4m` | wg_handshake | Largest accepted age of the latest handshake. Must be positive |

### Peers telegram

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `token` | string | (none) | Bot token. Use `${VAR}` |
| `chat_id` | string | (none) | Chat that receives the messages |
| `api_url` | string | `https://api.telegram.org` | Bot API base URL. Must be `http://` or `https://` |

## Full example

```yaml
node: host1
friendly_name: Host 1
parent: hv1
hierarchy: grouped

sinks:
  - type: mqtt
    host: 192.0.2.10
    port: 1883
    username: mqtt
    password: ${MQTT_PASSWORD}
    base_topic: server-status
    discovery_prefix: homeassistant
    retain: false
    qos: 0
  - type: webhook
    url: https://n8n.example.com/webhook/server-status
    token: ${WEBHOOK_TOKEN}
    on_change: true

control:
  http:
    enabled: true
    bind: 127.0.0.1
    port: 9099
    token: ${CONTROL_TOKEN}

update:
  repo: giovi321/server-status
  check_interval_seconds: 21600

rsnapshot:
  stuck_after: 12h
  margin: 8h

disks:
  "WD-WCC4N7XXXXXX": data-1
smart_attributes: curated

state_dir: /var/lib/server-status
smart_tests:
  enabled: false

kernel_log:
  window: 1h
```
