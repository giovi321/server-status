---
title: "Panopticon integration"
description: "The opt-in agent contract between server-status and the Panopticon monitoring core"
---

server-status is a Home Assistant agent first. It can also act as the agent of [Panopticon](https://github.com/giovi321/panopticon), a self-hosted monitoring core that reads the same MQTT topics directly, the way a Wazuh agent reports to its manager. Panopticon's repository is private; this page is the agent's half of the contract, and Panopticon documents its half in `docs/PLAN.md` (A3, "server-status-go agent contract") and `docs/API.md`.

Everything on this page is off by default. Without a `panopticon` section in the config the agent publishes exactly what it published before, and Home Assistant never reads any of these topics.

## What the integration adds

| Feature | Topic | Retained | Panopticon uses it to |
|---------|-------|----------|-----------------------|
| Manifest | `<base>/<node>/panopticon/manifest` | yes | Fill the map node (kind, parent link, address, tags, doc) and set this host's stale time from its publish interval |
| Lifecycle events | `<base>/<node>/panopticon/event` | no | Know when the host booted and when an `offline` is a planned stop rather than an outage |
| Maintenance | `<base>/<node>/panopticon/maintenance` | yes | Hold paging for this host while you work on it |
| Containers | `<base>/<node>/panopticon/containers` | yes | Build one node per container and compose stack, with restart policy, restart count and exit code |
| Refresh on demand | `<base>/<node>/cmd/refresh` (existing) | no | Ask for a fresh snapshot during triage or to confirm a recovery |
| Problem detail | `.../attributes` (existing) | as `retain` | Show which units failed, which containers are listed, and so on |

The last two existed before the integration and work for every agent; Panopticon simply uses them.

## Configuration

```yaml
node: web-vm
parent: hypervisor          # the host this one runs on (also Home Assistant's via_device)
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
  "parent": "hypervisor",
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
- `features` is optional and lists optional topics this agent publishes. `containers` is present when the containers topic is active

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

Available from the first release after v1.2.0. Published retained, only when the `panopticon` section is enabled and the Docker CLI is present. The agent runs `docker ps -a` and one batched `docker inspect` per cycle, publishes when the list changed, and publishes again after 10 unchanged cycles, so the retained `at` shows the agent is alive.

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

## The maintenance command

```bash
sudo server-status -c /etc/server-status/config.yaml maintenance on --for 2h --reason "kernel upgrade"
sudo server-status -c /etc/server-status/config.yaml maintenance off
```

`--for` takes a duration (`30m`, `2h`) or a number of minutes and defaults to 1 hour. `--reason` is limited to 200 characters. The command publishes to every MQTT sink in the config on its own short-lived connection, with client id `server-status-<node>-cli` and no last will, so it neither displaces the running agent nor marks the host offline. It refuses to run when the `panopticon` section is not enabled.

## Refresh on demand

Panopticon publishes `1` to `<base>/<node>/cmd/refresh`, the same command the Home Assistant Refresh button sends. The agent runs a collect-and-publish cycle at once and answers on `.../cmd/refresh/result`. No configuration is needed; the command exists whether or not the integration is on.

## Problem detail

Metrics whose detail does not fit a state publish it on their `attributes` topic, for example `systemd_failed_list` with `{"units": ["backup.service"]}`. Panopticon stores the latest attribute object with its item, so a problem on the host (for example on `systemd_failed_units`) can show the unit names next to it. See [MQTT topics](../../reference/topics/#attributes).

## Clean uninstall

With the integration on, `--purge` also clears the retained manifest, maintenance and containers topics. See [Clean uninstall](../../reliability/purge/).
