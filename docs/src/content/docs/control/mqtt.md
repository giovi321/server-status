---
title: "MQTT commands"
description: "Trigger refresh, restart, and update over MQTT"
---

When an MQTT sink is configured, the agent subscribes to a command topic for its node and exposes the same three commands, plus two for SMART self-tests when they are enabled, as the [HTTP control API](../http/). It also publishes Home Assistant button and update entities so you can trigger them from a dashboard.

## Command topics

```
<base>/<node>/cmd/<command>            (inbound, send payload "1")
<base>/<node>/cmd/<command>/result     (outbound, JSON {ok, message})
```

Publish `1` to the command topic (the two SMART commands take an empty payload or a JSON object, and refuse `1`); the agent runs it and publishes the result (non-retained) to the `/result` subtopic. Retained messages on command topics are ignored, so a stale retained command cannot re-fire when the agent reconnects.

```bash
mosquitto_pub -h 192.0.2.10 -u mqtt -P "$PW" \
  -t server-status/host1/cmd/refresh -m 1
```

## The commands

| Command | Effect | Result message |
|---------|--------|----------------|
| `refresh` | Run a collect-and-publish cycle now, instead of waiting for the next interval | `refresh queued` |
| `restart` | `systemctl restart server-status` on the host | `restarting` |
| `update` | Check for a newer release and, if there is one, download, verify, swap, and restart. See [Self-update](../self-update/) | `updated to <version>, restarting`, or `already up to date (<version>)` |

### SMART self-test commands

Registered only when `smart_tests.enabled` is true and `smartctl` is installed; they then appear in the manifest's `commands`. Each answers on `.../cmd/<command>/result` as usual.

| Command | Payload | Effect |
|---------|---------|--------|
| `smart-test-run` | empty or a JSON object | Start a run now. It ignores the window and follows the same group, busy, maintenance, `max_parallel` and stagger rules. Refused while a run is active, when the topology is incomplete, or when a named disk is unknown or excluded |
| `smart-test-abort` | empty or `{}` | Send `smartctl -X` to every disk the agent is testing, mark it `aborted`, end waiting disks as `skipped` and finish the run. A test started by hand is never touched |

The `smart-test-run` payload is a JSON object, all keys optional:

```json
{"disks": ["sda", "sdb"], "type": "short"}
```

- `disks` lists kernel names, at most 64. It overrides the configured `disks` and `arrays` scope and still honours `exclude`. Any unknown or excluded name refuses the whole request. Names are resolved to serials at once
- `type` is `short` or `long` and overrides the configured type for this run
- Unknown keys, trailing data and a payload over 4096 bytes are refused

Before sending `smartctl -X` the agent reads the drive again. A test that has already ended keeps its real result and is not counted as aborted. A drive that is absent from the topology, whose status cannot be read, or that does not accept `smartctl -X`, is left testing, the abort command answers `ok: false`, and the disk ends by its own result or time limit. The run is marked `aborted: true` in the state file once an abort was requested, also when some drives could not be stopped.

Commands run in their own goroutine, so a slow command does not hold up other messages on the connection; a command that takes long publishes its result when it finishes.

```bash
mosquitto_pub -h 192.0.2.10 -u mqtt -P "$PW" \
  -t server-status/host1/cmd/smart-test-run -m '{"disks":["sda"],"type":"short"}'
```

`server-status smart-tests run` and `abort` send these commands for you. See [SMART self-tests](../../metrics/smart-tests/#manual-runs).

An unknown command returns `{"ok":false,"message":"unknown command: <name>"}`.

## Home Assistant entities

On connect the agent publishes discovery for, on the host device:

- a **Refresh** button (`button.<node>_refresh`)
- a **Restart** button (`button.<node>_restart`)
- an **Agent** update entity (`update.<node>_agent`) whose Install action maps to the `update` command

Pressing a button publishes `1` to the matching command topic. These entities are created whenever an MQTT sink is present; there is no separate switch to enable them.

The update entity carries a real state: the agent publishes the installed version and the latest release it can see, so Home Assistant marks the host as having an update available and enables Install by itself. See [Self-update](../self-update/).

:::note[restart and update need privilege]
Both shell out to `systemctl`. The bundled systemd unit runs as `root`, so they work out of the box. If you run the agent as a non-root user, it must be allowed to restart its own service.
:::
