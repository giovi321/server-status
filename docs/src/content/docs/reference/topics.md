---
title: "MQTT topics"
description: "The exact topic layout for state, availability, discovery, and commands"
---

Everything the MQTT sink publishes lives under two roots: the `base_topic` (default `server-status`) for state, availability, and commands, and the `discovery_prefix` (default `homeassistant`) for Home Assistant discovery configs. The examples below use node `host1`.

## State

```
<base>/<node>[/<component>]/<key>[/<instance>]
```

- Host metric: `server-status/host1/cpu_usage`
- Multi-instance metric: `server-status/host1/fs_usage/mnt-data` (the instance is slugified to `[a-z0-9-]`)
- Sub-device metric: `server-status/host1/<component>/<key>[/<instance>]`

State values are plain strings. Binary sensors use `ON`/`OFF`. State is retained only when the sink's `retain` is `true` (default `false`).

Home Assistant discards a state longer than 255 characters, so string states are clipped to that length on publish.

## Attributes

```
<base>/<node>[/<component>]/<key>[/<instance>]/attributes
```

Metrics that carry more detail than a 255-character state can hold publish a JSON object here, and their discovery config points `json_attributes_topic` at it. Home Assistant surfaces the object's keys as entity attributes, which have no length limit. Example: `server-status/host1/docker/docker_containers/attributes`.

The payload is always a JSON object, never a bare array, so no `json_attributes_template` is involved. It follows the same `retain` setting as state. Metrics without attributes publish nothing here and omit `json_attributes_topic` entirely.

## Availability

```
<base>/<node>/availability     ->  online | offline
```

`server-status/host1/availability`. Published `online` (retained) on connect, and `offline` (retained) on clean shutdown or via the MQTT last-will if the connection drops. Every entity's discovery points its `availability_topic` here.

## Discovery config

```
<discovery_prefix>/<component>/<node>/<object_id>/config
```

- `component` is one of `sensor`, `binary_sensor`, `button`, `update`
- `object_id` is `<node>_<key>`, or `<node>_<component>_<key>` for sub-device entities, with the instance slug appended when present

Examples:

```
homeassistant/sensor/host1/host1_cpu_usage/config
homeassistant/sensor/host1/host1_fs_usage_mnt-data/config
homeassistant/binary_sensor/host1/host1_reboot_required/config
homeassistant/button/host1/host1_cmd_refresh/config
homeassistant/update/host1/host1_agent/config
```

Discovery configs are always published retained, so entities survive a broker or Home Assistant restart. They are re-sent once per broker connection. Clearing them (an empty retained payload) is exactly what `--purge` does. See [Clean uninstall](../../reliability/purge/).

## Commands

```
<base>/<node>/cmd/<command>            (inbound, payload "1")
<base>/<node>/cmd/<command>/result     (outbound, JSON {ok, message})
```

Publishing `1` to `server-status/host1/cmd/refresh` triggers the command; the agent publishes the result (non-retained) to `.../cmd/refresh/result`. Retained command messages are ignored, so a stale retained command can never re-fire on reconnect. See [MQTT commands](../../control/mqtt/).

## Agent update entity

The update entity's discovery sets its state topic to:

```
<base>/<node>/agent/update            JSON {installed_version, latest_version}
```

The Install action maps to the `update` command topic.

The payload is published **retained**, so the entity has a version the moment Home Assistant subscribes rather than showing unknown until the next check:

```json
{
  "installed_version": "v1.0.3",
  "latest_version": "v1.0.4",
  "title": "server-status v1.0.4",
  "release_url": "https://github.com/giovi321/server-status/releases/tag/v1.0.4"
}
```

`installed_version` is the running build. `latest_version` comes from the GitHub release check, refreshed every `update.check_interval_seconds` (default 6 hours) on a goroutine separate from the publish cycle, so a slow GitHub response delays neither a publish nor the watchdog ping. Before the first successful check, `latest_version` is omitted rather than sent empty, which Home Assistant reads as "not known yet". A failed check keeps the last known value instead of blanking it.

`--purge` clears this topic along with the discovery configs.

## Panopticon

Published only when the `panopticon` section of the config is enabled:

```
<base>/<node>/panopticon/manifest      retained JSON, on every (re)connect
<base>/<node>/panopticon/event         JSON lifecycle event (start, shutdown), not retained
<base>/<node>/panopticon/maintenance   retained JSON, set by the maintenance command
<base>/<node>/panopticon/containers    retained JSON, container inventory; needs Docker too
<base>/<node>/panopticon/storage       retained JSON, disk, array, volume and mount graph; needs lsblk
<base>/<node>/panopticon/config        retained JSON, effective config with secrets removed
<base>/<node>/panopticon/smart/result/<component>   retained JSON, one per disk, SMART self-test result
<base>/<node>/panopticon/smart/event   JSON SMART self-test run event, not retained
<base>/<node>/panopticon/smart/state   retained JSON, SMART self-test run state
```

Payloads and their versioning are on the [Panopticon integration](../../integrations/panopticon/) page.

## SMART self-tests

Published only when `smart_tests.enabled` is `true` and the `panopticon` section is enabled. Every payload has `"v": 1`. Without the `panopticon` section the tests still run and the `disk_self_test_*` sensors show the outcome. How a run works is on [SMART self-tests](../../metrics/smart-tests/).

### Result

`<base>/<node>/panopticon/smart/result/<component>`, retained, one per disk, replaced at each result. `<component>` is the disk's sub-device component, for example `disk-abc123`.

```json
{
  "v": 1,
  "run": "2026-12-15T01:00:00Z",
  "component": "disk-abc123",
  "device": "sda",
  "serial": "S1",
  "model": "EXAMPLE HDD",
  "groups": ["md0"],
  "type": "long",
  "started": "2026-12-15T01:00:30Z",
  "ended": "2026-12-15T19:42:10Z",
  "result": "passed",
  "detail": "Completed without error",
  "lba_first_error": null,
  "power_on_hours": 41230,
  "retries": 0,
  "smartctl_exit_bits": 4,
  "smartctl": {},
  "arrays": [{"name": "md0", "level": "raid1", "state": "clean", "sync_action": "idle",
              "members": [{"device": "sda", "serial": "S1", "role": "active"},
                          {"device": "sdb", "serial": "S2", "role": "active"}]}],
  "at": "2026-12-15T19:42:11Z"
}
```

- `run` is the run id, the start time of the run
- `result` is `passed`, `failed`, `aborted`, `timeout`, `skipped` or `error`
- `lba_first_error` is the first failing LBA of a `failed` result when the drive reports one, otherwise `null`
- `retries` is how many times the test was started again after an interruption. `started` is the start of the last attempt
- `groups` and `arrays` come from the storage topology: one entry per redundancy group the disk is in. `sync_action` is the array's md sync action at the end of the test and is absent for a ZFS vdev
- `at` is the time the result was published. A result that was kept while the broker was down carries the time it was finally sent, not `ended`
- `report_lost` is `true` when the stored report was lost across an agent restart. It is absent otherwise. `smartctl` is then `{}` and `arrays` is rebuilt from the topology at that time
- `smartctl_exit_bits` is the non-fatal part (bits 2 to 7) of smartctl's exit status for the report, for example `4` when a SMART command failed on a drive that otherwise answered. It is absent when 0. Bit 3 (`8`, disk failing) and bit 4 (`16`, prefail attributes) are health signals. A report that fails on bit 0 or 1 is a runner error: the test keeps its result, `runner_error` is published, `last_error` is set and `smartctl` is left out. `smartctl_exit_bits` also carries bits 3 and 4 seen on the status reads while the test ran
- `smartctl` holds these sections of `smartctl --json -x`, read right after the test: `device`, `model_name`, `serial_number`, `firmware_version`, `user_capacity`, `rotation_rate`, `smart_status`, `temperature`, `power_on_time`, `power_cycle_count`, `ata_smart_attributes`, `ata_smart_data.self_test`, `ata_smart_self_test_log`, `ata_smart_error_log` (summary and the 8 newest entries), `nvme_smart_health_information_log`, `nvme_self_test_log`, `nvme_error_information_log` (8 newest entries) and `smartctl.exit_status`
- The payload is capped at 64 KiB. The error logs lose their entries first, then the self-test log is cut to its 10 newest entries. If that is not enough, only the identity and status sections stay

### Event

`<base>/<node>/panopticon/smart/event`, not retained. Every event has `v`, `event`, `at` (when it happened) and, except for `runner_error` outside a run, `run`.

| `event` | Other fields |
|---------|--------------|
| `run_started` | `disks`: the component of every disk, in queue order. `detail` names configured arrays that matched nothing |
| `test_started` | `component`, `device`, `type`, `estimate` (seconds, when the drive gives one) |
| `test_deferred` | `component`, `device`, `reason`, once per reason and not per poll. Reasons: `group busy`, `array busy`, `maintenance`, `self-test already running`, `disk not present`, `retry after interrupted test` |
| `test_finished` | `component`, `device`, `result`, `detail` |
| `run_finished` | `counts`: number of disks per result |
| `runner_error` | `stage`, `component` when there is one, `stderr` cut to 1000 bytes. `run`, `command` and `exit` are present only when they apply: `run` while a run is active, `command` and `exit` when a smartctl command failed |

Waiting for the stagger, for `max_parallel` or for the topology produces no `test_deferred` event.

### State

`<base>/<node>/panopticon/smart/state`, retained, published on every change and again after a broker reconnect.

```json
{"v": 1, "enabled": true, "next_run": "2027-01-15T01:00:00+01:00",
 "run": {"id": "2026-12-15T01:00:00Z", "state": "running",
         "disks": [{"component": "disk-abc123", "state": "testing", "progress": 40},
                   {"component": "disk-def456", "state": "waiting", "reason": "group busy"}]},
 "last_error": null, "at": "2026-12-15T09:10:00Z"}
```

- `run` is `null` before the first run. `run.state` is `running` or `finished`
- A disk `state` is `waiting`, `testing` or `done`. `progress` (percent) is set while testing, `reason` while waiting, `result` when done
- `next_run` is the next scheduled start in the host's local time
- `last_error` is the latest runner failure, cleared when a run finishes clean. A topology failure (text starting `topology:`) clears as soon as the topology reads whole again, also after an agent restart, and does not stop a run from finishing clean

## Connection behavior

| Aspect | Value |
|--------|-------|
| Client id | `server-status-<node>` |
| Keepalive | 30s |
| Last will | `availability` topic, `offline`, retained |
| Auto-reconnect | on, 5s retry, capped at 60s |
| On (re)connect | republish `online`, re-subscribe commands, re-send discovery |

Because the client id is derived from the node, do not run two agents with the same node against one broker; the second connection displaces the first.
