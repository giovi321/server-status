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

:::caution[Nothing publishes this topic yet]
The agent never writes to `<base>/<node>/agent/update`, so Home Assistant sees no `installed_version` or `latest_version` and cannot tell whether an update exists. Trigger updates by publishing `1` to `<base>/<node>/cmd/update` (or `POST /command/update`), which works regardless. Populating the state is a known follow-up.
:::

## Connection behavior

| Aspect | Value |
|--------|-------|
| Client id | `server-status-<node>` |
| Keepalive | 30s |
| Last will | `availability` topic, `offline`, retained |
| Auto-reconnect | on, 5s retry, capped at 60s |
| On (re)connect | republish `online`, re-subscribe commands, re-send discovery |

Because the client id is derived from the node, do not run two agents with the same node against one broker; the second connection displaces the first.
