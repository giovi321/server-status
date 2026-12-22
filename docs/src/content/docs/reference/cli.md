---
title: "CLI flags"
description: "Every command-line flag server-status accepts"
---

server-status is invoked as `server-status [flags]`. Every mode except `--version` requires a config with `-c`/`--config`.

| Flag | Default | Description |
|------|---------|-------------|
| `-c`, `--config` | (required) | Path to the YAML config file. Without it, the agent exits with `missing -c/--config` |
| `--once` | `false` | Run exactly one collect-and-publish cycle, then exit |
| `--interval` | `60` | Seconds between cycles in the run loop |
| `--dump-detected` | `false` | Print detected collectors and the metrics they would publish as JSON, then exit. Does not connect to any sink |
| `--purge` | `false` | Connect and clear this host's retained MQTT discovery (removing it from Home Assistant), then exit |
| `--version` | `false` | Print the build version and exit |

`maintenance`, `smart-tests`, `storage` and `peers` read the systemd environment file `/etc/server-status/server-status.env` for variables that are not already set, before the config expands its `${VAR}` references. A set variable is never overridden and no value is printed. An absent or unreadable file is ignored, so as a non-root user export the variables yourself (`set -a; . /etc/server-status/server-status.env; set +a`). The config path is still needed: `server-status -c /etc/server-status/config.yaml smart-tests plan`.

One subcommand follows the flags:

| Command | Description |
|---------|-------------|
| `maintenance on [--for 2h] [--reason text]` | Publish a retained planned-maintenance request for this node (default 1 hour). Needs the `panopticon` section enabled. See [Panopticon integration](../../integrations/panopticon/#the-maintenance-command) |
| `maintenance off` | End the request |
| `smart-tests plan` | Print the SMART self-test order, groups, skipped disks and next run from the config and the live system. Starts nothing, needs no running agent. See [SMART self-tests](../../metrics/smart-tests/) |
| `smart-tests status` | Print the state file (`<state_dir>/smart-tests.json`) as JSON: the run, its disks and the unpublished results. A missing file prints a note, a corrupt file is an error and is left in place |
| `smart-tests run [--disk sda]... [--short]` | Send `smart-test-run` to the running agent over MQTT. `--disk` is repeatable; `--short` runs a short test instead of the configured type. Refuses when `smart_tests` is not enabled |
| `smart-tests abort` | Send `smart-test-abort` to the running agent |
| `storage` | Print the storage topology (disks, arrays, ZFS, mounts) as JSON and exit. Needs `lsblk`, not the `panopticon` section, and never publishes. See [Panopticon integration](../../integrations/panopticon/#the-storage-command) |
| `peers status` | Run one peer cycle without sending any message and without contacting peers, and print this host's own view as indented JSON. A note on stderr says peer reachability is not checked. Fails with `peers not enabled` when `peers.enabled` is off. See [Peer watch](../../integrations/peer-watch/#commands) |
| `peers test-message` | Send `Off-site watch: test from <name>` through Telegram, even with `dry_run`, and print `sent` or the error. Needs the Telegram settings |

`smart-tests run` and `abort` publish non-retained to `<base>/<node>/cmd/<command>` on every MQTT sink, on their own connection (client id `server-status-<node>-cli`), like `maintenance`. They do not wait for the answer, which arrives on `.../cmd/<command>/result`.

Flags use Go's flag parser, so both `-flag` and `--flag` forms work (for example `-once` and `--once` are equivalent). `--config` and `-c` are the same option.

## Common invocations

```bash
# First smoke test against the broker
server-status -c config.yaml --once

# See what this host detects, no broker needed
server-status -c config.yaml --dump-detected

# The run loop (what systemd runs)
server-status -c config.yaml --interval 60

# Remove this host from Home Assistant cleanly
server-status -c config.yaml --purge

# Version
server-status --version

# Check the SMART self-test plan, then run a short test of one disk
server-status -c /etc/server-status/config.yaml smart-tests plan
server-status -c /etc/server-status/config.yaml smart-tests run --disk sda --short

# Tell Panopticon this host is under planned maintenance for 90 minutes
server-status -c /etc/server-status/config.yaml maintenance on --for 90m --reason "disk swap"
```

## Exit behavior

- `--version` prints the version and returns immediately
- A missing or unreadable config is a fatal error
- If every configured sink fails to connect, the agent exits with a fatal error rather than running blind
- In the run loop, `SIGINT`/`SIGTERM` trigger a clean shutdown: the MQTT sink publishes `offline` and disconnects. With the Panopticon integration on, a `shutdown` event goes out first
