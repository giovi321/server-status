---
title: "SMART self-tests"
description: "Scheduled SMART self-tests: groups and order, busy checks, timeouts, results, retries and the disk time a run costs"
---

With `smart_tests` enabled, the agent starts SMART self-tests on a schedule, watches them to the end and publishes one result per disk. It is off unless configured. The fields are in the [configuration reference](../../reference/config/#smart-self-tests).

Tests run with or without the `panopticon` section. Without it, nothing is published beyond what Home Assistant already reads: the `disk_self_test_*` sensors show the outcome. With it, three topics carry results, events and state (see [MQTT topics](../../reference/topics/#smart-self-tests)).

```yaml
smart_tests:
  enabled: true
  type: long
  schedule:
    every: monthly
    day: 15
    window: "01:00-05:00"
```

## Check it before the first run

```bash
server-status -c /etc/server-status/config.yaml smart-tests plan
```

The `smart-tests`, `maintenance` and `storage` subcommands read `/etc/server-status/server-status.env`, the service's `EnvironmentFile`, for variables that are not already set, so `${MQTT_PASSWORD}` in the config resolves when you run them from a shell as root. A variable you have set yourself wins over the file. If the file is unreadable (not root), export the variables first: `set -a; . /etc/server-status/server-status.env; set +a`.

`plan` reads the live disks and the config and prints the order, the group of every disk, the disks that would be skipped and why, array names in the config that match nothing, and the next scheduled start. It starts nothing and works without a running agent. It also works with `enabled: false`, and says so.

## What a run is

A run is a queue of disks. It starts at the first schedule match: for `monthly`, the configured day, for `weekly` the configured weekday, at the start of the window or later inside it. The window gates only the start of the run. Once started, disks keep starting and tests keep running outside the window, until `run_limit` passes.

A run that has started once is not started again in the same window, also after an agent restart.

Which disks take part:

- `disks: all`: every disk the SMART collector publishes. It already leaves out nbd and virtual devices and devices without SMART
- `disks: arrays`: the current members of the listed md arrays and ZFS pools. ZFS pools count data and special disks, not spares, log or cache devices
- `exclude` removes a disk by serial or WWN in either mode

Members are looked up by serial every time a disk is about to start. Kernel names stored when the run began are never used, because `sda` and `sdb` can swap across a reboot. If the letters swapped in the middle of a run, the agent tests the drive with the right serial. A disk whose serial is missing from the topology waits with the reason `disk not present`.

SAS drives are skipped as not supported: the SCSI self-test log is not read in this release. So is any drive that refuses the self-test command.

## Groups and order

Every disk belongs to the redundancy groups of the arrays it is in:

- an md array, by its name (`md0`)
- a ZFS mirror, raidz or draid vdev (`zfs:tank/mirror-0`)

A partition member counts as its parent disk. A disk in no group is a group of its own. A disk that is a member of two arrays, for example partitions in `md0` and `md1`, belongs to both groups: while it is under test it blocks both, and it starts only when both are free.

Disks are ordered by kernel name at the time the run starts. Members of one group are tested one after the other, never together, so an array always keeps its redundancy during a test. Disks of different groups run at the same time.

A disk starts when all of these hold:

- no other disk of any of its groups is under test
- `max_parallel`, when above 0, is not reached
- `stagger` has passed since the last start on this host
- none of its arrays or pools is busy (next section)
- maintenance is not on for the node
- the drive is not already running a self-test

A disk that cannot start waits and is checked again on each tick. When `run_limit` passes, every disk still waiting gets the result `skipped` with the reason: `busy`, `maintenance`, or `group never free`.

The same topology that feeds the `storage` topic decides the groups. If it cannot be read or is incomplete, nothing starts: the agent publishes a `runner_error` with stage `topology` and tries again on the next tick, so the run starts when the topology is whole. A topology fault only defers starts. It does not mark the run as having had an error, and the `last_error` it sets (text starting `topology:`) clears at the next whole topology read, also when it was saved before an agent restart.

## Busy checks

A disk waits while any of its groups is busy:

| Group | Busy when |
|-------|-----------|
| md array | `/sys/block/<md>/md/sync_action` is not `idle` (check, repair, resync, recover, reshape) |
| md array without `sync_action` (`raid0`, `linear`) | never: these levels never resync, so they never block |
| ZFS pool | `zpool status` shows a scrub or a resilver in progress |

A state the agent cannot read counts as busy, so a disk of an array whose state is unknown waits instead of slowing a rebuild.

This is also what handles the monthly md check Debian's `checkarray` starts on the first Sunday: a run that begins during it waits for it to end. The default weekly day `sun` can meet it too, with the same result.

Maintenance: with the `panopticon` section on, the agent reads its own retained `<base>/<node>/panopticon/maintenance` topic. While maintenance is on, no disk starts. With the `panopticon` section off, the agent subscribes to nothing, and the check passes. Maintenance and busy checks apply to every disk start, not only to the first one.

A self-test already running on a drive when its turn comes, for example one started by hand with `smartctl -t`, is waited for. The agent never aborts it and does not report it as its own. When it ends, the disk's own test starts.

## Running and watching a test

The agent starts `smartctl -t long` or `-t short` and reads the drive's status every `poll_interval` with `smartctl --json -c -A -l selftest`. Progress comes from the remaining percentage the drive reports. ATA and NVMe drives take the same path; NVMe needs smartctl 7.3 or later.

A test is finished when the drive no longer reports one in progress and the self-test log has a new entry of the run's type, newer than the newest entry read at the start. The agent compares log positions, not hours, so a drive whose hour counter wraps still finishes correctly.

Tick: the loop that starts disks and polls runs every `min(stagger, poll_interval)`, with a floor of 1 second. With the defaults, a start is considered every 30 seconds and a running test is read every 10 minutes.

### Timeouts

A test that has not ended after `limit_factor` times the drive's own estimate plus `limit_extra` is stopped with `smartctl -X`, and the result is `timeout`. The defaults are a factor of 2 and an extra of 1 hour. Without an estimate from the drive, the limit is 24 hours for a long test and 1 hour for a short one, each multiplied by `limit_factor / 2`, so a factor of 3 gives 36 hours and 1 hour 30 minutes.

A drive that is slow because the array is busy can need more than the default. An SMR drive with a 490 minute estimate gets 17 hours 20 minutes by default, and a long test under load can run past that. Raise the factor for such hosts:

```yaml
smart_tests:
  limit_factor: 3   # 3 * 490 min + 1h = 25h30m
  limit_extra: 1h
```

Two edge cases end the same way: a disk that stays absent from the topology until its limit ends as `timeout` without an abort or a report, and a disk whose status cannot be read until its limit ends as `error` after a best-effort `smartctl -X`.

### Interrupted tests

A log entry "aborted by host" or "interrupted (host reset)", or a drive that spun down and dropped the test, is retried once, 1 hour later. A second interruption gives `aborted`. A retry waits behind the same gates as a first start. A retry that would start after `run_limit` ends as `skipped` with the detail.

Two short tests that finish in the same power-on hour with identical log entries look like no new result to the agent. The runner treats the second as interrupted and retries once an hour later.

### Restarts

The run is written to `smart-tests.json` in `state_dir` after every change. After a restart the agent reloads it, keeps watching the disks it was testing and does not start a second run in the same window. A reboot in the middle of a test shows up as an interrupted test, so the retry rule applies.

Without the file, the agent finds tests in progress from the drives and treats them as foreign: it waits for them and does not report them as its own.

If the file is corrupt or comes from a newer version, the agent renames it to `smart-tests.json.corrupt-<UTC time>` and starts with an empty state, after one `runner_error` with stage `state`. A fresh state has no record of the run that was already started, so a second run can start inside the same window. If the file cannot be set aside either, the agent will not write over it: saving stays blocked until the agent restarts, reported once.

## Results

Each disk of a run waits until its gates are free, tests, and ends with one result:

<div class="diagram-frame">
<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 496" role="img" aria-label="One disk in a SMART self-test run: it waits while a gate is closed, tests when all gates are free, is retried once after an interruption, and ends with one result: passed or failed, timeout, aborted or skipped">
  <defs>
    <pattern id="st-dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle class="dots" cx="1" cy="1" r="0.9"/></pattern>
    <marker id="st-a" viewBox="0 0 8 6" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto" markerUnits="userSpaceOnUse"><polygon class="head" points="0 0, 8 3, 0 6"/></marker>
    <marker id="st-aa" viewBox="0 0 8 6" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto" markerUnits="userSpaceOnUse"><polygon class="head-accent" points="0 0, 8 3, 0 6"/></marker>
  </defs>
  <rect class="bg" width="100%" height="100%"/>
  <rect width="100%" height="100%" fill="url(#st-dots)"/>
  <text class="t-eyebrow" x="40" y="36">SMART SELF-TESTS · ONE DISK</text>
  <text class="t-title" x="40" y="68">A disk waits, tests, and ends with one result</text>
  <path class="a" d="M46 200 L102 200" marker-end="url(#st-a)"/>
  <path class="a" d="M152 168 C152 112 216 112 216 166" marker-end="url(#st-a)"/>
  <path class="a" d="M264 200 L406 200" marker-end="url(#st-a)"/>
  <path class="a-accent dashed" d="M488 232 C488 296 184 296 184 234" marker-end="url(#st-aa)"/>
  <path class="a" d="M136 232 L136 360 L742 360" marker-end="url(#st-a)"/>
  <path class="a" d="M568 200 L600 200 M600 120 L600 280"/>
  <path class="a" d="M600 120 L742 120" marker-end="url(#st-a)"/>
  <path class="a" d="M600 200 L742 200" marker-end="url(#st-a)"/>
  <path class="a" d="M600 280 L742 280" marker-end="url(#st-a)"/>
  <circle class="dot" cx="600" cy="200" r="3"/>
  <rect class="mask" x="52" y="180" width="44" height="16" rx="2"/>
  <text class="t-label" x="74" y="192" text-anchor="middle">START</text>
  <rect class="mask" x="136" y="104" width="96" height="16" rx="2"/>
  <text class="t-label" x="184" y="116" text-anchor="middle">GATE CLOSED</text>
  <rect class="mask" x="292" y="180" width="88" height="16" rx="2"/>
  <text class="t-label" x="336" y="192" text-anchor="middle">GATES FREE</text>
  <rect class="mask" x="288" y="208" width="96" height="16" rx="2"/>
  <text class="t-sub" x="336" y="220" text-anchor="middle">smartctl -t</text>
  <rect class="mask" x="232" y="272" width="208" height="16" rx="2"/>
  <text class="t-label-accent" x="336" y="284" text-anchor="middle">INTERRUPTED · RETRY IN 1H</text>
  <rect class="mask" x="368" y="352" width="144" height="16" rx="2"/>
  <text class="t-label" x="440" y="364" text-anchor="middle">RUN_LIMIT PASSED</text>
  <rect class="mask" x="616" y="100" width="112" height="16" rx="2"/>
  <text class="t-label" x="672" y="112" text-anchor="middle">NEW LOG ENTRY</text>
  <rect class="mask" x="628" y="180" width="88" height="16" rx="2"/>
  <text class="t-label" x="672" y="192" text-anchor="middle">TIME LIMIT</text>
  <rect class="mask" x="612" y="260" width="120" height="16" rx="2"/>
  <text class="t-label" x="672" y="272" text-anchor="middle">INTERRUPTED 2X</text>
  <circle class="dot" cx="40" cy="200" r="6"/>
  <rect class="n-backend" x="104" y="168" width="160" height="64" rx="8"/>
  <text class="t-name" x="184" y="196" text-anchor="middle">Waiting</text>
  <text class="t-sub" x="184" y="216" text-anchor="middle">checked each tick</text>
  <rect class="n-backend" x="408" y="168" width="160" height="64" rx="8"/>
  <text class="t-name" x="488" y="196" text-anchor="middle">Testing</text>
  <text class="t-sub" x="488" y="216" text-anchor="middle">polled by smartctl</text>
  <rect class="n-store" x="744" y="96" width="160" height="48" rx="8"/>
  <text class="t-name" x="824" y="116" text-anchor="middle">Passed · failed</text>
  <text class="t-sub" x="824" y="134" text-anchor="middle">from the log</text>
  <rect class="n-store" x="744" y="176" width="160" height="48" rx="8"/>
  <text class="t-name" x="824" y="196" text-anchor="middle">Timeout</text>
  <text class="t-sub" x="824" y="214" text-anchor="middle">smartctl -X sent</text>
  <rect class="n-store" x="744" y="256" width="160" height="48" rx="8"/>
  <text class="t-name" x="824" y="276" text-anchor="middle">Aborted</text>
  <text class="t-sub" x="824" y="294" text-anchor="middle">or abort command</text>
  <rect class="n-store" x="744" y="336" width="160" height="48" rx="8"/>
  <text class="t-name" x="824" y="356" text-anchor="middle">Skipped</text>
  <text class="t-sub" x="824" y="374" text-anchor="middle">never started</text>
  <text class="t-callout" x="40" y="424">A disk whose test cannot start or be read ends as error</text>
  <line class="rule" x1="40" y1="448" x2="880" y2="448"/>
  <text class="t-legend-head" x="40" y="480">LEGEND</text>
  <rect class="n-backend" x="136" y="468" width="20" height="12" rx="2"/>
  <text class="t-legend" x="164" y="480">state</text>
  <rect class="n-store" x="232" y="468" width="20" height="12" rx="2"/>
  <text class="t-legend" x="260" y="480">result, published once</text>
  <line class="a" x1="448" y1="474" x2="468" y2="474"/>
  <text class="t-legend" x="476" y="480">transition</text>
  <line class="a-accent dashed" x1="576" y1="474" x2="596" y2="474"/>
  <text class="t-legend" x="604" y="480">retry, once</text>
</svg>
</div>

One result per disk per run:

| Result | Meaning |
|--------|---------|
| `passed` | The log reports the test completed without error |
| `failed` | The log reports a failure. The first failing LBA is kept when the drive gives one |
| `aborted` | Interrupted twice, or aborted with `smart-test-abort` |
| `timeout` | Still running after the limit; `smartctl -X` was sent |
| `skipped` | Never started: not supported, run limit reached, or the run was aborted before the disk's turn |
| `error` | The runner could not start or read the test |

Each result goes to `<base>/<node>/panopticon/smart/result/<component>`, retained and replaced by the next result of that disk. It holds the identity, the groups, the self-test and error logs read right after the test, and the state of every array the disk belongs to. The payload is capped at 64 KiB. Error logs are cut first, then the self-test log is cut to its 10 newest entries. The layout is in [MQTT topics](../../reference/topics/#smart-self-tests).

### Results the broker did not get

A result that cannot be published, because the broker is down, is kept in the state file and in a file under `<state_dir>/smart-results` and sent when the connection is back, oldest first, so the retained topic ends on the newest. A result kept through an agent restart still has its report, because the report file is kept next to it. If that file is gone, the result is sent with `report_lost: true` and an empty `smartctl` section.

At most 4 unpublished results are kept per disk. Past that, the oldest `passed` result is dropped first, and the drop is written to syslog. The state file's `unpublished` list can hold several entries for one disk. If the agent dies between dropping a result's file and saving the state, that result is published once more, with `report_lost`.

### smartctl exit status

smartctl's exit status is a bitmask. Bit 0 (1, command line did not parse) and bit 1 (2, device could not be opened) are failures: the call is an error as described below. Bits 2 to 7 (4 to 128) are not. They are common on healthy desktop drives, where bit 2 (4) means a SMART command failed, often an unsupported log page, and the JSON is still complete. The agent keeps the output of a report, status, start or abort that exits with these bits set. They do not give the disk the result `error`, free a group or set `last_error`. Invalid JSON, or valid JSON with bit 0 or 1 set, is still a failure. When `-t` or `-X` exits with bit 2 set, the command counts as done only if smartctl printed that the test has begun or was aborted; otherwise it is a failure, or `skipped` when the drive does not support the test.

The bits of the report read after a test are published in the result as `smartctl_exit_bits`, an integer that is absent when 0. Bit 3 (8, the disk is failing) and bit 4 (16, prefail attributes are below threshold) are health signals for the reader of the result, not runner errors.

### Runner failures

A failure that is not the drive's, such as smartctl missing, a topology read error, an unwritable state file or a JSON parse error, publishes a `runner_error` event, sets `last_error` in the state topic, writes a line to syslog at `daemon.err` and gives the disk the result `error` when its start or report fails. A repeated identical failure is reported once, until a different one or a clean run clears it. The agent does not exit on a runner failure, and a panic in the runner is recovered and reported the same way.

## Disk time

A long test reads the whole drive. On a large HDD it takes most of a day, and tests of one group run one after the other. A mirror of two large HDDs therefore takes about two days from the first start to the last result. A group of four takes four times one drive.

The default `run_limit` of 7 days covers that. For arrays of many large drives, or when `max_parallel` is low, raise it, or the last disks end as `skipped`. A test on a spinning drive slows its normal use. An SSD or NVMe long test is much shorter.

`smart-tests plan` shows the order, so you can add up the time before enabling a schedule.

## DST

The window is read in the host's local time. A window entirely inside the spring-forward gap (for example `02:00-03:00` in a zone that skips 02:00 to 03:00) is empty in that week, and no run starts. A start time that falls inside the gap moves forward by the length of the gap. In the autumn, the repeated hour counts at its first occurrence.

## After disabling

Setting `enabled: false` stops the runner. The retained `state` and `result` topics stay on the broker. Run `server-status -c config.yaml --purge` to clear them (see [Clean uninstall](../../reliability/purge/)). Purge clears the result topic of the disks present when it runs, so a disk that was removed in the meantime keeps its retained result until you clear it by hand.

## Manual runs

`smart-tests run` and `smart-tests abort` send the commands `smart-test-run` and `smart-test-abort`. A manual run ignores the window, uses the same group and busy rules and does not count as the window's scheduled run. The window and manual runs interact in two ways:

- A manual run that finishes inside the window lets the scheduled run start after it, because the window has no scheduled run yet
- A manual run that is still active when the window closes means that window's scheduled run is skipped: a run starts only while no run is active and the clock is inside the window. The next window runs as usual

`smart-test-abort` marks the run `aborted: true` in the state file. The flag records that an abort was requested. Drives that could not be stopped are reported in the command answer and keep testing until their own result or time limit, so a run with `aborted: true` can still end with results other than `aborted`. A test that had already ended when the abort arrived keeps its real result. See [MQTT commands](../../control/mqtt/#smart-self-test-commands) and the [CLI](../../reference/cli/).
