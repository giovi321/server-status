---
title: "Peer watch"
description: "Off-site observers that watch a site and send Telegram messages directly when the site's own alerting is dark, with a backup that speaks only when the primary cannot"
---

A site that goes dark takes its own alerting with it. If the power, the uplink or the VPN hub at home fails, the monitoring core, the automation server and the home automation system all stop at once, and silence looks like "all fine". Peer watch puts server-status agents on hosts outside the site. They probe the site and send a Telegram message straight to the bot API when the normal senders cannot.

Everything on this page is off by default. Without `peers.enabled: true` the agent behaves exactly as before.

## Roles

| Role | Config | What it does |
|------|--------|--------------|
| Primary observer | `observer: true`, `role: primary` | Runs outside the watched site. Probes the targets and sends a message for each verdict |
| Backup observer | `observer: true`, `role: backup`, `primary_probe` | Runs outside the watched site, on another network than the primary. Probes the targets like the primary, and also probes the primary. Sends only while the primary does not answer; otherwise it logs what it would have sent |
| Target | `targets` | What an observer judges up or down: a site (several probes through different parts of its path) or a service such as the monitoring core |
| Site agent | `enabled: true`, `observer: false` | Runs inside the watched site. Probes its targets (for example the observers) and publishes the result as metrics, so a path problem seen from the site shows up in [Panopticon](../panopticon/) or Home Assistant. Sends nothing |

Observers do not talk to each other. Each judges every target from its own probes alone, so every message comes from one observer. Two observers that both connect to the site's VPN hub often cannot reach each other through it, and a separate tunnel between them would be more to run and one more thing to fail. The backup only needs to know whether the primary is alive, which a plain probe of the primary's public address answers.

An observer's sinks (its MQTT broker, say) may sit inside the watched site. Peer watch starts before the sinks connect and keeps watching and alerting while none of them can be reached; the agent retries them in the background.

The examples on this page use two observers, `observer-a` (primary, a VPS with the public address `203.0.113.10`) and `observer-b` (backup, on another network), watching a site called `home` and a monitoring core called `panopticon`.

## Probes and the three-cycle rule

Every cycle (`peers.interval`, 60 seconds by default) an observer runs every probe of every target. A target is down for this observer only when every one of its probes fails in 3 consecutive cycles. One answering probe keeps it up. Probe types:

| Type | Checks | Needs |
|------|--------|-------|
| `tcp` | A TCP connection to `host:port` succeeds | `address` |
| `http` | An HTTP or HTTPS request gets a response below 500 (`expect: any`) or a 2xx (`expect: 2xx`) | `url`, optionally `connect` |
| `wg_handshake` | The latest WireGuard handshake with a peer is newer than `max_age` (default 4 minutes) | `interface`, `peer_key` |

Give a site several probes that go through different parts of its path, for example its public address on a port that answers and a public HTTPS name served from the site. A site then counts as down only when all of them fail. Probe only what this observer can reach by the path you mean: an observer that sends the site's public address into a VPN tunnel cannot probe the site's public path, so give it the tunnel probes instead.

A target can name earlier targets in `after`. It is judged only while those are up. A monitoring core behind a VPN hub is judged only while the hub is up, so "the core is down" is never reported when the real problem is the tunnel.

## Controls and abstaining

Controls are probes to places that should always answer, such as a public resolver over TCP 443. When an observer reaches none of its controls, its own connection is the likely problem, so it abstains: its verdict on every target is `cut_off` and it sends nothing. This is what stops one observer's bad link from paging as "site down". When its controls answer again after failing for at least 5 minutes, it sends one late report.

## Verdicts and messages

| This observer sees | Verdict | Message |
|--------------------|---------|---------|
| Every probe of the target failing for 3 cycles | Down | One page once the target has been down for 5 minutes, counted from the first failed cycle |
| The target answering again after a page | Up | One recovery |
| Its own controls failing | Cut off | Nothing. One late report when the controls answer again, if the cut lasted at least 5 minutes |
| A target behind one that is not up, or not checked yet | Unknown | Nothing |

The `alert` field of a target decides when its messages go out:

- `always`: the messages are sent whatever else is up. Use it for the site itself
- `fallback` (the default): pages are held back while the target named by `peers.panopticon_target` is up, because the monitoring core pages for them as usual. When that target is down or unknown, the observer sends directly. A recovery always follows a page that went out

A recovery is sent only after a page for that episode. Each message carries an event id, and the observer keeps a ledger, so a restart does not resend.

## Primary and backup

The primary sends every message its verdicts call for. The backup computes the same messages from its own probes, and at the moment each one is due it checks its `primary_probe` probes:

- If any primary probe answers, the primary is alive and sends for itself. The backup logs the message with `primary answers, not sending:` and records it as deferred. A deferred page is not sent later in the same episode, even if the primary stops answering afterwards
- If every primary probe fails, the backup sends the message, with the line `Sent by the backup observer: the primary does not answer`

Recoveries follow the same rule, with one exception: the backup always sends the recovery of an episode whose page it sent itself, even when the primary is back by then. Late reports follow the rule too.

Put the two observers on different networks and providers, so one outage does not take both, and probe the primary at an address that does not depend on the watched site.

## Messages

Messages go to the Telegram bot API with the prefix `Off-site watch:`, so they read apart from the monitoring core's own pages. First lines:

| Case | First line |
|------|-----------|
| Down | `Off-site watch: panopticon down, tunnel up` (the targets named in the target's `after` list, when all are up, follow the target; `Off-site watch: home down` for a target with no `after`) |
| Recovery | `Off-site watch: home back up after 17 min` |
| Late report | `Off-site watch: observer-b was cut off from 03:10 UTC to 03:22 UTC, its checks did not count` |
| Test | `Off-site watch: test from observer-a` |

Durations read `17 min`, `1 h` or `1 h 5 min`. Times are in the host's local time zone. The following lines give the start time and how long ago, which observer saw it and what else it can still reach, and the event id. Example from a backup whose primary does not answer:

```text
Off-site watch: home down
Since 03:10 UTC (6 min)
Seen from observer-b, which still reaches: controls
Sent by the backup observer: the primary does not answer
Event home-20261222T0310Z
```

## Configuration

The primary, abridged. See the [`peers` reference](../../reference/config/#peers) for every field:

```yaml
node: observer-a
peers:
  enabled: true
  observer: true
  role: primary
  dry_run: false
  resolvers: ["192.0.2.53:53", "192.0.2.54:53"]
  panopticon_target: panopticon
  telegram:
    token: ${PEER_TELEGRAM_TOKEN}
    chat_id: ${PEER_TELEGRAM_CHAT}
  controls:
    - {name: resolver-1, type: tcp, address: "192.0.2.53:443"}
    - {name: resolver-2, type: tcp, address: "192.0.2.54:443"}
  targets:
    - name: home
      alert: always
      probes:
        - {name: wan, type: tcp, address: "198.51.100.10:443"}
        - name: web
          type: http
          url: https://status.example.org/
          connect: "198.51.100.10:443"
    - name: tunnel
      after: [home]
      probes:
        - {name: hub, type: wg_handshake, interface: wg0, peer_key: "<hub public key>"}
    - name: panopticon
      after: [tunnel]
      alert: always
      probes:
        - {name: health, type: http, url: "http://192.0.2.20:8080/api/health", expect: 2xx}
```

The backup has the same shape with `role: backup`, its own targets and probes, and the primary probe. `primary_probe` takes one probe or a list; the primary counts as down only when all of them fail:

```yaml
node: observer-b
peers:
  enabled: true
  observer: true
  role: backup
  primary_probe: {name: observer-a, type: tcp, address: "203.0.113.10:443"}
  # controls, targets, telegram as on the primary
```

Set `name`, or the top-level `node` it defaults to: with neither the config is refused. Unknown keys under `peers` are refused too, with the line they are on.

A site agent watches the observers as plain targets:

```yaml
node: home
peers:
  enabled: true
  targets:
    - name: observer-a
      probes: [{name: ssh, type: tcp, address: "192.0.2.10:22"}]
    - name: observer-b
      probes: [{name: ssh, type: tcp, address: "192.0.2.11:22"}]
```

### Secrets

Keep the Telegram token out of the config file: write `${VAR}` references and put the values in the environment file (`/etc/server-status/server-status.env`, read by the systemd unit), mode 600, owned by root. Nothing in the config topic or the metrics carries the token or the chat id.

### Dry run

With `dry_run: true` the agent does everything except send: probes, verdicts and the primary check run, and each message that would go out is written to the log once instead. A new observer should run in dry run for a few days. `server-status peers test-message` sends a real test message even in dry run, so the bot and chat id can be checked on their own.

### Resolvers and connect

An observer must not depend on the watched site's DNS. If the site runs the resolver that answers for its own names, a site outage would break the probes before they fail, and the Telegram call as well. Two settings avoid that:

- `resolvers` lists DNS servers (`ip:port`) the probes and the Telegram client ask instead of the system resolver. A server that stays silent is tried last for 30 seconds, so one dead server does not slow every probe
- `connect` on an `http` probe dials a fixed `ip:port` while the request keeps the URL's host name, so TLS and the `Host` header stay right and no DNS is needed

## Ledger

The observer keeps what it has decided and handled in `<state_dir>/peer-ledger.json`, mode 600. It holds the open episode per target, the last 20 messages handled (sent, logged in dry run, or deferred to the primary) and the late report in progress, so a restart does not send a message twice or forget a pending recovery. Deleting the file while a problem is open can send that problem again.

## Commands

Two subcommands help with setup. Both read the environment file. See [CLI flags](../../reference/cli/):

```bash
sudo server-status -c /etc/server-status/config.yaml peers status
sudo server-status -c /etc/server-status/config.yaml peers test-message
```

`peers status` runs one cycle in dry run with a throwaway ledger and prints this host's view as JSON, including `primary_up` on a backup.

## With a monitoring core

Peer watch publishes ordinary metrics, so Panopticon and Home Assistant read them without any change: see [Peer watch metrics](../../metrics/reference/#peer-watch). Run the peer collector on a host inside the site as well (`observer: false`) and the site's own view of the observers appears next to the observers' view of the site. When the monitoring core is reachable, fallback messages are held back, so it pages as usual and the observers speak only when it cannot.
