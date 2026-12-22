---
title: "Peer watch"
description: "Off-site observers that watch a site, agree before alerting, and send Telegram messages directly when the site's own alerting is dark"
---

A site that goes dark takes its own alerting with it. If the power, the uplink or the VPN hub at home fails, the monitoring core, the automation server and the home automation system all stop at once, and silence looks like "all fine". Peer watch puts server-status agents on hosts outside the site. They watch the site and each other, agree before declaring anything down, and send a Telegram message straight to the bot API when the normal senders cannot.

Everything on this page is off by default. Without `peers.enabled: true` the agent behaves exactly as before.

## Roles

| Role | Config | What it does |
|------|--------|--------------|
| Observer | `peers.observer: true` | Runs outside the watched site. Probes targets, exchanges views with the other observers, votes, and sends Telegram messages |
| Target | `peers.targets` | What the observers judge up or down: a site (several probes through different parts of its path) or a service such as the monitoring core |
| Site agent | `peers.enabled: true`, `observer: false` | Runs inside the watched site. Probes the observers and publishes the result as metrics, so a path problem seen from the site shows up in [Panopticon](../panopticon/) or Home Assistant. Does not take part in the vote or the sending |

Each observer is also a target of the other observers, under its own name. The names `controls` and those of other targets and observers are not available: names are unique, ignoring case, and `controls` is reserved.

An observer's sinks (its MQTT broker, say) may sit inside the watched site. Peer watch starts before the sinks connect and keeps watching and alerting while none of them can be reached; the agent retries them in the background.

The examples on this page use two observers, `observer-a` (a VPS with a public address) and `observer-b` (behind NAT), watching a site called `home` and a monitoring core called `panopticon`.

## Prerequisite: a direct tunnel between observers

The observers must exchange views without the watched site. Give them a direct tunnel that does not route through the site, for example a two-peer WireGuard link on its own small subnet. `observer-a` listens on a public endpoint, `observer-b` dials out with a keepalive, which also works through NAT:

```ini
# observer-a: /etc/wireguard/peer-mesh.conf
[Interface]
Address = 198.51.100.1/30
ListenPort = 51821
PrivateKey = <observer-a private key>

[Peer]
PublicKey = <observer-b public key>
AllowedIPs = 198.51.100.2/32
```

```ini
# observer-b: /etc/wireguard/peer-mesh.conf
[Interface]
Address = 198.51.100.2/30
PrivateKey = <observer-b private key>

[Peer]
PublicKey = <observer-a public key>
Endpoint = observer-a.example.org:51821
AllowedIPs = 198.51.100.1/32
PersistentKeepalive = 25
```

The agents talk only over this tunnel, with no public fallback, so nothing new listens on a public address. A tunnel that is down between the observers is itself a reported state: each observer sees the other as unreachable.

## Probes and the three-cycle rule

Every cycle (`peers.interval`, 60 seconds by default) an observer runs every probe of every target. Give every observer the same `interval`: freshness and the holds below are counted in cycles and minutes that assume the observers keep the same pace. A target is down for this observer only when every one of its probes fails in 3 consecutive cycles. One answering probe keeps it up. Probe types:

| Type | Checks | Needs |
|------|--------|-------|
| `tcp` | A TCP connection to `host:port` succeeds | `address` |
| `http` | An HTTP or HTTPS request gets a response below 500 (`expect: any`) or a 2xx (`expect: 2xx`) | `url`, optionally `connect` |
| `wg_handshake` | The latest WireGuard handshake with a peer is newer than `max_age` (default 4 minutes) | `interface`, `peer_key` |

Give a site several probes that go through different parts of its path, for example its public address on a port that answers, a VPN hub endpoint and a public HTTPS name served from the site. A site then counts as down only when all of them fail.

A target can name earlier targets in `after`. It is judged only while those are up. A monitoring core behind a VPN hub is judged only while the hub is up, so "the core is down" is never reported when the real problem is the tunnel.

## Controls and abstaining

Controls are probes to places that should always answer, such as a public resolver over TCP 443. When an observer reaches none of its controls, its own connection is the likely problem, so it abstains: it publishes `controls: false`, and its results do not count in any verdict. This is what stops one observer's bad link from paging as "site down".

## Sharing views

Each observer publishes a small signed JSON view: its name, the time, whether its controls pass, per-target state with the time since it was in that state, and the last messages it sent. Observers exchange views by a swap:

- The listener is a separate HTTP server bound to a tunnel address (`peers.listen`). Wildcard addresses are refused. It is not the [control server](../../control/http/), which carries restart and update commands
- The dialling side (an observer with a `url` for the other) POSTs its view once per cycle and receives the other view in the reply. With a NAT'd observer, the NAT'd side dials
- A view received more than 3 intervals ago counts as unreachable. Freshness is judged by the receiver's clock at receipt, never by the time inside the view

## Agreement

Every observer computes the same verdict from the same views. The table applies to each target, and to each observer as a target.

| Counting observers say | Verdict | Message |
|------------------------|---------|---------|
| All see the target down (two or more) | Down | One page at once |
| Some down, some up | Path problem between the observers that see it down and the target | One notice after 15 minutes |
| One down, the other abstains or is unreachable | Down, seen by one observer | One page after 5 minutes, labelled "seen by one observer" |
| All abstain | Observers cut off | Nothing can be sent. Each observer records it, and sends one late report when its checks work again, if it was cut off for at least 5 minutes |

With two observers a one-to-one split is always a path problem, never "down". A lone counting observer pages only labelled as seen by one observer.

The `alert` field of a target decides when its messages go out:

- `always`: the messages are sent whatever else is up. Use it for the site itself
- `fallback` (the default): the messages are held back while the target named by `peers.panopticon_target` is up, because the monitoring core pages for them as usual. Every path notice is held back in the same way. When that target is down or unknown, the observers send directly

## One sender

Observers are ranked in `peers.rank`, the same order on every observer. For each event the first counting observer in the order sends. The next observer waits 2 minutes per higher-ranked counting observer, and sends only if no other observer has published a matching sent record for that event in its view. A recovery follows the same rule, and is sent only after a problem message for that episode was sent. It waits until every observer that saw the target down during the episode counts it up again: while one of them has just restarted, abstains or has a stale view, the others' "up" is held for up to 15 minutes. Each message carries an event id, and the views carry the last 20 messages sent, so a restart does not resend.

## Messages

Messages go to the Telegram bot API with the prefix `Off-site watch:`, so they read apart from the monitoring core's own pages. First lines:

| Case | First line |
|------|-----------|
| Down, all counting observers agree | `Off-site watch: panopticon down, home up` (the targets named in the target's `after` list, when all are up, follow the target; `Off-site watch: home down` for a target with no `after`) |
| Down, seen by one observer | `Off-site watch: home down, seen by one observer` |
| Path problem | `Off-site watch: path problem to home` |
| Recovery | `Off-site watch: home back up after 17 min` |
| Late report | `Off-site watch: observer-b was cut off from 03:10 UTC to 03:22 UTC, its checks did not count` |
| Test | `Off-site watch: test from observer-a` |

Durations read `17 min`, `1 h` or `1 h 5 min`. Times are in the host's local time zone. The following lines give the start time and how long ago, which observers see it down and up, what each observer can still reach, and the event id. Example:

```text
Off-site watch: home down
Since 03:10 UTC (6 min)
Down: observer-a, observer-b
observer-a still reaches: observer-b, controls
observer-b still reaches: observer-a, controls
Event home-20261222T0310Z
```

## Configuration

An observer, abridged. See the [`peers` reference](../../reference/config/#peers) for every field:

```yaml
node: observer-a
peers:
  enabled: true
  observer: true
  name: observer-a
  dry_run: false
  rank: [observer-a, observer-b]
  listen: 198.51.100.1:9480
  secret: ${PEER_SECRET}
  resolvers: ["192.0.2.53:53", "192.0.2.54:53"]
  panopticon_target: panopticon
  telegram:
    token: ${PEER_TELEGRAM_TOKEN}
    chat_id: ${PEER_TELEGRAM_CHAT}
  controls:
    - {name: resolver-1, type: tcp, address: "192.0.2.53:443"}
    - {name: resolver-2, type: tcp, address: "192.0.2.54:443"}
  observers:
    - name: observer-b
  targets:
    - name: home
      alert: always
      probes:
        - {name: wan, type: tcp, address: "203.0.113.10:443"}
        - {name: hub, type: tcp, address: "203.0.113.10:51820"}
        - name: web
          type: http
          url: https://status.example.org/
          connect: "203.0.113.10:443"
    - name: panopticon
      after: [home]
      alert: fallback
      probes:
        - {name: health, type: http, url: "http://192.0.2.20:8080/api/health", expect: 2xx}
```

Set `name`, or the top-level `node` it defaults to: with neither the config is refused.

`observer-b` has the same shape with `name: observer-b`, no `listen`, the entry `observers: [{name: observer-a, url: "http://198.51.100.1:9480"}]` to dial `observer-a`, and the same `rank`, `secret` and targets. `observer-a` lists `observer-b` without a `url`, because `observer-b` dials it.

### Secrets

Keep the mesh secret and the Telegram token out of the config file: write `${VAR}` references and put the values in the environment file (`/etc/server-status/server-status.env`, read by the systemd unit), mode 600, owned by root. The `secret` must be at least 32 bytes. Nothing in the config or the metrics carries a secret.

### Dry run

With `dry_run: true` the agent does everything except send: probes, views, verdicts and the sender election run, and each message that would go out is written to the log once instead. Dry-run sends are kept out of the published view, so a dry-run observer never suppresses a live one. A new observer should run in dry run for a few days. `server-status peers test-message` sends a real test message even in dry run, so the bot and chat id can be checked on their own.

### Resolvers and connect

An observer must not depend on the watched site's DNS. If the site runs the resolver that answers for its own names, a site outage would break the probes before they fail, and the Telegram call as well. Two settings avoid that:

- `resolvers` lists DNS servers (`ip:port`) the probes and the Telegram client ask instead of the system resolver. A server that stays silent is tried last for 30 seconds, so one dead server does not slow every probe
- `connect` on an `http` probe dials a fixed `ip:port` while the request keeps the URL's host name, so TLS and the `Host` header stay right and no DNS is needed

If the `listen` address cannot be bound at start (the tunnel interface is not up yet, or the port is still held), the agent logs it and retries every 30 seconds. The observer starts probing and voting only once its listener is up.

## Ledger

The observer keeps what it has decided and sent in `<state_dir>/peer-ledger.json`, mode 600. It holds the open episode per target, the last 20 sent messages and the late report in progress, so a restart does not send a message twice or forget a pending recovery. Deleting the file while a problem is open can send that problem again.

## View exchange protocol

The swap is one request: `POST /peer/v1/swap` with the sender's view as the body. Both the request and the reply are signed with two headers:

| Header | Value |
|--------|-------|
| `X-Peer-Time` | Unix time in seconds when the message was signed |
| `X-Peer-Signature` | `v1=` followed by the hex of `HMAC-SHA256(key, "<unix>\n" + body)`, with `<unix>` exactly as sent in `X-Peer-Time` |

A message is accepted only when its time is within 120 seconds of the receiver's clock and the signature matches the current secret or, during rotation, `previous_secret`. Keep clocks within that window (NTP). The receiver logs the cause (missing header, outside window, mismatch) without key material, and the peer gets a bare 401.

### Rotating the secret

1. Everywhere set `secret` to the old value and `previous_secret` to the new one, then restart each agent, in any order. Signing still uses the old key, and every observer now accepts both
2. Everywhere set `secret` to the new value and `previous_secret` to the old one, then restart each agent, in any order. Signing now uses the new key, and every observer still accepts both
3. Remove `previous_secret` everywhere

An observer signs only with `secret` and verifies with both keys, so a mix of observers on either side of a step still understand each other, and the mesh never has a moment where signatures fail.

## Commands

Two subcommands help with setup. Both read the environment file. See [CLI flags](../../reference/cli/):

```bash
sudo server-status -c /etc/server-status/config.yaml peers status
sudo server-status -c /etc/server-status/config.yaml peers test-message
```

## With a monitoring core

Peer watch publishes ordinary metrics, so Panopticon and Home Assistant read them without any change: see [Peer watch metrics](../../metrics/reference/#peer-watch). Run the peer collector on a host inside the site as well (`observer: false`) and the site's own view of the observers appears next to the observers' view of the site. When the monitoring core is reachable, fallback messages and path notices are held back, so it pages as usual and the observers speak only when it cannot.
