---
title: "Self-update"
description: "How the agent updates its own binary from a GitHub release, safely"
---

The agent can replace its own binary with the latest GitHub release, verify the download against a published checksum, and restart, all triggered from Home Assistant or a control command. The update path is fail-closed: without a valid checksum it refuses to swap anything.

## Triggering an update

Any of these runs the `update` command:

- Press **Install** on the host's **Agent** update entity in Home Assistant
- Publish `1` to `server-status/<node>/cmd/update`
- `POST /command/update` on the [HTTP control API](../http/)

## Knowing an update exists

The agent publishes the update entity's state (`installed_version`, `latest_version`, and a link to the release), so Home Assistant shows the host as having an update available and enables Install on its own. That check runs every `update.check_interval_seconds` (default 6 hours) on a background goroutine, independent of the publish cycle.

The interval is also a rate-limit budget. GitHub allows 60 unauthenticated API requests per hour per source address, and a fleet behind one address shares it. At the default a host spends four requests a day, so even a large fleet stays well inside the limit. Lower it with care.

Pressing Install does not trust that cached answer: the `update` command always re-resolves the latest release before doing anything, so it acts on what exists now.

## What happens

<div class="diagram-frame">
<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 404" role="img" aria-label="Self-update flow: resolve the latest release; if it is not newer, stop; download it; if the sha256 does not verify, abort with the binary untouched; otherwise swap atomically keeping a .bak and restart the service">
  <defs>
    <pattern id="su-dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle class="dots" cx="1" cy="1" r="0.9"/></pattern>
    <marker id="su-a" viewBox="0 0 8 6" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto" markerUnits="userSpaceOnUse"><polygon class="head" points="0 0, 8 3, 0 6"/></marker>
    <marker id="su-aa" viewBox="0 0 8 6" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto" markerUnits="userSpaceOnUse"><polygon class="head-accent" points="0 0, 8 3, 0 6"/></marker>
  </defs>
  <rect class="bg" width="100%" height="100%"/>
  <rect width="100%" height="100%" fill="url(#su-dots)"/>
  <text class="t-eyebrow" x="24" y="36">SELF-UPDATE</text>
  <text class="t-title" x="24" y="68">Nothing is swapped without a verified checksum</text>
  <path class="a" d="M144 180 L190 180" marker-end="url(#su-a)"/>
  <path class="a" d="M288 180 L334 180" marker-end="url(#su-a)"/>
  <path class="a" d="M240 220 L240 274" marker-end="url(#su-a)"/>
  <path class="a" d="M456 180 L502 180" marker-end="url(#su-a)"/>
  <path class="a" d="M600 180 L646 180" marker-end="url(#su-a)"/>
  <path class="a-accent" d="M552 220 L552 274" marker-end="url(#su-aa)"/>
  <path class="a" d="M768 180 L814 180" marker-end="url(#su-a)"/>
  <rect class="mask" x="296" y="160" width="32" height="16" rx="2"/>
  <text class="t-label" x="312" y="172" text-anchor="middle">YES</text>
  <rect class="mask" x="244" y="240" width="28" height="16" rx="2"/>
  <text class="t-label" x="248" y="252">NO</text>
  <rect class="mask" x="608" y="160" width="32" height="16" rx="2"/>
  <text class="t-label" x="624" y="172" text-anchor="middle">YES</text>
  <rect class="mask" x="556" y="240" width="28" height="16" rx="2"/>
  <text class="t-label-accent" x="560" y="252">NO</text>
  <rect class="n-backend" x="24" y="152" width="120" height="56" rx="6"/>
  <text class="t-name" x="84" y="176" text-anchor="middle">Resolve</text>
  <text class="t-sub" x="84" y="196" text-anchor="middle">latest release</text>
  <polygon class="n-backend" points="240,140 288,180 240,220 192,180"/>
  <text class="t-name" x="240" y="186" text-anchor="middle">Newer?</text>
  <rect class="n-store" x="160" y="276" width="160" height="48" rx="24"/>
  <text class="t-name" x="240" y="296" text-anchor="middle">Stop</text>
  <text class="t-sub" x="240" y="314" text-anchor="middle">already up to date</text>
  <rect class="n-backend" x="336" y="152" width="120" height="56" rx="6"/>
  <text class="t-name" x="396" y="176" text-anchor="middle">Download</text>
  <text class="t-sub" x="396" y="196" text-anchor="middle">≤ 512 MB</text>
  <polygon class="n-focal" points="552,140 600,180 552,220 504,180"/>
  <text class="t-name" x="552" y="186" text-anchor="middle">Verified?</text>
  <rect class="n-store" x="472" y="276" width="160" height="48" rx="24"/>
  <text class="t-name" x="552" y="296" text-anchor="middle">Abort</text>
  <text class="t-sub" x="552" y="314" text-anchor="middle">binary untouched</text>
  <rect class="n-backend" x="648" y="152" width="120" height="56" rx="6"/>
  <text class="t-name" x="708" y="176" text-anchor="middle">Swap</text>
  <text class="t-sub" x="708" y="196" text-anchor="middle">keep .bak</text>
  <rect class="n-store" x="816" y="156" width="120" height="48" rx="24"/>
  <text class="t-name" x="876" y="176" text-anchor="middle">Restart</text>
  <text class="t-sub" x="876" y="194" text-anchor="middle">systemctl</text>
  <line class="rule" x1="24" y1="352" x2="936" y2="352"/>
  <text class="t-legend-head" x="24" y="384">LEGEND</text>
  <rect class="n-backend" x="120" y="372" width="20" height="12" rx="2"/>
  <text class="t-legend" x="148" y="384">step</text>
  <polygon class="n-backend" points="220,370 232,378 220,386 208,378"/>
  <text class="t-legend" x="240" y="384">decision</text>
  <rect class="n-store" x="328" y="372" width="24" height="12" rx="6"/>
  <text class="t-legend" x="360" y="384">end</text>
  <line class="a-accent" x1="408" y1="378" x2="428" y2="378"/>
  <text class="t-legend" x="436" y="384">fail-closed check</text>
</svg>
</div>

1. **Resolve the latest release** for `update.repo` (default `giovi321/server-status`) through the GitHub API, and locate the asset named `server-status-linux-<arch>` for this host's architecture plus its `.sha256` sibling
2. **Version gate**. If the latest tag equals the running version, stop and report `already up to date`
3. **Download** the asset (bounded to 512 MB) and its checksum
4. **Verify** the sha256. A mismatch, a missing checksum asset, or any fetch error aborts the update with the binary untouched
5. **Swap atomically**. Write the new binary, move the current one to `<path>.bak`, then rename the new one into place. If the rename fails, the backup is rolled back
6. **Restart** the service so the new binary takes over

## Safety properties

- **Fail-closed checksum**. The agent refuses to apply an update it cannot verify. There is no "skip verification" path
- **Bounded download**. The asset read is capped, and the checksum read is capped, so a hostile or broken endpoint cannot exhaust memory
- **Atomic swap with rollback**. The running binary is only replaced by an already-verified, already-written file, and the previous binary is kept as `.bak`
- **Serialized**. Concurrent update attempts cannot race the swap

## Requirements

- A release must exist on the configured repo with the arch-specific asset and its `.sha256` (the project's release workflow produces both). See [Releasing](../../development/releasing/)
- The service user must be able to overwrite `/opt/server-status/server-status` and run `systemctl restart`. The bundled unit runs as `root`

:::note[On-demand]
Updates run when you trigger them (button or command). `update.check_interval_seconds` is the configured check interval; the agent does not silently self-update in the background.
:::
