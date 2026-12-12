package smarttest

import (
	"strings"
	"time"
)

// groupKeys is the set of groups a disk blocks: its own, or a private one
// when it has none.
func groupKeys(d *RunDisk) []string {
	if len(d.Groups) > 0 {
		return d.Groups
	}
	return []string{"self:" + d.Component + "/" + d.Serial + "/" + d.WWN}
}

// busyName maps a group id to the name ArrayBusy takes: an md array keeps its
// name, a zfs vdev id "zfs:<pool>/<vdev>" becomes "<pool>".
func busyName(group string) string {
	if rest, ok := strings.CutPrefix(group, "zfs:"); ok {
		pool, _, _ := strings.Cut(rest, "/")
		return pool
	}
	return group
}

func (d *RunDisk) occupies() bool {
	return d.State == StateTesting || (d.State == StateWaiting && d.Foreign)
}

func skipDetail(reason string) string {
	switch reason {
	case ReasonGroup, ReasonMaxParallel, ReasonStagger:
		return "group never free"
	case ReasonArrayBusy:
		return "busy"
	case "":
		return "not started"
	}
	return reason
}

// gate returns the reason a waiting disk cannot start now, empty when it can.
func (r *Runner) gate(now time.Time, run *Run, d *RunDisk, present bool, terr error) (kind, detail string) {
	if terr != nil {
		return ReasonTopology, terr.Error()
	}
	if !present {
		return ReasonNotPresent, ""
	}
	if d.RetryAt.After(now) {
		return ReasonRetry, ""
	}
	if d.Foreign {
		return ReasonForeign, ""
	}
	mine := map[string]bool{}
	for _, g := range groupKeys(d) {
		mine[g] = true
	}
	occupied := 0
	var last time.Time
	for i := range run.Disks {
		o := &run.Disks[i]
		if o != d && o.occupies() {
			for _, g := range groupKeys(o) {
				if mine[g] {
					return ReasonGroup, g
				}
			}
		}
		if o.occupies() {
			occupied++
		}
		if o.Started.After(last) {
			last = o.Started
		}
	}
	if r.cfg.MaxParallel > 0 && occupied >= r.cfg.MaxParallel {
		return ReasonMaxParallel, ""
	}
	if !last.IsZero() && now.Sub(last) < r.cfg.Stagger {
		return ReasonStagger, ""
	}
	for _, g := range d.Groups {
		if busy, why := r.busy.ArrayBusy(busyName(g)); busy {
			return ReasonArrayBusy, why
		}
	}
	if r.busy.Maintenance() {
		return ReasonMaintenance, ""
	}
	return "", ""
}

// deferDisk records why a disk waits and reports it once per reason. The
// reasons that only space out starts are not reported.
func (r *Runner) deferDisk(now time.Time, run *Run, d *RunDisk, kind, detail string) []Event {
	if d.Reason == kind {
		return nil
	}
	d.Reason = kind
	switch kind {
	case ReasonMaxParallel, ReasonStagger, ReasonTopology:
		return nil
	}
	return []Event{{Kind: "test_deferred", At: now, Run: run.ID, Component: d.Component, Device: d.Device,
		Reason: kind, Detail: detail}}
}
