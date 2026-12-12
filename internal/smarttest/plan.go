package smarttest

import (
	"sort"
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/panopticon"
)

// PlanDisk is one disk a run would test.
type PlanDisk struct {
	Order     int
	Device    string
	Component string
	Serial    string
	Model     string
	Groups    []string
}

// SkippedDisk is a disk of the topology a run would leave out.
type SkippedDisk struct {
	Device string
	Serial string
	Reason string
}

// PlanReport is what a run would do now, from the config and the live system.
type PlanReport struct {
	Enabled   bool
	Type      string
	NextRun   time.Time // zero when the schedule gives none
	Disks     []PlanDisk
	Skipped   []SkippedDisk
	Unmatched []string // arrays named in the config that were not found
	Problem   string   // why a run would not start, empty when it would
}

// Plan lists the disks in the order a run tries them, with their groups, the
// disks it leaves out and the next scheduled run. It only reads the topology:
// it starts nothing, reads no drive and writes no state.
func Plan(src Source, cfg config.SmartTestsConfig, now time.Time, loc *time.Location) PlanReport {
	rep := PlanReport{Enabled: cfg.Enabled, Type: cfg.Type, NextRun: NextRun(cfg.Schedule, now, loc)}
	p, err := src.Topology()
	if err != nil {
		rep.Problem = "storage topology: " + err.Error()
		return rep
	}
	if err := TopologyError(p); err != nil {
		rep.Problem = err.Error()
		return rep
	}
	published := src.SmartDisks()
	sel, unmatched := Disks(p, cfg, published)
	rep.Unmatched = unmatched
	all := cfg
	all.Disks, all.Arrays = "all", nil
	allEx, _ := Disks(p, all, published)
	all.Exclude = nil
	allNoEx, _ := Disks(p, all, published)
	in := func(ds []Disk, dev string) bool {
		for _, d := range ds {
			if d.Device == dev {
				return true
			}
		}
		return false
	}
	for i, d := range sel {
		rep.Disks = append(rep.Disks, PlanDisk{Order: i + 1, Device: d.Device, Component: d.Component,
			Serial: d.Serial, Model: d.Model, Groups: d.Groups})
	}
	devs := append([]panopticon.StorageDevice(nil), p.Devices...)
	sort.SliceStable(devs, func(i, j int) bool { return devs[i].ID < devs[j].ID })
	for _, d := range devs {
		if d.Type != "disk" || in(sel, d.ID) {
			continue
		}
		reason := "outside the listed arrays"
		_, isPublished := published[d.ID]
		switch {
		case !isPublished:
			reason = "not reported by smartctl"
		case !in(allNoEx, d.ID):
			reason = "same serial as another disk"
		case !in(allEx, d.ID):
			reason = "excluded"
		}
		rep.Skipped = append(rep.Skipped, SkippedDisk{Device: d.ID, Serial: d.Serial, Reason: reason})
	}
	return rep
}

// Plan reports what a run would do now. It starts nothing and saves nothing.
func (r *Runner) Plan(now time.Time) PlanReport { return Plan(r.src, r.cfg, now, r.loc) }
