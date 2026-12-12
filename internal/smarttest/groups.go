// Package smarttest schedules and runs SMART self-tests across the disks of a host.
package smarttest

import (
	"sort"
	"strings"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/panopticon"
)

// Disk is one physical disk a run can test.
//
// Groups lists the redundancy groups the disk sits in: the id of each md
// array (for example "md0") and of each ZFS mirror or raidz vdev (for example
// "zfs:tank/mirror-0") it belongs to, directly or through a partition. A disk
// in no group has none: it is a group of its own.
type Disk struct {
	Serial    string
	Device    string // kernel name at the time of the topology read, for display only
	Component string
	Model     string
	Groups    []string
}

// Disks returns the disks a run covers, with their redundancy groups, taken
// from the storage topology. smartDisks is the set of disks the SMART
// collector publishes: kernel name to component (smart.Components()). A disk
// that is not in it is never listed. A partition that is a member counts as
// its parent disk. Disks are matched later by Serial, never by Device.
func Disks(p panopticon.StoragePayload, cfg config.SmartTestsConfig, smartDisks map[string]string) []Disk {
	byID := make(map[string]panopticon.StorageDevice, len(p.Devices))
	for _, d := range p.Devices {
		byID[d.ID] = d
	}

	// disksUnder returns the ids of the physical disks below id, id included.
	var disksUnder func(id string, seen map[string]bool, out map[string]bool)
	disksUnder = func(id string, seen, out map[string]bool) {
		if seen[id] {
			return
		}
		seen[id] = true
		d, ok := byID[id]
		if !ok {
			return
		}
		if d.Type == "disk" {
			out[id] = true
			return
		}
		parents := append([]string(nil), d.Parents...)
		if d.MD != nil {
			for _, m := range d.MD.Members {
				parents = append(parents, m.ID)
			}
		}
		for _, par := range parents {
			disksUnder(par, seen, out)
		}
	}
	membersOf := func(id string) map[string]bool {
		out := map[string]bool{}
		disksUnder(id, map[string]bool{}, out)
		return out
	}

	groups := map[string][]string{} // disk id -> group ids
	for _, d := range p.Devices {
		isGroup := d.MD != nil || (d.Type == "vdev" && redundantVdev(d.Vdev))
		if !isGroup {
			continue
		}
		for disk := range membersOf(d.ID) {
			groups[disk] = append(groups[disk], d.ID)
		}
	}

	var wanted map[string]bool // nil: every published disk
	if cfg.Disks == "arrays" {
		wanted = map[string]bool{}
		for _, name := range cfg.Arrays {
			id := name
			if _, ok := byID[id]; !ok {
				id = "zfs:" + name
			}
			for disk := range membersOf(id) {
				wanted[disk] = true
			}
		}
	}
	excluded := map[string]bool{}
	for _, e := range cfg.Exclude {
		excluded[strings.ToLower(e)] = true
	}

	var out []Disk
	for _, d := range p.Devices {
		if d.Type != "disk" {
			continue
		}
		comp, published := smartDisks[d.ID]
		if !published || (wanted != nil && !wanted[d.ID]) {
			continue
		}
		if (d.Serial != "" && excluded[strings.ToLower(d.Serial)]) || (d.WWN != "" && excluded[strings.ToLower(d.WWN)]) {
			continue
		}
		if d.Component != "" {
			comp = d.Component
		}
		g := groups[d.ID]
		sort.Strings(g)
		out = append(out, Disk{Serial: d.Serial, Device: d.ID, Component: comp, Model: d.Model, Groups: g})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Device < out[j].Device })
	return out
}

// redundantVdev reports whether a ZFS vdev kind holds redundancy.
func redundantVdev(kind string) bool {
	return kind == "mirror" || strings.HasPrefix(kind, "raidz") || strings.HasPrefix(kind, "draid")
}
