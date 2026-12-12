// Package smarttest schedules and runs SMART self-tests across the disks of a host.
package smarttest

import (
	"errors"
	"fmt"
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
	WWN       string
	Device    string // kernel name at the time of the topology read, for display only
	Component string
	Model     string
	Groups    []string
}

// Disks returns the disks a run covers, with their redundancy groups, taken
// from the storage topology. smartDisks is the set of disks the SMART
// collector publishes: kernel name to component (smart.Components()). A disk
// that is not in it is never listed. A partition that is a member counts as
// its parent disk. Disks are matched later by Serial, never by Device. A disk
// seen under two kernel names (same serial) is listed once, under the first
// name in sort order.
//
// With disks: arrays, each name in cfg.Arrays must be an md array or a zfs
// pool (the pool name with or without the "zfs:" prefix); names that match
// neither are returned as unmatched so the caller can report them. A pool
// covers the disks of its data vdevs and of special and dedup devices; spare,
// log and cache devices are left out.
//
// The result is only complete when TopologyError(p) is nil: callers must check
// it first and refuse to start on an error.
func Disks(p panopticon.StoragePayload, cfg config.SmartTestsConfig, smartDisks map[string]string) (disks []Disk, unmatched []string) {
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

	// Leaf devices that serve a pool as spare, log or cache, and the leaves of
	// each vdev, to tell a vdev made only of such devices.
	auxiliary := map[string]bool{}
	leavesOf := map[string][]panopticon.StorageZFSDevice{}
	for _, z := range p.ZFSDevices {
		switch z.Role {
		case "spare", "log", "cache":
			auxiliary[z.ID] = true
		}
		leavesOf[z.Vdev] = append(leavesOf[z.Vdev], z)
	}
	auxiliaryTop := func(id string) bool {
		if auxiliary[id] {
			return true
		}
		leaves := leavesOf[id]
		if len(leaves) == 0 {
			return false
		}
		for _, z := range leaves {
			if !auxiliary[z.ID] {
				return false
			}
		}
		return true
	}
	// poolMembers returns the disks of a pool's data, special and dedup
	// devices: the exclusion is decided per top-level child, so a disk that
	// also carries a data partition stays in.
	poolMembers := func(pool string) map[string]bool {
		out := map[string]bool{}
		seen := map[string]bool{}
		for _, par := range byID[pool].Parents {
			if auxiliaryTop(par) {
				continue
			}
			disksUnder(par, seen, out)
		}
		return out
	}

	var wanted map[string]bool // nil: every published disk
	if cfg.Disks == "arrays" {
		wanted = map[string]bool{}
		for _, name := range cfg.Arrays {
			id := ""
			for _, c := range []string{name, "zfs:" + name} {
				if d, ok := byID[c]; ok && (d.MD != nil || d.Type == "zpool") {
					id = c
					break
				}
			}
			if id == "" {
				unmatched = append(unmatched, name)
				continue
			}
			members := membersOf(id)
			if byID[id].Type == "zpool" {
				members = poolMembers(id)
			}
			for disk := range members {
				wanted[disk] = true
			}
		}
	}
	excludedSerial := map[string]bool{}
	excludedWWN := map[string]bool{}
	for _, e := range cfg.Exclude {
		excludedSerial[strings.ToLower(strings.TrimSpace(e))] = true
		excludedWWN[normWWN(e)] = true
	}

	var out []Disk
	devs := append([]panopticon.StorageDevice(nil), p.Devices...)
	sort.SliceStable(devs, func(i, j int) bool { return devs[i].ID < devs[j].ID })
	seenSerial := map[string]bool{}
	for _, d := range devs {
		if d.Type != "disk" {
			continue
		}
		comp, published := smartDisks[d.ID]
		if !published || (wanted != nil && !wanted[d.ID]) {
			continue
		}
		if (d.Serial != "" && excludedSerial[strings.ToLower(strings.TrimSpace(d.Serial))]) || (d.WWN != "" && excludedWWN[normWWN(d.WWN)]) {
			continue
		}
		if d.Component != "" {
			comp = d.Component
		}
		if d.Serial != "" {
			if seenSerial[d.Serial] {
				continue
			}
			seenSerial[d.Serial] = true
		}
		g := groups[d.ID]
		sort.Strings(g)
		out = append(out, Disk{Serial: d.Serial, WWN: d.WWN, Device: d.ID, Component: comp, Model: d.Model, Groups: g})
	}
	return out, unmatched
}

// normWWN strips spaces and a leading 0x and lower-cases, so "0x5000AB" and
// "5000ab" compare equal.
func normWWN(s string) string {
	s = strings.ToLower(strings.Join(strings.Fields(s), ""))
	return strings.TrimPrefix(s, "0x")
}

// TopologyError reports why p cannot be trusted to give every redundancy
// group: devices not read, devices omitted by the size cap, md or zfs sources
// missing, or an ONLINE or DEGRADED zfs leaf device that could not be resolved to a disk
// (a failed leaf is left out: it cannot be tested anyway). A run
// must not start on such a topology, because a group could be missed and two
// members of one array tested at once.
func TopologyError(p panopticon.StoragePayload) error {
	if p.Devices == nil {
		return errors.New("storage topology not read")
	}
	if p.Omitted > 0 {
		return fmt.Errorf("storage topology incomplete: %d devices omitted", p.Omitted)
	}
	for _, m := range p.Missing {
		if m == "md" || m == "zfs" {
			return fmt.Errorf("storage topology incomplete: %s source missing", m)
		}
	}
	for _, z := range p.ZFSDevices {
		if z.ID == "" && (z.State == "ONLINE" || z.State == "DEGRADED") {
			return fmt.Errorf("storage topology incomplete: zfs device %q not resolved", z.Path)
		}
	}
	return nil
}

// redundantVdev reports whether a ZFS vdev kind holds redundancy.
func redundantVdev(kind string) bool {
	return kind == "mirror" || strings.HasPrefix(kind, "raidz") || strings.HasPrefix(kind, "draid")
}
