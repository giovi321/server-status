package collector

import (
	"context"
	"os"
	"regexp"
	"strconv"
	"strings"

	"github.com/giovi321/server-status/internal/model"
)

// RaidArray is one mdadm array parsed from /proc/mdstat.
type RaidArray struct {
	Name, Level, State string
	Active, Total      int
	Failed             int
	ResyncPct          int
	ResyncActive       bool
	Members            []RaidMember
	Map                string // the [UU_] status map, "" when absent
}

// RaidMember is one device of an md array, as listed on its /proc/mdstat header line.
type RaidMember struct {
	Name string // kernel name, "sda1"
	Slot int    // the number in brackets, sda1[0] -> 0
	Role string // "active", "spare" ((S) mark) or "faulty" ((F) mark)
}

var (
	mdHeader   = regexp.MustCompile(`^(md\d+)\s*:\s*(\S+)(.*)$`)
	mdMember   = regexp.MustCompile(`^(.+)\[(\d+)\]((?:\([A-Z]\))*)$`)
	mdMap      = regexp.MustCompile(`\[([U_]+)\]`)
	mdCounts   = regexp.MustCompile(`\[(\d+)/(\d+)\]`)
	mdRecovery = regexp.MustCompile(`(recovery|resync|reshape|check)\s*=\s*(\d+)(?:\.\d+)?%`)
)

// ParseMdstat parses /proc/mdstat into a slice of arrays.
// A member mark other than (F) and (S), such as (W), (J) or (R), folds into "active".
func ParseMdstat(data string) []RaidArray {
	var arrays []RaidArray
	var cur *RaidArray
	flush := func() {
		if cur != nil {
			arrays = append(arrays, *cur)
			cur = nil
		}
	}
	for _, line := range strings.Split(data, "\n") {
		if m := mdHeader.FindStringSubmatch(line); m != nil {
			flush()
			cur = &RaidArray{Name: m[1], State: m[2]}
			for _, tok := range strings.Fields(m[3]) {
				if mm := mdMember.FindStringSubmatch(tok); mm != nil {
					slot, _ := strconv.Atoi(mm[2])
					role := "active"
					switch {
					case strings.Contains(mm[3], "(F)"):
						role = "faulty"
					case strings.Contains(mm[3], "(S)"):
						role = "spare"
					}
					cur.Members = append(cur.Members, RaidMember{Name: mm[1], Slot: slot, Role: role})
				} else if cur.Level == "" && len(cur.Members) == 0 && !strings.HasPrefix(tok, "(") {
					cur.Level = tok
				}
			}
			continue
		}
		if cur == nil {
			continue
		}
		if m := mdCounts.FindStringSubmatch(line); m != nil {
			cur.Total, _ = strconv.Atoi(m[1])
			cur.Active, _ = strconv.Atoi(m[2])
			if cur.Total >= cur.Active {
				cur.Failed = cur.Total - cur.Active
			}
		}
		if m := mdMap.FindStringSubmatch(line); m != nil && cur.Map == "" {
			cur.Map = m[1]
		}
		if m := mdRecovery.FindStringSubmatch(line); m != nil {
			cur.ResyncActive = true
			cur.ResyncPct, _ = strconv.Atoi(m[2])
		}
	}
	flush()
	return arrays
}

func raidMetrics(a RaidArray) []model.Metric {
	comp := "raid-" + a.Name
	name := "RAID " + a.Name
	m := func(key, leaf string, val any, kind model.Kind, dc, cat string) model.Metric {
		return model.Metric{Key: key, Component: comp, ComponentName: name, Name: leaf, Value: val, Kind: kind, DeviceClass: dc, Category: cat}
	}
	degraded := a.Failed > 0 || (a.State != "active" && a.State != "clean")
	out := []model.Metric{
		m("raid_state", "State", a.State, model.KindText, "", "primary"),
		m("raid_degraded", "Degraded", degraded, model.KindBinarySensor, "problem", "primary"),
		{Key: "raid_active_devices", Component: comp, ComponentName: name, Name: "Active devices", Value: a.Active, StateClass: "measurement", Kind: model.KindSensor, Category: "primary"},
		{Key: "raid_total_devices", Component: comp, ComponentName: name, Name: "Total devices", Value: a.Total, StateClass: "measurement", Kind: model.KindSensor, Category: "diagnostic"},
		{Key: "raid_failed_devices", Component: comp, ComponentName: name, Name: "Failed devices", Value: a.Failed, StateClass: "measurement", Kind: model.KindSensor, Category: "primary"},
	}
	// Always published, 0 when no resync, recovery, reshape or check is running.
	// Publishing it only while one ran left Home Assistant holding the last
	// reading (e.g. 98 from a finished monthly check) indefinitely.
	pct := 0
	if a.ResyncActive {
		pct = a.ResyncPct
	}
	out = append(out, model.Metric{Key: "raid_resync_progress", Component: comp, ComponentName: name, Name: "Resync progress", Value: pct, Unit: "%", StateClass: "measurement", Kind: model.KindSensor, Category: "primary"})
	return out
}

func readMdstat() []RaidArray {
	data, err := os.ReadFile("/proc/mdstat")
	if err != nil {
		return nil
	}
	return ParseMdstat(string(data))
}

// Mdadm publishes mdadm RAID array health as sub-devices.
type Mdadm struct{}

func (Mdadm) Name() string { return "mdadm" }

func (Mdadm) Available() bool { return len(readMdstat()) > 0 }

func (Mdadm) Collect(ctx context.Context) ([]model.Metric, error) {
	var out []model.Metric
	for _, a := range readMdstat() {
		out = append(out, raidMetrics(a)...)
	}
	return out, nil
}
