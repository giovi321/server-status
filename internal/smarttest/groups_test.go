package smarttest

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/panopticon"
)

func loadStorage(t *testing.T, name string) panopticon.StoragePayload {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	var p panopticon.StoragePayload
	if err := json.Unmarshal(raw, &p); err != nil {
		t.Fatal(err)
	}
	return p
}

func groupsOf(ds []Disk) map[string][]string {
	out := map[string][]string{}
	for _, d := range ds {
		out[d.Device] = d.Groups
	}
	return out
}

func allDisks(p panopticon.StoragePayload) map[string]string {
	m := map[string]string{}
	for _, d := range p.Devices {
		if d.Type == "disk" {
			m[d.ID] = d.Component
		}
	}
	return m
}

func TestMirrorOneGroup(t *testing.T) {
	p := loadStorage(t, "mirror.json")
	got, _ := Disks(p, config.SmartTestsConfig{Disks: "all"}, allDisks(p))
	want := map[string][]string{"sda": {"md0"}, "sdb": {"md0"}, "sdc": nil}
	if !reflect.DeepEqual(groupsOf(got), want) {
		t.Fatalf("groups = %v, want %v", groupsOf(got), want)
	}
	if got[0].Serial != "ABC123" || got[0].Component != "disk-abc123" || got[0].Model != "Model A" {
		t.Fatalf("first disk = %+v", got[0])
	}
}

func TestRaidzVdevGroup(t *testing.T) {
	p := loadStorage(t, "raidz.json")
	got, _ := Disks(p, config.SmartTestsConfig{Disks: "all"}, allDisks(p))
	g := "zfs:tank/raidz1-0"
	want := map[string][]string{"sda": {g}, "sdb": {g}, "sdc": {g}, "sdd": nil}
	if !reflect.DeepEqual(groupsOf(got), want) {
		t.Fatalf("groups = %v, want %v", groupsOf(got), want)
	}
}

func TestPartitionInTwoArrays(t *testing.T) {
	p := loadStorage(t, "two-arrays.json")
	got, _ := Disks(p, config.SmartTestsConfig{Disks: "all"}, allDisks(p))
	want := map[string][]string{
		"sda": {"md0", "md1"}, "sdb": {"md0"}, "sdc": {"md1"}, "sdd": nil,
	}
	if !reflect.DeepEqual(groupsOf(got), want) {
		t.Fatalf("groups = %v, want %v", groupsOf(got), want)
	}
	for _, d := range got {
		if d.Device == "sda1" {
			t.Fatal("a partition is listed as a disk")
		}
	}
}

func TestExclude(t *testing.T) {
	p := loadStorage(t, "mirror.json")
	cfg := config.SmartTestsConfig{Disks: "all", Exclude: []string{"DEF456", "0x5000000000000003"}}
	got, _ := Disks(p, cfg, allDisks(p))
	want := map[string][]string{"sda": {"md0"}}
	if !reflect.DeepEqual(groupsOf(got), want) {
		t.Fatalf("groups = %v, want %v", groupsOf(got), want)
	}
}

func TestOnlyPublishedDisks(t *testing.T) {
	p := loadStorage(t, "mirror.json")
	got, _ := Disks(p, config.SmartTestsConfig{Disks: "all"}, map[string]string{"sdc": "disk-ghi789"})
	if len(got) != 1 || got[0].Device != "sdc" {
		t.Fatalf("got %+v", got)
	}
}

func devicesOf(ds []Disk) []string {
	var out []string
	for _, d := range ds {
		out = append(out, d.Device)
	}
	return out
}

func TestArraysMode(t *testing.T) {
	p := loadStorage(t, "two-arrays.json")
	cfg := config.SmartTestsConfig{Disks: "arrays", Arrays: []string{"md1"}}
	got, unmatched := Disks(p, cfg, allDisks(p))
	want := map[string][]string{"sda": {"md0", "md1"}, "sdc": {"md1"}}
	if !reflect.DeepEqual(groupsOf(got), want) || len(unmatched) != 0 {
		t.Fatalf("groups = %v unmatched = %v, want %v", groupsOf(got), unmatched, want)
	}

	z := loadStorage(t, "raidz.json")
	got, _ = Disks(z, config.SmartTestsConfig{Disks: "arrays", Arrays: []string{"tank"}}, allDisks(z))
	if d := devicesOf(got); !reflect.DeepEqual(d, []string{"sda", "sdb", "sdc"}) {
		t.Fatalf("pool members = %v", d)
	}
}

func TestZFSMirrorGroup(t *testing.T) {
	p := loadStorage(t, "zfs-mirror.json")
	got, _ := Disks(p, config.SmartTestsConfig{Disks: "all"}, allDisks(p))
	g := "zfs:tank/mirror-0"
	want := map[string][]string{"sda": {g}, "sdb": {g}, "sdc": nil, "sdd": nil, "sde": nil, "sdf": nil}
	if !reflect.DeepEqual(groupsOf(got), want) {
		t.Fatalf("groups = %v, want %v", groupsOf(got), want)
	}
	if got[0].WWN != "0x5000000000000001" {
		t.Fatalf("wwn = %q", got[0].WWN)
	}
}

func TestArraysPoolRoles(t *testing.T) {
	p := loadStorage(t, "zfs-mirror.json")
	for _, name := range []string{"tank", "zfs:tank"} {
		cfg := config.SmartTestsConfig{Disks: "arrays", Arrays: []string{name}}
		got, unmatched := Disks(p, cfg, allDisks(p))
		// data vdevs and the special device; spare, log and unrelated excluded
		if d := devicesOf(got); !reflect.DeepEqual(d, []string{"sda", "sdb", "sdc"}) || len(unmatched) != 0 {
			t.Fatalf("%s: disks = %v unmatched = %v", name, d, unmatched)
		}
	}
}

func TestArraysLogOnPartition(t *testing.T) {
	p := loadStorage(t, "zfs-log-partition.json")
	cfg := config.SmartTestsConfig{Disks: "arrays", Arrays: []string{"tank"}}
	got, _ := Disks(p, cfg, allDisks(p))
	if d := devicesOf(got); !reflect.DeepEqual(d, []string{"sda"}) {
		t.Fatalf("disks = %v", d)
	}
}

func TestArraysLogMirror(t *testing.T) {
	p := loadStorage(t, "zfs-log-mirror.json")
	cfg := config.SmartTestsConfig{Disks: "arrays", Arrays: []string{"tank"}}
	got, _ := Disks(p, cfg, allDisks(p))
	if d := devicesOf(got); !reflect.DeepEqual(d, []string{"sda"}) {
		t.Fatalf("disks = %v", d)
	}
}

func TestArraysPartitionWithDataAndLog(t *testing.T) {
	p := loadStorage(t, "zfs-log-partition.json")
	for i := range p.Devices {
		if p.Devices[i].ID == "zfs:tank" {
			p.Devices[i].Parents = append(p.Devices[i].Parents, "nvme0n1p2")
		}
	}
	p.Devices = append(p.Devices, panopticon.StorageDevice{ID: "nvme0n1p2", Type: "part", Parents: []string{"nvme0n1"}})
	p.ZFSDevices = append(p.ZFSDevices, panopticon.StorageZFSDevice{Vdev: "zfs:tank", ID: "nvme0n1p2", Path: "/dev/disk/by-id/disk-n-part2", State: "ONLINE"})
	cfg := config.SmartTestsConfig{Disks: "arrays", Arrays: []string{"tank"}}
	got, _ := Disks(p, cfg, allDisks(p))
	if d := devicesOf(got); !reflect.DeepEqual(d, []string{"nvme0n1", "sda"}) {
		t.Fatalf("disks = %v", d)
	}
}

func TestArraysUnmatched(t *testing.T) {
	p := loadStorage(t, "two-arrays.json")
	cfg := config.SmartTestsConfig{Disks: "arrays", Arrays: []string{"md1", "md9", "sda", "sda1"}}
	got, unmatched := Disks(p, cfg, allDisks(p))
	if !reflect.DeepEqual(unmatched, []string{"md9", "sda", "sda1"}) {
		t.Fatalf("unmatched = %v", unmatched)
	}
	if d := devicesOf(got); !reflect.DeepEqual(d, []string{"sda", "sdc"}) {
		t.Fatalf("disks = %v", d)
	}
}

func TestExcludeWWNForms(t *testing.T) {
	p := loadStorage(t, "mirror.json")
	for _, e := range []string{"0X5000000000000003", "5000000000000003", " 0x5000 0000 0000 0003 "} {
		got, _ := Disks(p, config.SmartTestsConfig{Disks: "all", Exclude: []string{e}}, allDisks(p))
		if d := devicesOf(got); !reflect.DeepEqual(d, []string{"sda", "sdb"}) {
			t.Fatalf("exclude %q: disks = %v", e, d)
		}
	}
	// payload WWN in upper case with the 0x prefix, exclude in lower case without
	p.Devices[0].WWN = "0x5000000000000001"
	p.Devices[1].WWN = "5000CCA000000002"
	got, _ := Disks(p, config.SmartTestsConfig{Disks: "all", Exclude: []string{"5000cca000000002", "0x5000000000000001"}}, allDisks(p))
	if d := devicesOf(got); !reflect.DeepEqual(d, []string{"sdc"}) {
		t.Fatalf("disks = %v", d)
	}
}

func TestDedupBySerial(t *testing.T) {
	p := loadStorage(t, "mirror.json")
	// a multipath-style duplicate: same serial on a second kernel name
	p.Devices = append(p.Devices, panopticon.StorageDevice{ID: "sdz", Type: "disk", Serial: "ABC123", Component: "disk-abc123"})
	got, _ := Disks(p, config.SmartTestsConfig{Disks: "all"}, allDisks(p))
	if d := devicesOf(got); !reflect.DeepEqual(d, []string{"sda", "sdb", "sdc"}) {
		t.Fatalf("disks = %v", d)
	}
}

func TestTopologyError(t *testing.T) {
	ok := loadStorage(t, "zfs-mirror.json")
	if err := TopologyError(ok); err != nil {
		t.Fatalf("complete topology: %v", err)
	}
	cases := map[string]func(p *panopticon.StoragePayload){
		"devices not read": func(p *panopticon.StoragePayload) { p.Devices = nil },
		"omitted":          func(p *panopticon.StoragePayload) { p.Omitted = 2 },
		"md missing":       func(p *panopticon.StoragePayload) { p.Missing = []string{"md"} },
		"zfs missing":      func(p *panopticon.StoragePayload) { p.Missing = []string{"lsblk", "zfs"} },
		"unresolved zfs leaf": func(p *panopticon.StoragePayload) {
			p.ZFSDevices = append(p.ZFSDevices, panopticon.StorageZFSDevice{Vdev: "zfs:tank", Path: "/dev/disk/by-id/disk-x", State: "ONLINE"})
		},
		"unresolved degraded zfs leaf": func(p *panopticon.StoragePayload) {
			p.ZFSDevices = append(p.ZFSDevices, panopticon.StorageZFSDevice{Vdev: "zfs:tank", Path: "/dev/disk/by-id/disk-x", State: "DEGRADED"})
		},
	}
	for name, mut := range cases {
		p := loadStorage(t, "zfs-mirror.json")
		mut(&p)
		if err := TopologyError(p); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	// a failed leaf that cannot be resolved is left out, not refused
	for _, st := range []string{"UNAVAIL", "REMOVED", "FAULTED", "OFFLINE"} {
		q := loadStorage(t, "zfs-mirror.json")
		q.ZFSDevices = append(q.ZFSDevices, panopticon.StorageZFSDevice{Vdev: "zfs:tank", Path: "/dev/disk/by-id/disk-x", State: st})
		if err := TopologyError(q); err != nil {
			t.Errorf("%s leaf: %v", st, err)
		}
	}
	// an unrelated missing source does not refuse
	p := loadStorage(t, "zfs-mirror.json")
	p.Missing = []string{"mounts"}
	if err := TopologyError(p); err != nil {
		t.Errorf("unrelated missing: %v", err)
	}
}
