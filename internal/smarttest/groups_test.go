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
	got := Disks(p, config.SmartTestsConfig{Disks: "all"}, allDisks(p))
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
	got := Disks(p, config.SmartTestsConfig{Disks: "all"}, allDisks(p))
	g := "zfs:tank/raidz1-0"
	want := map[string][]string{"sda": {g}, "sdb": {g}, "sdc": {g}, "sdd": nil}
	if !reflect.DeepEqual(groupsOf(got), want) {
		t.Fatalf("groups = %v, want %v", groupsOf(got), want)
	}
}

func TestPartitionInTwoArrays(t *testing.T) {
	p := loadStorage(t, "two-arrays.json")
	got := Disks(p, config.SmartTestsConfig{Disks: "all"}, allDisks(p))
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

func TestArraysMode(t *testing.T) {
	p := loadStorage(t, "two-arrays.json")
	cfg := config.SmartTestsConfig{Disks: "arrays", Arrays: []string{"md1"}}
	got := Disks(p, cfg, allDisks(p))
	want := map[string][]string{"sda": {"md0", "md1"}, "sdc": {"md1"}}
	if !reflect.DeepEqual(groupsOf(got), want) {
		t.Fatalf("groups = %v, want %v", groupsOf(got), want)
	}

	z := loadStorage(t, "raidz.json")
	got = Disks(z, config.SmartTestsConfig{Disks: "arrays", Arrays: []string{"tank"}}, allDisks(z))
	if len(got) != 3 {
		t.Fatalf("pool members = %v", groupsOf(got))
	}
}

func TestExclude(t *testing.T) {
	p := loadStorage(t, "mirror.json")
	cfg := config.SmartTestsConfig{Disks: "all", Exclude: []string{"DEF456", "0x5000000000000003"}}
	got := Disks(p, cfg, allDisks(p))
	want := map[string][]string{"sda": {"md0"}}
	if !reflect.DeepEqual(groupsOf(got), want) {
		t.Fatalf("groups = %v, want %v", groupsOf(got), want)
	}
}

func TestOnlyPublishedDisks(t *testing.T) {
	p := loadStorage(t, "mirror.json")
	got := Disks(p, config.SmartTestsConfig{Disks: "all"}, map[string]string{"sdc": "disk-ghi789"})
	if len(got) != 1 || got[0].Device != "sdc" {
		t.Fatalf("got %+v", got)
	}
}
