package collector

import (
	"os"
	"path/filepath"
	"testing"
)

func TestClassifyATA(t *testing.T) {
	cases := []struct {
		msg        string
		kind, port string
		ok         bool
	}{
		{"ata5.00: exception Emask 0x10 SAct 0x0 SErr 0x40d0000 action 0xe frozen", "exc", "ata5", true},
		{"ata35: exception Emask 0x10", "exc", "ata35", true},
		{"ata35.00: exception Emask 0x10", "exc", "ata35", true},
		{"ata5: hard resetting link", "rst", "ata5", true},
		{"ata35.00: disable device", "dead", "ata35", true},
		{"ata35: disable device", "dead", "ata35", true},
		{"ata99: exception Emask 0x10 test", "exc", "ata99", true},
		{"ata5: SATA link up 6.0 Gbps (SStatus 133 SControl 300)", "", "", false},
		{"ata5.00: configured for UDMA/133", "", "", false},
		{"xata5: exception Emask 0x10", "", "", false},
		{"ata: exception", "", "", false},
		{" ata5: hard resetting link", "", "", false},
		{"ata5.00: hard resetting link", "", "", false},
	}
	for _, c := range cases {
		kind, port, ok := classifyATA(c.msg)
		if kind != c.kind || port != c.port || ok != c.ok {
			t.Errorf("%q: got %q %q %v, want %q %q %v", c.msg, kind, port, ok, c.kind, c.port, c.ok)
		}
	}
}

// ataFixture builds a sysfs tree with the given port -> block device pairs and
// a by-id directory with the given name -> target links.
func ataFixture(t *testing.T, ports map[string]string, byID map[string]string) ataMapper {
	t.Helper()
	sys, dev := t.TempDir(), t.TempDir()
	for port, blk := range ports {
		mkATAPort(t, sys, port, blk)
	}
	if err := os.MkdirAll(filepath.Join(dev, "disk", "by-id"), 0o755); err != nil {
		t.Fatal(err)
	}
	links := map[string]string{}
	for name, target := range byID {
		p := filepath.Join(dev, "disk", "by-id", name)
		if err := os.WriteFile(p, nil, 0o644); err != nil {
			t.Fatal(err)
		}
		links[p] = target
	}
	return ataMapper{sysRoot: sys, devRoot: dev, smartComps: func() map[string]string { return nil },
		readlink: func(p string) (string, error) {
			if v, ok := links[p]; ok {
				return v, nil
			}
			return "", os.ErrNotExist
		}}
}

func mkATAPort(t *testing.T, sys, port, blk string) {
	t.Helper()
	d := filepath.Join(sys, "class", "ata_port", port, "device", "host4", "target4:0:0", "4:0:0:0", "block", blk)
	if err := os.MkdirAll(d, 0o755); err != nil {
		t.Fatal(err)
	}
}

func TestATAMapUsesSmartComponent(t *testing.T) {
	m := ataFixture(t, map[string]string{"ata5": "sde"}, nil)
	m.smartComps = func() map[string]string { return map[string]string{"sde": "disk-example1"} }
	d := newATAResolver(m).resolve("ata5")
	if d.Component != "disk-example1" || d.Blk != "sde" {
		t.Fatalf("%+v", d)
	}
}

func TestATAMapFallsBackToByIDSerial(t *testing.T) {
	m := ataFixture(t, map[string]string{"ata7": "sdc"}, map[string]string{
		"ata-WDC_WD40EFRX-EXAMPLE_WD-EXAMPLE123": "../../sdc",
		"ata-OTHER_DISK_SERIAL9":                   "../../sdd",
	})
	d := newATAResolver(m).resolve("ata7")
	if d.Component != "disk-wd-example123" || d.Serial != "WD-EXAMPLE123" || d.Blk != "sdc" {
		t.Fatalf("%+v", d)
	}
}

func TestATAMapKeepsLastKnownAfterVanish(t *testing.T) {
	m := ataFixture(t, map[string]string{"ata35": "sdl"}, nil)
	m.smartComps = func() map[string]string { return map[string]string{"sdl": "disk-example2"} }
	r := newATAResolver(m)
	if d := r.resolve("ata35"); d.Component != "disk-example2" {
		t.Fatalf("%+v", d)
	}
	if err := os.RemoveAll(filepath.Join(m.sysRoot, "class", "ata_port", "ata35")); err != nil {
		t.Fatal(err)
	}
	m.smartComps = func() map[string]string { return nil } // SMART lost the disk too
	r.m = m
	d := r.resolve("ata35")
	if d.Component != "disk-example2" || d.Blk != "sdl" {
		t.Fatalf("lost the disk after it vanished: %+v", d)
	}
	// A different disk on the same port replaces the remembered one.
	mkATAPort(t, m.sysRoot, "ata35", "sdm")
	m.smartComps = func() map[string]string { return map[string]string{"sdm": "disk-newone"} }
	r.m = m
	if d := r.resolve("ata35"); d.Component != "disk-newone" {
		t.Fatalf("%+v", d)
	}
	r.reset()
	if err := os.RemoveAll(filepath.Join(m.sysRoot, "class", "ata_port", "ata35")); err != nil {
		t.Fatal(err)
	}
	if d := r.resolve("ata35"); d.Component != "ata-ata35" {
		t.Fatalf("after reset: %+v", d)
	}
}

func TestATAMapUnmappedPort(t *testing.T) {
	m := ataFixture(t, nil, nil)
	d := newATAResolver(m).resolve("ata99")
	if d.Component != "ata-ata99" || d.Blk != "" {
		t.Fatalf("%+v", d)
	}
}

func TestATAMapSkipsPartitionLinks(t *testing.T) {
	m := ataFixture(t, map[string]string{"ata2": "sdb"}, map[string]string{
		"ata-ACME_DISK_PART1SERIAL-part1": "../../sdb1",
		"ata-ACME_DISK_REALSERIAL":        "../../sdb",
	})
	_, serial := m.lookup("ata2")
	if serial != "REALSERIAL" {
		t.Fatalf("serial %q", serial)
	}
	m = ataFixture(t, map[string]string{"ata2": "sdb"}, map[string]string{"ata-ACME_DISK_SER-part1": "../../sdb"})
	if _, serial := m.lookup("ata2"); serial != "" {
		t.Fatalf("a -part link must not give a serial: %q", serial)
	}
}
