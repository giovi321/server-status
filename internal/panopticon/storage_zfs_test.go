package panopticon

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func readZpoolFixture(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "zpool", name))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestZpoolStatusMirror(t *testing.T) {
	pools := ParseZpoolStatus(readZpoolFixture(t, "status-0.8-mirror.txt"))
	if len(pools) != 1 {
		t.Fatalf("pools = %d, want 1", len(pools))
	}
	p := pools[0]
	if p.Name != "tank" || p.State != "ONLINE" {
		t.Fatalf("pool = %+v", p)
	}
	if len(p.Vdevs) != 1 || p.Vdevs[0].Name != "mirror-0" || p.Vdevs[0].Kind != "mirror" {
		t.Fatalf("vdevs = %+v", p.Vdevs)
	}
	kids := p.Vdevs[0].Children
	if len(kids) != 2 {
		t.Fatalf("children = %d, want 2", len(kids))
	}
	for _, k := range kids {
		if !strings.HasPrefix(k.Path, "/dev/disk/by-id/ata-EXAMPLE_SER000") || k.Kind != "disk" || k.State != "ONLINE" {
			t.Errorf("child = %+v", k)
		}
	}
	if !strings.HasPrefix(kids[0].Path, "/dev/disk/by-id/ata-EXAMPLE_SER0003") {
		t.Errorf("first child path = %q", kids[0].Path)
	}
}

func TestZpoolStatusDegraded(t *testing.T) {
	pools := ParseZpoolStatus(readZpoolFixture(t, "status-2.1-degraded.txt"))
	if len(pools) != 1 || pools[0].State != "DEGRADED" {
		t.Fatalf("pools = %+v", pools)
	}
	kids := pools[0].Vdevs[0].Children
	if len(kids) != 3 {
		t.Fatalf("children = %d, want 3", len(kids))
	}
	if kids[1].State != "FAULTED" || kids[1].Cksum != 12 || kids[1].Read != 0 {
		t.Errorf("faulted = %+v", kids[1])
	}
	if kids[2].State != "UNAVAIL" || kids[2].Name != "1234567890123456789" ||
		kids[2].Path != "/dev/disk/by-id/ata-EXAMPLE_SER0005-part1" {
		t.Errorf("missing = %+v", kids[2])
	}
}

func TestZpoolStatusRoles(t *testing.T) {
	pools := ParseZpoolStatus(readZpoolFixture(t, "status-2.2-roles.txt"))
	if len(pools) != 1 || pools[0].Name != "rpool" {
		t.Fatalf("pools = %+v", pools)
	}
	var kinds []string
	for _, v := range pools[0].Vdevs {
		kinds = append(kinds, v.Kind)
	}
	if want := []string{"raidz1", "special", "logs", "cache", "spares"}; !reflect.DeepEqual(kinds, want) {
		t.Fatalf("kinds = %v, want %v", kinds, want)
	}
	if got := pools[0].Vdevs[0].Children[0].Read; got != 1200 {
		t.Errorf("read = %d, want 1200", got)
	}
	raid := pools[0].Vdevs[0]
	if len(raid.Children) != 3 {
		t.Fatalf("raidz children = %+v", raid.Children)
	}
	sp1 := raid.Children[1]
	if sp1.Name != "spare-1" || sp1.Kind != "spare" || sp1.Path != "" || sp1.State != "DEGRADED" || len(sp1.Children) != 2 {
		t.Fatalf("spare-1 = %+v", sp1)
	}
	if sp1.Children[0].State != "FAULTED" || !strings.HasSuffix(sp1.Children[0].Path, "SER0007-part3") ||
		sp1.Children[1].Kind != "disk" || !strings.HasSuffix(sp1.Children[1].Path, "SER0015-part1") {
		t.Errorf("spare-1 children = %+v", sp1.Children)
	}
	special := pools[0].Vdevs[1]
	if len(special.Children) != 1 || special.Children[0].Kind != "mirror" || len(special.Children[0].Children) != 2 {
		t.Errorf("special = %+v", special)
	}
	cache := pools[0].Vdevs[3]
	if len(cache.Children) != 1 || cache.Children[0].Path == "" {
		t.Errorf("cache = %+v", cache)
	}
	sp := pools[0].Vdevs[4].Children
	if len(sp) != 2 || sp[0].State != "AVAIL" || sp[1].State != "INUSE" {
		t.Fatalf("spares = %+v", sp)
	}
	for _, s := range sp {
		if s.Read != 0 || s.Write != 0 || s.Cksum != 0 || s.Path == "" {
			t.Errorf("spare = %+v", s)
		}
	}
}

func TestZpoolStatusMultiplePoolsAndBareErrors(t *testing.T) {
	in := "  pool: tank\n state: ONLINE\nconfig:\n\n\tNAME  STATE  READ WRITE CKSUM\n\ttank  ONLINE  0 0 0\n\t  sda  ONLINE  0 0 0\n\nerrors:\n" +
		"\n  pool: backup\n state: ONLINE\nconfig:\n\n\tNAME  STATE  READ WRITE CKSUM\n\tbackup  ONLINE  0 0 0\n\t  sdb  ONLINE  0 0 0\n\nerrors: No known data errors\n"
	pools := ParseZpoolStatus([]byte(in))
	if len(pools) != 2 || pools[0].Name != "tank" || pools[1].Name != "backup" {
		t.Fatalf("pools = %+v", pools)
	}
	if len(pools[0].Vdevs) != 1 || pools[0].Vdevs[0].Name != "sda" || pools[0].Vdevs[0].Kind != "disk" ||
		pools[0].Vdevs[0].Path != "sda" || pools[0].Vdevs[0].Cksum != 0 {
		t.Errorf("tank vdevs = %+v", pools[0].Vdevs)
	}
	if pools[0].Vdevs[0].Name != "sda" || pools[0].State != "ONLINE" {
		t.Errorf("tank = %+v", pools[0])
	}
	if len(pools[1].Vdevs) != 1 || pools[1].Vdevs[0].Name != "sdb" {
		t.Errorf("backup vdevs = %+v", pools[1].Vdevs)
	}
	if got := ParseZpoolStatus([]byte("no pools available\n")); len(got) != 0 {
		t.Errorf("no pools: %+v", got)
	}
}

func TestZpoolStatusReplacingAndDraidSpare(t *testing.T) {
	in := "  pool: tank\n state: DEGRADED\nconfig:\n\n\tNAME  STATE  READ WRITE CKSUM\n\ttank  DEGRADED  0 0 0\n" +
		"\t  mirror-0  DEGRADED  0 0 0\n\t    /dev/sda1  ONLINE  0 0 0\n\t    replacing-1  DEGRADED  0 0 0\n" +
		"\t      /dev/sdb1  UNAVAIL  0 0 0\n\t      /dev/sdc1  ONLINE  0 0 0\n\t  indirect-1  ONLINE  0 0 0\n" +
		"\tspares\n\t  draid1-0-0  AVAIL\n\nerrors: No known data errors\n"
	p := ParseZpoolStatus([]byte(in))[0]
	rep := p.Vdevs[0].Children[1]
	if rep.Kind != "replacing" || rep.Path != "" || len(rep.Children) != 2 || rep.Children[1].Path != "/dev/sdc1" {
		t.Errorf("replacing = %+v", rep)
	}
	if ind := p.Vdevs[1]; ind.Kind != "indirect" || ind.Path != "" {
		t.Errorf("indirect = %+v", ind)
	}
	if sp := p.Vdevs[2].Children[0]; sp.Kind != "disk" || sp.Path != "draid1-0-0" || sp.State != "AVAIL" {
		t.Errorf("draid spare = %+v", sp)
	}
}

func TestZpoolCounts(t *testing.T) {
	for in, want := range map[string]int64{"0": 0, "12": 12, "1.2K": 1200, "3M": 3000000, "2G": 2000000000, "1T": 1000000000000, "-": 0} {
		got, ok := parseZpoolCount(in)
		if !ok || got != want {
			t.Errorf("parseZpoolCount(%q) = %d, %v; want %d", in, got, ok, want)
		}
	}
	if _, ok := parseZpoolCount("was"); ok {
		t.Error("word accepted as a count")
	}
}

func TestZfsList(t *testing.T) {
	in := "tank\tfilesystem\t/tank\t-\nrpool/data/vm-101-disk-0\tvolume\t-\t34359738368\n\nbad line\n"
	got := ParseZfsList([]byte(in))
	want := []ZDataset{
		{Name: "tank", Type: "filesystem", Mountpoint: "/tank"},
		{Name: "rpool/data/vm-101-disk-0", Type: "volume", VolSize: 34359738368},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v, want %+v", got, want)
	}
}

func TestZpoolSizes(t *testing.T) {
	got := ParseZpoolSizes([]byte("tank\t8001563222016\nrpool\t1000204886016\nbroken\tx\n"))
	want := map[string]int64{"tank": 8001563222016, "rpool": 1000204886016}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}
