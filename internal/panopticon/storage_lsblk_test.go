package panopticon

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func readLsblkFixture(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "lsblk", name))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func lsblkByKName(t *testing.T, devs []BlockDevice) map[string]BlockDevice {
	t.Helper()
	m := map[string]BlockDevice{}
	for _, d := range devs {
		if _, dup := m[d.KName]; dup {
			t.Fatalf("kname %s appears twice", d.KName)
		}
		m[d.KName] = d
	}
	return m
}

func TestParseLsblkStringsAndTypedAgree(t *testing.T) {
	a, err := ParseLsblk(readLsblkFixture(t, "strings.json"))
	if err != nil {
		t.Fatal(err)
	}
	b, err := ParseLsblk(readLsblkFixture(t, "typed.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a, b) {
		t.Fatalf("strings and typed differ:\n%+v\n%+v", a, b)
	}
	sda := lsblkByKName(t, a)["sda"]
	if sda.Size != 2000398934016 || sda.Rota == nil || !*sda.Rota || sda.Serial != "SER0001" || sda.Tran != "sata" {
		t.Fatalf("sda = %+v", sda)
	}
	if sda.RO {
		t.Fatal("sda should not be read-only")
	}
	if md := lsblkByKName(t, a)["md0"]; md.Rota == nil || !*md.Rota {
		t.Fatalf("md0 rota = %v", md.Rota)
	}
}

func TestParseLsblkMultiParentOnce(t *testing.T) {
	devs, err := ParseLsblk(readLsblkFixture(t, "stacked.json"))
	if err != nil {
		t.Fatal(err)
	}
	m := lsblkByKName(t, devs)
	if got := m["md0"].Parents; !reflect.DeepEqual(got, []string{"sda1", "sdb1"}) {
		t.Fatalf("md0 parents = %v", got)
	}
	if got := m["md1"].Parents; !reflect.DeepEqual(got, []string{"sda2", "sdb2"}) {
		t.Fatalf("md1 parents = %v", got)
	}
	lv := m["dm-0"]
	if lv.Name != "vg0-root" || !reflect.DeepEqual(lv.Parents, []string{"md0"}) {
		t.Fatalf("dm-0 = %+v", lv)
	}
	if got := m["dm-1"].Parents; !reflect.DeepEqual(got, []string{"sdc1"}) {
		t.Fatalf("dm-1 parents = %v", got)
	}
	if m["sda"].Parents != nil || !reflect.DeepEqual(m["sda1"].Parents, []string{"sda"}) {
		t.Fatalf("sda parents %v, sda1 parents %v", m["sda"].Parents, m["sda1"].Parents)
	}
	if m["sda1"].UUID != m["sdb1"].UUID || m["sda1"].UUID == "" || m["sda1"].UUID == m["sda2"].UUID {
		t.Fatalf("member uuids: %q %q %q", m["sda1"].UUID, m["sdb1"].UUID, m["sda2"].UUID)
	}
	if r := m["sda1"].Rota; r == nil || !*r {
		t.Fatalf("sda1 rota = %v", r)
	}
	for _, k := range []string{"loop0", "sr0", "zd0"} {
		if _, ok := m[k]; !ok {
			t.Fatalf("%s missing", k)
		}
	}
	if m["md0"].MajMin != "9:0" || m["sr0"].Type != "rom" || !m["loop0"].RO {
		t.Fatalf("fields: %+v %+v %+v", m["md0"], m["sr0"], m["loop0"])
	}
	// first-seen order
	if devs[0].KName != "sda" || devs[1].KName != "sda1" || devs[2].KName != "md0" {
		t.Fatalf("order: %s %s %s", devs[0].KName, devs[1].KName, devs[2].KName)
	}
}

func TestParseLsblkPKNameFallback(t *testing.T) {
	devs, err := ParseLsblk([]byte(`{"blockdevices":[{"name":"sda1","kname":"sda1","pkname":"sda","type":"part"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	if len(devs) != 1 || !reflect.DeepEqual(devs[0].Parents, []string{"sda"}) {
		t.Fatalf("devs = %+v", devs)
	}
}

func TestParseLsblkBadJSON(t *testing.T) {
	if _, err := ParseLsblk([]byte("not json")); err == nil {
		t.Fatal("expected error")
	}
}

func TestParseLsblkNullRotaAndNumericRO(t *testing.T) {
	devs, err := ParseLsblk([]byte(`{"blockdevices":[{"name":"sr0","kname":"sr0","type":"rom","rota":null,"ro":1}]}`))
	if err != nil {
		t.Fatal(err)
	}
	if len(devs) != 1 || devs[0].Rota != nil || !devs[0].RO {
		t.Fatalf("devs = %+v", devs)
	}
}
