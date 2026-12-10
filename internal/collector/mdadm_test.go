package collector

import (
	"reflect"
	"testing"
)

// /proc/mdstat: a healthy md0 (raid1) and a degraded+resyncing md1 (raid5).
const mdstatFixture = `Personalities : [raid1] [raid6] [raid5] [raid4]
md0 : active raid1 sdb1[1] sda1[0]
      3906887168 blocks super 1.2 [2/2] [UU]

md1 : active raid5 sdd1[3] sdc1[1] sde1[2]
      7813772800 blocks super 1.2 level 5, 512k chunk, algorithm 2 [4/3] [UU_U]
      [==========>..........]  recovery = 52.3% (1234567/2345678) finish=100.0min speed=100000K/sec

unused devices: <none>
`

func TestParseMdstat(t *testing.T) {
	arrays := ParseMdstat(mdstatFixture)
	by := map[string]RaidArray{}
	for _, a := range arrays {
		by[a.Name] = a
	}
	md0, ok := by["md0"]
	if !ok || md0.Level != "raid1" || md0.Total != 2 || md0.Active != 2 || md0.Failed != 0 {
		t.Fatalf("md0: %+v ok=%v", md0, ok)
	}
	md1, ok := by["md1"]
	if !ok || md1.Total != 4 || md1.Active != 3 || md1.Failed != 1 {
		t.Fatalf("md1: %+v", md1)
	}
	if !md1.ResyncActive || md1.ResyncPct != 52 {
		t.Fatalf("md1 resync: active=%v pct=%d", md1.ResyncActive, md1.ResyncPct)
	}
}

func TestParseMdstatInactiveDegraded(t *testing.T) {
	in := "md2 : inactive sdf1[0](S)\n      976630488 blocks super 1.2\n\nunused devices: <none>\n"
	arrays := ParseMdstat(in)
	if len(arrays) != 1 || arrays[0].Name != "md2" {
		t.Fatalf("inactive array not parsed: %+v", arrays)
	}
	if arrays[0].State != "inactive" {
		t.Fatalf("state: %q", arrays[0].State)
	}
	ms := raidMetrics(arrays[0])
	found := false
	for _, m := range ms {
		if m.Key == "raid_degraded" {
			found = true
			if m.Value != true {
				t.Fatalf("inactive array must report raid_degraded=true")
			}
		}
	}
	if !found {
		t.Fatal("no raid_degraded metric emitted")
	}
}

func resyncValue(t *testing.T, a RaidArray) any {
	t.Helper()
	for _, m := range raidMetrics(a) {
		if m.Key == "raid_resync_progress" {
			return m.Value
		}
	}
	t.Fatalf("%s: no raid_resync_progress metric emitted", a.Name)
	return nil
}

// An idle array must publish 0, or Home Assistant keeps the last reading from
// a finished check forever.
func TestResyncProgressZeroWhenIdle(t *testing.T) {
	by := map[string]RaidArray{}
	for _, a := range ParseMdstat(mdstatFixture) {
		by[a.Name] = a
	}
	if v := resyncValue(t, by["md0"]); v != 0 {
		t.Fatalf("idle md0 resync progress = %v, want 0", v)
	}
	if v := resyncValue(t, by["md1"]); v != 52 {
		t.Fatalf("recovering md1 resync progress = %v, want 52", v)
	}
}

func TestParseMdstatMembers(t *testing.T) {
	in := "md0 : active raid1 sdb1[1] sda1[0]\n      1953382464 blocks super 1.2 [2/2] [UU]\n\nunused devices: <none>\n"
	arrays := ParseMdstat(in)
	if len(arrays) != 1 {
		t.Fatalf("arrays: %+v", arrays)
	}
	a := arrays[0]
	want := []RaidMember{{"sdb1", 1, "active"}, {"sda1", 0, "active"}}
	if !reflect.DeepEqual(a.Members, want) || a.Map != "UU" || a.Level != "raid1" {
		t.Fatalf("got %+v", a)
	}
}

func TestParseMdstatFaultyAndSpare(t *testing.T) {
	in := "md1 : active raid1 sdc2[2](S) sdb2[1](F) sda2[0]\n      1953382464 blocks super 1.2 [2/1] [U_]\n"
	arrays := ParseMdstat(in)
	if len(arrays) != 1 {
		t.Fatalf("arrays: %+v", arrays)
	}
	a := arrays[0]
	want := []RaidMember{{"sdc2", 2, "spare"}, {"sdb2", 1, "faulty"}, {"sda2", 0, "active"}}
	if !reflect.DeepEqual(a.Members, want) || a.Map != "U_" {
		t.Fatalf("got %+v", a)
	}
}

func TestParseMdstatInactiveHasNoLevel(t *testing.T) {
	in := "md127 : inactive sdd1[0](S)\n      976630488 blocks super 1.2\n"
	arrays := ParseMdstat(in)
	if len(arrays) != 1 {
		t.Fatalf("arrays: %+v", arrays)
	}
	a := arrays[0]
	want := []RaidMember{{"sdd1", 0, "spare"}}
	if a.Level != "" || a.State != "inactive" || !reflect.DeepEqual(a.Members, want) || a.Map != "" {
		t.Fatalf("got %+v", a)
	}
}

func TestParseMdstatSkipsParenthesisedFlagsInLevel(t *testing.T) {
	in := "md0 : active (auto-read-only) raid1 sda1[0] sdb1[1]\n      976630488 blocks super 1.2 [2/2] [UU]\n"
	arrays := ParseMdstat(in)
	if len(arrays) != 1 || arrays[0].Level != "raid1" || arrays[0].State != "active" {
		t.Fatalf("got %+v", arrays)
	}
}
