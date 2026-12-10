package collector

import "testing"

// A trimmed /proc/self/mountinfo sample: real root + a data mount, plus pseudo fs to filter.
const mountinfoFixture = `22 28 0:21 / /proc rw,nosuid shared:14 - proc proc rw
23 28 0:22 / /sys rw,nosuid shared:15 - sysfs sysfs rw
24 28 0:5 / /dev rw,nosuid shared:2 - devtmpfs devtmpfs rw,size=1234k
28 1 254:0 / / rw,relatime shared:1 - ext4 /dev/mapper/vg-root rw
40 28 254:1 / /mnt/storage ro,relatime shared:29 - xfs /dev/mapper/vg-storage ro
55 28 0:44 / /run/snapd/ns rw shared:99 - tmpfs tmpfs rw
77 28 7:0 / /snap/core/1 ro,nodev - squashfs /dev/loop0 ro
`

func TestParseMountinfoFiltersPseudo(t *testing.T) {
	mounts := parseMountinfo(mountinfoFixture)
	byTarget := map[string]Mount{}
	for _, m := range mounts {
		byTarget[m.Target] = m
	}
	if _, ok := byTarget["/proc"]; ok {
		t.Error("/proc should be filtered")
	}
	if _, ok := byTarget["/run/snapd/ns"]; ok {
		t.Error("tmpfs should be filtered")
	}
	if _, ok := byTarget["/snap/core/1"]; ok {
		t.Error("squashfs should be filtered")
	}
	root, ok := byTarget["/"]
	if !ok || root.FSType != "ext4" || root.ReadOnly {
		t.Fatalf("root: %+v ok=%v", root, ok)
	}
	st, ok := byTarget["/mnt/storage"]
	if !ok || st.FSType != "xfs" || !st.ReadOnly {
		t.Fatalf("storage: %+v ok=%v", st, ok)
	}
}

func TestParseMountinfoDedupKeepsLast(t *testing.T) {
	in := "100 1 8:1 / /data rw,relatime shared:1 - ext4 /dev/sdb1 rw\n" +
		"101 1 8:2 / /data ro,relatime shared:2 - xfs /dev/sdc1 ro\n"
	mounts := parseMountinfo(in)
	n := 0
	var got Mount
	for _, m := range mounts {
		if m.Target == "/data" {
			n++
			got = m
		}
	}
	if n != 1 {
		t.Fatalf("expected 1 /data entry, got %d", n)
	}
	if got.FSType != "xfs" || !got.ReadOnly {
		t.Fatalf("expected last-seen xfs ro, got %+v", got)
	}
}

func TestParseMountinfoUnescapesTarget(t *testing.T) {
	in := "100 1 8:1 / /mnt/my\\040drive rw - ext4 /dev/sdd1 rw\n"
	mounts := parseMountinfo(in)
	if len(mounts) != 1 || mounts[0].Target != "/mnt/my drive" {
		t.Fatalf("expected decoded '/mnt/my drive', got %+v", mounts)
	}
}

func TestFsUsagePercent(t *testing.T) {
	if got := fsUsagePercent(1000, 250, 250); got != 75 { // used=750, denom=used+avail=1000
		t.Fatalf("normal: %d", got)
	}
	if got := fsUsagePercent(1000, 2000, 0); got != 0 {
		t.Fatalf("free>total guard: %d", got)
	}
	if got := fsUsagePercent(0, 0, 0); got != 0 {
		t.Fatalf("zero: %d", got)
	}
}

func TestFsInodePercent(t *testing.T) {
	if got := fsInodePercent(1000, 250); got != 75 {
		t.Fatalf("normal: %d", got)
	}
	if got := fsInodePercent(1000, 2000); got != 0 {
		t.Fatalf("ffree>files underflow guard: %d", got)
	}
	if got := fsInodePercent(0, 0); got != 0 {
		t.Fatalf("zero files: %d", got)
	}
}

func TestParseMountinfoAllFields(t *testing.T) {
	in := "28 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw\n" +
		"60 28 8:17 /data /srv/data rw,relatime shared:5 - ext4 /dev/sdb1 rw\n" +
		"61 28 0:52 / /tank/media rw,xattr shared:7 - zfs tank/media rw\n" +
		"62 28 0:61 / /mnt/backup rw,relatime shared:9 - nfs4 host2:/srv/backup rw\n" +
		"22 28 0:21 / /proc rw,nosuid shared:14 - proc proc rw\n"
	got := ParseMountinfoAll(in)
	if len(got) != 4 {
		t.Fatalf("expected 4 entries, got %d: %+v", len(got), got)
	}
	by := map[string]MountEntry{}
	for _, e := range got {
		by[e.Target] = e
	}
	if e := by["/"]; e.MajMin != "8:1" || e.Root != "/" || e.Source != "/dev/sda1" {
		t.Errorf("root: %+v", e)
	}
	if e := by["/srv/data"]; e.MajMin != "8:17" || e.Root != "/data" {
		t.Errorf("bind: %+v", e)
	}
	if e := by["/tank/media"]; e.Source != "tank/media" || e.FSType != "zfs" || e.MajMin != "0:52" {
		t.Errorf("zfs: %+v", e)
	}
	if e := by["/mnt/backup"]; e.Source != "host2:/srv/backup" || e.FSType != "nfs4" || e.MajMin != "0:61" {
		t.Errorf("nfs: %+v", e)
	}
	if _, ok := by["/proc"]; ok {
		t.Error("proc should be absent")
	}
}

func TestParseMountinfoAllUnescapesRootAndLastWins(t *testing.T) {
	in := "100 1 8:1 /my\\040dir /data rw - ext4 /dev/sdb1 rw\n" +
		"101 1 8:2 /second /data ro - xfs /dev/sdc1 ro\n"
	got := ParseMountinfoAll(in)
	if len(got) != 1 || got[0].MajMin != "8:2" || got[0].Root != "/second" {
		t.Fatalf("last mount should win: %+v", got)
	}
	got = ParseMountinfoAll("100 1 8:1 /my\\040dir /data rw - ext4 /dev/sdb1 rw\n")
	if len(got) != 1 || got[0].Root != "/my dir" {
		t.Fatalf("root unescape: %+v", got)
	}
}

func TestIsPseudoFS(t *testing.T) {
	if !IsPseudoFS("proc") || !IsPseudoFS("tmpfs") || IsPseudoFS("ext4") || IsPseudoFS("zfs") {
		t.Error("unexpected IsPseudoFS result")
	}
}

func TestParseMountinfoUnchanged(t *testing.T) {
	got := parseMountinfo(mountinfoFixture)
	want := []Mount{
		{Source: "/dev/mapper/vg-root", Target: "/", FSType: "ext4", ReadOnly: false},
		{Source: "/dev/mapper/vg-storage", Target: "/mnt/storage", FSType: "xfs", ReadOnly: true},
	}
	if len(got) != len(want) {
		t.Fatalf("got %+v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("entry %d: got %+v want %+v", i, got[i], want[i])
		}
	}
}

const pseudoMountFixture = `30 1 0:50 / /etc/pve rw,relatime - fuse /dev/fuse rw,user_id=0
31 1 0:51 / /proc/fs/nfsd rw,relatime - nfsd nfsd rw
32 1 0:52 / /var/lib/lxcfs rw,nosuid - fuse.lxcfs lxcfs rw
33 1 0:53 / /mnt/sshfs rw - fuse host1:/export rw
34 1 0:54 / /mnt/smbfuse rw - fuse //nas/share rw
35 1 0:55 / /mnt/nfs rw - nfs host1:/export rw
36 1 0:56 / /mnt/nfs4 rw - nfs4 nas:/data rw
37 1 0:57 / /mnt/v6 rw - fuse [fd00::1]:/export rw
`

func TestParseMountinfoSkipsPseudoMounts(t *testing.T) {
	got := map[string]bool{}
	for _, e := range ParseMountinfoAll(pseudoMountFixture) {
		got[e.Target] = true
	}
	for _, skipped := range []string{"/etc/pve", "/proc/fs/nfsd", "/var/lib/lxcfs"} {
		if got[skipped] {
			t.Errorf("%s should be skipped", skipped)
		}
	}
	for _, kept := range []string{"/mnt/sshfs", "/mnt/smbfuse", "/mnt/nfs", "/mnt/nfs4", "/mnt/v6"} {
		if !got[kept] {
			t.Errorf("%s should be kept", kept)
		}
	}
}

func TestIsPseudoMount(t *testing.T) {
	cases := []struct {
		fstype, source string
		want           bool
	}{
		{"fuse", "/dev/fuse", true},
		{"fuse", "host1:/export", false},
		{"fuse", "[fd00::1]:/export", false},
		{"fuse", `\\nas\share`, false},
		{"fuse", "//nas/share", false},
		{"fuse", ":/export", true},
		{"fuse", "user@host1:/export", false},
		{"fuse", "host1:", false},
		{"fuse", "/a:b", true},
		{"fuse", "fusefs", true},
		{"nfsd", "nfsd", true},
		{"fuse.lxcfs", "lxcfs", true},
		{"nfs", "host1:/export", false},
		{"nfs4", "nas:/data", false},
		{"ext4", "/dev/sda1", false},
		{"tmpfs", "tmpfs", true},
	}
	for _, c := range cases {
		if got := isPseudoMount(c.fstype, c.source); got != c.want {
			t.Errorf("isPseudoMount(%q, %q) = %v, want %v", c.fstype, c.source, got, c.want)
		}
	}
	if IsPseudoFS("nfs") || IsPseudoFS("nfs4") || !IsPseudoFS("nfsd") {
		t.Error("nfsd must be pseudo, nfs and nfs4 must not")
	}
}
