package panopticon

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"strings"
	"testing"
	"time"
)

type fakeSources struct {
	lsblk, mdstat, mountinfo, status, sizes, zfsList       []byte
	lsblkErr, statusErr, zfsErr, mdErr, mountErr, sizesErr error
	zfs                                                    bool
	resolve                                                map[string]string
}

func (f *fakeSources) Lsblk(context.Context) ([]byte, error)       { return f.lsblk, f.lsblkErr }
func (f *fakeSources) Mdstat() ([]byte, error)                     { return f.mdstat, f.mdErr }
func (f *fakeSources) Mountinfo() ([]byte, error)                  { return f.mountinfo, f.mountErr }
func (f *fakeSources) HasZFS() bool                                { return f.zfs }
func (f *fakeSources) ZpoolStatus(context.Context) ([]byte, error) { return f.status, f.statusErr }
func (f *fakeSources) ZpoolSizes(context.Context) ([]byte, error)  { return f.sizes, f.sizesErr }
func (f *fakeSources) ZfsList(context.Context) ([]byte, error)     { return f.zfsList, f.zfsErr }
func (f *fakeSources) Resolve(p string) string                     { return f.resolve[p] }

var storageNow = time.Date(2026, 12, 10, 8, 0, 0, 0, time.UTC)

func fixture(t *testing.T, parts ...string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(append([]string{"testdata"}, parts...)...))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func findDev(p StoragePayload, id string) *StorageDevice {
	for i := range p.Devices {
		if p.Devices[i].ID == id {
			return &p.Devices[i]
		}
	}
	return nil
}

func findMount(p StoragePayload, target string) *StorageMount {
	for i := range p.Mounts {
		if p.Mounts[i].Target == target {
			return &p.Mounts[i]
		}
	}
	return nil
}

func TestStoragePayloadExample(t *testing.T) {
	src := &fakeSources{
		lsblk: fixture(t, "lsblk", "stacked.json"),
		mdstat: []byte("Personalities : [raid1]\n" +
			"md0 : active raid1 sdb1[1] sda1[0]\n      1000063152128 blocks super 1.2 [2/2] [UU]\n\n" +
			"md1 : active raid1 sdb2[1] sda2[0]\n      500000000 blocks super 1.2 [2/2] [UU]\n\nunused devices: <none>\n"),
		mountinfo: []byte("20 1 9:0 / / rw,relatime - ext4 /dev/md0 rw\n" +
			"21 20 9:1 / /boot rw,relatime - ext4 /dev/md1 rw\n" +
			"22 20 0:50 / /mnt/backup rw,relatime - nfs4 host2:/srv/backup rw\n"),
	}
	p := CollectStorage(context.Background(), src, nil, storageNow)
	if !p.Complete || p.V != 1 || p.At != "2026-12-10T08:00:00Z" {
		t.Fatalf("payload = %+v", p)
	}
	md0 := findDev(p, "md0")
	if md0 == nil || md0.Type != "raid1" || !reflect.DeepEqual(md0.Parents, []string{"sda1", "sdb1"}) {
		t.Fatalf("md0 = %+v", md0)
	}
	if md0.MD == nil || md0.MD.Degraded || md0.MD.State != "active" || md0.MD.Level != "raid1" || len(md0.MD.Members) != 2 {
		t.Fatalf("md0.MD = %+v", md0.MD)
	}
	for _, m := range md0.MD.Members {
		if m.Role != "active" {
			t.Fatalf("member = %+v", m)
		}
	}
	if d := findDev(p, "sda"); d == nil || d.Component != "disk-ser0001" {
		t.Fatalf("sda = %+v", d)
	}
	if d := findDev(p, "dm-0"); d == nil || d.Name != "vg0-root" {
		t.Fatalf("dm-0 = %+v", d)
	}
	if m := findMount(p, "/"); m == nil || m.Device != "md0" || m.Root != "" {
		t.Fatalf("/ = %+v", m)
	}
	if m := findMount(p, "/mnt/backup"); m == nil || m.Device != "" || m.Source != "host2:/srv/backup" || m.FSType != "nfs4" {
		t.Fatalf("nfs = %+v", m)
	}
	if p.ZFSDevices != nil {
		t.Fatalf("zfs_devices = %+v", p.ZFSDevices)
	}
	b, _ := json.Marshal(p)
	if strings.Contains(string(b), "zfs_devices") {
		t.Fatalf("json has zfs_devices: %s", b)
	}
	for _, d := range p.Devices {
		if d.Type == "loop" || d.Type == "rom" || strings.HasPrefix(d.ID, "loop") || d.ID == "sr0" {
			t.Fatalf("virtual device kept: %+v", d)
		}
	}
}

func TestStorageMdLevelWithReadOnlyFlag(t *testing.T) {
	src := &fakeSources{
		lsblk:  fixture(t, "lsblk", "stacked.json"),
		mdstat: []byte("md0 : active (auto-read-only) raid1 sdb1[1] sda1[0]\n      1000063152128 blocks super 1.2 [2/1] [U_]\n"),
	}
	p := CollectStorage(context.Background(), src, nil, storageNow)
	md0 := findDev(p, "md0")
	if md0 == nil || md0.MD == nil || md0.MD.Level != "raid1" || !md0.MD.Degraded {
		t.Fatalf("md0 = %+v", md0)
	}
}

func TestStorageComponentFromSmart(t *testing.T) {
	src := &fakeSources{lsblk: fixture(t, "lsblk", "stacked.json")}
	p := CollectStorage(context.Background(), src, map[string]string{"sda": "disk-custom"}, storageNow)
	if d := findDev(p, "sda"); d == nil || d.Component != "disk-custom" {
		t.Fatalf("sda = %+v", d)
	}
	if d := findDev(p, "sda1"); d == nil || d.Component != "" {
		t.Fatalf("sda1 = %+v", d)
	}
}

const zfsLsblk = `{"blockdevices":[
{"name":"sdc","kname":"sdc","maj:min":"8:32","type":"disk","size":1000204886016,"serial":"SER0003","children":[
 {"name":"sdc1","kname":"sdc1","pkname":"sdc","maj:min":"8:33","type":"part","size":1000203804160}]},
{"name":"sdd","kname":"sdd","maj:min":"8:48","type":"disk","size":1000204886016,"serial":"SER0004","children":[
 {"name":"sdd1","kname":"sdd1","pkname":"sdd","maj:min":"8:49","type":"part","size":1000203804160}]},
{"name":"zd0","kname":"zd0","maj:min":"230:0","type":"disk","size":34359738368,"children":[
 {"name":"zd0p1","kname":"zd0p1","pkname":"zd0","maj:min":"230:1","type":"part","size":34358689792}]}
]}`

func zfsSources(t *testing.T) *fakeSources {
	return &fakeSources{
		lsblk:  []byte(zfsLsblk),
		zfs:    true,
		status: fixture(t, "zpool", "status-2.1-degraded.txt"),
		sizes:  []byte("tank\t4000787030016\n"),
		zfsList: []byte("tank\tfilesystem\t/tank\t-\ntank/media\tfilesystem\t/tank/media\t-\n" +
			"rpool/data/vm-101-disk-0\tvolume\t-\t34359738368\n"),
		mountinfo: []byte("30 1 0:60 / /tank/media rw - zfs tank/media rw\n"),
		resolve: map[string]string{
			"/dev/disk/by-id/ata-EXAMPLE_SER0003-part1": "sdc1",
			"/dev/disk/by-id/ata-EXAMPLE_SER0004-part1": "sdd1",
			"/dev/zvol/rpool/data/vm-101-disk-0":        "zd0",
		},
	}
}

func TestStorageZFS(t *testing.T) {
	p := CollectStorage(context.Background(), zfsSources(t), nil, storageNow)
	if !p.Complete {
		t.Fatalf("payload = %+v", p)
	}
	pool := findDev(p, "zfs:tank")
	if pool == nil || pool.Type != "zpool" || pool.ZFS == nil || pool.ZFS.State != "DEGRADED" ||
		!reflect.DeepEqual(pool.Parents, []string{"zfs:tank/mirror-0"}) || pool.Size != 4000787030016 {
		t.Fatalf("pool = %+v", pool)
	}
	if v := findDev(p, "zfs:tank/mirror-0"); v == nil || v.Type != "vdev" || v.Vdev != "mirror" ||
		!reflect.DeepEqual(v.Parents, []string{"sdc1", "sdd1"}) {
		t.Fatalf("vdev = %+v", v)
	}
	if d := findDev(p, "zfs:tank/media"); d == nil || d.Type != "dataset" || d.Mountpoint != "/tank/media" ||
		!reflect.DeepEqual(d.Parents, []string{"zfs:tank"}) {
		t.Fatalf("dataset = %+v", d)
	}
	zv := findDev(p, "zfs:rpool/data/vm-101-disk-0")
	if zv == nil || zv.Type != "zvol" || zv.KName != "zd0" || zv.Size != 34359738368 {
		t.Fatalf("zvol = %+v", zv)
	}
	if findDev(p, "zd0") != nil {
		t.Fatal("zd0 still present")
	}
	if d := findDev(p, "zd0p1"); d == nil || !reflect.DeepEqual(d.Parents, []string{"zfs:rpool/data/vm-101-disk-0"}) {
		t.Fatalf("zd0p1 = %+v", d)
	}
	if m := findMount(p, "/tank/media"); m == nil || m.Device != "zfs:tank/media" {
		t.Fatalf("mount = %+v", m)
	}
	var faulted, missing *StorageZFSDevice
	for i := range p.ZFSDevices {
		switch p.ZFSDevices[i].State {
		case "FAULTED":
			faulted = &p.ZFSDevices[i]
		case "UNAVAIL":
			missing = &p.ZFSDevices[i]
		}
	}
	if faulted == nil || faulted.ID != "sdd1" || faulted.Cksum != 12 || faulted.Vdev != "zfs:tank/mirror-0" {
		t.Fatalf("faulted = %+v", faulted)
	}
	if missing == nil || missing.ID != "" || missing.Path != "/dev/disk/by-id/ata-EXAMPLE_SER0005-part1" {
		t.Fatalf("missing = %+v", missing)
	}
	// every parent names a device of the payload
	for _, d := range p.Devices {
		for _, par := range d.Parents {
			if findDev(p, par) == nil {
				t.Fatalf("%s names missing parent %s", d.ID, par)
			}
		}
	}
}

func TestStorageZFSOnlyMountedDatasets(t *testing.T) {
	src := zfsSources(t)
	src.zfsList = []byte("tank\tfilesystem\t/tank\t-\ntank/media\tfilesystem\t/tank/media\t-\n" +
		"tank/archive\tfilesystem\tnone\t-\ntank/legacy\tfilesystem\tlegacy\t-\n" +
		"rpool/data/vm-101-disk-0\tvolume\t-\t34359738368\n")
	p := CollectStorage(context.Background(), src, nil, storageNow)
	if findDev(p, "zfs:tank/archive") != nil || findDev(p, "zfs:tank/legacy") != nil {
		t.Fatal("unmounted dataset listed")
	}
	if d := findDev(p, "zfs:tank/media"); d == nil || d.Type != "dataset" || d.Mountpoint != "/tank/media" {
		t.Fatalf("mounted dataset = %+v", d)
	}
	if d := findDev(p, "zfs:rpool/data/vm-101-disk-0"); d == nil || d.Type != "zvol" {
		t.Fatalf("zvol = %+v", d)
	}
}

func TestStorageZFSDatasetsKeptWhenMountinfoUnread(t *testing.T) {
	src := zfsSources(t)
	src.zfsList = []byte("tank\tfilesystem\t/tank\t-\ntank/media\tfilesystem\t/tank/media\t-\n" +
		"tank/archive\tfilesystem\tnone\t-\n")
	src.mountinfo, src.mountErr = nil, errors.New("boom")
	p := CollectStorage(context.Background(), src, nil, storageNow)
	if findDev(p, "zfs:tank/media") == nil || findDev(p, "zfs:tank/archive") == nil {
		t.Fatalf("datasets = %+v", p.Devices)
	}
}

func TestStorageZFSRoles(t *testing.T) {
	src := zfsSources(t)
	src.status = fixture(t, "zpool", "status-2.2-roles.txt")
	src.resolve = map[string]string{}
	p := CollectStorage(context.Background(), src, nil, storageNow)
	roles := map[string]string{}
	for _, z := range p.ZFSDevices {
		roles[z.Path] = z.Role
	}
	for path, want := range map[string]string{
		"/dev/disk/by-id/ata-EXAMPLE_SER0006-part3":  "",
		"/dev/disk/by-id/nvme-EXAMPLE_SER0009-part1": "special",
		"/dev/disk/by-id/nvme-EXAMPLE_SER0011-part2": "log",
		"/dev/disk/by-id/nvme-EXAMPLE_SER0013-part3": "cache",
		"/dev/disk/by-id/ata-EXAMPLE_SER0014-part1":  "spare",
	} {
		if got, ok := roles[path]; !ok || got != want {
			t.Fatalf("role of %s = %q (present %v), want %q", path, got, ok, want)
		}
	}
}

func TestStorageMountByName(t *testing.T) {
	src := &fakeSources{
		lsblk: fixture(t, "lsblk", "stacked.json"),
		mountinfo: []byte("20 1 0:33 / /data rw - btrfs /dev/sda2 rw\n" +
			"21 1 0:34 / /var rw - ext4 /dev/mapper/vg0-root rw\n" +
			"22 1 0:35 /sub /srv ro - ext4 /dev/sdc1 rw\n"),
	}
	p := CollectStorage(context.Background(), src, nil, storageNow)
	if m := findMount(p, "/data"); m == nil || m.Device != "sda2" || m.Source != "" {
		t.Fatalf("/data = %+v", m)
	}
	if m := findMount(p, "/var"); m == nil || m.Device != "dm-0" {
		t.Fatalf("/var = %+v", m)
	}
	if m := findMount(p, "/srv"); m == nil || m.Device != "sdc1" || m.Root != "/sub" || !m.RO {
		t.Fatalf("/srv = %+v", m)
	}
}

func TestStorageMountedLoopIsKept(t *testing.T) {
	src := &fakeSources{
		lsblk:     fixture(t, "lsblk", "stacked.json"),
		mountinfo: []byte("20 1 7:0 / /mnt/img rw - ext4 /dev/loop0 rw\n"),
	}
	p := CollectStorage(context.Background(), src, nil, storageNow)
	if m := findMount(p, "/mnt/img"); m == nil || m.Device != "loop0" || findDev(p, "loop0") == nil {
		t.Fatalf("mount = %+v", m)
	}
}

func TestStorageLsblkFails(t *testing.T) {
	src := &fakeSources{lsblkErr: errors.New("boom"), mountinfo: []byte("20 1 9:0 / / rw - ext4 /dev/md0 rw\n")}
	p := CollectStorage(context.Background(), src, nil, storageNow)
	if p.Complete || p.Error != "lsblk failed" {
		t.Fatalf("payload = %+v", p)
	}
	b, _ := json.Marshal(p)
	for _, k := range []string{`"devices"`, `"zfs_devices"`, `"mounts"`} {
		if strings.Contains(string(b), k) {
			t.Fatalf("json has %s: %s", k, b)
		}
	}
}

func TestStorageZpoolFails(t *testing.T) {
	src := zfsSources(t)
	src.statusErr = errors.New("boom")
	p := CollectStorage(context.Background(), src, nil, storageNow)
	if p.Complete || p.Error != "zpool status failed" || !reflect.DeepEqual(p.Missing, []string{"zfs"}) {
		t.Fatalf("payload = %+v", p)
	}
	if findDev(p, "sdc1") == nil || len(p.Mounts) != 1 || p.ZFSDevices != nil {
		t.Fatalf("payload = %+v", p)
	}
	for _, d := range p.Devices {
		if strings.HasPrefix(d.ID, "zfs:") {
			t.Fatalf("zfs device %s present", d.ID)
		}
	}
	if m := findMount(p, "/tank/media"); m == nil || m.Device != "" || m.Source != "tank/media" {
		t.Fatalf("mount = %+v", m)
	}
}

func TestStorageZfsListFails(t *testing.T) {
	src := zfsSources(t)
	src.zfsErr = errors.New("boom")
	p := CollectStorage(context.Background(), src, nil, storageNow)
	if p.Complete || p.Error != "zfs list failed" || !reflect.DeepEqual(p.Missing, []string{"zfs"}) {
		t.Fatalf("payload = %+v", p)
	}
}

func zvolList(n int, nameLen int) []byte {
	var sb strings.Builder
	for i := 0; i < n; i++ {
		name := fmt.Sprintf("tank/%s%04d", strings.Repeat("v", nameLen), i)
		fmt.Fprintf(&sb, "%s\tvolume\t-\t1073741824\n", name)
	}
	return []byte(sb.String())
}

func TestStorageLimits(t *testing.T) {
	base := zfsSources(t)
	base.zfsList = nil
	base.mountinfo = nil
	basePayload := CollectStorage(context.Background(), base, nil, storageNow)
	baseDevices := len(basePayload.Devices)

	src := zfsSources(t)
	src.zfsList = zvolList(1200, 4)
	src.mountinfo = nil
	p := CollectStorage(context.Background(), src, nil, storageNow)
	b, _ := json.Marshal(p)
	if len(p.Devices) > MaxStorageDevices || len(b) > MaxStorageBytes || p.Complete {
		t.Fatalf("devices %d bytes %d complete %v", len(p.Devices), len(b), p.Complete)
	}
	if want := baseDevices + 1200 - len(p.Devices); p.Omitted != want || want != baseDevices+1200-1000 {
		t.Fatalf("omitted = %d, want %d", p.Omitted, want)
	}
	for _, id := range []string{"sdc", "sdc1", "sdd", "sdd1", "zfs:tank"} {
		if findDev(p, id) == nil {
			t.Fatalf("%s cut", id)
		}
	}
	for _, d := range p.Devices {
		for _, par := range d.Parents {
			if findDev(p, par) == nil {
				t.Fatalf("%s names missing parent %s", d.ID, par)
			}
		}
	}
}

func TestStorageLimitsBytes(t *testing.T) {
	src := zfsSources(t)
	src.zfsList = zvolList(900, 240)
	src.mountinfo = nil
	p := CollectStorage(context.Background(), src, nil, storageNow)
	b, _ := json.Marshal(p)
	if len(b) > MaxStorageBytes || p.Complete || p.Omitted == 0 {
		t.Fatalf("bytes %d complete %v omitted %d", len(b), p.Complete, p.Omitted)
	}
	if p.Omitted != 900-countType(p, "zvol") {
		t.Fatalf("omitted = %d, zvols kept %d", p.Omitted, countType(p, "zvol"))
	}
	if findDev(p, "sdc1") == nil || findDev(p, "zfs:tank") == nil {
		t.Fatal("non-zvol device cut")
	}
}

func countType(p StoragePayload, typ string) int {
	n := 0
	for _, d := range p.Devices {
		if d.Type == typ {
			n++
		}
	}
	return n
}

func TestStorageLimitsCutDatasetsAndKeepMountIDs(t *testing.T) {
	src := zfsSources(t)
	var sb strings.Builder
	for i := 0; i < 1100; i++ {
		fmt.Fprintf(&sb, "tank/d%04d\tfilesystem\t/tank/d%04d\t-\n", i, i)
	}
	src.zfsList = []byte(sb.String())
	var mi strings.Builder
	mi.WriteString("30 1 0:60 / /tank/d1099 rw - zfs tank/d1099 rw\n") // first, so the mount limit keeps it
	for i := 0; i < 1099; i++ {
		fmt.Fprintf(&mi, "%d 1 0:60 / /tank/d%04d rw - zfs tank/d%04d rw\n", 30+i, i, i)
	}
	src.mountinfo = []byte(mi.String())
	p := CollectStorage(context.Background(), src, nil, storageNow)
	if len(p.Devices) > MaxStorageDevices || p.Complete || p.Omitted != (1100-countType(p, "dataset"))+(1100-MaxStorageMounts) {
		t.Fatalf("devices %d omitted %d datasets %d", len(p.Devices), p.Omitted, countType(p, "dataset"))
	}
	m := findMount(p, "/tank/d1099")
	if m == nil || m.Device != "" || m.Source != "zfs:tank/d1099" {
		t.Fatalf("mount = %+v", m)
	}
}

func TestStorageFixturesGeneric(t *testing.T) {
	ser := regexp.MustCompile(`(?i:serial)"?\s*[:=]\s*"?([A-Za-z0-9_-]+)|SER[0-9A-Za-z]+`)
	byID := regexp.MustCompile(`/dev/disk/by-id/\S+`)
	genericByID := regexp.MustCompile(`^/dev/disk/by-id/[a-z0-9]+-EXAMPLE_SER\d{4}(-part\d+)?$`)
	ok := regexp.MustCompile(`^SER\d{4}$`)
	files, _ := filepath.Glob(filepath.Join("testdata", "lsblk", "*"))
	more, _ := filepath.Glob(filepath.Join("testdata", "zpool", "*"))
	files = append(files, more...)
	if len(files) == 0 {
		t.Fatal("no fixtures")
	}
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		for _, id := range byID.FindAllString(string(b), -1) {
			if !genericByID.MatchString(id) {
				t.Errorf("%s: by-id path %q is not generic", f, id)
			}
		}
		for _, m := range ser.FindAllStringSubmatch(string(b), -1) {
			tok := m[0]
			if m[1] != "" {
				tok = m[1]
			}
			if tok == "null" {
				continue
			}
			if !ok.MatchString(tok) {
				t.Errorf("%s: serial %q is not generic", f, tok)
			}
		}
	}
}

func TestStorageMdstatFails(t *testing.T) {
	src := &fakeSources{lsblk: fixture(t, "lsblk", "stacked.json"), mdErr: errors.New("boom"),
		mountinfo: []byte("20 1 9:0 / / rw - ext4 /dev/md0 rw\n")}
	p := CollectStorage(context.Background(), src, nil, storageNow)
	if p.Complete || p.Error != "mdstat failed" || !reflect.DeepEqual(p.Missing, []string{"md"}) {
		t.Fatalf("payload = %+v", p)
	}
	if md0 := findDev(p, "md0"); md0 == nil || md0.MD != nil || len(p.Mounts) != 1 {
		t.Fatalf("payload = %+v", p)
	}
}

func TestStorageMountinfoFails(t *testing.T) {
	src := &fakeSources{lsblk: fixture(t, "lsblk", "stacked.json"), mountErr: errors.New("boom")}
	p := CollectStorage(context.Background(), src, nil, storageNow)
	if p.Complete || p.Error != "mountinfo failed" || !reflect.DeepEqual(p.Missing, []string{"mounts"}) || p.Mounts != nil || p.Devices == nil {
		t.Fatalf("payload = %+v", p)
	}
}

func TestStorageZpoolSizesFails(t *testing.T) {
	src := zfsSources(t)
	src.sizesErr = errors.New("boom")
	p := CollectStorage(context.Background(), src, nil, storageNow)
	if p.Complete || p.Error != "zpool list failed" || !reflect.DeepEqual(p.Missing, []string{"zfs"}) || findDev(p, "zfs:tank") != nil {
		t.Fatalf("payload = %+v", p)
	}
}

func TestStorageUnmatchedZdHasNoComponent(t *testing.T) {
	src := zfsSources(t)
	src.zfsList = nil // no zvol match: zd0 stays as an lsblk disk
	p := CollectStorage(context.Background(), src, nil, storageNow)
	if d := findDev(p, "zd0"); d == nil || d.Component != "" {
		t.Fatalf("zd0 = %+v", d)
	}
	if d := findDev(p, "sdc"); d == nil || d.Component == "" {
		t.Fatalf("sdc = %+v", d)
	}
}

func TestStorageMountCountLimitKeepsDevices(t *testing.T) {
	src := &fakeSources{lsblk: fixture(t, "lsblk", "stacked.json")}
	var sb strings.Builder
	for i := 0; i < 600; i++ {
		fmt.Fprintf(&sb, "%d 1 8:1 / /mnt/m%04d rw - ext4 /dev/sda1 rw\n", 100+i, i)
	}
	src.mountinfo = []byte(sb.String())
	base := CollectStorage(context.Background(), &fakeSources{lsblk: src.lsblk}, nil, storageNow)
	p := CollectStorage(context.Background(), src, nil, storageNow)
	if len(p.Devices) != len(base.Devices) || len(p.Mounts) != MaxStorageMounts || p.Omitted != 100 || p.Complete {
		t.Fatalf("devices %d/%d mounts %d omitted %d complete %v", len(p.Devices), len(base.Devices), len(p.Mounts), p.Omitted, p.Complete)
	}
}

func TestStorageNestedVdevIDsAreUnique(t *testing.T) {
	status := "  pool: tank\n state: DEGRADED\nconfig:\n\n" +
		"\tNAME                                           STATE     READ WRITE CKSUM\n" +
		"\ttank                                           DEGRADED     0     0     0\n" +
		"\t  mirror-0                                     DEGRADED     0     0     0\n" +
		"\t    replacing-1                                DEGRADED     0     0     0\n" +
		"\t      /dev/disk/by-id/ata-EXAMPLE_SER0003-part1  ONLINE       0     0     0\n" +
		"\t      /dev/disk/by-id/ata-EXAMPLE_SER0004-part1  ONLINE       0     0     0\n" +
		"\t  mirror-1                                     DEGRADED     0     0     0\n" +
		"\t    replacing-1                                DEGRADED     0     0     0\n" +
		"\t      /dev/disk/by-id/ata-EXAMPLE_SER0005-part1  ONLINE       0     0     0\n" +
		"\t      /dev/disk/by-id/ata-EXAMPLE_SER0006-part1  ONLINE       0     0     0\n\nerrors: No known data errors\n"
	src := zfsSources(t)
	src.status = []byte(status)
	src.zfsList = nil
	src.resolve = map[string]string{
		"/dev/disk/by-id/ata-EXAMPLE_SER0003-part1": "sdc1",
		"/dev/disk/by-id/ata-EXAMPLE_SER0004-part1": "sdd1",
	}
	p := CollectStorage(context.Background(), src, nil, storageNow)
	seen := map[string]bool{}
	for _, d := range p.Devices {
		if seen[d.ID] {
			t.Fatalf("duplicate id %s", d.ID)
		}
		seen[d.ID] = true
	}
	r0, r1 := findDev(p, "zfs:tank/mirror-0/replacing-1"), findDev(p, "zfs:tank/mirror-1/replacing-1")
	if r0 == nil || r1 == nil || !reflect.DeepEqual(r0.Parents, []string{"sdc1", "sdd1"}) || r1.Parents != nil {
		t.Fatalf("r0 = %+v r1 = %+v", r0, r1)
	}
	if m := findDev(p, "zfs:tank/mirror-0"); m == nil || !reflect.DeepEqual(m.Parents, []string{"zfs:tank/mirror-0/replacing-1"}) {
		t.Fatalf("mirror-0 = %+v", m)
	}
	var vdevs []string
	for _, z := range p.ZFSDevices {
		vdevs = append(vdevs, z.Vdev)
	}
	want := []string{"zfs:tank/mirror-0/replacing-1", "zfs:tank/mirror-0/replacing-1", "zfs:tank/mirror-1/replacing-1", "zfs:tank/mirror-1/replacing-1"}
	if !reflect.DeepEqual(vdevs, want) {
		t.Fatalf("vdevs = %v", vdevs)
	}
}

func TestStorageZFSDevicesPresentWhenNoPools(t *testing.T) {
	src := zfsSources(t)
	src.status, src.sizes, src.zfsList, src.mountinfo = nil, nil, nil, nil
	p := CollectStorage(context.Background(), src, nil, storageNow)
	b, _ := json.Marshal(p)
	if !p.Complete || !strings.Contains(string(b), `"zfs_devices":[]`) {
		t.Fatalf("json = %s", b)
	}
}

func TestStorageZFSDeviceIDOnlyForListedDevices(t *testing.T) {
	src := zfsSources(t)
	src.resolve["/dev/disk/by-id/ata-EXAMPLE_SER0004-part1"] = "loop7" // dropped virtual device
	p := CollectStorage(context.Background(), src, nil, storageNow)
	for _, z := range p.ZFSDevices {
		if z.State == "FAULTED" && z.ID != "" {
			t.Fatalf("id = %q", z.ID)
		}
	}
}

func TestStorageDuplicateIDsAreSkipped(t *testing.T) {
	src := zfsSources(t)
	long := strings.Repeat("a", 300)
	src.zfsList = []byte("tank/mirror-0\tfilesystem\t/x\t-\ntank/" + long + "1\tfilesystem\t-\t-\ntank/" + long + "2\tfilesystem\t-\t-\n")
	src.mountinfo, src.mountErr = nil, errors.New("boom") // mountinfo unread: every dataset is kept
	p := CollectStorage(context.Background(), src, nil, storageNow)
	seen := map[string]bool{}
	for _, d := range p.Devices {
		if seen[d.ID] {
			t.Fatalf("duplicate id %q", d.ID)
		}
		seen[d.ID] = true
	}
	if d := findDev(p, "zfs:tank/mirror-0"); d == nil || d.Type != "vdev" {
		t.Fatalf("vdev = %+v", d)
	}
	if p.Omitted != 2 || p.Complete {
		t.Fatalf("omitted %d complete %v", p.Omitted, p.Complete)
	}
}

func TestStorageExtremeCutsLeaveNoDanglingNames(t *testing.T) {
	// a pool with many leaves with long paths and a long-pathed status
	var st strings.Builder
	st.WriteString("  pool: tank\n state: ONLINE\nconfig:\n\n\tNAME  STATE  READ WRITE CKSUM\n\ttank  ONLINE  0 0 0\n\t  mirror-0  ONLINE  0 0 0\n")
	for i := 0; i < 4000; i++ {
		fmt.Fprintf(&st, "\t    /dev/disk/by-id/ata-EXAMPLE_SER%04d-part1%s  ONLINE  0 0 0\n", i%10000, strings.Repeat("x", 100))
	}
	st.WriteString("\nerrors: No known data errors\n")
	src := zfsSources(t)
	src.status = []byte(st.String())
	src.zfsList = nil
	p := CollectStorage(context.Background(), src, nil, storageNow)
	b, _ := json.Marshal(p)
	if len(b) > MaxStorageBytes || p.Complete || p.Omitted == 0 {
		t.Fatalf("bytes %d complete %v omitted %d", len(b), p.Complete, p.Omitted)
	}
	ids := map[string]bool{}
	for _, d := range p.Devices {
		ids[d.ID] = true
		for _, par := range d.Parents {
			if !ids[par] && findDev(p, par) == nil {
				t.Fatalf("%s names missing parent %s", d.ID, par)
			}
		}
		if d.MD != nil {
			for _, m := range d.MD.Members {
				if findDev(p, m.ID) == nil {
					t.Fatalf("member %s missing", m.ID)
				}
			}
		}
	}
	for _, z := range p.ZFSDevices {
		if findDev(p, z.Vdev) == nil || (z.ID != "" && findDev(p, z.ID) == nil) {
			t.Fatalf("zfs device names a missing id: %+v", z)
		}
	}
}

func TestStorageCutDeviceCleansReferences(t *testing.T) {
	p := StoragePayload{V: 1, Complete: true}
	p.Devices = append(p.Devices, StorageDevice{ID: "md1", Type: "raid1",
		MD: &StorageMD{State: "active", Members: []StorageMDMember{{ID: "sda1"}, {ID: "sdb1"}}}})
	for i := 0; i < MaxStorageDevices-2; i++ {
		p.Devices = append(p.Devices, StorageDevice{ID: fmt.Sprintf("z%04d", i), Type: "part"})
	}
	// 1002 devices: the last two, the vdev and sda1, are cut
	p.Devices = append(p.Devices, StorageDevice{ID: "sdb1", Type: "part"},
		StorageDevice{ID: "sda1", Type: "part"}, StorageDevice{ID: "zfs:tank/mirror-0", Type: "vdev"})
	p.ZFSDevices = []StorageZFSDevice{
		{Vdev: "zfs:tank/mirror-0", ID: "sda1"},
		{Vdev: "z0000", ID: "sda1"},
	}
	p.Mounts = []StorageMount{{Target: "/", Device: "sda1"}}
	out := applyStorageLimits(p)
	if len(out.Devices) != MaxStorageDevices || out.Complete {
		t.Fatalf("devices %d complete %v", len(out.Devices), out.Complete)
	}
	if findDev(out, "zfs:tank/mirror-0") != nil || findDev(out, "sda1") != nil {
		t.Fatalf("expected cuts did not happen")
	}
	md := findDev(out, "md1")
	if md == nil || len(md.MD.Members) != 1 || md.MD.Members[0].ID != "sdb1" {
		t.Fatalf("md1 = %+v", md)
	}
	for _, m := range md.MD.Members {
		if findDev(out, m.ID) == nil {
			t.Fatalf("member %s names a cut device", m.ID)
		}
	}
	if len(out.ZFSDevices) != 1 || out.ZFSDevices[0].ID != "" || out.ZFSDevices[0].Vdev != "z0000" {
		t.Fatalf("zfs_devices = %+v", out.ZFSDevices)
	}
	if m := out.Mounts[0]; m.Device != "" || m.Source != "sda1" {
		t.Fatalf("mount = %+v", m)
	}
	if out.Omitted != 3 { // two devices and the zfs_devices entry of the cut vdev
		t.Fatalf("omitted = %d, want 3", out.Omitted)
	}
}

func TestStorageSkipsPseudoMounts(t *testing.T) {
	src := &fakeSources{
		lsblk: fixture(t, "lsblk", "stacked.json"),
		mountinfo: []byte("20 1 0:33 / /data rw - btrfs /dev/sda2 rw\n" +
			"30 1 0:50 / /etc/pve rw - fuse /dev/fuse rw\n" +
			"31 1 0:51 / /proc/fs/nfsd rw - nfsd nfsd rw\n" +
			"32 1 0:52 / /var/lib/lxcfs rw - fuse.lxcfs lxcfs rw\n" +
			"33 1 0:53 / /mnt/nas rw - nfs4 nas:/data rw\n" +
			"34 1 0:54 / /mnt/ssh rw - fuse host1:/export rw\n"),
	}
	p := CollectStorage(context.Background(), src, nil, storageNow)
	for _, path := range []string{"/etc/pve", "/proc/fs/nfsd", "/var/lib/lxcfs"} {
		if m := findMount(p, path); m != nil {
			t.Errorf("%s should not be in mounts: %+v", path, m)
		}
	}
	for _, path := range []string{"/data", "/mnt/nas", "/mnt/ssh"} {
		if findMount(p, path) == nil {
			t.Errorf("%s should be in mounts", path)
		}
	}
	if m := findMount(p, "/mnt/ssh"); m == nil || m.Source != "host1:/export" || m.Device != "" {
		t.Errorf("/mnt/ssh = %+v", m)
	}
	if m := findMount(p, "/mnt/nas"); m != nil && m.Source != "nas:/data" {
		t.Errorf("/mnt/nas source = %q", m.Source)
	}
}
