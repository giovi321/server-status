package panopticon

import (
	"context"
	"encoding/json"
	"path"
	"sort"
	"strings"
	"time"

	"github.com/giovi321/server-status/internal/collector"
	"github.com/giovi321/server-status/internal/ha"
)

// StorageTopic is the retained storage topology of a node.
func StorageTopic(base, node string) string { return base + "/" + node + "/panopticon/storage" }

const (
	MaxStorageDevices = 1000
	MaxStorageMounts  = 500
	MaxStorageBytes   = 256 << 10

	storageStringMax = 256
)

// StorageDevice is one node of the storage graph.
type StorageDevice struct {
	ID         string      `json:"id"`
	Name       string      `json:"name,omitempty"` // lsblk NAME when it differs from id
	Type       string      `json:"type"`
	Parents    []string    `json:"parents,omitempty"`
	Size       int64       `json:"size,omitempty"`
	FSType     string      `json:"fstype,omitempty"`
	UUID       string      `json:"uuid,omitempty"`
	Label      string      `json:"label,omitempty"`
	PartLabel  string      `json:"partlabel,omitempty"`
	Model      string      `json:"model,omitempty"`
	Serial     string      `json:"serial,omitempty"`
	WWN        string      `json:"wwn,omitempty"`
	Rota       *bool       `json:"rota,omitempty"`
	Tran       string      `json:"tran,omitempty"`
	RO         bool        `json:"ro,omitempty"`
	Component  string      `json:"component,omitempty"`  // disks only
	KName      string      `json:"kname,omitempty"`      // zvols: the zd device
	Vdev       string      `json:"vdev,omitempty"`       // vdevs: ZVdev.Kind
	Mountpoint string      `json:"mountpoint,omitempty"` // datasets
	MD         *StorageMD  `json:"md,omitempty"`
	ZFS        *StorageZFS `json:"zfs,omitempty"`
}

// StorageMD is the state of an md array.
type StorageMD struct {
	Level    string            `json:"level,omitempty"`
	State    string            `json:"state"`
	Degraded bool              `json:"degraded"`
	Members  []StorageMDMember `json:"members"`
}

// StorageMDMember is one member of an md array.
type StorageMDMember struct {
	ID   string `json:"id"`
	Slot int    `json:"slot"`
	Role string `json:"role"`
}

// StorageZFS is the state of a pool or vdev.
type StorageZFS struct {
	State string `json:"state"`
}

// StorageZFSDevice is one leaf device of a pool.
type StorageZFSDevice struct {
	Vdev  string `json:"vdev"`         // id of the enclosing vdev, or of the pool for a plain-disk vdev
	ID    string `json:"id,omitempty"` // kernel name when resolved
	Path  string `json:"path"`
	State string `json:"state"`
	Role  string `json:"role,omitempty"` // "spare", "cache", "log", "special", "dedup" outside data vdevs
	Read  int64  `json:"read"`
	Write int64  `json:"write"`
	Cksum int64  `json:"cksum"`
}

// StorageMount is one real mount.
type StorageMount struct {
	Target string `json:"target"`
	Device string `json:"device,omitempty"` // a device id of this payload
	Source string `json:"source,omitempty"` // set when no device matched (network, 9p, virtiofs)
	FSType string `json:"fstype"`
	Root   string `json:"root,omitempty"` // set when not "/"
	RO     bool   `json:"ro"`
}

// StoragePayload is the retained storage topology document.
type StoragePayload struct {
	V          int                `json:"v"`
	At         string             `json:"at"`
	Complete   bool               `json:"complete"`
	Error      string             `json:"error,omitempty"`
	Missing    []string           `json:"missing,omitempty"`
	Omitted    int                `json:"omitted,omitempty"`
	Devices    []StorageDevice    `json:"devices,omitzero"` // nil: not read; empty: read, none
	ZFSDevices []StorageZFSDevice `json:"zfs_devices,omitzero"`
	Mounts     []StorageMount     `json:"mounts,omitzero"`
}

// StorageSources is what the assembly reads.
type StorageSources interface {
	Lsblk(ctx context.Context) ([]byte, error)
	Mdstat() ([]byte, error) // missing file: nil, nil
	Mountinfo() ([]byte, error)
	HasZFS() bool
	ZpoolStatus(ctx context.Context) ([]byte, error)
	ZpoolSizes(ctx context.Context) ([]byte, error)
	ZfsList(ctx context.Context) ([]byte, error)
	Resolve(path string) string // /dev/disk/by-id/... to kernel name; "" when unknown
}

func cs(s string) string { return clip(s, storageStringMax) }

func virtualBlock(d BlockDevice) bool {
	switch d.Type {
	case "loop", "ram", "zram", "rom":
		return true
	}
	k := d.KName
	if strings.HasPrefix(k, "nbd") || strings.HasPrefix(k, "zram") {
		return true
	}
	return strings.HasPrefix(k, "ram") && len(k) > 3 && k[3] >= '0' && k[3] <= '9'
}

// CollectStorage assembles the storage payload. It never fails: a source that
// cannot be read leaves its list out and marks the payload incomplete.
func CollectStorage(ctx context.Context, src StorageSources, components map[string]string, now time.Time) StoragePayload {
	p := StoragePayload{V: 1, At: now.UTC().Format(time.RFC3339)}
	fail := func(msg string) {
		if p.Error == "" {
			p.Error = msg
		}
	}

	raw, err := src.Lsblk(ctx)
	var blocks []BlockDevice
	if err == nil {
		blocks, err = ParseLsblk(raw)
	}
	if err != nil {
		p.Error = "lsblk failed"
		return p
	}

	var arrays map[string]collector.RaidArray
	if md, err := src.Mdstat(); err != nil {
		fail("mdstat failed")
		p.Missing = append(p.Missing, "md")
	} else if len(md) > 0 {
		arrays = map[string]collector.RaidArray{}
		for _, a := range collector.ParseMdstat(string(md)) {
			arrays[a.Name] = a
		}
	}

	var mounts []collector.MountEntry
	mountsRead := false
	if mi, err := src.Mountinfo(); err != nil {
		fail("mountinfo failed")
		p.Missing = append(p.Missing, "mounts")
	} else {
		mounts = collector.ParseMountinfoAll(string(mi))
		mountsRead = true
	}

	var pools []ZPool
	var datasets []ZDataset
	var sizes map[string]int64
	zfsRead := false
	if src.HasZFS() {
		st, e1 := src.ZpoolStatus(ctx)
		sz, e2 := src.ZpoolSizes(ctx)
		zl, e3 := src.ZfsList(ctx)
		switch {
		case e1 != nil:
			fail("zpool status failed")
		case e2 != nil:
			fail("zpool list failed")
		case e3 != nil:
			fail("zfs list failed")
		}
		if e1 != nil || e2 != nil || e3 != nil {
			p.Missing = append(p.Missing, "zfs")
		} else {
			pools, datasets, sizes = ParseZpoolStatus(st), ParseZfsList(zl), ParseZpoolSizes(sz)
			zfsRead = true
		}
	}

	// zvols: match each to the lsblk zd entry it exposes
	zvolOfKName := map[string]string{} // zd0 -> zfs:<name>
	kNameOfZvol := map[string]string{} // zfs:<name> -> zd0
	for _, d := range datasets {
		if d.Type != "volume" {
			continue
		}
		if k := src.Resolve("/dev/zvol/" + d.Name); k != "" {
			for _, b := range blocks {
				if b.KName == k {
					zvolOfKName[k] = "zfs:" + d.Name
					kNameOfZvol["zfs:"+d.Name] = k
					break
				}
			}
		}
	}

	// link mounts to lsblk devices
	byMajMin := map[string]string{}
	byName := map[string]string{}
	for _, b := range blocks {
		id := b.KName
		if z, ok := zvolOfKName[b.KName]; ok {
			id = z
		}
		if b.MajMin != "" && !strings.HasPrefix(b.MajMin, "0:") {
			byMajMin[b.MajMin] = id
		}
		byName[b.KName] = id
		if _, ok := byName[b.Name]; !ok {
			byName[b.Name] = id
		}
	}
	mountDevice := make([]string, len(mounts)) // device id from lsblk, "" when none
	for i, m := range mounts {
		if id, ok := byMajMin[m.MajMin]; ok {
			mountDevice[i] = id
		} else if strings.HasPrefix(m.Source, "/dev/") {
			if id, ok := byName[path.Base(m.Source)]; ok {
				mountDevice[i] = id
			}
		}
	}

	// keep real devices, plus virtual ones that are mounted, plus ancestors
	mounted := map[string]bool{}
	for _, id := range mountDevice {
		mounted[id] = true
	}
	index := map[string]int{}
	for i, b := range blocks {
		index[b.KName] = i
	}
	keep := map[string]bool{}
	var markKeep func(k string)
	markKeep = func(k string) {
		if keep[k] {
			return
		}
		keep[k] = true
		for _, par := range blocks[index[k]].Parents {
			if _, isZvol := zvolOfKName[par]; isZvol {
				continue
			}
			if _, ok := index[par]; ok {
				markKeep(par)
			}
		}
	}
	for _, b := range blocks {
		if _, isZvol := zvolOfKName[b.KName]; isZvol {
			continue
		}
		if !virtualBlock(b) || mounted[b.KName] {
			markKeep(b.KName)
		}
	}

	devices := []StorageDevice{}
	for _, b := range blocks {
		if !keep[b.KName] {
			continue
		}
		d := StorageDevice{
			ID: cs(b.KName), Type: cs(b.Type), Size: b.Size, FSType: cs(b.FSType), UUID: cs(b.UUID),
			Label: cs(b.Label), PartLabel: cs(b.PartLabel), Model: cs(b.Model), Serial: cs(b.Serial),
			WWN: cs(b.WWN), Rota: b.Rota, Tran: cs(b.Tran), RO: b.RO,
		}
		if b.Name != b.KName {
			d.Name = cs(b.Name)
		}
		for _, par := range b.Parents {
			if z, ok := zvolOfKName[par]; ok {
				par = z
			}
			d.Parents = append(d.Parents, cs(par))
		}
		if b.Type == "disk" && !strings.HasPrefix(b.KName, "zd") {
			if c := components[b.KName]; c != "" {
				d.Component = cs(c)
			} else {
				id := b.Serial
				if id == "" {
					id = b.WWN
				}
				if id == "" {
					id = b.KName
				}
				d.Component = cs("disk-" + ha.InstanceSlug(id))
			}
		}
		if a, ok := arrays[b.KName]; ok {
			md := &StorageMD{Level: cs(a.Level), State: cs(a.State), Members: []StorageMDMember{},
				Degraded: strings.Contains(a.Map, "_") || a.Failed > 0 || a.State == "inactive"}
			for _, m := range a.Members {
				md.Members = append(md.Members, StorageMDMember{ID: cs(m.Name), Slot: m.Slot, Role: m.Role})
			}
			d.MD = md
		}
		devices = append(devices, d)
	}

	var zfsDevices []StorageZFSDevice
	have := map[string]bool{}
	for _, d := range devices {
		have[d.ID] = true
	}
	if zfsRead {
		zfsDevices = []StorageZFSDevice{}
	}
	for _, pool := range pools {
		poolID := "zfs:" + pool.Name
		pd := StorageDevice{ID: cs(poolID), Type: "zpool", Size: sizes[pool.Name], ZFS: &StorageZFS{State: cs(pool.State)}}
		var walk func(v ZVdev, enclosing, role string) (parent string)
		// walk returns the id a parent should list for v: a kernel name for a
		// leaf (when known), the vdev id for a non-leaf; "" when none.
		walk = func(v ZVdev, enclosing, role string) string {
			if v.Kind == "disk" {
				k := ""
				if v.Path != "" {
					k = src.Resolve(v.Path)
				}
				id := ""
				if have[k] {
					id = cs(k)
				}
				zfsDevices = append(zfsDevices, StorageZFSDevice{
					Vdev: cs(enclosing), ID: id, Path: cs(v.Path), State: cs(v.State), Role: role,
					Read: v.Read, Write: v.Write, Cksum: v.Cksum,
				})
				if have[k] {
					return k
				}
				return ""
			}
			id := enclosing + "/" + v.Name
			vd := StorageDevice{ID: cs(id), Type: "vdev", Vdev: cs(v.Kind), ZFS: &StorageZFS{State: cs(v.State)}}
			for _, c := range v.Children {
				if par := walk(c, id, role); par != "" {
					vd.Parents = appendUnique(vd.Parents, cs(par))
				}
			}
			devices = append(devices, vd)
			return id
		}
		devices = append(devices, pd)
		poolIdx := len(devices) - 1
		var poolParents []string
		for _, top := range pool.Vdevs {
			role := zfsRole(top.Kind)
			if role != "" { // spares, logs, cache, special, dedup: a container
				for _, c := range top.Children {
					if par := walk(c, poolID, role); par != "" {
						poolParents = appendUnique(poolParents, cs(par))
					}
				}
				continue
			}
			if par := walk(top, poolID, ""); par != "" {
				poolParents = appendUnique(poolParents, cs(par))
			}
		}
		devices[poolIdx].Parents = poolParents
	}
	taken := map[string]bool{}
	for _, d := range devices {
		taken[d.ID] = true
	}
	// Only mounted datasets are listed: a mount in mountinfo with fstype zfs and
	// the dataset name as its source. Zvols are always listed. When mountinfo was
	// not read, mounted and unmounted datasets cannot be told apart, so every
	// dataset is kept.
	zfsMounted := map[string]bool{}
	for _, m := range mounts {
		if m.FSType == "zfs" {
			zfsMounted[m.Source] = true
		}
	}
	for _, d := range datasets {
		pool, _, _ := strings.Cut(d.Name, "/")
		if pool == d.Name {
			continue // the pool's own root dataset is the pool device
		}
		if d.Type != "volume" && mountsRead && !zfsMounted[d.Name] {
			continue // not mounted now
		}
		if taken[cs("zfs:"+d.Name)] {
			p.Omitted++ // the id is already used (a vdev of that name, or a clipped duplicate)
			continue
		}
		taken[cs("zfs:"+d.Name)] = true
		sd := StorageDevice{ID: cs("zfs:" + d.Name), Parents: []string{cs("zfs:" + pool)}}
		if d.Type == "volume" {
			sd.Type, sd.Size = "zvol", d.VolSize
			sd.KName = cs(kNameOfZvol["zfs:"+d.Name])
		} else {
			sd.Type, sd.Mountpoint = "dataset", cs(d.Mountpoint)
		}
		devices = append(devices, sd)
	}
	ids := map[string]bool{}
	for _, d := range devices {
		ids[d.ID] = true
	}

	// a parent the payload lacks (a pool absent from zpool status, say) is dropped
	for i := range devices {
		var parents []string
		for _, par := range devices[i].Parents {
			if ids[par] {
				parents = append(parents, par)
			}
		}
		devices[i].Parents = parents
	}

	var outMounts []StorageMount
	if mountsRead {
		outMounts = []StorageMount{}
		for i, m := range mounts {
			sm := StorageMount{Target: cs(m.Target), FSType: cs(m.FSType), RO: m.ReadOnly}
			if m.Root != "/" {
				sm.Root = cs(m.Root)
			}
			dev := mountDevice[i]
			if dev == "" && m.FSType == "zfs" {
				dev = "zfs:" + m.Source
			}
			if dev != "" && ids[dev] {
				sm.Device = cs(dev)
			} else {
				sm.Source = cs(m.Source)
			}
			outMounts = append(outMounts, sm)
		}
	}

	p.Devices, p.ZFSDevices, p.Mounts = devices, zfsDevices, outMounts
	p.Complete = p.Error == "" && len(p.Missing) == 0 && p.Omitted == 0
	return applyStorageLimits(p)
}

func zfsRole(kind string) string {
	switch kind {
	case "spares":
		return "spare"
	case "logs":
		return "log"
	case "cache", "special", "dedup":
		return kind
	}
	return ""
}

func appendUnique(s []string, v string) []string {
	for _, x := range s {
		if x == v {
			return s
		}
	}
	return append(s, v)
}

// applyStorageLimits meets the count limits on their own lists first (devices:
// zvols, then datasets, then other devices, all from the end; mounts from the
// end). Only when the rendered payload is still over MaxStorageBytes does it
// keep cutting in one combined order: zvols, datasets, other devices, mounts,
// zfs_devices. Entries that name a cut device are cleaned up: md members and
// zfs_devices ids are dropped or cleared, zfs_devices of a cut vdev are dropped.
func applyStorageLimits(p StoragePayload) StoragePayload {
	size := func(q StoragePayload) int {
		b, err := json.Marshal(q)
		if err != nil {
			return 0
		}
		return len(b)
	}
	if len(p.Devices) <= MaxStorageDevices && len(p.Mounts) <= MaxStorageMounts && size(p) <= MaxStorageBytes {
		return p
	}
	var order []int // device indices in cutting order
	for _, typ := range []string{"zvol", "dataset", ""} {
		for i := len(p.Devices) - 1; i >= 0; i-- {
			t := p.Devices[i].Type
			if (typ == "" && t != "zvol" && t != "dataset") || t == typ {
				order = append(order, i)
			}
		}
	}
	nd, nm, nz := len(order), len(p.Mounts), len(p.ZFSDevices)
	build := func(kd, km, kz int) StoragePayload {
		cutDev := map[int]bool{}
		cutIDs := map[string]bool{}
		for _, i := range order[:kd] {
			cutDev[i] = true
			cutIDs[p.Devices[i].ID] = true
		}
		q := p
		q.Devices = nil
		if p.Devices != nil {
			q.Devices = []StorageDevice{}
		}
		for i, d := range p.Devices {
			if cutDev[i] {
				continue
			}
			var parents []string
			for _, par := range d.Parents {
				if !cutIDs[par] {
					parents = append(parents, par)
				}
			}
			d.Parents = parents
			if d.MD != nil {
				md := *d.MD
				md.Members = []StorageMDMember{}
				for _, m := range d.MD.Members {
					if !cutIDs[m.ID] {
						md.Members = append(md.Members, m)
					}
				}
				d.MD = &md
			}
			q.Devices = append(q.Devices, d)
		}
		q.Mounts = nil
		if p.Mounts != nil {
			q.Mounts = []StorageMount{}
		}
		for _, m := range p.Mounts[:nm-km] {
			if cutIDs[m.Device] {
				m.Source, m.Device = m.Device, ""
			}
			q.Mounts = append(q.Mounts, m)
		}
		q.ZFSDevices = nil
		dropped := 0
		if p.ZFSDevices != nil {
			q.ZFSDevices = []StorageZFSDevice{}
		}
		for _, z := range p.ZFSDevices {
			if cutIDs[z.Vdev] {
				dropped++
				continue
			}
			if cutIDs[z.ID] {
				z.ID = ""
			}
			q.ZFSDevices = append(q.ZFSDevices, z)
		}
		if kz > len(q.ZFSDevices) {
			kz = len(q.ZFSDevices)
		}
		dropped += kz
		q.ZFSDevices = q.ZFSDevices[:len(q.ZFSDevices)-kz]
		q.Omitted = p.Omitted + kd + km + dropped
		q.Complete = false
		return q
	}
	kd0, km0 := max(0, nd-MaxStorageDevices), max(0, nm-MaxStorageMounts)
	// extra cuts j beyond the count limits: devices, then mounts, then zfs_devices
	at := func(j int) StoragePayload {
		d := min(j, nd-kd0)
		m := min(j-d, nm-km0)
		return build(kd0+d, km0+m, j-d-m)
	}
	total := (nd - kd0) + (nm - km0) + nz
	fits := func(j int) bool { return size(at(j)) <= MaxStorageBytes }
	j := sort.Search(total, func(j int) bool { return fits(j) })
	for j < total && !fits(j) {
		j++
	}
	return at(j)
}
