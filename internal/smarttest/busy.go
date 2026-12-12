package smarttest

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// Busy answers the two questions that hold a start back besides the group
// rule.
type Busy interface {
	// ArrayBusy reports whether an md array or a zfs pool is doing resync,
	// check, repair, recover, reshape, scrub or resilver work, with a short
	// description when it is. name is the md device name or the pool name.
	ArrayBusy(name string) (busy bool, detail string)
	// Maintenance reports whether maintenance is on for this node.
	Maintenance() bool
}

// SysBusy is the Busy implementation for a Linux host.
type SysBusy struct {
	// SysBlock is the sysfs block directory; "/sys/block" when empty.
	SysBlock string
	// ZpoolStatus returns `zpool status <pool>`; the real command when nil.
	ZpoolStatus func(pool string) (string, error)
	// MaintenanceOn reads the node's retained maintenance state. Nil means
	// not in maintenance (Panopticon off).
	MaintenanceOn func() bool
}

// ArrayBusy checks name as an md array when it has an md directory, and as a
// zfs pool otherwise. A state it cannot read counts as busy: starting a test
// on a disk of an array whose state is unknown could slow a rebuild.
func (b SysBusy) ArrayBusy(name string) (bool, string) {
	root := b.SysBlock
	if root == "" {
		root = "/sys/block"
	}
	data, err := os.ReadFile(filepath.Join(root, name, "md", "sync_action"))
	if err != nil {
		// raid0 and linear arrays have an md directory but no sync_action:
		// they never resync.
		if st, serr := os.Stat(filepath.Join(root, name, "md")); errors.Is(err, os.ErrNotExist) && serr == nil && st.IsDir() {
			return false, ""
		}
		return b.poolBusy(name)
	}
	if action := strings.TrimSpace(string(data)); action != "idle" {
		return true, fmt.Sprintf("%s %s", name, action)
	}
	return false, ""
}

func (b SysBusy) zpool(pool string) (string, error) {
	if b.ZpoolStatus != nil {
		return b.ZpoolStatus(pool)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "zpool", "status", pool).Output()
	return string(out), err
}

func (b SysBusy) poolBusy(pool string) (bool, string) {
	out, err := b.zpool(pool)
	if err != nil {
		return true, fmt.Sprintf("%s: zpool status failed: %v", pool, err)
	}
	l := strings.ToLower(out)
	switch {
	case strings.Contains(l, "scrub in progress"):
		return true, pool + " scrub in progress"
	case strings.Contains(l, "resilver in progress"):
		return true, pool + " resilver in progress"
	}
	return false, ""
}

func (b SysBusy) Maintenance() bool {
	return b.MaintenanceOn != nil && b.MaintenanceOn()
}
