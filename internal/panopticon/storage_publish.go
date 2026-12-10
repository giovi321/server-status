package panopticon

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"time"
)

// StoragePublisher collects the storage topology each cycle and publishes it
// when it changed, and at least every RepublishCycles cycles otherwise.
type StoragePublisher struct {
	// Sources reads the system.
	Sources StorageSources
	// Components returns the SMART component of each disk by kernel name; nil means none.
	Components func() map[string]string
	// Publish sends the payload retained. A failure leaves the change
	// detection untouched so the next cycle tries again.
	Publish func(body []byte) error
	// Now is the clock.
	Now func() time.Time

	last      []byte // the last published payload without "at"
	unchanged int
}

// Cycle collects, and publishes when due or when force is set. It reports
// whether it published.
func (p *StoragePublisher) Cycle(ctx context.Context, force bool) (bool, error) {
	var comps map[string]string
	if p.Components != nil {
		comps = p.Components()
	}
	pl := CollectStorage(ctx, p.Sources, comps, p.Now())
	at := pl.At
	pl.At = ""
	key, err := json.Marshal(pl)
	if err != nil {
		return false, err
	}
	if !force && p.last != nil && bytes.Equal(key, p.last) {
		p.unchanged++
		if p.unchanged < RepublishCycles {
			return false, nil
		}
	}
	pl.At = at
	body, err := json.Marshal(pl)
	if err != nil {
		return false, err
	}
	if err := p.Publish(body); err != nil {
		return false, err
	}
	p.last, p.unchanged = key, 0
	return true, nil
}

// ExecStorage reads the real system. An empty ZpoolBin or ZfsBin means no ZFS.
// The binary fields cannot be called Lsblk, Zpool and Zfs: Lsblk is also the
// source method.
type ExecStorage struct{ LsblkBin, ZpoolBin, ZfsBin string }

var _ StorageSources = ExecStorage{}

// mdstatPath is a variable so a test can point it at a missing file.
var mdstatPath = "/proc/mdstat"

const lsblkColumns = "NAME,KNAME,PKNAME,MAJ:MIN,TYPE,SIZE,FSTYPE,UUID,LABEL,PARTLABEL,SERIAL,WWN,MODEL,ROTA,TRAN,RO"

func runStorage(ctx context.Context, bin string, args ...string) ([]byte, error) {
	return exec.CommandContext(ctx, bin, args...).Output()
}

func (e ExecStorage) Lsblk(ctx context.Context) ([]byte, error) {
	return runStorage(ctx, e.LsblkBin, "-J", "-b", "-o", lsblkColumns)
}

// Mdstat returns nil, nil when /proc/mdstat does not exist.
func (e ExecStorage) Mdstat() ([]byte, error) {
	b, err := os.ReadFile(mdstatPath)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	return b, err
}

func (e ExecStorage) Mountinfo() ([]byte, error) { return os.ReadFile("/proc/self/mountinfo") }

func (e ExecStorage) HasZFS() bool { return e.ZpoolBin != "" && e.ZfsBin != "" }

func (e ExecStorage) ZpoolStatus(ctx context.Context) ([]byte, error) {
	return runStorage(ctx, e.ZpoolBin, "status", "-P")
}

func (e ExecStorage) ZpoolSizes(ctx context.Context) ([]byte, error) {
	return runStorage(ctx, e.ZpoolBin, "list", "-H", "-p", "-o", "name,size")
}

func (e ExecStorage) ZfsList(ctx context.Context) ([]byte, error) {
	return runStorage(ctx, e.ZfsBin, "list", "-H", "-p", "-t", "filesystem,volume", "-o", "name,type,mountpoint,volsize")
}

// Resolve follows a device path (by-id, zvol) to the kernel name; "" on error.
func (e ExecStorage) Resolve(path string) string {
	r, err := filepath.EvalSymlinks(path)
	if err != nil {
		return ""
	}
	return filepath.Base(r)
}
