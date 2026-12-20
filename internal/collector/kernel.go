package collector

import (
	"context"
	"errors"
	"fmt"
	"log"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/model"
)

// kernelKinds is the order of the per-kind arrays in kernelComp.
var kernelKinds = [3]string{ataExc, ataRst, ataDead}

func kindIndex(kind string) int {
	for i, k := range kernelKinds {
		if k == kind {
			return i
		}
	}
	return -1
}

// kernelComp holds what the journal said about one disk (or unmapped port)
// in this boot. counts are boot totals as far as the journal holds; times are
// the match times still inside the window.
type kernelComp struct {
	port   string
	disk   ataDisk
	counts [3]int
	times  [3][]time.Time
}

// Kernel publishes ATA link trouble per disk from the kernel log: boot totals,
// and counts over a time window that rules can watch. It reads the journal
// after a cursor, so a cycle costs the lines written since the last one.
type Kernel struct {
	cfg  config.Config
	src  journalSource
	res  *ataResolver
	now  func() time.Time
	mu   sync.Mutex
	boot string
	// cursor is the cursor of the last line read; empty means read the boot.
	cursor   string
	comps    map[string]*kernelComp
	readable bool
	// present is the ports that map to an sd disk now, with their disk.
	present map[string]ataDisk

	smart *Smart

	haveJournalctl func() bool
	// ports caches the resolution of each port within one Collect.
	ports map[string]ataDisk
}

// NewKernel builds the kernel log collector. The SMART collector gives the
// component of each disk, so the items join the SMART items of the same disk.
func NewKernel(cfg config.Config, smart *Smart) *Kernel {
	bin := journalctlPath()
	k := newKernel(cfg, execJournal{bin: bin}, newATAMapper(smart), time.Now)
	k.smart = smart
	k.haveJournalctl = func() bool { return bin != "" }
	return k
}

func newKernel(cfg config.Config, src journalSource, m ataMapper, now func() time.Time) *Kernel {
	return &Kernel{cfg: cfg, src: src, res: newATAResolver(m), now: now,
		comps: map[string]*kernelComp{}, present: map[string]ataDisk{}, readable: true}
}

// SmartSource returns the SMART collector whose components the items join.
func (k *Kernel) SmartSource() *Smart { return k.smart }

func (*Kernel) Name() string { return "kernel" }

// Available is true when the collector is on and journalctl exists. A journal
// that cannot be read is not a reason to switch the collector off: Collect
// publishes kernel_log/readable false while reads fail.
func (k *Kernel) Available() bool {
	return k.cfg.KernelLog.On() && k.haveJournalctl != nil && k.haveJournalctl()
}

func (k *Kernel) window() time.Duration {
	if k.cfg.KernelLog.Window > 0 {
		return k.cfg.KernelLog.Window
	}
	return time.Hour
}

func (k *Kernel) Collect(ctx context.Context) ([]model.Metric, error) {
	k.mu.Lock()
	defer k.mu.Unlock()
	now := k.now()
	k.ports = map[string]ataDisk{}
	k.refreshPorts()

	// A read of the whole boot replaces what we hold, so a lost cursor can
	// never double the counts. The reset happens when the first line arrives,
	// so a read that fails before any line keeps the old counts.
	fresh := k.cursor == ""
	err := k.src.Read(ctx, k.cursor, func(e kernelEntry) {
		if fresh {
			fresh = false
			k.comps = map[string]*kernelComp{}
		}
		k.apply(e)
	})
	was := k.readable
	switch {
	case err == nil:
		k.readable = true
	case errors.Is(err, errCursorLost):
		k.readable = false
		k.cursor = "" // the next cycle reads the whole boot
	default:
		k.readable = false
	}
	if err != nil && was {
		log.Printf("kernel log: read failed, publishing readable=false: %v", err)
	}
	k.prune(now)
	return k.metrics(now), nil
}

// resolvePort maps a port, once per Collect.
func (k *Kernel) resolvePort(port string) ataDisk {
	if d, ok := k.ports[port]; ok {
		return d
	}
	d := k.res.resolve(port)
	k.ports[port] = d
	return d
}

// refreshPorts maps every ATA port now, so the disk behind a port is known
// before it leaves the bus.
func (k *Kernel) refreshPorts() {
	present := map[string]ataDisk{}
	for _, port := range k.res.m.ports() {
		if d := k.resolvePort(port); strings.HasPrefix(d.Blk, "sd") {
			present[port] = d
		}
	}
	k.present = present
}

func (k *Kernel) apply(e kernelEntry) {
	if e.BootID != "" && k.boot != "" && e.BootID != k.boot {
		k.comps = map[string]*kernelComp{}
		k.res.reset()
		k.ports = map[string]ataDisk{}
		k.refreshPorts()
	}
	if e.BootID != "" {
		k.boot = e.BootID
	}
	if e.Cursor != "" {
		k.cursor = e.Cursor
	}
	kind, port, ok := classifyATA(e.Message)
	if !ok {
		return
	}
	d := k.resolvePort(port)
	// Optical drives and other non-sd devices are not disks to watch.
	if d.Blk != "" && !strings.HasPrefix(d.Blk, "sd") {
		return
	}
	c := k.comps[d.Component]
	if c == nil {
		c = &kernelComp{}
		k.comps[d.Component] = c
	}
	c.port, c.disk = port, d
	i := kindIndex(kind)
	c.counts[i]++
	c.times[i] = append(c.times[i], e.At)
}

func (k *Kernel) prune(now time.Time) {
	cut := now.Add(-k.window())
	for _, c := range k.comps {
		for i := range c.times {
			kept := c.times[i][:0]
			for _, t := range c.times[i] {
				if !t.Before(cut) {
					kept = append(kept, t)
				}
			}
			c.times[i] = kept
		}
	}
}

func (k *Kernel) metrics(now time.Time) []model.Metric {
	win := formatWindow(k.window())
	// Every mapped sd disk, with zeros, plus every component with a match.
	type row struct {
		c    *kernelComp
		port string
		disk ataDisk
	}
	rows := map[string]*row{}
	for port, d := range k.present {
		c := k.comps[d.Component]
		if c == nil {
			c = &kernelComp{}
		}
		rows[d.Component] = &row{c: c, port: port, disk: d}
	}
	for comp, c := range k.comps {
		if rows[comp] == nil {
			rows[comp] = &row{c: c, port: c.port, disk: c.disk}
		}
	}
	comps := make([]string, 0, len(rows))
	for comp := range rows {
		comps = append(comps, comp)
	}
	sort.Strings(comps)

	out := []model.Metric{{Key: "kernel_log", Instance: "readable", Name: "Kernel log readable", Value: k.readable,
		Kind: model.KindBinarySensor, Category: "diagnostic"}}
	cut := now.Add(-k.window())
	for _, comp := range comps {
		r := rows[comp]
		label := "Disk " + r.port
		name := label
		if r.disk.Blk != "" {
			label = "Disk " + r.disk.Blk
			name = k.cfg.DiskName(r.disk.Serial, label)
		}
		var total, recent [3]int
		total = r.c.counts
		for i := range recent {
			for _, t := range r.c.times[i] {
				if !t.Before(cut) {
					recent[i]++
				}
			}
		}
		suffix := fmt.Sprintf("in %s (%s, this boot: exc %d, rst %d, dead %d)", win, r.port, total[0], total[1], total[2])
		attrs := func(title string) map[string]any {
			return map[string]any{"port": r.port, "device": r.disk.Blk, "boot_id": k.boot,
				"exceptions": total[0], "link_resets": total[1], "disabled": total[2], "window": win,
				"title": label + ": " + title + " " + suffix}
		}
		sensor := func(key, leaf string, val int, sc, cat string) model.Metric {
			return model.Metric{Key: key, Component: comp, ComponentName: name, Name: leaf, Value: val,
				Kind: model.KindSensor, StateClass: sc, Category: cat}
		}
		out = append(out,
			sensor("ata_exceptions", "ATA exceptions", total[0], "total_increasing", "diagnostic"),
			sensor("ata_link_resets", "ATA link resets", total[1], "total_increasing", "diagnostic"),
			sensor("ata_disabled", "ATA disabled", total[2], "total_increasing", "diagnostic"))
		le := sensor("ata_link_errors_recent", "ATA link errors recent", recent[0]+recent[1], "measurement", "primary")
		le.Attributes = attrs(joinParts([]string{plural(recent[0], "exception", "exceptions"), plural(recent[1], "link reset", "link resets")}, "+0 link errors"))
		dr := sensor("ata_disabled_recent", "ATA disabled recent", recent[2], "measurement", "primary")
		dr.Attributes = attrs(joinParts([]string{plural(recent[2], "device disabled", "devices disabled")}, "+0 devices disabled"))
		out = append(out, le, dr)
	}
	return out
}

// plural returns "+N things", or "" for zero, so a title names only what happened.
func plural(n int, one, many string) string {
	switch n {
	case 0:
		return ""
	case 1:
		return "+1 " + one
	}
	return fmt.Sprintf("+%d %s", n, many)
}

func joinParts(parts []string, none string) string {
	var kept []string
	for _, p := range parts {
		if p != "" {
			kept = append(kept, p)
		}
	}
	if len(kept) == 0 {
		return none
	}
	return strings.Join(kept, ", ")
}

// formatWindow prints a window as written in the config: 1h, 30m.
func formatWindow(d time.Duration) string {
	switch {
	case d%time.Hour == 0:
		return fmt.Sprintf("%dh", d/time.Hour)
	case d%time.Minute == 0:
		return fmt.Sprintf("%dm", d/time.Minute)
	}
	return d.String()
}
