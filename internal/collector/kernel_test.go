package collector

import (
	"bytes"
	"context"
	"errors"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/ha"
	"github.com/giovi321/server-status/internal/model"
)

// fakeJournal serves canned entries and records the cursors it was asked for.
type fakeJournal struct {
	mu    sync.Mutex
	fn    func(cursor string) ([]kernelEntry, error)
	calls []string
}

func (f *fakeJournal) Read(_ context.Context, cursor string, visit func(kernelEntry)) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, cursor)
	entries, err := f.fn(cursor)
	for _, e := range entries {
		visit(e)
	}
	return err
}

type fakeClock struct{ t time.Time }

func (c *fakeClock) now() time.Time          { return c.t }
func (c *fakeClock) advance(d time.Duration) { c.t = c.t.Add(d) }

// kernelRig is a kernel collector over the fixture boot: ata5 is sde (SMART
// component disk-example1), ata35 is sdl (disk-example2).
type kernelRig struct {
	k       *Kernel
	j       *fakeJournal
	clock   *fakeClock
	entries []kernelEntry
	sys     string
	t0      time.Time // time of the first fixture line
}

func newKernelRig(t *testing.T, cfg config.Config, entries []kernelEntry, clockAfterFirst time.Duration) *kernelRig {
	t.Helper()
	m := ataFixture(t, map[string]string{"ata5": "sde", "ata35": "sdl"}, nil)
	m.smartComps = func() map[string]string {
		return map[string]string{"sde": "disk-example1", "sdl": "disk-example2"}
	}
	r := &kernelRig{entries: entries, sys: m.sysRoot, t0: entries[0].At}
	// Like journalctl: the whole boot, or the lines after the cursor.
	r.j = &fakeJournal{fn: func(cursor string) ([]kernelEntry, error) {
		for i, e := range r.entries {
			if cursor != "" && e.Cursor == cursor {
				return r.entries[i+1:], nil
			}
		}
		return r.entries, nil
	}}
	r.clock = &fakeClock{t: r.t0.Add(clockAfterFirst)}
	r.k = newKernel(cfg, r.j, m, r.clock.now)
	return r
}

func kernelCfg() config.Config {
	return config.Config{Node: "n1", KernelLog: config.KernelLogConfig{Window: time.Hour}}
}

func (r *kernelRig) collect(t *testing.T) []model.Metric {
	t.Helper()
	got, err := r.k.Collect(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	return got
}

func findItem(ms []model.Metric, comp, key string) (model.Metric, bool) {
	for _, m := range ms {
		if m.Component == comp && m.Key == key {
			return m, true
		}
	}
	return model.Metric{}, false
}

func wantItem(t *testing.T, ms []model.Metric, comp, key string, want int) model.Metric {
	t.Helper()
	m, ok := findItem(ms, comp, key)
	if !ok {
		t.Fatalf("no item %s/%s", comp, key)
	}
	if m.Value != want {
		t.Fatalf("%s/%s = %v, want %d", comp, key, m.Value, want)
	}
	return m
}

const (
	sde = "disk-example1"
	sdl = "disk-example2"
)

func TestKernelCountsFixtureBoot(t *testing.T) {
	r := newKernelRig(t, kernelCfg(), loadKernelFixture(t, "boot-sde.json"), 4*time.Hour)
	ms := r.collect(t)
	wantItem(t, ms, sde, "ata_exceptions", 1)
	wantItem(t, ms, sde, "ata_link_resets", 1)
	wantItem(t, ms, sde, "ata_disabled", 0)
	wantItem(t, ms, sdl, "ata_exceptions", 1)
	wantItem(t, ms, sdl, "ata_disabled", 1)
}

func TestKernelRecentInsideWindow(t *testing.T) {
	r := newKernelRig(t, kernelCfg(), loadKernelFixture(t, "boot-sde.json"), 3601*time.Second+10*time.Minute)
	ms := r.collect(t)
	wantItem(t, ms, sde, "ata_link_errors_recent", 2)
	wantItem(t, ms, sde, "ata_disabled_recent", 0)
}

func TestKernelRecentLeavesWindow(t *testing.T) {
	r := newKernelRig(t, kernelCfg(), loadKernelFixture(t, "boot-sde.json"), 3601*time.Second+10*time.Minute)
	wantItem(t, r.collect(t), sde, "ata_link_errors_recent", 2)
	r.clock.advance(51 * time.Minute) // 61 minutes after the lines
	ms := r.collect(t)
	wantItem(t, ms, sde, "ata_link_errors_recent", 0)
	wantItem(t, ms, sde, "ata_exceptions", 1)
	wantItem(t, ms, sde, "ata_link_resets", 1)
}

func TestKernelFirstStartOldBurstIsNotRecent(t *testing.T) {
	r := newKernelRig(t, kernelCfg(), loadKernelFixture(t, "boot-sde.json"), 6*time.Hour)
	ms := r.collect(t)
	for _, c := range []string{sde, sdl} {
		wantItem(t, ms, c, "ata_link_errors_recent", 0)
		wantItem(t, ms, c, "ata_disabled_recent", 0)
	}
	wantItem(t, ms, sde, "ata_exceptions", 1)
	// A second cycle, and a restart that reads the whole boot again, stay at 0.
	r.clock.advance(time.Minute)
	wantItem(t, r.collect(t), sde, "ata_link_errors_recent", 0)
	r2 := newKernelRig(t, kernelCfg(), loadKernelFixture(t, "boot-sde.json"), 6*time.Hour)
	wantItem(t, r2.collect(t), sde, "ata_link_errors_recent", 0)
}

func TestKernelAfterCursorAddsOnlyNewLines(t *testing.T) {
	all := loadKernelFixture(t, "boot-sde.json")
	r := newKernelRig(t, kernelCfg(), all, 3601*time.Second+10*time.Minute)
	r.collect(t)
	last := all[len(all)-1]
	fresh := kernelEntry{Message: "ata5.00: exception Emask 0x10 SAct 0x0", At: r.clock.now(), BootID: last.BootID, Cursor: "s=abc;i=ff"}
	r.j.fn = func(cursor string) ([]kernelEntry, error) {
		if cursor != last.Cursor {
			t.Errorf("cursor %q, want %q", cursor, last.Cursor)
		}
		return []kernelEntry{fresh}, nil
	}
	ms := r.collect(t)
	wantItem(t, ms, sde, "ata_exceptions", 2)
	wantItem(t, ms, sde, "ata_link_errors_recent", 3)
	if got := r.j.calls; len(got) != 2 || got[0] != "" || got[1] != last.Cursor {
		t.Fatalf("calls %q", got)
	}
	// Nothing new: the cursor stays on the last line and counts do not move.
	r.j.fn = func(cursor string) ([]kernelEntry, error) {
		if cursor != "s=abc;i=ff" {
			t.Errorf("cursor %q", cursor)
		}
		return nil, nil
	}
	wantItem(t, r.collect(t), sde, "ata_exceptions", 2)
}

func readable(t *testing.T, ms []model.Metric) bool {
	t.Helper()
	m, ok := findItem(ms, "", "kernel_log")
	if !ok {
		t.Fatal("no kernel_log/readable item")
	}
	return m.Value.(bool)
}

func TestKernelReadErrorKeepsState(t *testing.T) {
	all := loadKernelFixture(t, "boot-sde.json")
	r := newKernelRig(t, kernelCfg(), all, 3601*time.Second+10*time.Minute)
	if !readable(t, r.collect(t)) {
		t.Fatal("first read ok must be readable")
	}
	r.j.fn = func(string) ([]kernelEntry, error) { return nil, errors.New("journalctl: exit status 1") }
	ms := r.collect(t)
	if readable(t, ms) {
		t.Fatal("a failed read must publish readable false")
	}
	wantItem(t, ms, sde, "ata_exceptions", 1)
	wantItem(t, ms, sde, "ata_link_errors_recent", 2)
	r.j.fn = func(cursor string) ([]kernelEntry, error) {
		if cursor != all[len(all)-1].Cursor {
			t.Errorf("cursor moved to %q after a failed read", cursor)
		}
		return nil, nil
	}
	ms = r.collect(t)
	if !readable(t, ms) {
		t.Fatal("a good read after a failure must be readable again")
	}
	wantItem(t, ms, sde, "ata_exceptions", 1)
}

func TestKernelLostCursorRereadsWithoutDoubling(t *testing.T) {
	all := loadKernelFixture(t, "boot-sde.json")
	r := newKernelRig(t, kernelCfg(), all, 3601*time.Second+10*time.Minute)
	r.collect(t)
	r.j.fn = func(cursor string) ([]kernelEntry, error) {
		if cursor != "" {
			return nil, errCursorLost
		}
		return all, nil
	}
	if readable(t, r.collect(t)) {
		t.Fatal("the failed cursor read is not readable")
	}
	ms := r.collect(t) // reads the whole boot again
	if !readable(t, ms) {
		t.Fatal("whole-boot read must be readable")
	}
	wantItem(t, ms, sde, "ata_exceptions", 1)
	wantItem(t, ms, sde, "ata_link_resets", 1)
	wantItem(t, ms, sde, "ata_link_errors_recent", 2)
	if got := r.j.calls[len(r.j.calls)-1]; got != "" {
		t.Fatalf("last read used cursor %q", got)
	}
}

func TestKernelNewBootResets(t *testing.T) {
	all := loadKernelFixture(t, "boot-sde.json")
	r := newKernelRig(t, kernelCfg(), all, 3601*time.Second+10*time.Minute)
	r.collect(t)
	r.j.fn = func(string) ([]kernelEntry, error) {
		return []kernelEntry{{Message: "ata5: hard resetting link", At: r.clock.now(), BootID: "ffffffffffffffffffffffffffffffff", Cursor: "n1"}}, nil
	}
	ms := r.collect(t)
	wantItem(t, ms, sde, "ata_exceptions", 0)
	wantItem(t, ms, sde, "ata_link_resets", 1)
	wantItem(t, ms, sde, "ata_link_errors_recent", 1)
	wantItem(t, ms, sdl, "ata_disabled", 0)
}

func TestKernelDisableAfterVanishLandsOnDisk(t *testing.T) {
	all := loadKernelFixture(t, "boot-sde.json")[:7] // boot lines only, no ata35 trouble yet
	r := newKernelRig(t, kernelCfg(), all, 10*time.Minute)
	ms := r.collect(t)
	wantItem(t, ms, sdl, "ata_disabled", 0) // port ata35 is mapped now
	if err := os.RemoveAll(filepath.Join(r.sys, "class", "ata_port", "ata35")); err != nil {
		t.Fatal(err)
	}
	r.k.res.m.smartComps = func() map[string]string { return nil }
	r.clock.advance(time.Minute)
	r.j.fn = func(string) ([]kernelEntry, error) {
		return []kernelEntry{{Message: "ata35.00: disable device", At: r.clock.now(), BootID: all[0].BootID, Cursor: "n2"}}, nil
	}
	ms = r.collect(t)
	wantItem(t, ms, sdl, "ata_disabled", 1)
	wantItem(t, ms, sdl, "ata_disabled_recent", 1)
	if _, ok := findItem(ms, "ata-ata35", "ata_disabled"); ok {
		t.Fatal("the vanished disk must not turn into an ata-<port> component")
	}
}

func TestKernelUnmappedPortItems(t *testing.T) {
	all := loadKernelFixture(t, "boot-sde.json")[:3]
	r := newKernelRig(t, kernelCfg(), all, 10*time.Minute)
	r.collect(t)
	r.j.fn = func(string) ([]kernelEntry, error) {
		return []kernelEntry{{Message: "ata99: exception Emask 0x10 test", At: r.clock.now(), BootID: all[0].BootID, Cursor: "n3"}}, nil
	}
	ms := r.collect(t)
	m := wantItem(t, ms, "ata-ata99", "ata_link_errors_recent", 1)
	want := "Disk ata99: +1 exception in 1h (ata99, this boot: exc 1, rst 0, dead 0)"
	if m.Attributes["title"] != want {
		t.Fatalf("title %q", m.Attributes["title"])
	}
	wantItem(t, ms, "ata-ata99", "ata_exceptions", 1)
}

func TestKernelTitleText(t *testing.T) {
	r := newKernelRig(t, kernelCfg(), loadKernelFixture(t, "boot-sde.json"), 3601*time.Second+10*time.Minute)
	ms := r.collect(t)
	m, _ := findItem(ms, sde, "ata_link_errors_recent")
	want := "Disk sde: +1 exception, +1 link reset in 1h (ata5, this boot: exc 1, rst 1, dead 0)"
	if m.Attributes["title"] != want {
		t.Fatalf("title %q", m.Attributes["title"])
	}
	for k, v := range map[string]any{"port": "ata5", "device": "sde", "exceptions": 1, "link_resets": 1, "disabled": 0, "window": "1h"} {
		if m.Attributes[k] != v {
			t.Errorf("attribute %s = %v, want %v", k, m.Attributes[k], v)
		}
	}
	if m.Attributes["boot_id"] != "a1b2c3d4e5f60718293a4b5c6d7e8f90" {
		t.Errorf("boot_id %v", m.Attributes["boot_id"])
	}
	// Two exceptions pluralise.
	more := append([]kernelEntry{}, r.entries...)
	more = append(more, kernelEntry{Message: "ata5.00: exception Emask 0x10", At: r.clock.now(), BootID: more[0].BootID, Cursor: "n4"})
	r.j.fn = func(string) ([]kernelEntry, error) { return more[len(more)-1:], nil }
	m, _ = findItem(r.collect(t), sde, "ata_link_errors_recent")
	want = "Disk sde: +2 exceptions, +1 link reset in 1h (ata5, this boot: exc 2, rst 1, dead 0)"
	if m.Attributes["title"] != want {
		t.Fatalf("title %q", m.Attributes["title"])
	}
	// The disabled item carries its own title.
	d, ok := findItem(r.collect(t), sdl, "ata_disabled_recent")
	if !ok || d.Attributes["title"] == nil {
		t.Fatal("ata_disabled_recent has no title")
	}
}

func TestKernelDisabledTitle(t *testing.T) {
	r := newKernelRig(t, kernelCfg(), loadKernelFixture(t, "boot-sde.json"), 7202*time.Second+time.Minute)
	m, _ := findItem(r.collect(t), sdl, "ata_disabled_recent")
	want := "Disk sdl: +1 device disabled in 1h (ata35, this boot: exc 1, rst 0, dead 1)"
	if m.Value != 1 || m.Attributes["title"] != want {
		t.Fatalf("%v %q", m.Value, m.Attributes["title"])
	}
}

func TestKernelWindowFromConfig(t *testing.T) {
	cfg := kernelCfg()
	cfg.KernelLog.Window = 30 * time.Minute
	r := newKernelRig(t, cfg, loadKernelFixture(t, "boot-sde.json"), 3601*time.Second+40*time.Minute)
	m := wantItem(t, r.collect(t), sde, "ata_link_errors_recent", 0)
	if !strings.Contains(m.Attributes["title"].(string), " in 30m (") || m.Attributes["window"] != "30m" {
		t.Fatalf("title %q window %v", m.Attributes["title"], m.Attributes["window"])
	}
}

func TestKernelReadableItemTopic(t *testing.T) {
	r := newKernelRig(t, kernelCfg(), loadKernelFixture(t, "boot-sde.json"), time.Hour)
	m, ok := findItem(r.collect(t), "", "kernel_log")
	if !ok {
		t.Fatal("no host item")
	}
	if got := ha.StateTopic("server-status", "n1", m.Component, m.Key, m.Instance); got != "server-status/n1/kernel_log/readable" {
		t.Fatalf("topic %q", got)
	}
	if m.Kind != model.KindBinarySensor || m.DeviceClass != "" || m.Value != true {
		t.Fatalf("%+v", m)
	}
}

func TestKernelZeroItemsForMappedDisks(t *testing.T) {
	r := newKernelRig(t, kernelCfg(), loadKernelFixture(t, "boot-sde.json")[:3], 10*time.Minute)
	ms := r.collect(t)
	for _, c := range []string{sde, sdl} {
		for _, k := range []string{"ata_exceptions", "ata_link_resets", "ata_disabled", "ata_link_errors_recent", "ata_disabled_recent"} {
			wantItem(t, ms, c, k, 0)
		}
	}
	// No ATA item for anything that is not a mapped sd disk.
	for _, m := range ms {
		if m.Component != "" && m.Component != sde && m.Component != sdl {
			t.Fatalf("unexpected component %q", m.Component)
		}
	}
}

func TestKernelOffWhenDisabled(t *testing.T) {
	off := false
	cfg := kernelCfg()
	cfg.KernelLog.Enabled = &off
	if NewKernel(cfg, nil).Available() {
		t.Fatal("enabled: false must make the collector unavailable")
	}
}

func TestKernelAvailableWithJournalctlEvenIfReadsFail(t *testing.T) {
	k := newKernel(kernelCfg(), &fakeJournal{}, ataMapper{}, time.Now)
	k.haveJournalctl = func() bool { return true }
	if !k.Available() {
		t.Fatal("journalctl present and collector on must be available; Collect reports readable")
	}
	k.haveJournalctl = func() bool { return false }
	if k.Available() {
		t.Fatal("no journalctl binary must be unavailable")
	}
}

func TestKernelStartupFailureThenRecovery(t *testing.T) {
	all := loadKernelFixture(t, "boot-sde.json")
	r := newKernelRig(t, kernelCfg(), all, 3601*time.Second+10*time.Minute)
	r.k.haveJournalctl = func() bool { return true }
	if !r.k.Available() {
		t.Fatal("must be available")
	}
	r.j.fn = func(string) ([]kernelEntry, error) { return nil, errors.New("journalctl: exit status 1") }
	if readable(t, r.collect(t)) {
		t.Fatal("failing reads must publish readable false")
	}
	r.j.fn = func(string) ([]kernelEntry, error) { return all, nil }
	ms := r.collect(t)
	if !readable(t, ms) {
		t.Fatal("recovered read must be readable")
	}
	wantItem(t, ms, sde, "ata_exceptions", 1)
}

func TestKernelLogsReadFailureOnStateChangeOnly(t *testing.T) {
	var buf bytes.Buffer
	log.SetOutput(&buf)
	defer log.SetOutput(os.Stderr)
	r := newKernelRig(t, kernelCfg(), loadKernelFixture(t, "boot-sde.json"), time.Hour)
	r.j.fn = func(string) ([]kernelEntry, error) { return nil, errors.New("boom") }
	for i := 0; i < 3; i++ {
		r.collect(t)
	}
	if n := strings.Count(buf.String(), "kernel log"); n != 1 {
		t.Fatalf("want one log line, got %d: %q", n, buf.String())
	}
	if !strings.Contains(buf.String(), "boom") {
		t.Fatalf("log line lacks the error: %q", buf.String())
	}
	r.j.fn = func(string) ([]kernelEntry, error) { return nil, nil }
	r.collect(t)
	r.j.fn = func(string) ([]kernelEntry, error) { return nil, errors.New("boom2") }
	r.collect(t)
	if n := strings.Count(buf.String(), "kernel log"); n != 2 {
		t.Fatalf("a new failure after recovery logs again: %d: %q", n, buf.String())
	}
}

// streamJournal yields n synthetic lines through visit without holding them.
// Line i has cursor "c<i>". atas maps a line index to an ATA message. cutAt
// > 0 makes the read fail with a deadline after that many lines of this call.
type streamJournal struct {
	n     int
	atas  map[int]string
	t0    time.Time
	cutAt int
	calls []string
}

func (s *streamJournal) Read(_ context.Context, cursor string, visit func(kernelEntry)) error {
	s.calls = append(s.calls, cursor)
	start := 0
	if cursor != "" {
		i, err := strconv.Atoi(strings.TrimPrefix(cursor, "c"))
		if err != nil {
			return errCursorLost
		}
		start = i + 1
	}
	yielded := 0
	for i := start; i < s.n; i++ {
		if s.cutAt > 0 && yielded == s.cutAt {
			return context.DeadlineExceeded
		}
		msg := "IN=eth0 OUT= firewall drop"
		if m, ok := s.atas[i]; ok {
			msg = m
		}
		visit(kernelEntry{Message: msg, At: s.t0.Add(time.Duration(i) * time.Millisecond), BootID: "b1", Cursor: "c" + strconv.Itoa(i)})
		yielded++
	}
	return nil
}

func newStreamRig(t *testing.T, sj *streamJournal) (*Kernel, *fakeClock) {
	t.Helper()
	m := ataFixture(t, map[string]string{"ata5": "sde", "ata35": "sdl"}, nil)
	m.smartComps = func() map[string]string {
		return map[string]string{"sde": "disk-example1", "sdl": "disk-example2"}
	}
	sj.t0 = time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	clock := &fakeClock{t: sj.t0.Add(10 * time.Hour)}
	return newKernel(kernelCfg(), sj, m, clock.now), clock
}

func TestKernelManyLinesKeepsOnlyATAMatches(t *testing.T) {
	sj := &streamJournal{n: 300000, atas: map[int]string{10: "ata5.00: exception Emask 0x10", 200000: "ata5: hard resetting link", 299999: "ata35.00: disable device"}}
	k, _ := newStreamRig(t, sj)
	ms, err := k.Collect(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	wantItem(t, ms, sde, "ata_exceptions", 1)
	wantItem(t, ms, sde, "ata_link_resets", 1)
	wantItem(t, ms, sdl, "ata_disabled", 1)
	if k.cursor != "c299999" {
		t.Fatalf("cursor %q", k.cursor)
	}
	held := 0
	for _, c := range k.comps {
		for i := range c.times {
			held += len(c.times[i])
		}
	}
	if held > 3 {
		t.Fatalf("collector holds %d timestamps for 3 matches", held)
	}
}

func TestKernelCutOffReadResumesFromLastCursor(t *testing.T) {
	sj := &streamJournal{n: 1000, atas: map[int]string{100: "ata5.00: exception Emask 0x10", 250: "ata5: hard resetting link", 700: "ata5.00: exception Emask 0x10"}, cutAt: 300}
	k, _ := newStreamRig(t, sj)
	ms, _ := k.Collect(context.Background())
	if readable(t, ms) {
		t.Fatal("a cut off read is not readable")
	}
	wantItem(t, ms, sde, "ata_exceptions", 1)
	wantItem(t, ms, sde, "ata_link_resets", 1)
	if k.cursor != "c299" {
		t.Fatalf("cursor after cut: %q", k.cursor)
	}
	sj.cutAt = 0
	ms, _ = k.Collect(context.Background())
	if !readable(t, ms) {
		t.Fatal("the resumed read finished")
	}
	wantItem(t, ms, sde, "ata_exceptions", 2)
	wantItem(t, ms, sde, "ata_link_resets", 1)
	if len(sj.calls) != 2 || sj.calls[0] != "" || sj.calls[1] != "c299" {
		t.Fatalf("calls %q", sj.calls)
	}
}

func TestKernelOpticalDriveIsIgnored(t *testing.T) {
	m := ataFixture(t, map[string]string{"ata5": "sde", "ata2": "sr0"}, nil)
	m.smartComps = func() map[string]string { return map[string]string{"sde": "disk-example1"} }
	sj := &streamJournal{n: 5, atas: map[int]string{1: "ata2.00: exception Emask 0x10", 2: "ata2: hard resetting link", 3: "ata2.00: disable device", 4: "ata5: hard resetting link"}}
	sj.t0 = time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	clock := &fakeClock{t: sj.t0.Add(time.Minute)}
	k := newKernel(kernelCfg(), sj, m, clock.now)
	ms, _ := k.Collect(context.Background())
	for _, it := range ms {
		if it.Component != "" && it.Component != sde {
			t.Fatalf("unexpected component %q for an optical drive", it.Component)
		}
	}
	wantItem(t, ms, sde, "ata_link_resets", 1)
}

func TestKernelResolvesEachPortOncePerCollect(t *testing.T) {
	atas := map[int]string{}
	for i := 0; i < 50; i++ {
		atas[i] = "ata5.00: exception Emask 0x10"
	}
	sj := &streamJournal{n: 60, atas: atas}
	k, _ := newStreamRig(t, sj)
	calls := 0
	k.res.m.smartComps = func() map[string]string {
		calls++
		return map[string]string{"sde": "disk-example1", "sdl": "disk-example2"}
	}
	k.Collect(context.Background())
	if calls != 2 {
		t.Fatalf("resolved %d times, want once per port (2)", calls)
	}
}

func TestKernelVacuumRereadOfOldBurstIsNotRecent(t *testing.T) {
	all := loadKernelFixture(t, "boot-sde.json")
	r := newKernelRig(t, kernelCfg(), all, 3601*time.Second+10*time.Minute)
	wantItem(t, r.collect(t), sde, "ata_link_errors_recent", 2)
	// The burst leaves the window, then the journal loses the cursor and the
	// whole boot is read again: the old lines must not come back as recent.
	r.clock.advance(2 * time.Hour)
	r.j.fn = func(cursor string) ([]kernelEntry, error) {
		if cursor != "" {
			return nil, errCursorLost
		}
		return all, nil
	}
	r.collect(t)
	ms := r.collect(t)
	wantItem(t, ms, sde, "ata_link_errors_recent", 0)
	wantItem(t, ms, sde, "ata_exceptions", 1)
}
