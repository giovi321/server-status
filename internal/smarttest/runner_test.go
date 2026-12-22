package smarttest

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/panopticon"
)

// t0 is inside the window of the test schedule (day 1, 01:00 to 05:00 UTC).
var t0 = time.Date(2026, time.December, 1, 1, 0, 0, 0, time.UTC)

// buildPayload makes a storage topology. disks maps kernel name to serial;
// arrays maps an md name to its member kernel names.
func buildPayload(disks map[string]string, arrays map[string][]string) panopticon.StoragePayload {
	var devs []string
	names := make([]string, 0, len(disks))
	for n := range disks {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		s := disks[n]
		devs = append(devs, fmt.Sprintf(`{"id":%q,"type":"disk","model":"EXAMPLE HDD","serial":%q,"wwn":"0x5000%s","component":"disk-%s"}`,
			n, s, strings.ToLower(s), strings.ToLower(s)))
	}
	arrNames := make([]string, 0, len(arrays))
	for n := range arrays {
		arrNames = append(arrNames, n)
	}
	sort.Strings(arrNames)
	for _, a := range arrNames {
		var parents, members []string
		for i, m := range arrays[a] {
			parents = append(parents, fmt.Sprintf("%q", m))
			members = append(members, fmt.Sprintf(`{"id":%q,"slot":%d,"role":"active"}`, m, i))
		}
		devs = append(devs, fmt.Sprintf(`{"id":%q,"type":"raid1","parents":[%s],"md":{"level":"raid1","state":"active","members":[%s]}}`,
			a, strings.Join(parents, ","), strings.Join(members, ",")))
	}
	raw := `{"v":1,"at":"2026-12-01T00:00:00Z","complete":true,"devices":[` + strings.Join(devs, ",") + `]}`
	var p panopticon.StoragePayload
	if err := json.Unmarshal([]byte(raw), &p); err != nil {
		panic(err)
	}
	return p
}

type fakeSource struct {
	p   panopticon.StoragePayload
	err error
}

func (f *fakeSource) Topology() (panopticon.StoragePayload, error) { return f.p, f.err }
func (f *fakeSource) SmartDisks() map[string]string {
	m := map[string]string{}
	for _, d := range f.p.Devices {
		if d.Type == "disk" {
			m[d.ID] = d.Component
		}
	}
	return m
}

// serialOf returns the serial of the drive at a kernel name now.
func (f *fakeSource) serialOf(dev string) string {
	for _, d := range f.p.Devices {
		if d.ID == dev {
			return d.Serial
		}
	}
	return ""
}

type fakeDrive struct {
	inProgress   bool
	remaining    int
	hours        int64
	estimate     time.Duration
	log          []LogEntry // newest first
	startErr     error
	statusErr    error
	notSupported bool
	statusBits   int
	started      int
}

type fakeCtl struct {
	src    *fakeSource
	drives map[string]*fakeDrive // by serial
	calls  []string
	polled []string // kernel names Status was called for
	panics bool
	// reportJSON, when set, is what Report returns.
	reportJSON json.RawMessage
	// reportBits is the smartctl exit status Report returns.
	reportBits int
	// abortErr, when set, is what Abort returns.
	abortErr error
}

func (c *fakeCtl) drive(dev string) *fakeDrive {
	d := c.drives[c.src.serialOf(dev)]
	if d == nil {
		panic("no drive at " + dev)
	}
	return d
}

func (c *fakeCtl) Start(dev, _ string, kind string) error {
	c.calls = append(c.calls, "start "+dev+" "+kind)
	d := c.drive(dev)
	if d.startErr != nil {
		return d.startErr
	}
	d.inProgress = true
	d.started++
	return nil
}

func (c *fakeCtl) Status(dev, _ string) (Status, error) {
	c.polled = append(c.polled, dev)
	if c.panics {
		panic("boom")
	}
	d := c.drive(dev)
	if d.statusErr != nil {
		return Status{}, d.statusErr
	}
	if d.notSupported {
		return Status{}, ErrNotSupported
	}
	return Status{InProgress: d.inProgress, Remaining: d.remaining, LogEntries: append([]LogEntry(nil), d.log...),
		Estimate: d.estimate, EstimateShort: d.estimate, PowerOnHours: d.hours, ExitBits: d.statusBits}, nil
}

func (c *fakeCtl) Abort(dev, _ string) error {
	c.calls = append(c.calls, "abort "+dev)
	if c.abortErr != nil {
		return c.abortErr
	}
	c.drive(dev).inProgress = false
	return nil
}

func (c *fakeCtl) Report(dev, _ string) (json.RawMessage, int, error) {
	c.calls = append(c.calls, "report "+dev)
	if c.reportJSON != nil {
		return c.reportJSON, c.reportBits, nil
	}
	return json.RawMessage(`{"serial_number":"` + c.src.serialOf(dev) + `"}`), c.reportBits, nil
}

// end finishes the test of a drive with a log entry of the given status.
func (c *fakeCtl) end(serial, status string, hours int64, lba *int64) {
	d := c.drives[serial]
	d.inProgress = false
	d.hours = hours
	d.log = append([]LogEntry{{Type: "long", Status: status, Hours: hours, LBA: lba, Detail: status}}, d.log...)
}

func (c *fakeCtl) count(prefix string) int {
	n := 0
	for _, s := range c.calls {
		if strings.HasPrefix(s, prefix) {
			n++
		}
	}
	return n
}

type fakeBusy struct {
	busy  map[string]string
	maint bool
	asked []string
}

func (b *fakeBusy) ArrayBusy(name string) (bool, string) {
	b.asked = append(b.asked, name)
	d, ok := b.busy[name]
	return ok, d
}
func (b *fakeBusy) Maintenance() bool { return b.maint }

type memStore struct {
	st      State
	saves   int
	loadErr error
	saveErr error
}

func (m *memStore) Load() (State, error) { return m.st, m.loadErr }
func (m *memStore) Save(s State) error {
	if m.saveErr != nil {
		return m.saveErr
	}
	m.saves++
	m.st = s
	return nil
}

type harness struct {
	t     *testing.T
	r     *Runner
	src   *fakeSource
	ctl   *fakeCtl
	busy  *fakeBusy
	store *memStore
	cfg   config.SmartTestsConfig
}

func testConfig() config.SmartTestsConfig {
	return config.SmartTestsConfig{Enabled: true, Type: "long", Schedule: monthly("1", "01:00-05:00"), Disks: "all",
		Stagger: 0, PollInterval: 0, RunLimit: 7 * 24 * time.Hour,
		LimitFactor: 2, LimitExtra: time.Hour}
}

// newHarness builds a runner over a topology. Drives are keyed by serial and
// start with 1000 power-on hours and a 10 minute estimate.
func newHarness(t *testing.T, disks map[string]string, arrays map[string][]string, mod func(*config.SmartTestsConfig)) *harness {
	t.Helper()
	cfg := testConfig()
	if mod != nil {
		mod(&cfg)
	}
	h := &harness{t: t, cfg: cfg, store: &memStore{}, busy: &fakeBusy{busy: map[string]string{}}}
	h.src = &fakeSource{p: buildPayload(disks, arrays)}
	h.ctl = &fakeCtl{src: h.src, drives: map[string]*fakeDrive{}}
	for _, s := range disks {
		h.ctl.drives[s] = &fakeDrive{hours: 1000, estimate: 10 * time.Minute}
	}
	h.r = NewRunner(cfg, time.UTC, h.src, h.ctl, h.busy, h.store)
	return h
}

// mirror2 is sda and sdb in md0 with serials S1 and S2.
func mirror2(t *testing.T, mod func(*config.SmartTestsConfig)) *harness {
	return newHarness(t, map[string]string{"sda": "S1", "sdb": "S2"}, map[string][]string{"md0": {"sda", "sdb"}}, mod)
}

func kinds(evs []Event) []string {
	var k []string
	for _, e := range evs {
		k = append(k, e.Kind)
	}
	return k
}

func ofKind(evs []Event, kind string) []Event {
	var out []Event
	for _, e := range evs {
		if e.Kind == kind {
			out = append(out, e)
		}
	}
	return out
}

func (h *harness) testing() []string {
	var out []string
	if h.r.state.Run == nil {
		return nil
	}
	for _, d := range h.r.state.Run.Disks {
		if d.State == StateTesting {
			out = append(out, d.Serial)
		}
	}
	return out
}

func (h *harness) disk(serial string) RunDisk {
	for _, d := range h.r.state.Run.Disks {
		if d.Serial == serial {
			return d
		}
	}
	h.t.Fatalf("no run disk %s", serial)
	return RunDisk{}
}

func TestNeverTwoInGroup(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1", "sdb": "S2", "sdc": "S3"},
		map[string][]string{"md0": {"sda", "sdb"}}, nil)
	h.r.Step(t0)
	if got, want := h.ctl.calls[:], []string{"start sda long", "start sdc long"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("calls = %v, want %v", got, want)
	}
	h.ctl.end("S1", "passed", 1010, nil)
	h.r.Step(t0.Add(time.Hour))
	if got := h.testing(); !reflect.DeepEqual(got, []string{"S2", "S3"}) {
		t.Fatalf("testing = %v, want S2 and S3", got)
	}
}

func TestUngroupedDisksAreOwnGroups(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1", "sdb": "S2"}, nil, nil)
	h.r.Step(t0)
	if got := h.testing(); !reflect.DeepEqual(got, []string{"S1", "S2"}) {
		t.Fatalf("two disks in no group should test together, testing = %v", got)
	}
}

func TestStagger(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1", "sdb": "S2"}, nil, func(c *config.SmartTestsConfig) {
		c.Stagger = 30 * time.Second
	})
	h.r.Step(t0)
	if h.ctl.count("start") != 1 {
		t.Fatalf("calls = %v, want one start", h.ctl.calls)
	}
	evs := h.r.Step(t0.Add(10 * time.Second))
	if h.ctl.count("start") != 1 || len(ofKind(evs, "test_deferred")) != 0 {
		t.Fatalf("within the stagger: calls = %v, events = %v", h.ctl.calls, kinds(evs))
	}
	h.r.Step(t0.Add(31 * time.Second))
	if h.ctl.count("start") != 2 {
		t.Fatalf("after the stagger: calls = %v", h.ctl.calls)
	}
}

func TestMaxParallel(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1", "sdb": "S2", "sdc": "S3"}, nil, func(c *config.SmartTestsConfig) {
		c.MaxParallel = 2
	})
	h.r.Step(t0)
	if h.ctl.count("start") != 2 {
		t.Fatalf("calls = %v, want two starts", h.ctl.calls)
	}
}

func TestBusyDefers(t *testing.T) {
	h := mirror2(t, nil)
	h.busy.busy["md0"] = "md0 resync"
	var deferred []Event
	for i := 0; i < 4; i++ {
		deferred = append(deferred, ofKind(h.r.Step(t0.Add(time.Duration(i)*10*time.Minute)), "test_deferred")...)
	}
	if h.ctl.count("start") != 0 {
		t.Fatalf("started while busy: %v", h.ctl.calls)
	}
	// One event per disk and reason, not per poll.
	if len(deferred) != 2 || deferred[0].Reason != ReasonArrayBusy || deferred[0].Detail != "md0 resync" {
		t.Fatalf("deferred = %+v, want one array busy event per disk", deferred)
	}
	delete(h.busy.busy, "md0")
	h.r.Step(t0.Add(time.Hour))
	if h.ctl.count("start") != 1 {
		t.Fatalf("calls = %v, want a start once idle", h.ctl.calls)
	}
}

func TestMaintenanceDefers(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.busy.maint = true
	var deferred []Event
	for i := 0; i < 3; i++ {
		deferred = append(deferred, ofKind(h.r.Step(t0.Add(time.Duration(i)*time.Minute)), "test_deferred")...)
	}
	if h.ctl.count("start") != 0 || len(deferred) != 1 || deferred[0].Reason != ReasonMaintenance {
		t.Fatalf("calls = %v, deferred = %+v", h.ctl.calls, deferred)
	}
	h.busy.maint = false
	h.r.Step(t0.Add(time.Hour))
	if h.ctl.count("start") != 1 {
		t.Fatalf("calls = %v, want a start after maintenance", h.ctl.calls)
	}
}

func TestBusyAndMaintenanceReasonsEachOnce(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.busy.maint = true
	var reasons []string
	step := func(i int) {
		for _, e := range ofKind(h.r.Step(t0.Add(time.Duration(i)*time.Minute)), "test_deferred") {
			reasons = append(reasons, e.Reason)
		}
	}
	step(0)
	step(1)
	// A disk with no group is never array busy, so only maintenance appears.
	if !reflect.DeepEqual(reasons, []string{ReasonMaintenance}) {
		t.Fatalf("reasons = %v", reasons)
	}
}

func TestZFSGroupBusyUsesPoolName(t *testing.T) {
	for in, want := range map[string]string{"md0": "md0", "zfs:tank/mirror-0": "tank", "zfs:tank": "tank"} {
		if got := busyName(in); got != want {
			t.Errorf("busyName(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestSerialLookupAfterSwap(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0)
	if !reflect.DeepEqual(h.ctl.calls[:1], []string{"start sda long"}) {
		t.Fatalf("calls = %v", h.ctl.calls)
	}
	// Reboot in the middle of the run: the kernel names swap.
	h.src.p = buildPayload(map[string]string{"sda": "S2", "sdb": "S1"}, map[string][]string{"md0": {"sda", "sdb"}})
	h.ctl.calls = nil
	h.ctl.end("S1", "passed", 1010, nil) // the S1 drive, now at sdb, finishes
	evs := h.r.Step(t0.Add(time.Hour))
	fin := ofKind(evs, "test_finished")
	if len(fin) != 1 || fin[0].Result.Serial != "S1" || fin[0].Device != "sdb" || fin[0].Outcome != ResultPassed {
		t.Fatalf("finished = %+v", fin)
	}
	// S2 now sits at sda; the agent must test the drive with serial S2.
	if got := h.ctl.count("start sda"); got != 1 || h.ctl.count("start sdb") != 0 {
		t.Fatalf("calls = %v, want S2 started at its new name sda", h.ctl.calls)
	}
	if h.ctl.drives["S2"].started != 1 {
		t.Fatalf("S2 not started")
	}
}

func TestSerialLookupWhileWatching(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0)
	h.src.p = buildPayload(map[string]string{"sda": "S2", "sdb": "S1"}, map[string][]string{"md0": {"sda", "sdb"}})
	h.ctl.calls = nil
	h.r.Step(t0.Add(10 * time.Minute)) // S1 still testing
	if got := h.disk("S1").Device; got != "sdb" {
		t.Fatalf("S1 device = %q, want sdb", got)
	}
	if h.ctl.drives["S2"].inProgress {
		t.Fatalf("the wrong drive was started")
	}
}

func TestForeignTestWaited(t *testing.T) {
	h := mirror2(t, nil)
	h.ctl.drives["S1"].inProgress = true // started by hand
	evs := h.r.Step(t0)
	var deferred []Event
	for _, e := range ofKind(evs, "test_deferred") {
		if e.Component == "disk-s1" {
			deferred = append(deferred, e)
		}
	}
	if len(deferred) != 1 || deferred[0].Reason != ReasonForeign {
		t.Fatalf("deferred = %+v", deferred)
	}
	if h.ctl.count("start") != 0 {
		t.Fatalf("started over a foreign test or beside it: %v", h.ctl.calls)
	}
	for i := 1; i < 4; i++ {
		evs = h.r.Step(t0.Add(time.Duration(i) * 10 * time.Minute))
		if len(evs) != 0 || h.ctl.count("start") != 0 || h.ctl.count("abort") != 0 {
			t.Fatalf("poll %d: events %v calls %v", i, kinds(evs), h.ctl.calls)
		}
	}
	// The hand-started test ends; only then does the agent start its own.
	h.ctl.drives["S1"].inProgress = false
	evs = h.r.Step(t0.Add(time.Hour))
	if len(ofKind(evs, "test_finished")) != 0 {
		t.Fatalf("a foreign test was reported as ours: %+v", evs)
	}
	if h.ctl.count("start sda") != 1 || h.ctl.count("abort") != 0 {
		t.Fatalf("calls = %v", h.ctl.calls)
	}
}

func TestTimeoutAborts(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0)
	// Estimate 10 min: the limit is 2 x 10 min + 1 h.
	h.r.Step(t0.Add(79 * time.Minute))
	if h.ctl.count("abort") != 0 {
		t.Fatalf("aborted early: %v", h.ctl.calls)
	}
	evs := h.r.Step(t0.Add(81 * time.Minute))
	fin := ofKind(evs, "test_finished")
	if h.ctl.count("abort sda") != 1 || len(fin) != 1 || fin[0].Outcome != ResultTimeout || fin[0].Result.Result != ResultTimeout {
		t.Fatalf("calls = %v, finished = %+v", h.ctl.calls, fin)
	}
	// The run moves on: the other member starts.
	if h.ctl.count("start sdb") != 1 {
		t.Fatalf("calls = %v, want the run to move on to sdb", h.ctl.calls)
	}
}

func TestTimeoutWithoutEstimate(t *testing.T) {
	for kind, limit := range map[string]time.Duration{"long": 24 * time.Hour, "short": time.Hour} {
		h := newHarness(t, map[string]string{"sda": "S1"}, nil, func(c *config.SmartTestsConfig) { c.Type = kind })
		h.ctl.drives["S1"].estimate = 0
		h.r.Step(t0)
		h.r.Step(t0.Add(limit - time.Minute))
		if h.ctl.count("abort") != 0 {
			t.Fatalf("%s: aborted early", kind)
		}
		h.r.Step(t0.Add(limit + time.Minute))
		if h.ctl.count("abort") != 1 {
			t.Fatalf("%s: not aborted after %v: %v", kind, limit, h.ctl.calls)
		}
	}
}

func TestInterruptedRetriedOnce(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.r.Step(t0)
	h.ctl.end("S1", "aborted", 1005, nil)
	evs := h.r.Step(t0.Add(time.Hour))
	if len(ofKind(evs, "test_finished")) != 0 || h.ctl.count("start") != 1 {
		t.Fatalf("an interrupted test must not end the disk: %v %v", kinds(evs), h.ctl.calls)
	}
	if d := ofKind(evs, "test_deferred"); len(d) != 1 || d[0].Reason != ReasonRetry {
		t.Fatalf("events = %+v", evs)
	}
	h.r.Step(t0.Add(time.Hour + 30*time.Minute))
	if h.ctl.count("start") != 1 {
		t.Fatalf("retried before the hour was up: %v", h.ctl.calls)
	}
	h.r.Step(t0.Add(2 * time.Hour))
	if h.ctl.count("start") != 2 {
		t.Fatalf("calls = %v, want one retry", h.ctl.calls)
	}
	h.ctl.end("S1", "aborted", 1010, nil)
	fin := ofKind(h.r.Step(t0.Add(3*time.Hour)), "test_finished")
	if len(fin) != 1 || fin[0].Outcome != ResultAborted || fin[0].Result.Retries != 1 {
		t.Fatalf("finished = %+v", fin)
	}
	h.r.Step(t0.Add(5 * time.Hour))
	if h.ctl.count("start") != 2 {
		t.Fatalf("a second retry started: %v", h.ctl.calls)
	}
}

func TestInterruptedThenPassed(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.r.Step(t0)
	h.ctl.end("S1", "aborted", 1005, nil)
	h.r.Step(t0.Add(time.Hour))
	h.r.Step(t0.Add(2 * time.Hour))
	h.ctl.end("S1", "passed", 1020, nil)
	fin := ofKind(h.r.Step(t0.Add(3*time.Hour)), "test_finished")
	if len(fin) != 1 || fin[0].Outcome != ResultPassed || fin[0].Result.Retries != 1 {
		t.Fatalf("finished = %+v", fin)
	}
}

func TestFailedKeepsLBA(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.r.Step(t0)
	lba := int64(123456789)
	h.ctl.end("S1", "failed", 1010, &lba)
	fin := ofKind(h.r.Step(t0.Add(time.Hour)), "test_finished")
	if len(fin) != 1 || fin[0].Outcome != ResultFailed {
		t.Fatalf("finished = %+v", fin)
	}
	r := fin[0].Result
	if r.LBAFirstError == nil || *r.LBAFirstError != lba || r.PowerOnHours != 1010 || r.Serial != "S1" || r.Type != "long" {
		t.Fatalf("result = %+v", r)
	}
	if len(fin[0].Report) == 0 {
		t.Fatalf("the report was not read after the test")
	}
}

func TestOldLogEntryIsNotAResult(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.ctl.drives["S1"].log = []LogEntry{{Type: "long", Status: "passed", Hours: 400}}
	h.r.Step(t0)
	// Not in progress and only an old entry: the drive dropped the test.
	h.ctl.drives["S1"].inProgress = false
	evs := h.r.Step(t0.Add(time.Hour))
	if len(ofKind(evs, "test_finished")) != 0 {
		t.Fatalf("an entry from before the start counted: %+v", evs)
	}
}

// finishWrapped ends a test with a log entry whose hours are 16 bits wide while
// the power-on hours are not, as on a drive past 65535 hours.
func (c *fakeCtl) finishWrapped(serial string, e LogEntry, powerOn int64) {
	d := c.drives[serial]
	d.inProgress = false
	d.hours = powerOn
	d.log = append([]LogEntry{e}, d.log...)
}

func TestFinishAfterSixteenBitHoursWrap(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.ctl.drives["S1"].hours = 70000
	h.ctl.drives["S1"].log = []LogEntry{{Type: "long", Status: "passed", Hours: 4400}}
	h.r.Step(t0)
	h.ctl.finishWrapped("S1", LogEntry{Type: "long", Status: "passed", Hours: 4465, Detail: "ok"}, 70065)
	fin := ofKind(h.r.Step(t0.Add(time.Hour)), "test_finished")
	if len(fin) != 1 || fin[0].Outcome != ResultPassed || h.ctl.count("start") != 1 {
		t.Fatalf("finished = %+v, calls = %v", fin, h.ctl.calls)
	}
}

func TestEntryOlderThanStartEntryIsNeverTaken(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.ctl.drives["S1"].log = []LogEntry{
		{Type: "short", Status: "passed", Hours: 500},
		{Type: "long", Status: "passed", Hours: 400},
	}
	h.r.Step(t0)
	// A new entry of another type; the long entry below the start entry is old.
	h.ctl.finishWrapped("S1", LogEntry{Type: "short", Status: "failed", Hours: 600}, 1001)
	evs := h.r.Step(t0.Add(time.Hour))
	if len(ofKind(evs, "test_finished")) != 0 {
		t.Fatalf("an entry below the start entry counted: %+v", evs)
	}
}

func TestEmptyLogAtStartTakesAnyNewEntryOfTheType(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.ctl.drives["S1"].hours = 70000
	h.r.Step(t0)
	h.ctl.finishWrapped("S1", LogEntry{Type: "long", Status: "passed", Hours: 4465}, 70010)
	fin := ofKind(h.r.Step(t0.Add(time.Hour)), "test_finished")
	if len(fin) != 1 || fin[0].Outcome != ResultPassed {
		t.Fatalf("finished = %+v", fin)
	}
}

func TestFailuresOfTwoDisksAreEachReportedOnce(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1", "sdb": "S2"}, nil, nil)
	h.r.Step(t0)
	if len(h.testing()) != 2 {
		t.Fatalf("testing = %v", h.testing())
	}
	for _, s := range []string{"S1", "S2"} {
		h.ctl.drives[s].statusErr = &CommandError{Command: "smartctl", Exit: 2, Stderr: "broken"}
	}
	first := ofKind(h.r.Step(t0.Add(time.Minute)), "runner_error")
	if len(first) != 2 {
		t.Fatalf("first poll runner errors = %+v", first)
	}
	for i := 2; i < 5; i++ {
		if again := ofKind(h.r.Step(t0.Add(time.Duration(i)*time.Minute)), "runner_error"); len(again) != 0 {
			t.Fatalf("poll %d repeated %+v", i, again)
		}
	}
}

func TestNVMeProgress(t *testing.T) {
	h := newHarness(t, map[string]string{"nvme0n1": "S3"}, nil, nil)
	h.r.Step(t0)
	h.ctl.drives["S3"].remaining = 60
	h.r.Step(t0.Add(10 * time.Minute))
	if got := h.disk("S3").Progress; got != 40 {
		t.Fatalf("progress = %d, want 40", got)
	}
}

func TestRunLimitSkipsBusy(t *testing.T) {
	h := mirror2(t, nil)
	h.busy.busy["md0"] = "md0 check"
	h.r.Step(t0)
	evs := h.r.Step(t0.Add(7*24*time.Hour + time.Minute))
	fin := ofKind(evs, "test_finished")
	if len(fin) != 2 || fin[0].Outcome != ResultSkipped || fin[0].Detail != "busy" {
		t.Fatalf("finished = %+v", fin)
	}
	rf := ofKind(evs, "run_finished")
	if len(rf) != 1 || rf[0].Counts[ResultSkipped] != 2 {
		t.Fatalf("run_finished = %+v", rf)
	}
}

func TestRunLimitSkipsGroupNeverFree(t *testing.T) {
	h := mirror2(t, func(c *config.SmartTestsConfig) { c.RunLimit = time.Hour })
	h.r.Step(t0)
	evs := h.r.Step(t0.Add(70 * time.Minute)) // sda still testing
	fin := ofKind(evs, "test_finished")
	if len(fin) != 1 || fin[0].Component != "disk-s2" || fin[0].Detail != "group never free" {
		t.Fatalf("finished = %+v", fin)
	}
	if h.disk("S1").State != StateTesting {
		t.Fatalf("the running test must carry on past the limit")
	}
}

func TestRunLimitSkipsMaintenance(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.busy.maint = true
	h.r.Step(t0)
	fin := ofKind(h.r.Step(t0.Add(8*24*time.Hour)), "test_finished")
	if len(fin) != 1 || fin[0].Detail != ReasonMaintenance {
		t.Fatalf("finished = %+v", fin)
	}
}

func TestWindowOnlyGatesRunStart(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0)
	h.ctl.end("S1", "passed", 1010, nil)
	evs := h.r.Step(t0.Add(13 * time.Hour)) // 14:00, outside the window
	if h.ctl.count("start sdb") != 1 || len(ofKind(evs, "test_started")) != 1 {
		t.Fatalf("calls = %v, events = %v", h.ctl.calls, kinds(evs))
	}
}

func TestNoRunOutsideWindow(t *testing.T) {
	h := mirror2(t, nil)
	for _, at := range []time.Time{t0.Add(-time.Hour), t0.Add(5 * time.Hour), t0.AddDate(0, 0, 1)} {
		if evs := h.r.Step(at); len(evs) != 0 {
			t.Fatalf("at %v: events %v", at, kinds(evs))
		}
	}
	if h.r.state.Run != nil {
		t.Fatalf("a run started outside the window")
	}
}

func TestRestartInsideWindowStartsRun(t *testing.T) {
	h := mirror2(t, nil)
	evs := h.r.Step(t0.Add(time.Hour)) // 02:00, first step after a restart, no run yet
	if len(ofKind(evs, "run_started")) != 1 || h.ctl.count("start") != 1 {
		t.Fatalf("events %v calls %v", kinds(evs), h.ctl.calls)
	}
}

func TestRestartAfterRunStartedDoesNotStartAnother(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0)
	h.ctl.end("S1", "passed", 1010, nil)
	h.r.Step(t0.Add(time.Minute))
	h.ctl.end("S2", "passed", 1010, nil)
	h.r.Step(t0.Add(2 * time.Minute))
	if h.r.state.Run.State != RunFinished {
		t.Fatalf("run state = %s", h.r.state.Run.State)
	}
	starts := h.ctl.count("start")
	// The agent restarts at 02:00, inside the same window.
	h2 := NewRunner(h.cfg, time.UTC, h.src, h.ctl, h.busy, h.store)
	if evs := h2.Step(t0.Add(time.Hour)); len(evs) != 0 || h.ctl.count("start") != starts {
		t.Fatalf("events %v calls %v", kinds(evs), h.ctl.calls)
	}
	// And a restart with the run still going carries on watching it.
	h3 := mirror2(t, nil)
	h3.r.Step(t0)
	h4 := NewRunner(h3.cfg, time.UTC, h3.src, h3.ctl, h3.busy, h3.store)
	h3.ctl.end("S1", "passed", 1010, nil)
	fin := ofKind(h4.Step(t0.Add(time.Hour)), "test_finished")
	if len(fin) != 1 || fin[0].Component != "disk-s1" {
		t.Fatalf("finished = %+v", fin)
	}
}

func TestNextWindowStartsNewRun(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.r.Step(t0)
	h.ctl.end("S1", "passed", 1010, nil)
	h.r.Step(t0.Add(time.Hour))
	next := time.Date(2027, time.January, 1, 1, 30, 0, 0, time.UTC)
	if evs := h.r.Step(next); len(ofKind(evs, "run_started")) != 1 {
		t.Fatalf("events %v", kinds(evs))
	}
}

func TestWindowReadInConfiguredZone(t *testing.T) {
	loc, err := time.LoadLocation("Europe/Berlin")
	if err != nil {
		t.Fatal(err)
	}
	h := mirror2(t, nil)
	h.r = NewRunner(h.cfg, loc, h.src, h.ctl, h.busy, h.store)
	// 00:30 UTC is 01:30 in Berlin in December: inside the window.
	if evs := h.r.Step(time.Date(2026, time.December, 1, 0, 30, 0, 0, time.UTC)); len(ofKind(evs, "run_started")) != 1 {
		t.Fatalf("events %v", kinds(evs))
	}
}

func TestDisabledDoesNothing(t *testing.T) {
	h := mirror2(t, func(c *config.SmartTestsConfig) { c.Enabled = false })
	if evs := h.r.Step(t0); len(evs) != 0 || len(h.ctl.calls) != 0 || h.store.saves != 0 {
		t.Fatalf("events %v calls %v", kinds(evs), h.ctl.calls)
	}
}

func TestIncompleteTopologyStartsNothing(t *testing.T) {
	h := mirror2(t, nil)
	h.src.p.Missing = []string{"md"}
	evs := h.r.Step(t0)
	errs := ofKind(evs, "runner_error")
	if len(errs) != 1 || errs[0].Stage != "topology" || errs[0].Stderr == "" {
		t.Fatalf("events = %+v", evs)
	}
	if len(h.ctl.calls) != 0 || h.r.state.Run != nil || !h.r.state.LastScheduledStart.IsZero() {
		t.Fatalf("calls %v run %v", h.ctl.calls, h.r.state.Run)
	}
	if h.r.LastError() == "" {
		t.Fatalf("last error not set")
	}
	// The same fault at the next poll is not reported again.
	if evs := h.r.Step(t0.Add(10 * time.Minute)); len(evs) != 0 {
		t.Fatalf("repeated error: %+v", evs)
	}
	// Once the topology is whole, the run starts in the same window.
	h.src.p.Missing = nil
	if evs := h.r.Step(t0.Add(20 * time.Minute)); len(ofKind(evs, "run_started")) != 1 {
		t.Fatalf("events %v", kinds(evs))
	}
}

// A topology fault clears LastError once the topology reads whole again,
// before the run starts.
func TestTopologyFaultClearsWhenWhole(t *testing.T) {
	h := mirror2(t, nil)
	h.src.p.Missing = []string{"zfs"}
	h.r.Step(t0)
	if !strings.HasPrefix(h.r.LastError(), topologyPrefix) {
		t.Fatalf("last error = %q", h.r.LastError())
	}
	h.src.p.Missing = nil
	h.r.Step(t0.Add(10 * time.Minute))
	if h.r.LastError() != "" {
		t.Fatalf("last error kept: %q", h.r.LastError())
	}
}

// A topology fault during a run neither marks the run nor outlives the
// next whole read, so the run can still end clean.
func TestTopologyFaultDuringRunDoesNotMarkRun(t *testing.T) {
	h := mirror2(t, nil)
	if evs := h.r.Step(t0); len(ofKind(evs, "run_started")) != 1 {
		t.Fatalf("events %v", kinds(evs))
	}
	h.src.p.Missing = []string{"zfs"}
	h.r.Step(t0.Add(5 * time.Minute))
	if h.r.state.Run.HadError || h.r.LastError() == "" {
		t.Fatalf("had error %v last %q", h.r.state.Run.HadError, h.r.LastError())
	}
	h.src.p.Missing = nil
	h.r.Step(t0.Add(10 * time.Minute))
	if h.r.LastError() != "" {
		t.Fatalf("last error kept: %q", h.r.LastError())
	}
}

// A topology fault saved before a restart clears at the first whole read.
func TestSavedTopologyFaultClearsAfterRestart(t *testing.T) {
	h := mirror2(t, nil)
	h.r.state.LastError = topologyPrefix + "storage topology incomplete: zfs source missing"
	h.r.Step(t0.Add(-48 * time.Hour))
	if h.r.LastError() != "" {
		t.Fatalf("last error kept: %q", h.r.LastError())
	}
}

func TestTopologyReadErrorStartsNothing(t *testing.T) {
	h := mirror2(t, nil)
	h.src.err = errors.New("lsblk failed")
	evs := h.r.Step(t0)
	if len(ofKind(evs, "runner_error")) != 1 || len(h.ctl.calls) != 0 {
		t.Fatalf("events %+v calls %v", evs, h.ctl.calls)
	}
}

func TestStartFailureGivesDiskError(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1", "sdb": "S2"}, nil, nil)
	h.ctl.drives["S1"].startErr = &CommandError{Command: "smartctl -t long /dev/sda", Exit: 2, Stderr: "cannot open"}
	evs := h.r.Step(t0)
	re := ofKind(evs, "runner_error")
	if len(re) != 1 || re[0].Stage != "start" || re[0].Exit != 2 || re[0].Component != "disk-s1" {
		t.Fatalf("runner errors = %+v", re)
	}
	var res *Result
	for _, e := range ofKind(evs, "test_finished") {
		if e.Component == "disk-s1" {
			res = e.Result
		}
	}
	if res == nil || res.Result != ResultError {
		t.Fatalf("result = %+v", res)
	}
	if h.ctl.count("start sdb") != 1 {
		t.Fatalf("the other disk should still run: %v", h.ctl.calls)
	}
	if h.r.LastError() == "" {
		t.Fatalf("last error not set")
	}
}

func TestNotSupportedSkipped(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.ctl.drives["S1"].notSupported = true
	fin := ofKind(h.r.Step(t0), "test_finished")
	if len(fin) != 1 || fin[0].Outcome != ResultSkipped || fin[0].Detail != "not supported" {
		t.Fatalf("finished = %+v", fin)
	}
	if h.r.LastError() != "" {
		t.Fatalf("last error = %q", h.r.LastError())
	}
}

func TestLastErrorClearedByNextCleanRun(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.ctl.drives["S1"].startErr = errors.New("no smartctl")
	h.r.Step(t0)
	if h.r.LastError() == "" || h.r.state.Run.State != RunFinished {
		t.Fatalf("last error %q run %s", h.r.LastError(), h.r.state.Run.State)
	}
	h.ctl.drives["S1"].startErr = nil
	h.r.Step(time.Date(2027, time.January, 1, 1, 0, 0, 0, time.UTC))
	h.ctl.end("S1", "passed", 1010, nil)
	h.r.Step(time.Date(2027, time.January, 1, 2, 0, 0, 0, time.UTC))
	if h.r.LastError() != "" {
		t.Fatalf("last error = %q after a clean run", h.r.LastError())
	}
}

func TestStepRecoversPanic(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.r.Step(t0)
	h.ctl.panics = true
	evs := h.r.Step(t0.Add(time.Hour))
	re := ofKind(evs, "runner_error")
	if len(re) != 1 || re[0].Stage != "panic" || !strings.Contains(re[0].Stderr, "boom") {
		t.Fatalf("events = %+v", evs)
	}
}

func TestStateSaveFailureReported(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.store.saveErr = errors.New("read-only file system")
	evs := h.r.Step(t0)
	re := ofKind(evs, "runner_error")
	if len(re) != 1 || re[0].Stage != "state" {
		t.Fatalf("events = %+v", evs)
	}
	if len(h.ctl.calls) == 0 {
		t.Fatalf("a state failure must not stop the test")
	}
}

func TestStateLoadFailureReported(t *testing.T) {
	store := &memStore{loadErr: errors.New("corrupt")}
	src := &fakeSource{p: buildPayload(map[string]string{"sda": "S1"}, nil)}
	r := NewRunner(testConfig(), time.UTC, src, &fakeCtl{src: src, drives: map[string]*fakeDrive{"S1": {hours: 1}}}, &fakeBusy{}, store)
	evs := r.Step(t0.Add(-time.Hour))
	if re := ofKind(evs, "runner_error"); len(re) != 1 || re[0].Stage != "state" {
		t.Fatalf("events = %+v", evs)
	}
}

func TestArraysUnmatchedReported(t *testing.T) {
	h := mirror2(t, func(c *config.SmartTestsConfig) {
		c.Disks = "arrays"
		c.Arrays = []string{"md0", "md9"}
	})
	evs := h.r.Step(t0)
	rs := ofKind(evs, "run_started")
	if len(rs) != 1 || !strings.Contains(rs[0].Detail, "md9") || !reflect.DeepEqual(h.r.state.Run.Unmatched, []string{"md9"}) {
		t.Fatalf("run_started = %+v", rs)
	}
}

func TestFindMatchesSerialElseWWN(t *testing.T) {
	fresh := []Disk{{Serial: "S1", WWN: "0x5000aa", Device: "sdb"}, {Serial: "", WWN: "0x5000BB", Device: "sdc"}}
	if d := find(fresh, &RunDisk{Serial: "s1"}); d == nil || d.Device != "sdb" {
		t.Fatalf("serial match = %+v", d)
	}
	if d := find(fresh, &RunDisk{Serial: "", WWN: "5000bb"}); d == nil || d.Device != "sdc" {
		t.Fatalf("wwn match = %+v", d)
	}
	if d := find(fresh, &RunDisk{Serial: "S9", WWN: "0x5000aa"}); d != nil {
		t.Fatalf("a serial that is not there must not match by wwn: %+v", d)
	}
}

func TestDiskGoneWaitsThenSkips(t *testing.T) {
	h := mirror2(t, nil)
	h.busy.busy["md0"] = "md0 check"
	h.r.Step(t0)
	h.src.p = buildPayload(map[string]string{"sda": "S1"}, map[string][]string{"md0": {"sda"}})
	evs := h.r.Step(t0.Add(time.Hour))
	d := ofKind(evs, "test_deferred")
	if len(d) != 1 || d[0].Component != "disk-s2" || d[0].Reason != ReasonNotPresent {
		t.Fatalf("deferred = %+v", d)
	}
}

func TestStateSavedAfterEveryStep(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0)
	if h.store.saves != 1 || h.store.st.Run == nil || h.store.st.LastScheduledStart.IsZero() {
		t.Fatalf("saves %d state %+v", h.store.saves, h.store.st)
	}
}

func TestStepDeterministic(t *testing.T) {
	run := func() []string {
		h := newHarness(t, map[string]string{"sda": "S1", "sdb": "S2", "sdc": "S3"},
			map[string][]string{"md0": {"sda", "sdb"}}, nil)
		var out []string
		for i := 0; i < 3; i++ {
			out = append(out, kinds(h.r.Step(t0.Add(time.Duration(i)*time.Minute)))...)
		}
		return append(out, h.ctl.calls...)
	}
	if a, b := run(), run(); !reflect.DeepEqual(a, b) {
		t.Fatalf("runs differ: %v vs %v", a, b)
	}
}

func TestParseStatusFixtures(t *testing.T) {
	load := func(name string) Status {
		t.Helper()
		raw, err := os.ReadFile(filepath.Join("testdata", name))
		if err != nil {
			t.Fatal(err)
		}
		st, err := parseStatus(raw)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		return st
	}
	st := load("smartctl-ata-in-progress.json")
	if !st.InProgress || st.Remaining != 90 || st.Estimate != 600*time.Minute || st.EstimateShort != 2*time.Minute || st.PowerOnHours != 1000 {
		t.Fatalf("ata in progress = %+v", st)
	}
	st = load("smartctl-ata-passed.json")
	if st.InProgress || len(st.LogEntries) != 2 || st.LogEntries[0] != (LogEntry{Type: "long", Status: "passed", Hours: 1010, Detail: "Completed without error"}) {
		t.Fatalf("ata passed = %+v", st)
	}
	st = load("smartctl-ata-failed.json")
	if e := st.LogEntries[0]; e.Status != "failed" || e.LBA == nil || *e.LBA != 123456789 {
		t.Fatalf("ata failed = %+v", st)
	}
	st = load("smartctl-nvme-failed.json")
	if e := st.LogEntries[0]; e.Status != "failed" || e.LBA == nil || *e.LBA != 4096 {
		t.Fatalf("nvme failed = %+v", st)
	}
	st = load("smartctl-ata-aborted.json")
	if e := st.LogEntries[0]; st.InProgress || e.Status != "aborted" || e.Type != "long" {
		t.Fatalf("ata aborted = %+v", st)
	}
	st = load("smartctl-nvme-in-progress.json")
	if !st.InProgress || st.Remaining != 60 || st.PowerOnHours != 800 || len(st.LogEntries) != 1 || st.LogEntries[0].Type != "short" {
		t.Fatalf("nvme in progress = %+v", st)
	}
	st = load("smartctl-nvme-finished.json")
	if st.InProgress || st.LogEntries[0].Type != "long" || st.LogEntries[0].Status != "passed" || st.LogEntries[0].Hours != 805 {
		t.Fatalf("nvme finished = %+v", st)
	}
	raw, _ := os.ReadFile(filepath.Join("testdata", "smartctl-no-selftest.json"))
	if _, err := parseStatus(raw); !errors.Is(err, ErrNotSupported) {
		t.Fatalf("no self-test support: err = %v", err)
	}
	if _, err := parseStatus([]byte("not json")); err == nil {
		t.Fatalf("bad JSON accepted")
	}
}

func TestExecSmartctlCommands(t *testing.T) {
	var got [][]string
	var exit int
	var stderr string
	s := ExecSmartctl{Bin: "smartctl", Run: func(bin string, args ...string) ([]byte, []byte, int, error) {
		got = append(got, args)
		return []byte(`{"a":1}`), []byte(stderr), exit, nil
	}}
	if err := s.Start("sda", "", "long"); err != nil {
		t.Fatal(err)
	}
	if err := s.Start("nvme0n1", "nvme", "short"); err != nil {
		t.Fatal(err)
	}
	if err := s.Abort("sda", ""); err != nil {
		t.Fatal(err)
	}
	if _, _, err := s.Report("sda", ""); err != nil {
		t.Fatal(err)
	}
	want := [][]string{{"-t", "long", "/dev/sda"}, {"-t", "short", "-d", "nvme", "/dev/nvme0n1"},
		{"-X", "/dev/sda"}, {"--json", "-x", "/dev/sda"}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("args = %v, want %v", got, want)
	}
	// power_on_time is only in smartctl's output with -A.
	got = nil
	_, _ = s.Status("sda", "")
	_, _ = s.Status("nvme0n1", "nvme")
	if want := [][]string{{"--json", "-c", "-A", "-l", "selftest", "/dev/sda"},
		{"--json", "-c", "-A", "-l", "selftest", "-d", "nvme", "/dev/nvme0n1"}}; !reflect.DeepEqual(got, want) {
		t.Fatalf("status args = %v, want %v", got, want)
	}
	// Health bits in the exit status are not a failure of the command.
	exit = 8
	if err := s.Abort("sda", ""); err != nil {
		t.Fatalf("exit 8: %v", err)
	}
	exit, stderr = 2, "Smartctl open device: /dev/sda failed"
	err := s.Start("sda", "", "long")
	var ce *CommandError
	if !errors.As(err, &ce) || ce.Exit != 2 || !strings.Contains(ce.Stderr, "failed") {
		t.Fatalf("err = %v", err)
	}
	exit, stderr = 4, "Self-test not supported on this device"
	if err := s.Start("sda", "", "long"); !errors.Is(err, ErrNotSupported) {
		t.Fatalf("err = %v", err)
	}
}

func TestSysBusyMD(t *testing.T) {
	dir := t.TempDir()
	write := func(name, action string) {
		p := filepath.Join(dir, name, "md")
		if err := os.MkdirAll(p, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(p, "sync_action"), []byte(action+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("md0", "idle")
	write("md1", "resync")
	b := SysBusy{SysBlock: dir, ZpoolStatus: func(string) (string, error) { return "", errors.New("no zpool") }}
	if busy, _ := b.ArrayBusy("md0"); busy {
		t.Fatalf("idle array reported busy")
	}
	if busy, why := b.ArrayBusy("md1"); !busy || !strings.Contains(why, "resync") {
		t.Fatalf("resync: %v %q", busy, why)
	}
	if busy, _ := b.ArrayBusy("md7"); !busy {
		t.Fatalf("an unreadable state must count as busy")
	}
}

func TestSysBusyZFS(t *testing.T) {
	status := map[string]string{
		"quiet": "  pool: quiet\n state: ONLINE\nscan: scrub repaired 0B in 00:10:00 with 0 errors\n",
		"scrub": "  pool: scrub\n scan: scrub in progress since Tue Dec  1 01:00:00 2026\n",
		"resil": "  pool: resil\n scan: resilver in progress since Tue Dec  1 01:00:00 2026\n",
	}
	b := SysBusy{SysBlock: t.TempDir(), ZpoolStatus: func(p string) (string, error) { return status[p], nil }}
	for pool, want := range map[string]bool{"quiet": false, "scrub": true, "resil": true} {
		if busy, _ := b.ArrayBusy(pool); busy != want {
			t.Errorf("%s: busy = %v, want %v", pool, busy, want)
		}
	}
	if b.Maintenance() {
		t.Fatalf("maintenance on without a source")
	}
	b.MaintenanceOn = func() bool { return true }
	if !b.Maintenance() {
		t.Fatalf("maintenance not read")
	}
}

// A fault that recovers and comes back is reported again.
func TestRecoveredStatusFaultIsReportedAgain(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.r.Step(t0)
	bad := &CommandError{Command: "smartctl", Exit: 2, Stderr: "broken"}
	h.ctl.drives["S1"].statusErr = bad
	if n := len(ofKind(h.r.Step(t0.Add(time.Minute)), "runner_error")); n != 1 {
		t.Fatalf("first failure: %d runner_errors", n)
	}
	h.ctl.drives["S1"].statusErr = nil
	if n := len(ofKind(h.r.Step(t0.Add(2*time.Minute)), "runner_error")); n != 0 {
		t.Fatalf("recovery: %d runner_errors", n)
	}
	h.ctl.drives["S1"].statusErr = bad
	if n := len(ofKind(h.r.Step(t0.Add(3*time.Minute)), "runner_error")); n != 1 {
		t.Fatalf("second failure: %d runner_errors, want it reported again", n)
	}
}

// abortsBetween starts one disk and reports whether it was aborted at each of
// the two offsets from the start.
func limitProbe(t *testing.T, kind string, est time.Duration, mod func(*config.SmartTestsConfig), before, after time.Duration) {
	t.Helper()
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, func(c *config.SmartTestsConfig) {
		c.Type = kind
		if mod != nil {
			mod(c)
		}
	})
	h.ctl.drives["S1"].estimate = est
	h.r.Step(t0)
	h.r.Step(t0.Add(before))
	if h.ctl.count("abort") != 0 {
		t.Fatalf("aborted before %v: %v", before, h.ctl.calls)
	}
	h.r.Step(t0.Add(after))
	if h.ctl.count("abort") != 1 {
		t.Fatalf("not aborted after %v: %v", after, h.ctl.calls)
	}
}

func TestLimitDefaultFactor(t *testing.T) {
	// 2*490m + 1h = 17h20m
	limitProbe(t, "long", 490*time.Minute, nil, 17*time.Hour+19*time.Minute, 17*time.Hour+21*time.Minute)
}

func TestLimitFactorThree(t *testing.T) {
	// 3*490m + 1h = 25h30m
	limitProbe(t, "long", 490*time.Minute, func(c *config.SmartTestsConfig) { c.LimitFactor = 3 },
		25*time.Hour+29*time.Minute, 25*time.Hour+31*time.Minute)
}

func TestLimitExtraApplies(t *testing.T) {
	// 2*490m + 0 = 16h20m
	limitProbe(t, "long", 490*time.Minute, func(c *config.SmartTestsConfig) { c.LimitExtra = 0 },
		16*time.Hour+19*time.Minute, 16*time.Hour+21*time.Minute)
}

func TestLimitFactorStretchesNoEstimateFallback(t *testing.T) {
	// long fallback 24h * 3/2 = 36h
	limitProbe(t, "long", 0, func(c *config.SmartTestsConfig) { c.LimitFactor = 3 },
		35*time.Hour+59*time.Minute, 36*time.Hour+1*time.Minute)
	// short fallback 1h * 3/2 = 1h30m
	limitProbe(t, "short", 0, func(c *config.SmartTestsConfig) { c.LimitFactor = 3 },
		89*time.Minute, 91*time.Minute)
}
