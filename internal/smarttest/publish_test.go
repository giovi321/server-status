package smarttest

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/panopticon"
)

func readTestdata(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func decodeAny(t *testing.T, b []byte) any {
	t.Helper()
	var v any
	if err := json.Unmarshal(b, &v); err != nil {
		t.Fatalf("not JSON: %v\n%s", err, b)
	}
	return v
}

func decodeMap(t *testing.T, b []byte) map[string]any {
	t.Helper()
	m, ok := decodeAny(t, b).(map[string]any)
	if !ok {
		t.Fatalf("not an object: %s", b)
	}
	return m
}

func goldenResult() Result {
	return Result{Run: "2026-12-15T01:00:00Z", Component: "disk-abc123", Device: "sda", Serial: "ABC123",
		Model: "EXAMPLE HDD 12TB", Type: "long", Result: ResultPassed, Detail: "Completed without error",
		Groups:  []string{"md0"},
		Started: time.Date(2026, 12, 15, 1, 0, 30, 0, time.UTC), Ended: time.Date(2026, 12, 15, 19, 42, 10, 0, time.UTC),
		PowerOnHours: 41230}
}

func goldenArrays() []ArrayState {
	return []ArrayState{{Name: "md0", Level: "raid1", State: "clean", SyncAction: "idle", Members: []ArrayMember{
		{Device: "sda", Serial: "ABC123", Role: "active"}, {Device: "sdb", Serial: "DEF456", Role: "active"}}}}
}

func TestResultShape(t *testing.T) {
	body, err := ResultPayload(goldenResult(), readTestdata(t, "report-ata-full.json"), goldenArrays())
	if err != nil {
		t.Fatal(err)
	}
	got, want := decodeAny(t, body), decodeAny(t, readTestdata(t, "result-shape.golden.json"))
	if !reflect.DeepEqual(got, want) {
		gj, _ := json.MarshalIndent(got, "", " ")
		wj, _ := json.MarshalIndent(want, "", " ")
		t.Fatalf("result payload differs from golden\n got %s\nwant %s", gj, wj)
	}
}

// A result without a report or arrays still has the keys a reader expects.
func TestResultWithoutReportKeepsKeys(t *testing.T) {
	r := goldenResult()
	r.Groups = nil
	body, err := ResultPayload(r, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	m := decodeMap(t, body)
	if g, ok := m["groups"].([]any); !ok || len(g) != 0 {
		t.Fatalf("groups %v", m["groups"])
	}
	if a, ok := m["arrays"].([]any); !ok || len(a) != 0 {
		t.Fatalf("arrays %v", m["arrays"])
	}
	if s, ok := m["smartctl"].(map[string]any); !ok || len(s) != 0 {
		t.Fatalf("smartctl %v", m["smartctl"])
	}
	if v, ok := m["lba_first_error"]; !ok || v != nil {
		t.Fatalf("lba_first_error %v", m)
	}
}

func TestResultKeepsFirstFailingLBA(t *testing.T) {
	r := goldenResult()
	r.Result = ResultFailed
	lba := int64(123456)
	r.LBAFirstError = &lba
	body, err := ResultPayload(r, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if v := decodeMap(t, body)["lba_first_error"]; v != float64(123456) {
		t.Fatalf("lba_first_error %v", v)
	}
}

func TestResultInvalidReport(t *testing.T) {
	if _, err := ResultPayload(goldenResult(), json.RawMessage(`{"model_name":`), nil); err == nil {
		t.Fatal("want an error for a report that is not JSON")
	}
}

func table(n int, pad string, key string) []any {
	var out []any
	for i := 1; i <= n; i++ {
		out = append(out, map[string]any{"n": i, key: pad})
	}
	return out
}

func reportWith(t *testing.T, sections map[string]any) json.RawMessage {
	t.Helper()
	b, err := json.Marshal(sections)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func smartctlOf(t *testing.T, body []byte) map[string]any {
	t.Helper()
	s, ok := decodeMap(t, body)["smartctl"].(map[string]any)
	if !ok {
		t.Fatalf("no smartctl in %s", body)
	}
	return s
}

func tableLen(t *testing.T, v any, path ...string) int {
	t.Helper()
	for _, p := range path {
		m, ok := v.(map[string]any)
		if !ok {
			return -1
		}
		v = m[p]
	}
	l, ok := v.([]any)
	if !ok {
		return -1
	}
	return len(l)
}

func TestResultErrorLogsKeepEightNewest(t *testing.T) {
	rep := reportWith(t, map[string]any{
		"serial_number":                     "ABC123",
		"ata_smart_error_log":               map[string]any{"summary": map[string]any{"count": 30, "table": table(30, "x", "p")}},
		"nvme_error_information_log":        map[string]any{"size": 64, "unread": 0, "table": table(20, "x", "p")},
		"ata_smart_self_test_log":           map[string]any{"standard": map[string]any{"count": 30, "table": table(30, "x", "p")}},
		"nvme_self_test_log":                map[string]any{"table": table(30, "x", "p")},
		"nvme_smart_health_information_log": map[string]any{"critical_warning": 0},
	})
	body, err := ResultPayload(goldenResult(), rep, nil)
	if err != nil {
		t.Fatal(err)
	}
	s := smartctlOf(t, body)
	if n := tableLen(t, s, "ata_smart_error_log", "summary", "table"); n != 8 {
		t.Fatalf("ata error entries %d, want 8", n)
	}
	if n := tableLen(t, s, "nvme_error_information_log", "table"); n != 8 {
		t.Fatalf("nvme error entries %d, want 8", n)
	}
	// Below the cap the self-test logs stay whole.
	if n := tableLen(t, s, "ata_smart_self_test_log", "standard", "table"); n != 30 {
		t.Fatalf("self-test entries %d, want 30", n)
	}
	first := s["ata_smart_error_log"].(map[string]any)["summary"].(map[string]any)["table"].([]any)[0].(map[string]any)["n"]
	if first != float64(1) {
		t.Fatalf("kept entries are not the first (newest) ones: %v", first)
	}
}

func TestResultCap64KiB(t *testing.T) {
	fat := strings.Repeat("e", 12000)

	// Fat error log entries go first; the self-test log stays whole.
	rep := reportWith(t, map[string]any{
		"serial_number":           "ABC123",
		"smart_status":            map[string]any{"passed": true},
		"ata_smart_error_log":     map[string]any{"summary": map[string]any{"count": 8, "table": table(8, fat, "msg")}},
		"ata_smart_self_test_log": map[string]any{"standard": map[string]any{"count": 30, "table": table(30, "ok", "msg")}},
	})
	body, err := ResultPayload(goldenResult(), rep, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(body) > MaxResultBytes {
		t.Fatalf("payload %d bytes, cap %d", len(body), MaxResultBytes)
	}
	s := smartctlOf(t, body)
	if n := tableLen(t, s, "ata_smart_error_log", "summary", "table"); n > 0 {
		t.Fatalf("error log still has %d entries", n)
	}
	if c := s["ata_smart_error_log"].(map[string]any)["summary"].(map[string]any)["count"]; c != float64(8) {
		t.Fatalf("error log count lost: %v", c)
	}
	if n := tableLen(t, s, "ata_smart_self_test_log", "standard", "table"); n != 30 {
		t.Fatalf("self-test log cut to %d before it had to be", n)
	}

	// Fat entries in both: the error log is cut, then the self-test log to its 10 newest.
	rep = reportWith(t, map[string]any{
		"serial_number":           "ABC123",
		"ata_smart_error_log":     map[string]any{"summary": map[string]any{"count": 8, "table": table(8, fat, "msg")}},
		"ata_smart_self_test_log": map[string]any{"standard": map[string]any{"count": 30, "table": table(30, strings.Repeat("s", 3000), "msg")}},
	})
	body, err = ResultPayload(goldenResult(), rep, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(body) > MaxResultBytes {
		t.Fatalf("payload %d bytes, cap %d", len(body), MaxResultBytes)
	}
	s = smartctlOf(t, body)
	if n := tableLen(t, s, "ata_smart_error_log", "summary", "table"); n > 0 {
		t.Fatalf("error log still has %d entries", n)
	}
	if n := tableLen(t, s, "ata_smart_self_test_log", "standard", "table"); n != 10 {
		t.Fatalf("self-test entries %d, want 10", n)
	}
	tbl := s["ata_smart_self_test_log"].(map[string]any)["standard"].(map[string]any)["table"].([]any)
	if tbl[0].(map[string]any)["n"] != float64(1) || tbl[9].(map[string]any)["n"] != float64(10) {
		t.Fatalf("kept entries are not the 10 newest: %v", tbl)
	}

	// A payload that is already small is left alone.
	body, err = ResultPayload(goldenResult(), readTestdata(t, "report-ata-full.json"), nil)
	if err != nil || len(body) > MaxResultBytes {
		t.Fatalf("small payload: %v %d", err, len(body))
	}
}

// Whatever the report holds, the payload never goes past the cap.
func TestResultCapHoldsForAnyReport(t *testing.T) {
	huge := strings.Repeat("a", 80000)
	rep := reportWith(t, map[string]any{
		"serial_number":        "ABC123",
		"model_name":           "EXAMPLE HDD",
		"smart_status":         map[string]any{"passed": true},
		"ata_smart_attributes": map[string]any{"table": table(1, huge, "name")},
	})
	body, err := ResultPayload(goldenResult(), rep, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(body) > MaxResultBytes {
		t.Fatalf("payload %d bytes", len(body))
	}
	if s := smartctlOf(t, body); s["serial_number"] != "ABC123" || s["smart_status"] == nil {
		t.Fatalf("identity sections lost: %v", s)
	}
}

func TestArraysFromTopology(t *testing.T) {
	// md0 on two partitions, a ZFS mirror on two disks.
	raw := `{"v":1,"complete":true,"devices":[
	 {"id":"sda","type":"disk","serial":"ABC123"},{"id":"sdb","type":"disk","serial":"DEF456"},
	 {"id":"sdc","type":"disk","serial":"GHI789"},{"id":"sdd","type":"disk","serial":"JKL012"},
	 {"id":"sda1","type":"part","parents":["sda"]},{"id":"sdb1","type":"part","parents":["sdb"]},
	 {"id":"md0","type":"raid1","parents":["sda1","sdb1"],"md":{"level":"raid1","state":"clean",
	   "members":[{"id":"sda1","slot":0,"role":"active"},{"id":"sdb1","slot":1,"role":"spare"}]}},
	 {"id":"zfs:tank/mirror-0","type":"vdev","vdev":"mirror","parents":["sdc","sdd"],"zfs":{"state":"ONLINE"}}
	],"zfs_devices":[
	 {"vdev":"zfs:tank/mirror-0","id":"sdc","path":"/dev/x","state":"ONLINE"},
	 {"vdev":"zfs:tank/mirror-0","id":"sdd","path":"/dev/y","state":"DEGRADED"}]}`
	var p panopticon.StoragePayload
	if err := json.Unmarshal([]byte(raw), &p); err != nil {
		t.Fatal(err)
	}
	syncAct := func(name string) string {
		if name == "md0" {
			return "idle"
		}
		return ""
	}
	got := ArraysFor(p, []string{"md0", "zfs:tank/mirror-0", "gone"}, syncAct)
	want := []ArrayState{
		{Name: "md0", Level: "raid1", State: "clean", SyncAction: "idle", Members: []ArrayMember{
			{Device: "sda", Serial: "ABC123", Role: "active"}, {Device: "sdb", Serial: "DEF456", Role: "spare"}}},
		{Name: "zfs:tank/mirror-0", Level: "mirror", State: "ONLINE", Members: []ArrayMember{
			{Device: "sdc", Serial: "GHI789", Role: "online"}, {Device: "sdd", Serial: "JKL012", Role: "degraded"}}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("arrays\n got %+v\nwant %+v", got, want)
	}
	if ArraysFor(p, nil, syncAct) == nil {
		t.Fatal("no groups must give an empty list, not nil")
	}
}

// ---- publisher ----

var errDown = errors.New("broker down")

type outMsg struct {
	Kind      string // result, event, state
	Component string
	Body      []byte
}

type fakeOut struct {
	mu       sync.Mutex
	up       bool
	msgs     []outMsg
	panicNow bool
	// panicEvents makes every event publish panic.
	panicEvents bool
}

func newOut() *fakeOut { return &fakeOut{up: true} }

func (f *fakeOut) put(kind, comp string, body []byte) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.panicEvents && kind == "event" {
		panic("transport exploded again")
	}
	if f.panicNow && kind == "event" {
		f.panicNow = false
		panic("transport exploded")
	}
	if !f.up {
		return errDown
	}
	f.msgs = append(f.msgs, outMsg{kind, comp, append([]byte(nil), body...)})
	return nil
}
func (f *fakeOut) Result(c string, b []byte) error { return f.put("result", c, b) }
func (f *fakeOut) Event(b []byte) error            { return f.put("event", "", b) }
func (f *fakeOut) State(b []byte) error            { return f.put("state", "", b) }

func (f *fakeOut) of(kind string) []outMsg {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []outMsg
	for _, m := range f.msgs {
		if m.Kind == kind {
			out = append(out, m)
		}
	}
	return out
}

func (f *fakeOut) events(t *testing.T) []map[string]any {
	var out []map[string]any
	for _, m := range f.of("event") {
		out = append(out, decodeMap(t, m.Body))
	}
	return out
}

func (f *fakeOut) eventsOf(t *testing.T, name string) []map[string]any {
	var out []map[string]any
	for _, e := range f.events(t) {
		if e["event"] == name {
			out = append(out, e)
		}
	}
	return out
}

func (f *fakeOut) lastState(t *testing.T) map[string]any {
	s := f.of("state")
	if len(s) == 0 {
		t.Fatal("no state published")
	}
	return decodeMap(t, s[len(s)-1].Body)
}

func (f *fakeOut) setUp(up bool) {
	f.mu.Lock()
	f.up = up
	f.mu.Unlock()
}

type memResults struct {
	mu    sync.Mutex
	un    []Result
	saves int
}

func (m *memResults) Unpublished() []Result {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]Result(nil), m.un...)
}
func (m *memResults) SetUnpublished(rs []Result) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.un = append([]Result(nil), rs...)
}
func (m *memResults) Save(State) error { m.mu.Lock(); m.saves++; m.mu.Unlock(); return nil }

type pubHarness struct {
	*harness
	out *fakeOut
	res ResultStore
	pub *Publisher
	log []string
}

func newPubHarness(t *testing.T, mod func(*config.SmartTestsConfig)) *pubHarness {
	t.Helper()
	h := mirror2(t, mod)
	ph := &pubHarness{harness: h, out: newOut(), res: &memResults{}}
	ph.pub = NewPublisher(h.r, ph.res, ph.out)
	ph.pub.Syslog = func(s string) { ph.log = append(ph.log, s) }
	ph.pub.SyncAction = func(string) string { return "idle" }
	return ph
}

// runToFinish drives a mirror of two disks through a whole run.
func (ph *pubHarness) runToFinish(t *testing.T) {
	t.Helper()
	ph.pub.Tick(t0)
	ph.ctl.end("S1", "passed", 1010, nil)
	ph.pub.Tick(t0.Add(time.Minute))
	ph.ctl.end("S2", "passed", 1020, nil)
	ph.pub.Tick(t0.Add(2 * time.Minute))
}

func TestResultsRetainedPerComponent(t *testing.T) {
	ph := newPubHarness(t, nil)
	ph.runToFinish(t)
	res := ph.out.of("result")
	if len(res) != 2 || res[0].Component != "disk-s1" || res[1].Component != "disk-s2" {
		t.Fatalf("results %+v", res)
	}
	m := decodeMap(t, res[0].Body)
	if m["v"] != float64(1) || m["result"] != "passed" || m["run"] != t0.Format(time.RFC3339) ||
		m["serial"] != "S1" || m["device"] != "sda" {
		t.Fatalf("payload %v", m)
	}
	if arr, _ := m["arrays"].([]any); len(arr) != 1 || arr[0].(map[string]any)["name"] != "md0" {
		t.Fatalf("arrays %v", m["arrays"])
	}
	// The drive's report was read after the test and reached the payload.
	if s, _ := m["smartctl"].(map[string]any); s["serial_number"] != "S1" {
		t.Fatalf("smartctl %v", m["smartctl"])
	}
	if left := ph.res.Unpublished(); len(left) != 0 {
		t.Fatalf("published results still kept: %+v", left)
	}
}

func TestEventShapes(t *testing.T) {
	ph := newPubHarness(t, nil)
	ph.pub.Tick(t0)
	ph.pub.Tick(t0.Add(time.Second)) // the same deferral again: still one event
	ph.ctl.end("S1", "passed", 1010, nil)
	ph.pub.Tick(t0.Add(time.Minute))
	ph.ctl.end("S2", "passed", 1020, nil)
	ph.pub.Tick(t0.Add(2 * time.Minute))

	var names []string
	for _, e := range ph.out.events(t) {
		if e["v"] != float64(1) || e["at"] == nil {
			t.Fatalf("event without v or at: %v", e)
		}
		names = append(names, e["event"].(string))
	}
	want := []string{"run_started", "test_started", "test_deferred", "test_finished", "test_started", "test_finished", "run_finished"}
	if !reflect.DeepEqual(names, want) {
		t.Fatalf("events %v, want %v", names, want)
	}
	rs := ph.out.eventsOf(t, "run_started")[0]
	if rs["run"] != t0.Format(time.RFC3339) || !reflect.DeepEqual(rs["disks"], []any{"disk-s1", "disk-s2"}) {
		t.Fatalf("run_started %v", rs)
	}
	ts := ph.out.eventsOf(t, "test_started")[0]
	if ts["component"] != "disk-s1" || ts["device"] != "sda" || ts["type"] != "long" || ts["estimate"] != float64(600) {
		t.Fatalf("test_started %v", ts)
	}
	td := ph.out.eventsOf(t, "test_deferred")[0]
	if td["component"] != "disk-s2" || td["reason"] != ReasonGroup {
		t.Fatalf("test_deferred %v", td)
	}
	tf := ph.out.eventsOf(t, "test_finished")[0]
	if tf["component"] != "disk-s1" || tf["result"] != "passed" {
		t.Fatalf("test_finished %v", tf)
	}
	rf := ph.out.eventsOf(t, "run_finished")[0]
	if !reflect.DeepEqual(rf["counts"], map[string]any{"passed": float64(2)}) {
		t.Fatalf("run_finished %v", rf)
	}
	for _, m := range ph.out.of("event") {
		if m.Component != "" {
			t.Fatalf("event %+v", m)
		}
	}
}

func TestStateTopic(t *testing.T) {
	ph := newPubHarness(t, nil)
	ph.ctl.drives["S1"].remaining = 40
	ph.pub.Tick(t0)
	st := ph.out.lastState(t)
	if st["v"] != float64(1) || st["enabled"] != true || st["at"] == nil {
		t.Fatalf("state %v", st)
	}
	if st["next_run"] != "2027-01-01T01:00:00Z" {
		t.Fatalf("next_run %v", st["next_run"])
	}
	if v, ok := st["last_error"]; !ok || v != nil {
		t.Fatalf("last_error %v", v)
	}
	run := st["run"].(map[string]any)
	if run["id"] != t0.Format(time.RFC3339) || run["state"] != "running" {
		t.Fatalf("run %v", run)
	}
	disks := run["disks"].([]any)
	d0, d1 := disks[0].(map[string]any), disks[1].(map[string]any)
	if d0["component"] != "disk-s1" || d0["state"] != "testing" || d0["progress"] == nil {
		t.Fatalf("disk 0 %v", d0)
	}
	if d1["component"] != "disk-s2" || d1["state"] != "waiting" || d1["reason"] != ReasonGroup {
		t.Fatalf("disk 1 %v", d1)
	}

	// Unchanged state is not published again; a change is.
	ph.pub.Tick(t0.Add(time.Second)) // the first poll moves the progress
	n := len(ph.out.of("state"))
	ph.pub.Tick(t0.Add(2 * time.Second))
	if got := len(ph.out.of("state")); got != n {
		t.Fatalf("state republished without a change: %d -> %d\n%s\n%s", n, got, ph.out.of("state")[0].Body, ph.out.of("state")[1].Body)
	}
	ph.ctl.end("S1", "passed", 1010, nil)
	ph.pub.Tick(t0.Add(time.Minute))
	if got := len(ph.out.of("state")); got == n {
		t.Fatal("state not republished after a change")
	}

	// On connect it goes out again, unchanged.
	n = len(ph.out.of("state"))
	ph.pub.Connected()
	ph.pub.Tick(t0.Add(70 * time.Second))
	if got := len(ph.out.of("state")); got != n+1 {
		t.Fatalf("state not republished on connect: %d -> %d", n, got)
	}
}

func TestStateWithoutRun(t *testing.T) {
	ph := newPubHarness(t, nil)
	ph.pub.Tick(t0.Add(-48 * time.Hour)) // outside the window: no run
	st := ph.out.lastState(t)
	if v, ok := st["run"]; !ok || v != nil {
		t.Fatalf("run %v", v)
	}
}

func TestRunnerErrorPayloadAndSyslog(t *testing.T) {
	ph := newPubHarness(t, nil)
	long := strings.Repeat("x", 3000)
	ph.ctl.drives["S1"].startErr = &CommandError{Command: "smartctl -t long /dev/sda", Exit: 2, Stderr: long}
	ph.pub.Tick(t0)
	errs := ph.out.eventsOf(t, "runner_error")
	if len(errs) != 1 {
		t.Fatalf("runner_error events %v", ph.out.events(t))
	}
	e := errs[0]
	if e["stage"] != "start" || e["component"] != "disk-s1" || e["command"] != "smartctl -t long /dev/sda" || e["exit"] != float64(2) {
		t.Fatalf("runner_error %v", e)
	}
	if s := e["stderr"].(string); len(s) != 1000 {
		t.Fatalf("stderr %d bytes, want 1000", len(s))
	}
	if len(ph.log) != 1 || !strings.Contains(ph.log[0], "start") || !strings.Contains(ph.log[0], "disk-s1") ||
		!strings.Contains(ph.log[0], "smartctl -t long /dev/sda") {
		t.Fatalf("syslog %q", ph.log)
	}
	// The disk got the result error and the result went out.
	var found bool
	for _, m := range ph.out.of("result") {
		if m.Component == "disk-s1" && decodeMap(t, m.Body)["result"] == "error" {
			found = true
		}
	}
	if !found {
		t.Fatalf("no error result for disk-s1: %v", ph.out.of("result"))
	}
}

func TestRunnerErrorSetsLastError(t *testing.T) {
	ph := newPubHarness(t, nil)
	ph.ctl.drives["S1"].startErr = errors.New("cannot start")
	ph.runToFinish(t)
	if st := ph.out.lastState(t); st["last_error"] == nil || !strings.Contains(st["last_error"].(string), "cannot start") {
		t.Fatalf("last_error %v", st["last_error"])
	}
	if st := ph.out.lastState(t); st["run"].(map[string]any)["state"] != "finished" {
		t.Fatalf("run %v", st["run"])
	}
	// The next window runs clean and clears it.
	ph.ctl.drives["S1"].startErr = nil
	next := time.Date(2027, time.January, 1, 1, 0, 0, 0, time.UTC)
	ph.pub.Tick(next)
	ph.ctl.end("S1", "passed", 1100, nil)
	ph.pub.Tick(next.Add(time.Minute))
	ph.ctl.end("S2", "passed", 1110, nil)
	ph.pub.Tick(next.Add(2 * time.Minute))
	if st := ph.out.lastState(t); st["last_error"] != nil {
		t.Fatalf("last_error not cleared by a clean run: %v", st["last_error"])
	}
}

func TestPanicRecovered(t *testing.T) {
	ph := newPubHarness(t, nil)
	ph.ctl.panics = true
	ph.pub.Tick(t0) // must not panic
	errs := ph.out.eventsOf(t, "runner_error")
	if len(errs) != 1 || errs[0]["stage"] != "panic" || !strings.Contains(errs[0]["stderr"].(string), "boom") {
		t.Fatalf("runner_error %v", errs)
	}
	if len(ph.log) != 1 || !strings.Contains(ph.log[0], "panic") {
		t.Fatalf("syslog %q", ph.log)
	}
	if st := ph.out.lastState(t); st["last_error"] == nil {
		t.Fatalf("last_error not set: %v", st)
	}
	// The runner carries on at the next tick.
	ph.ctl.panics = false
	ph.pub.Tick(t0.Add(time.Minute))
	if len(ph.out.eventsOf(t, "test_started")) != 1 {
		t.Fatalf("runner did not restart: %v", ph.out.events(t))
	}
}

// A panic in the publisher itself (here the transport) is recovered too.
func TestPublisherPanicRecovered(t *testing.T) {
	ph := newPubHarness(t, nil)
	ph.out.panicNow = true
	ph.pub.Tick(t0) // must not panic
	if len(ph.log) == 0 || !strings.Contains(ph.log[0], "panic") {
		t.Fatalf("syslog %q", ph.log)
	}
	ph.pub.Tick(t0.Add(time.Minute))
	if len(ph.out.of("state")) == 0 {
		t.Fatal("publisher did not carry on")
	}
}

func newFilePubHarness(t *testing.T, dir string) (*pubHarness, *FileStore) {
	t.Helper()
	h := mirror2(t, nil)
	fs := &FileStore{Dir: dir}
	h.r = NewRunner(h.cfg, time.UTC, h.src, h.ctl, h.busy, fs)
	ph := &pubHarness{harness: h, out: newOut(), res: fs}
	ph.pub = NewPublisher(h.r, fs, ph.out)
	ph.pub.ResultsDir = filepath.Join(dir, "smart-results")
	ph.pub.Syslog = func(s string) { ph.log = append(ph.log, s) }
	ph.pub.SyncAction = func(string) string { return "idle" }
	return ph, fs
}

// With the broker down a result is kept in the state file; after a restart
// and a reconnect it is published.
func TestUnpublishedResultsSentOnReconnect(t *testing.T) {
	dir := t.TempDir()
	ph, _ := newFilePubHarness(t, dir)
	ph.out.setUp(false)
	ph.pub.Tick(t0)
	ph.ctl.end("S1", "passed", 1010, nil)
	ph.pub.Tick(t0.Add(time.Minute))
	if n := len(ph.out.of("result")); n != 0 {
		t.Fatalf("%d results reached a broker that is down", n)
	}
	if left := ph.res.Unpublished(); len(left) != 1 || left[0].Component != "disk-s1" {
		t.Fatalf("unpublished %+v", left)
	}
	// The state file holds it already.
	if rs, ok, err := LoadState(dir); err != nil || !ok || len(rs.Unpublished) != 1 {
		t.Fatalf("state file: %v %v %+v", err, ok, rs.Unpublished)
	}

	// Same process: the broker comes back.
	ph.out.setUp(true)
	ph.pub.Connected()
	ph.pub.Tick(t0.Add(2 * time.Minute))
	res := ph.out.of("result")
	if len(res) != 1 || res[0].Component != "disk-s1" || decodeMap(t, res[0].Body)["result"] != "passed" {
		t.Fatalf("results after reconnect %+v", res)
	}
	if s, _ := decodeMap(t, res[0].Body)["smartctl"].(map[string]any); s["serial_number"] != "S1" {
		t.Fatalf("report lost on the retry: %v", s)
	}
	if left := ph.res.Unpublished(); len(left) != 0 {
		t.Fatalf("still kept after publishing: %+v", left)
	}
	if rs, _, _ := LoadState(dir); len(rs.Unpublished) != 0 {
		t.Fatalf("state file still lists them: %+v", rs.Unpublished)
	}
}

func TestUnpublishedResultsSurviveRestart(t *testing.T) {
	dir := t.TempDir()
	ph, _ := newFilePubHarness(t, dir)
	ph.out.setUp(false)
	ph.pub.Tick(t0)
	ph.ctl.end("S1", "passed", 1010, nil)
	ph.pub.Tick(t0.Add(time.Minute))

	// A new process: fresh store, runner and publisher over the same directory.
	h2 := mirror2(t, nil)
	fs2 := &FileStore{Dir: dir}
	h2.r = NewRunner(h2.cfg, time.UTC, h2.src, h2.ctl, h2.busy, fs2)
	out2 := newOut()
	pub2 := NewPublisher(h2.r, fs2, out2)
	pub2.ResultsDir = filepath.Join(dir, "smart-results")
	pub2.Syslog = func(string) {}
	pub2.Connected()
	pub2.Tick(t0.Add(3 * time.Minute))
	res := out2.of("result")
	if len(res) != 1 || res[0].Component != "disk-s1" {
		t.Fatalf("results after restart %+v", res)
	}
	m := decodeMap(t, res[0].Body)
	if m["result"] != "passed" || m["run"] != t0.Format(time.RFC3339) || m["serial"] != "S1" {
		t.Fatalf("payload %v", m)
	}
	if left := fs2.Unpublished(); len(left) != 0 {
		t.Fatalf("still kept: %+v", left)
	}
}

// A broker that is down for one result and up for the next keeps the order.
func TestUnpublishedKeptInOrder(t *testing.T) {
	ph := newPubHarness(t, nil)
	ph.out.setUp(false)
	ph.runToFinish(t)
	if left := ph.res.Unpublished(); len(left) != 2 || left[0].Component != "disk-s1" || left[1].Component != "disk-s2" {
		t.Fatalf("unpublished %+v", left)
	}
	ph.out.setUp(true)
	ph.pub.Tick(t0.Add(3 * time.Minute))
	res := ph.out.of("result")
	if len(res) != 2 || res[0].Component != "disk-s1" || res[1].Component != "disk-s2" {
		t.Fatalf("results %+v", res)
	}
}

func TestDisabledPublishesNothing(t *testing.T) {
	ph := newPubHarness(t, func(c *config.SmartTestsConfig) { c.Enabled = false })
	ph.pub.Connected()
	ph.pub.Tick(t0)
	ph.pub.Tick(t0.Add(time.Minute))
	if len(ph.out.msgs) != 0 || len(ph.log) != 0 || ph.ctl.count("start") != 0 {
		t.Fatalf("disabled agent published %+v / %q", ph.out.msgs, ph.log)
	}
}

// Without a transport (Panopticon off) tests still run, and no results pile
// up for a publisher that does not exist.
func TestNoTransportKeepsNothing(t *testing.T) {
	h := mirror2(t, nil)
	res := &memResults{}
	pub := NewPublisher(h.r, res, nil)
	pub.Tick(t0)
	h.ctl.end("S1", "passed", 1010, nil)
	pub.Tick(t0.Add(time.Minute))
	if h.ctl.count("start") != 2 {
		t.Fatalf("calls %v", h.ctl.calls)
	}
	if left := res.Unpublished(); len(left) != 0 {
		t.Fatalf("unpublished %+v", left)
	}
}

func TestSyslogLineForTheErrorEvenWithoutTransport(t *testing.T) {
	h := mirror2(t, nil)
	h.ctl.drives["S1"].startErr = errors.New("cannot start")
	var log []string
	pub := NewPublisher(h.r, &memResults{}, nil)
	pub.Syslog = func(s string) { log = append(log, s) }
	pub.Tick(t0)
	if len(log) != 1 || !strings.Contains(log[0], "cannot start") {
		t.Fatalf("syslog %q", log)
	}
}

func TestResultPayloadErrorIsReported(t *testing.T) {
	ph := newPubHarness(t, nil)
	ph.ctl.reportJSON = json.RawMessage(`{"serial_number":`)
	ph.pub.Tick(t0)
	ph.ctl.end("S1", "passed", 1010, nil)
	ph.pub.Tick(t0.Add(time.Minute))
	errs := ph.out.eventsOf(t, "runner_error")
	if len(errs) != 1 || errs[0]["stage"] != "result" || errs[0]["component"] != "disk-s1" {
		t.Fatalf("runner_error %v", errs)
	}
	// The result still goes out, without the report.
	res := ph.out.of("result")
	if len(res) != 1 || decodeMap(t, res[0].Body)["result"] != "passed" {
		t.Fatalf("results %+v", res)
	}
}

func TestTickInterval(t *testing.T) {
	cases := []struct {
		stagger, poll, want time.Duration
	}{
		{30 * time.Second, 10 * time.Minute, 30 * time.Second},
		{20 * time.Minute, 10 * time.Minute, 10 * time.Minute},
		{0, 10 * time.Minute, 10 * time.Minute},
		{30 * time.Second, 0, 30 * time.Second},
		{0, 0, 30 * time.Second},
		{10 * time.Millisecond, time.Hour, time.Second},
	}
	for _, c := range cases {
		got := TickInterval(config.SmartTestsConfig{Stagger: c.stagger, PollInterval: c.poll})
		if got != c.want {
			t.Errorf("stagger %v poll %v: %v, want %v", c.stagger, c.poll, got, c.want)
		}
	}
}

// ---- maintenance topic ----

func TestMaintenanceState(t *testing.T) {
	now := time.Date(2026, 12, 1, 3, 0, 0, 0, time.UTC)
	m := &MaintenanceState{Now: func() time.Time { return now }}
	// Panopticon off or the topic absent: no message ever arrives.
	if m.On() {
		t.Fatal("maintenance on before any message")
	}
	for _, c := range []struct {
		name, body string
		want       bool
	}{
		{"on until later", `{"v":1,"on":true,"at":"2026-12-01T02:00:00Z","until":"2026-12-01T04:00:00Z"}`, true},
		{"on, until passed", `{"v":1,"on":true,"at":"2026-12-01T00:00:00Z","until":"2026-12-01T02:00:00Z"}`, false},
		{"on without until", `{"v":1,"on":true,"at":"2026-12-01T02:00:00Z"}`, true},
		{"off", `{"v":1,"on":false,"at":"2026-12-01T02:30:00Z"}`, false},
		{"on again", `{"v":1,"on":true,"until":"2026-12-01T04:00:00Z"}`, true},
		{"cleared", ``, false},
		{"on again 2", `{"v":1,"on":true,"until":"2026-12-01T04:00:00Z"}`, true},
		{"not JSON", `nonsense`, false},
	} {
		m.Set([]byte(c.body))
		if got := m.On(); got != c.want {
			t.Errorf("%s: On() = %v, want %v", c.name, got, c.want)
		}
	}
	// The window ends by itself.
	m.Set([]byte(`{"v":1,"on":true,"until":"2026-12-01T04:00:00Z"}`))
	now = now.Add(2 * time.Hour)
	if m.On() {
		t.Fatal("still on after until")
	}
	// A payload from a newer contract is ignored as a whole.
	m.Set([]byte(`{"v":2,"on":true}`))
	if m.On() {
		t.Fatal("v 2 payload acted on")
	}
}

// With the broker up and Panopticon off the retained maintenance topic is
// never read: the runner's maintenance check passes and a test starts.
func TestPanopticonOffMaintenanceCheckPasses(t *testing.T) {
	// No arrays, so no sysfs reads; MaintenanceOn is nil, as with Panopticon off.
	h := newHarness(t, map[string]string{"sda": "S1", "sdb": "S2"}, nil, nil)
	b := SysBusy{}
	if b.Maintenance() {
		t.Fatal("maintenance reported with no topic")
	}
	r := NewRunner(h.cfg, time.UTC, h.src, h.ctl, b, h.store)
	r.Step(t0)
	if h.ctl.count("start") == 0 {
		t.Fatalf("maintenance check held a test back: %v", h.ctl.calls)
	}
}

func TestMaintenanceStateFeedsTheRunner(t *testing.T) {
	h := mirror2(t, nil)
	m := &MaintenanceState{Now: func() time.Time { return t0 }}
	m.Set([]byte(`{"v":1,"on":true,"until":"2026-12-01T04:00:00Z"}`))
	r := NewRunner(h.cfg, time.UTC, h.src, h.ctl, SysBusy{MaintenanceOn: m.On}, h.store)
	evs := r.Step(t0)
	if h.ctl.count("start") != 0 || len(ofKind(evs, "test_deferred")) == 0 {
		t.Fatalf("test started in maintenance: %v %v", h.ctl.calls, kinds(evs))
	}
}

// ---- fix round: kept reports, per-run faults, deduplicated panics ----

// restart builds a new publisher over the same state directory, as after a
// restart of the agent.
func restart(t *testing.T, dir string) (*Publisher, *fakeOut, *FileStore) {
	t.Helper()
	h2 := mirror2(t, nil)
	fs2 := &FileStore{Dir: dir}
	h2.r = NewRunner(h2.cfg, time.UTC, h2.src, h2.ctl, h2.busy, fs2)
	out2 := newOut()
	pub2 := NewPublisher(h2.r, fs2, out2)
	pub2.ResultsDir = filepath.Join(dir, "smart-results")
	pub2.Syslog = func(string) {}
	pub2.SyncAction = func(string) string { return "idle" }
	return pub2, out2, fs2
}

// A result kept while the broker is down and across a restart goes out with
// its report, and its file is gone afterwards.
func TestKeptResultKeepsItsReportAcrossRestart(t *testing.T) {
	dir := t.TempDir()
	ph, _ := newFilePubHarness(t, dir)
	ph.out.setUp(false)
	ph.pub.Tick(t0)
	ph.ctl.end("S1", "passed", 1010, nil)
	ph.pub.Tick(t0.Add(time.Minute))

	files, _ := filepath.Glob(filepath.Join(dir, "smart-results", "*.json"))
	if len(files) != 1 {
		t.Fatalf("result files %v", files)
	}
	if fi, err := os.Stat(files[0]); err != nil || fi.Mode().Perm() != 0o600 {
		t.Fatalf("file mode %v %v", fi, err)
	}
	if fi, err := os.Stat(filepath.Join(dir, "smart-results")); err != nil || fi.Mode().Perm() != 0o700 {
		t.Fatalf("dir mode %v %v", fi, err)
	}

	pub2, out2, _ := restart(t, dir)
	pub2.Connected()
	pub2.Tick(t0.Add(3 * time.Minute))
	res := out2.of("result")
	if len(res) != 1 {
		t.Fatalf("results %+v", res)
	}
	m := decodeMap(t, res[0].Body)
	s, _ := m["smartctl"].(map[string]any)
	if s["serial_number"] != "S1" {
		t.Fatalf("report lost across the restart: %v", s)
	}
	if _, has := m["report_lost"]; has {
		t.Fatalf("report_lost set on an intact report: %v", m)
	}
	if arr, _ := m["arrays"].([]any); len(arr) != 1 {
		t.Fatalf("arrays %v", m["arrays"])
	}
	if left, _ := filepath.Glob(filepath.Join(dir, "smart-results", "*.json")); len(left) != 0 {
		t.Fatalf("file kept after publishing: %v", left)
	}
}

// The file stays while the broker does not take the result.
func TestKeptResultFileStaysUntilPublished(t *testing.T) {
	dir := t.TempDir()
	ph, _ := newFilePubHarness(t, dir)
	ph.out.setUp(false)
	ph.pub.Tick(t0)
	ph.ctl.end("S1", "passed", 1010, nil)
	ph.pub.Tick(t0.Add(time.Minute))
	ph.pub.Tick(t0.Add(2 * time.Minute))
	if files, _ := filepath.Glob(filepath.Join(dir, "smart-results", "*.json")); len(files) != 1 {
		t.Fatalf("files %v", files)
	}
}

// With the file gone the result is rebuilt from the live topology and marked.
func TestMissingReportFileMarksReportLost(t *testing.T) {
	dir := t.TempDir()
	ph, _ := newFilePubHarness(t, dir)
	ph.out.setUp(false)
	ph.pub.Tick(t0)
	ph.ctl.end("S1", "passed", 1010, nil)
	ph.pub.Tick(t0.Add(time.Minute))
	files, _ := filepath.Glob(filepath.Join(dir, "smart-results", "*.json"))
	for _, f := range files {
		if err := os.Remove(f); err != nil {
			t.Fatal(err)
		}
	}

	pub2, out2, _ := restart(t, dir)
	pub2.Connected()
	pub2.Tick(t0.Add(3 * time.Minute))
	res := out2.of("result")
	if len(res) != 1 {
		t.Fatalf("results %+v", res)
	}
	m := decodeMap(t, res[0].Body)
	if m["report_lost"] != true || m["result"] != "passed" {
		t.Fatalf("payload %v", m)
	}
	arr, _ := m["arrays"].([]any)
	if len(arr) != 1 || arr[0].(map[string]any)["name"] != "md0" {
		t.Fatalf("arrays not rebuilt from the topology: %v", m["arrays"])
	}
}

// A file that cannot be read is the same as a missing one.
func TestUnreadableReportFileMarksReportLost(t *testing.T) {
	dir := t.TempDir()
	ph, _ := newFilePubHarness(t, dir)
	ph.out.setUp(false)
	ph.pub.Tick(t0)
	ph.ctl.end("S1", "passed", 1010, nil)
	ph.pub.Tick(t0.Add(time.Minute))
	files, _ := filepath.Glob(filepath.Join(dir, "smart-results", "*.json"))
	for _, f := range files {
		if err := os.WriteFile(f, []byte("{not json"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	pub2, out2, _ := restart(t, dir)
	pub2.Connected()
	pub2.Tick(t0.Add(3 * time.Minute))
	res := out2.of("result")
	if len(res) != 1 || decodeMap(t, res[0].Body)["report_lost"] != true {
		t.Fatalf("results %+v", res)
	}
}

// Every unpublished result is kept and sent oldest first: a failure followed
// by a pass of the same disk reaches Panopticon as both.
func TestResultFilesBoundedPerComponent(t *testing.T) {
	dir := t.TempDir()
	ph, _ := newFilePubHarness(t, dir)
	ph.out.setUp(false)
	ph.pub.Tick(t0)
	ph.ctl.end("S1", "failed", 1010, nil)
	ph.pub.Tick(t0.Add(time.Minute))
	ph.ctl.end("S2", "passed", 1020, nil)
	ph.pub.Tick(t0.Add(2 * time.Minute))
	next := time.Date(2027, time.January, 1, 1, 0, 0, 0, time.UTC)
	ph.pub.Tick(next)
	ph.ctl.end("S1", "passed", 1100, nil)
	ph.pub.Tick(next.Add(time.Minute))
	ph.ctl.end("S2", "passed", 1110, nil)
	ph.pub.Tick(next.Add(2 * time.Minute))

	files, _ := filepath.Glob(filepath.Join(dir, "smart-results", "*.json"))
	if len(files) != 4 {
		t.Fatalf("files %v", files)
	}
	if left := ph.res.Unpublished(); len(left) != 4 {
		t.Fatalf("unpublished %+v", left)
	}
	ph.out.setUp(true)
	ph.pub.Tick(next.Add(3 * time.Minute))
	var s1 []string
	for _, r := range ph.out.of("result") {
		if r.Component == "disk-s1" {
			s1 = append(s1, decodeMap(t, r.Body)["result"].(string))
		}
	}
	if !reflect.DeepEqual(s1, []string{"failed", "passed"}) {
		t.Fatalf("disk-s1 results published %v, want failed then passed", s1)
	}
	if left, _ := filepath.Glob(filepath.Join(dir, "smart-results", "*.json")); len(left) != 0 {
		t.Fatalf("files left after publishing: %v", left)
	}
}

// keepAt keeps a result of disk-s1 that ended n minutes after t0.
func keepAt(ph *pubHarness, n int, result string) {
	r := goldenResult()
	r.Component, r.Result = "disk-s1", result
	r.Ended = t0.Add(time.Duration(n) * time.Minute)
	ph.pub.mu.Lock()
	ph.pub.keep(r.Ended, Event{Kind: "test_finished", At: r.Ended, Result: &r})
	ph.pub.mu.Unlock()
}

func keptResults(ph *pubHarness) []string {
	var out []string
	for _, r := range ph.res.Unpublished() {
		out = append(out, fmt.Sprintf("%d:%s", int(r.Ended.Sub(t0)/time.Minute), r.Result))
	}
	return out
}

// At most 4 results are kept per component. The oldest passed one goes first,
// so a failure survives; each eviction is logged and only its file goes.
func TestUnpublishedCapKeepsFailures(t *testing.T) {
	dir := t.TempDir()
	ph, _ := newFilePubHarness(t, dir)
	ph.out.setUp(false)
	keepAt(ph, 1, "failed")
	for n := 2; n <= 6; n++ {
		keepAt(ph, n, "passed")
	}
	want := []string{"1:failed", "4:passed", "5:passed", "6:passed"}
	if got := keptResults(ph); !reflect.DeepEqual(got, want) {
		t.Fatalf("kept %v, want %v", got, want)
	}
	files, _ := filepath.Glob(filepath.Join(dir, "smart-results", "disk-s1-*.json"))
	if len(files) != 4 {
		t.Fatalf("files %v", files)
	}
	var evictions int
	for _, l := range ph.log {
		if strings.Contains(l, "evicted") && strings.Contains(l, "disk-s1") {
			evictions++
		}
	}
	if evictions != 2 {
		t.Fatalf("%d eviction log lines, want 2: %q", evictions, ph.log)
	}
}

// With no passed result among them, the oldest goes.
func TestUnpublishedCapEvictsOldestWhenAllFailed(t *testing.T) {
	ph, _ := newFilePubHarness(t, t.TempDir())
	ph.out.setUp(false)
	for n := 1; n <= 5; n++ {
		keepAt(ph, n, "failed")
	}
	want := []string{"2:failed", "3:failed", "4:failed", "5:failed"}
	if got := keptResults(ph); !reflect.DeepEqual(got, want) {
		t.Fatalf("kept %v, want %v", got, want)
	}
}

// The first flush removes files no kept result refers to: a temp file of a
// crashed write and a payload whose state entry is gone.
func TestFirstFlushSweepsOrphanFiles(t *testing.T) {
	dir := t.TempDir()
	rd := filepath.Join(dir, "smart-results")
	if err := os.MkdirAll(rd, 0o700); err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{"result-123.tmp", "disk-s9-5.json"} {
		if err := os.WriteFile(filepath.Join(rd, n), []byte("{}"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	ph, _ := newFilePubHarness(t, dir)
	ph.out.setUp(false)
	ph.pub.Tick(t0)
	ph.ctl.end("S1", "passed", 1010, nil)
	ph.pub.Tick(t0.Add(time.Minute))
	ents, _ := os.ReadDir(rd)
	if len(ents) != 1 || !strings.HasPrefix(ents[0].Name(), "disk-s1-") {
		t.Fatalf("directory after the sweep: %v", ents)
	}
}

// at is the publish time, ended stays the end of the test.
func TestResultAtIsPublishTime(t *testing.T) {
	dir := t.TempDir()
	ph, _ := newFilePubHarness(t, dir)
	ph.out.setUp(false)
	ph.pub.Tick(t0)
	ph.ctl.end("S1", "passed", 1010, nil)
	ph.pub.Tick(t0.Add(time.Minute))
	ph.out.setUp(true)
	later := t0.Add(7 * time.Minute)
	ph.pub.Connected()
	ph.pub.Tick(later)
	res := ph.out.of("result")
	if len(res) != 1 {
		t.Fatalf("results %+v", res)
	}
	m := decodeMap(t, res[0].Body)
	if m["at"] != later.UTC().Format(time.RFC3339) {
		t.Fatalf("at %v, want %s", m["at"], later.UTC().Format(time.RFC3339))
	}
	if m["ended"] == m["at"] || m["ended"] == "" {
		t.Fatalf("ended %v", m["ended"])
	}
}

// report_lost is part of the result shape, and absent on an intact result.
func TestResultReportLostShape(t *testing.T) {
	body, err := ResultPayload(goldenResult(), readTestdata(t, "report-ata-full.json"), goldenArrays())
	if err != nil {
		t.Fatal(err)
	}
	if _, has := decodeMap(t, body)["report_lost"]; has {
		t.Fatal("report_lost on an intact result")
	}
	lost, err := resultPayloadLost(goldenResult(), goldenArrays())
	if err != nil {
		t.Fatal(err)
	}
	m := decodeMap(t, lost)
	if m["report_lost"] != true {
		t.Fatalf("report_lost %v", m["report_lost"])
	}
	if s, _ := m["smartctl"].(map[string]any); len(s) != 0 {
		t.Fatalf("smartctl %v", s)
	}
	want := decodeMap(t, readTestdata(t, "result-shape.golden.json"))
	for k := range want {
		if _, ok := m[k]; !ok {
			t.Fatalf("lost payload misses %q", k)
		}
	}
}

// A fault early in a run is not cleared by the end of that run.
func TestPublisherFaultSurvivesItsRunEnd(t *testing.T) {
	ph := newPubHarness(t, nil)
	ph.ctl.reportJSON = json.RawMessage(`{"serial_number":`)
	ph.pub.Tick(t0)
	ph.ctl.end("S1", "passed", 1010, nil)
	ph.pub.Tick(t0.Add(time.Minute)) // S1 result cannot be built: fault
	ph.ctl.reportJSON = nil
	ph.ctl.end("S2", "passed", 1020, nil)
	ph.pub.Tick(t0.Add(2 * time.Minute)) // the run finishes in a tick without a fault
	if len(ph.out.eventsOf(t, "run_finished")) != 1 {
		t.Fatalf("run did not finish: %v", ph.out.events(t))
	}
	if st := ph.out.lastState(t); st["last_error"] == nil {
		t.Fatalf("last_error cleared by the end of the run that caused it: %v", st)
	}
	// The next clean run clears it.
	next := time.Date(2027, time.January, 1, 1, 0, 0, 0, time.UTC)
	ph.pub.Tick(next)
	ph.ctl.end("S1", "passed", 1100, nil)
	ph.pub.Tick(next.Add(time.Minute))
	ph.ctl.end("S2", "passed", 1110, nil)
	ph.pub.Tick(next.Add(2 * time.Minute))
	if st := ph.out.lastState(t); st["last_error"] != nil {
		t.Fatalf("last_error not cleared by a clean run: %v", st["last_error"])
	}
}

type panicStore struct{ memResults }

func (*panicStore) Unpublished() []Result { panic("store exploded") }

// A publisher panic that repeats is reported once, not at every tick.
func TestPublisherPanicsAreDeduplicated(t *testing.T) {
	h := mirror2(t, nil)
	out := newOut()
	pub := NewPublisher(h.r, &panicStore{}, out)
	var log []string
	pub.Syslog = func(s string) { log = append(log, s) }
	for i := 0; i < 4; i++ {
		pub.Tick(t0.Add(time.Duration(i) * time.Minute))
	}
	errs := out.eventsOf(t, "runner_error")
	if len(errs) != 1 || errs[0]["stage"] != "panic" || len(log) != 1 {
		t.Fatalf("runner_error %v, syslog %q", errs, log)
	}
}

// A transport that panics at every event is reported once as well.
func TestTransportPanicsAreDeduplicated(t *testing.T) {
	ph := newPubHarness(t, nil)
	ph.out.panicEvents = true
	ph.pub.Tick(t0)
	n := len(ph.log)
	if n == 0 {
		t.Fatal("transport panic not logged")
	}
	next := time.Date(2027, time.January, 1, 1, 0, 0, 0, time.UTC)
	ph.pub.Tick(t0.Add(time.Minute))
	ph.ctl.end("S1", "passed", 1100, nil)
	ph.pub.Tick(next)
	ph.pub.Tick(next.Add(time.Minute))
	if len(ph.log) != n {
		t.Fatalf("panic logged again: %q", ph.log)
	}
}

// A result that cannot be built even without its report is reported, not
// dropped without a trace.
func TestResultDroppedOverCapIsReported(t *testing.T) {
	ph := newPubHarness(t, nil)
	r := goldenResult()
	r.Detail = strings.Repeat("x", MaxResultBytes+10)
	ev := Event{Kind: "test_finished", At: t0, Result: &r, Report: json.RawMessage(`{"serial_number":`)}
	ph.pub.mu.Lock()
	ok := ph.pub.keep(t0, ev)
	ph.pub.mu.Unlock()
	if ok {
		t.Fatal("keep reported success for a dropped result")
	}
	var dropped bool
	for _, l := range ph.log {
		if strings.Contains(l, "dropped") && strings.Contains(l, r.Component) {
			dropped = true
		}
	}
	if !dropped {
		t.Fatalf("no syslog line for the dropped result: %q", ph.log)
	}
	var evDropped bool
	for _, e := range ph.out.eventsOf(t, "runner_error") {
		if s, _ := e["stderr"].(string); strings.Contains(s, "dropped") {
			evDropped = true
		}
	}
	if !evDropped {
		t.Fatalf("no runner_error for the dropped result: %v", ph.out.events(t))
	}
	if left := ph.res.Unpublished(); len(left) != 0 {
		t.Fatalf("unpublished %+v", left)
	}
}

func TestConnectedDoesNotWaitForATick(t *testing.T) {
	ph := newPubHarness(t, nil)
	// A Tick holds the publisher for a whole Step.
	ph.pub.mu.Lock()
	done := make(chan struct{})
	go func() { ph.pub.Connected(); close(done) }()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		ph.pub.mu.Unlock()
		t.Fatal("Connected waited for the running Tick")
	}
	ph.pub.mu.Unlock()
	select {
	case <-ph.pub.Wake():
	default:
		t.Fatal("Connected did not wake the loop")
	}
}

func TestMaintenanceSeenAfterTheFirstMessage(t *testing.T) {
	m := &MaintenanceState{}
	select {
	case <-m.Seen():
		t.Fatal("seen before any message")
	default:
	}
	m.Set([]byte("not json"))
	select {
	case <-m.Seen():
	default:
		t.Fatal("not seen after a message")
	}
	m.Set(nil) // again: no panic on a second close
}
