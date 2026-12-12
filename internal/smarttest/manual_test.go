package smarttest

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/giovi321/server-status/internal/command"
	"github.com/giovi321/server-status/internal/config"
)

func TestParseRunRequest(t *testing.T) {
	long := `{"disks":["` + strings.Repeat("a", command.MaxPayloadBytes) + `"]}`
	var many []string
	for i := 0; i <= maxRequestDisks; i++ {
		many = append(many, `"sd`+strings.Repeat("a", i+1)+`"`)
	}
	cases := []struct {
		name, in string
		want     RunRequest
		bad      string // text the refusal must contain; empty means accepted
	}{
		{"nil", "", RunRequest{}, ""},
		{"blank", " \n", RunRequest{}, ""},
		{"empty object", "{}", RunRequest{}, ""},
		{"disks and type", `{"disks":["sda","nvme0n1"],"type":"short"}`, RunRequest{Disks: []string{"sda", "nvme0n1"}, Type: "short"}, ""},
		{"null disks", `{"disks":null}`, RunRequest{}, ""},
		{"unknown field", `{"disk":["sda"]}`, RunRequest{}, "unknown field"},
		{"bad type", `{"type":"extended"}`, RunRequest{}, "short or long"},
		{"path as disk", `{"disks":["../sda"]}`, RunRequest{}, "plain device name"},
		{"empty disk", `{"disks":[""]}`, RunRequest{}, "plain device name"},
		{"duplicate", `{"disks":["sda","sda"]}`, RunRequest{}, "twice"},
		{"array not object", `["sda"]`, RunRequest{}, "JSON object"},
		{"null", `null`, RunRequest{}, "JSON object"},
		{"wrong type", `{"disks":"sda"}`, RunRequest{}, "payload"},
		{"trailing data", `{"disks":["sda"]} {"type":"short"}`, RunRequest{}, "after the JSON object"},
		{"trailing garbage", `{} x`, RunRequest{}, "after the JSON object"},
		{"too long", long, RunRequest{}, "longer than"},
		{"too many disks", `{"disks":[` + strings.Join(many, ",") + `]}`, RunRequest{}, "at most"},
	}
	for _, c := range cases {
		got, err := ParseRunRequest([]byte(c.in))
		if c.bad != "" {
			if err == nil || !strings.Contains(err.Error(), c.bad) {
				t.Errorf("%s: err = %v, want it to contain %q", c.name, err, c.bad)
			}
			continue
		}
		if err != nil || !reflect.DeepEqual(got, c.want) {
			t.Errorf("%s: got %+v, %v; want %+v", c.name, got, err, c.want)
		}
	}
}

func TestRunRefusedWhileActive(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0) // the scheduled run is active
	before := h.r.State()
	if _, err := h.r.StartManual(t0.Add(time.Minute), RunRequest{}); !errors.Is(err, ErrRunActive) {
		t.Fatalf("err = %v, want ErrRunActive", err)
	}
	if !reflect.DeepEqual(h.r.State(), before) {
		t.Fatal("a refused run changed the state")
	}
	// The same through the command.
	pub := NewPublisher(h.r, &memResults{}, nil)
	res := pub.RunCommand(context.Background(), nil)
	if res.OK || !strings.Contains(res.Message, "already active") {
		t.Fatalf("result = %+v", res)
	}
}

func TestManualRunIgnoresWindowHonoursGates(t *testing.T) {
	outside := t0.Add(13 * time.Hour) // 14:00, outside the window
	h := mirror2(t, func(c *config.SmartTestsConfig) { c.Stagger = 30 * time.Second })
	if evs := h.r.Step(outside); len(evs) != 0 {
		t.Fatalf("a run started outside the window: %v", kinds(evs))
	}
	sum, err := h.r.StartManual(outside, RunRequest{})
	if err != nil || sum.Disks != 2 || sum.Type != "long" {
		t.Fatalf("summary %+v, err %v", sum, err)
	}
	if h.ctl.count("start") != 0 {
		t.Fatal("StartManual started a test before the gates were read")
	}
	if !h.r.State().LastScheduledStart.IsZero() || h.r.State().Run.Scheduled {
		t.Fatalf("a manual run is not the scheduled one: %+v", h.r.State())
	}
	evs := h.r.Step(outside.Add(time.Second))
	if got := kinds(evs); !reflect.DeepEqual(got, []string{"run_started", "test_started", "test_deferred"}) {
		t.Fatalf("events = %v", got)
	}
	if h.ctl.count("start sda") != 1 || h.ctl.count("start sdb") != 0 {
		t.Fatalf("calls = %v: the mirror partner must wait", h.ctl.calls)
	}
}

func TestManualRunMaintenanceBusyAndMaxParallel(t *testing.T) {
	at := t0.Add(13 * time.Hour)
	h := newHarness(t, map[string]string{"sda": "S1", "sdb": "S2", "sdc": "S3"}, nil,
		func(c *config.SmartTestsConfig) { c.MaxParallel = 1 })
	h.busy.maint = true
	if _, err := h.r.StartManual(at, RunRequest{}); err != nil {
		t.Fatal(err)
	}
	h.r.Step(at)
	if h.ctl.count("start") != 0 {
		t.Fatalf("started during maintenance: %v", h.ctl.calls)
	}
	h.busy.maint = false
	h.r.Step(at.Add(time.Minute))
	if h.ctl.count("start") != 1 {
		t.Fatalf("max_parallel 1: calls %v", h.ctl.calls)
	}
}

func TestManualRunDisksAndType(t *testing.T) {
	at := t0.Add(13 * time.Hour)
	h := mirror2(t, nil)
	if _, err := h.r.StartManual(at, RunRequest{Disks: []string{"sdz"}}); err == nil ||
		!strings.Contains(err.Error(), "sdz") {
		t.Fatalf("unknown disk: err = %v", err)
	}
	if h.r.State().Run != nil {
		t.Fatal("a refused request left a run")
	}
	if _, err := h.r.StartManual(at, RunRequest{Disks: []string{"sdb", "sdz"}}); err == nil {
		t.Fatal("one unknown disk must refuse the whole request")
	}
	sum, err := h.r.StartManual(at, RunRequest{Disks: []string{"sdb"}, Type: "short"})
	if err != nil || sum.Disks != 1 || sum.Type != "short" {
		t.Fatalf("summary %+v, err %v", sum, err)
	}
	h.r.Step(at)
	if !reflect.DeepEqual(h.ctl.calls[:1], []string{"start sdb short"}) || h.ctl.count("start") != 1 {
		t.Fatalf("calls = %v", h.ctl.calls)
	}
}

func TestManualRunDisksOutsideConfiguredArraysAndExcluded(t *testing.T) {
	at := t0.Add(13 * time.Hour)
	h := newHarness(t, map[string]string{"sda": "S1", "sdb": "S2", "sdc": "S3"}, map[string][]string{"md0": {"sda", "sdb"}},
		func(c *config.SmartTestsConfig) {
			c.Disks, c.Arrays, c.Exclude = "arrays", []string{"md0"}, []string{"S3"}
		})
	if _, err := h.r.StartManual(at, RunRequest{Disks: []string{"sdc"}}); err == nil {
		t.Fatal("an excluded disk must be refused")
	}
	sum, err := h.r.StartManual(at, RunRequest{})
	if err != nil || sum.Disks != 2 {
		t.Fatalf("config selection: %+v, %v", sum, err)
	}
}

func TestManualRunRefusals(t *testing.T) {
	at := t0.Add(13 * time.Hour)
	h := mirror2(t, func(c *config.SmartTestsConfig) { c.Enabled = false })
	if _, err := h.r.StartManual(at, RunRequest{}); err == nil {
		t.Fatal("disabled: want refusal")
	}
	h = mirror2(t, nil)
	h.src.err = errors.New("lsblk failed")
	if _, err := h.r.StartManual(at, RunRequest{}); err == nil || h.r.State().Run != nil {
		t.Fatalf("topology error: %v", err)
	}
	h.src.err = nil
	h.store.saveErr = errors.New("disk full")
	if _, err := h.r.StartManual(at, RunRequest{}); err == nil || h.r.State().Run != nil {
		t.Fatalf("save error must leave no run: %v, %+v", err, h.r.State().Run)
	}
	if _, err := h.r.StartManual(at, RunRequest{Type: "bogus"}); err == nil {
		t.Fatal("bad type")
	}
}

func TestAbortMarksAborted(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0) // S1 testing, S2 waiting for the group
	h.ctl.calls = nil
	sum, err := h.r.Abort(t0.Add(time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(sum.Aborted, []string{"disk-s1"}) || sum.Dropped != 1 || len(sum.Failed) != 0 {
		t.Fatalf("summary %+v", sum)
	}
	if h.ctl.count("abort sda") != 1 || h.ctl.count("abort sdb") != 0 || h.ctl.drives["S1"].inProgress {
		t.Fatalf("calls = %v", h.ctl.calls)
	}
	run := h.r.State().Run
	if run.State != RunFinished || !run.Aborted || !run.AbortedAt.Equal(t0.Add(time.Minute)) {
		t.Fatalf("run not recorded as aborted: %+v", run)
	}
	if h.disk("S1").Result != ResultAborted || h.disk("S1").State != StateDone ||
		h.disk("S2").Result != ResultSkipped || h.disk("S2").Detail == "" {
		t.Fatalf("disks: %+v", run.Disks)
	}
	if st := h.store.st.Run; st == nil || !st.Aborted || st.State != RunFinished {
		t.Fatalf("abort not saved: %+v", st)
	}
	// The events leave at the next step; the queue never starts again.
	evs := h.r.Step(t0.Add(2 * time.Minute))
	var outcomes []string
	for _, e := range ofKind(evs, "test_finished") {
		outcomes = append(outcomes, e.Component+"="+e.Outcome)
	}
	if !reflect.DeepEqual(outcomes, []string{"disk-s1=aborted", "disk-s2=skipped"}) ||
		len(ofKind(evs, "run_finished")) != 1 || h.ctl.count("start") != 0 {
		t.Fatalf("events %v outcomes %v calls %v", kinds(evs), outcomes, h.ctl.calls)
	}
	if fin := ofKind(evs, "test_finished")[0]; fin.Report == nil {
		t.Fatal("the report of an aborted test was not read")
	}
	if _, err := h.r.Abort(t0.Add(3 * time.Minute)); !errors.Is(err, ErrNoRun) {
		t.Fatalf("second abort: %v", err)
	}
}

func TestAbortWithoutRun(t *testing.T) {
	h := mirror2(t, nil)
	if _, err := h.r.Abort(t0); !errors.Is(err, ErrNoRun) {
		t.Fatalf("err = %v", err)
	}
	pub := NewPublisher(h.r, &memResults{}, nil)
	if res := pub.AbortCommand(context.Background(), nil); res.OK || !strings.Contains(res.Message, "no run") {
		t.Fatalf("result %+v", res)
	}
}

func TestAbortNeverTouchesForeignTests(t *testing.T) {
	h := mirror2(t, nil)
	h.ctl.drives["S1"].inProgress = true // started by hand before the run
	h.r.Step(t0)
	if !h.disk("S1").Foreign {
		t.Fatal("setup: S1 must be foreign")
	}
	h.ctl.calls = nil
	sum, err := h.r.Abort(t0.Add(time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	if h.ctl.count("abort") != 0 || !h.ctl.drives["S1"].inProgress || len(sum.Aborted) != 0 {
		t.Fatalf("a foreign test was touched: calls %v, summary %+v", h.ctl.calls, sum)
	}
	if h.disk("S1").Result == ResultAborted {
		t.Fatal("a foreign test was reported as aborted by the agent")
	}
}

func TestAbortFindsTheDriveBySerial(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0) // S1 testing at sda
	h.src.p = buildPayload(map[string]string{"sda": "S2", "sdb": "S1"}, map[string][]string{"md0": {"sda", "sdb"}})
	h.ctl.calls = nil
	if _, err := h.r.Abort(t0.Add(time.Minute)); err != nil {
		t.Fatal(err)
	}
	if h.ctl.count("abort sdb") != 1 || h.ctl.count("abort sda") != 0 {
		t.Fatalf("calls = %v, want the abort sent to the drive with serial S1, now sdb", h.ctl.calls)
	}
}

func TestAbortLeavesAMissingDriveRunning(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0)
	h.src.p = buildPayload(map[string]string{"sdb": "S2"}, map[string][]string{"md0": {"sdb"}}) // S1 gone
	h.ctl.calls = nil
	sum, err := h.r.Abort(t0.Add(time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	if h.ctl.count("abort") != 0 || !reflect.DeepEqual(sum.Failed, []string{"disk-s1"}) {
		t.Fatalf("calls %v, summary %+v", h.ctl.calls, sum)
	}
	run := h.r.State().Run
	if run.State != RunRunning || h.disk("S1").State != StateTesting || h.disk("S2").Result != ResultSkipped || !run.Aborted {
		t.Fatalf("run %+v", run)
	}
}

func TestPlanStartsNothing(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1", "sdb": "S2", "sdc": "S3"}, map[string][]string{"md0": {"sda", "sdb"}},
		func(c *config.SmartTestsConfig) { c.Exclude = []string{"S3"} })
	rep := h.r.Plan(t0.Add(-time.Hour))
	if len(h.ctl.calls) != 0 || len(h.ctl.polled) != 0 || h.store.saves != 0 || h.r.State().Run != nil {
		t.Fatalf("plan acted: calls %v, saves %d, state %+v", h.ctl.calls, h.store.saves, h.r.State())
	}
	if len(rep.Disks) != 2 || rep.Disks[0].Device != "sda" || rep.Disks[0].Order != 1 ||
		!reflect.DeepEqual(rep.Disks[0].Groups, []string{"md0"}) || rep.Disks[1].Device != "sdb" {
		t.Fatalf("disks %+v", rep.Disks)
	}
	if len(rep.Skipped) != 1 || rep.Skipped[0].Device != "sdc" || rep.Skipped[0].Reason != "excluded" {
		t.Fatalf("skipped %+v", rep.Skipped)
	}
	if !rep.NextRun.Equal(t0) || rep.Problem != "" || rep.Type != "long" {
		t.Fatalf("report %+v", rep)
	}
}

func TestPlanReasonsAndProblems(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1", "sdb": "S2", "sdc": "S3"}, map[string][]string{"md0": {"sda", "sdb"}},
		func(c *config.SmartTestsConfig) { c.Disks, c.Arrays = "arrays", []string{"md0", "md9"} })
	rep := h.r.Plan(t0)
	if len(rep.Skipped) != 1 || rep.Skipped[0].Reason != "outside the listed arrays" ||
		!reflect.DeepEqual(rep.Unmatched, []string{"md9"}) {
		t.Fatalf("report %+v", rep)
	}
	h.src.err = errors.New("lsblk failed")
	if rep := h.r.Plan(t0); rep.Problem == "" || len(rep.Disks) != 0 {
		t.Fatalf("topology error: %+v", rep)
	}
}

func TestCommandsThroughTheDispatcher(t *testing.T) {
	h := mirror2(t, nil)
	pub := NewPublisher(h.r, &memResults{}, nil)
	pub.Now = func() time.Time { return t0.Add(13 * time.Hour) }
	d := command.New()
	pub.Register(d)
	if got := d.Names(); !reflect.DeepEqual(got, []string{"smart-test-abort", "smart-test-run"}) {
		t.Fatalf("names %v", got)
	}
	ctx := context.Background()
	if res := d.Run(ctx, "smart-test-run", []byte(`{"disks":["sda"],"bogus":1}`)); res.OK ||
		!strings.Contains(res.Message, "unknown field") || h.r.State().Run != nil {
		t.Fatalf("unknown field: %+v", res)
	}
	res := d.Run(ctx, "smart-test-run", []byte(`{"disks":["sda"],"type":"short"}`))
	if !res.OK || !strings.Contains(res.Message, "short") || h.r.State().Run == nil {
		t.Fatalf("run: %+v", res)
	}
	select {
	case <-pub.Wake():
	default:
		t.Fatal("the tick loop was not woken")
	}
	if res := d.Run(ctx, "smart-test-abort", []byte(`{"all":true}`)); res.OK {
		t.Fatalf("abort with a payload: %+v", res)
	}
	if res := d.Run(ctx, "smart-test-abort", []byte(`{}`)); !res.OK || !strings.Contains(res.Message, "dropped 1") {
		t.Fatalf("abort: %+v", res)
	}
}

func TestAbortKeepsTheRealResultOfAFinishedTest(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0)
	h.ctl.end("S1", "passed", 1010, nil) // ended since the last poll
	h.ctl.calls = nil
	sum, err := h.r.Abort(t0.Add(time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	if h.ctl.count("abort") != 0 || len(sum.Aborted) != 0 || !reflect.DeepEqual(sum.Ended, []string{"disk-s1"}) {
		t.Fatalf("calls %v, summary %+v", h.ctl.calls, sum)
	}
	if h.disk("S2").Result != ResultSkipped {
		t.Fatalf("the queue must be dropped: %+v", h.disk("S2"))
	}
	evs := h.r.Step(t0.Add(2 * time.Minute))
	var got []string
	for _, e := range ofKind(evs, "test_finished") {
		got = append(got, e.Component+"="+e.Outcome)
	}
	if !reflect.DeepEqual(got, []string{"disk-s2=skipped", "disk-s1=passed"}) && !reflect.DeepEqual(got, []string{"disk-s1=passed", "disk-s2=skipped"}) {
		t.Fatalf("outcomes %v", got)
	}
	if h.r.State().Run.State != RunFinished || h.ctl.count("abort") != 0 {
		t.Fatalf("run %+v, calls %v", h.r.State().Run, h.ctl.calls)
	}
}

func TestAbortStopFailureLeavesTheTestRunning(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0)
	h.ctl.abortErr = errors.New("smartctl -X failed")
	sum, err := h.r.Abort(t0.Add(time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(sum.Failed, []string{"disk-s1"}) || len(sum.Aborted) != 0 {
		t.Fatalf("summary %+v", sum)
	}
	if h.disk("S1").State != StateTesting || h.disk("S2").Result != ResultSkipped {
		t.Fatalf("disks %+v", h.r.State().Run.Disks)
	}
	evs := h.r.Step(t0.Add(2 * time.Minute))
	var stages []string
	for _, e := range ofKind(evs, "runner_error") {
		stages = append(stages, e.Stage)
	}
	if !reflect.DeepEqual(stages, []string{"abort"}) || !strings.Contains(h.r.LastError(), "smartctl -X failed") {
		t.Fatalf("stages %v, last error %q", stages, h.r.LastError())
	}
	pub := NewPublisher(h.r, &memResults{}, nil)
	pub.Now = func() time.Time { return t0.Add(3 * time.Minute) }
	if res := pub.AbortCommand(context.Background(), nil); res.OK {
		t.Fatalf("a second abort over a run with a stuck test: %+v", res)
	}
}

func TestAbortThenManualRunInTheSameSecond(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0)
	if _, err := h.r.Abort(t0.Add(time.Minute)); err != nil {
		t.Fatal(err)
	}
	first := h.r.State().Run.ID
	if _, err := h.r.StartManual(t0, RunRequest{}); err != nil { // same second as the first run's start
		t.Fatal(err)
	}
	second := h.r.State().Run.ID
	if first != t0.Format(time.RFC3339) || second == first {
		t.Fatalf("ids %q then %q", first, second)
	}
	h.r.Abort(t0)
	if _, err := h.r.StartManual(t0, RunRequest{}); err != nil {
		t.Fatal(err)
	}
	if third := h.r.State().Run.ID; third == second || third == first {
		t.Fatalf("third id %q", third)
	}
}
