package smarttest

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

// A drive that drops the test and logs nothing new is not finished, even when
// its log holds an entry of the same type from the same power-on hour (a test
// started by hand that ended just before).
func TestDroppedTestWithSameHoursEntryIsNotAResult(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.ctl.drives["S1"].log = []LogEntry{{Type: "long", Status: "passed", Hours: 1000, Detail: "passed"}}
	h.r.Step(t0)
	h.ctl.drives["S1"].inProgress = false
	evs := h.r.Step(t0.Add(time.Hour))
	if len(ofKind(evs, "test_finished")) != 0 {
		t.Fatalf("an entry that was already logged at start counted: %+v", evs)
	}
	if d := ofKind(evs, "test_deferred"); len(d) != 1 || d[0].Reason != ReasonRetry {
		t.Fatalf("events = %+v, want a retry", evs)
	}
}

// The disk under test is missing from the topology and another drive now
// holds its old kernel name: nothing is read from or aborted on that name.
func TestAbsentDiskUnderTestIsNeverPolledOrAborted(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0)
	h.src.p = buildPayload(map[string]string{"sda": "S2"}, map[string][]string{"md0": {"sda"}})
	h.ctl.calls, h.ctl.polled = nil, nil
	h.r.Step(t0.Add(10 * time.Minute))
	if len(h.ctl.polled) != 0 {
		t.Fatalf("polled %v while the disk under test is absent", h.ctl.polled)
	}
	if d := h.disk("S1"); d.State != StateTesting || d.Reason != ReasonNotPresent {
		t.Fatalf("S1 = %+v, want testing and not present", d)
	}
	if h.ctl.count("start") != 0 {
		t.Fatalf("the group must stay occupied: %v", h.ctl.calls)
	}
	// The limit is 2 x 10 min + 1 h.
	evs := h.r.Step(t0.Add(81 * time.Minute))
	fin := ofKind(evs, "test_finished")
	if len(fin) != 1 || fin[0].Result.Serial != "S1" || fin[0].Outcome != ResultTimeout || !strings.Contains(fin[0].Detail, "not present") {
		t.Fatalf("finished = %+v", fin)
	}
	if h.ctl.count("abort") != 0 || h.ctl.count("report") != 0 {
		t.Fatalf("calls = %v, want no abort and no report for an absent disk", h.ctl.calls)
	}
}

// A failing status read while a disk tests keeps the disk testing and its
// groups occupied: the partner must not start next to a drive that is still
// running.
func TestStatusErrorKeepsDiskTestingAndGroupHeld(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0)
	h.ctl.drives["S1"].statusErr = errors.New("smartctl timed out")
	evs := h.r.Step(t0.Add(10 * time.Minute))
	if re := ofKind(evs, "runner_error"); len(re) != 1 || re[0].Stage != "status" {
		t.Fatalf("runner errors = %+v", re)
	}
	if got := h.testing(); !reflect.DeepEqual(got, []string{"S1"}) {
		t.Fatalf("testing = %v, want S1 only", got)
	}
	if h.ctl.count("start sdb") != 0 {
		t.Fatalf("the mirror partner started: %v", h.ctl.calls)
	}
	evs = h.r.Step(t0.Add(20 * time.Minute))
	if len(ofKind(evs, "runner_error")) != 0 {
		t.Fatalf("the same error repeated: %+v", evs)
	}
	// The limit is 2 x 10 min + 1 h: the deadline ends it.
	evs = h.r.Step(t0.Add(81 * time.Minute))
	fin := ofKind(evs, "test_finished")
	if len(fin) != 1 || fin[0].Result.Serial != "S1" || fin[0].Outcome != ResultError {
		t.Fatalf("finished = %+v", fin)
	}
	if h.ctl.count("abort sda") != 1 {
		t.Fatalf("calls = %v, want an abort at the deadline", h.ctl.calls)
	}
	if h.ctl.count("start sdb") != 1 {
		t.Fatalf("calls = %v, want the partner to start once S1 ended", h.ctl.calls)
	}
}

// An interrupted disk whose retry is held back by a gate when the run limit
// passes ends the same way as one still waiting for its retry hour.
func TestRunLimitAfterInterruptedRetry(t *testing.T) {
	for name, blocked := range map[string]bool{"in retry hour": false, "blocked by a gate": true} {
		h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
		h.r.Step(t0)
		h.ctl.end("S1", "aborted", 1005, nil)
		h.r.Step(t0.Add(time.Hour))
		if blocked {
			h.busy.maint = true
			h.r.Step(t0.Add(2 * time.Hour))
			if got := h.disk("S1").Reason; got != ReasonMaintenance {
				t.Fatalf("%s: reason = %q", name, got)
			}
		}
		fin := ofKind(h.r.Step(t0.Add(7*24*time.Hour+time.Minute)), "test_finished")
		if len(fin) != 1 || fin[0].Outcome != ResultSkipped || fin[0].Detail == "" {
			t.Fatalf("%s: finished = %+v", name, fin)
		}
	}
}

// The same fault in the next run is reported again.
func TestRunnerErrorReportedAgainInNextRun(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.ctl.drives["S1"].startErr = errors.New("no smartctl")
	if re := ofKind(h.r.Step(t0), "runner_error"); len(re) != 1 {
		t.Fatalf("first run: %+v", re)
	}
	next := time.Date(2027, time.January, 1, 1, 0, 0, 0, time.UTC)
	if re := ofKind(h.r.Step(next), "runner_error"); len(re) != 1 {
		t.Fatalf("second run: %+v, want the fault reported again", re)
	}
}

func TestStateIsADeepCopy(t *testing.T) {
	h := mirror2(t, nil)
	h.r.Step(t0)
	s := h.r.State()
	s.Run.Disks[0].Result = "changed"
	s.Run.Disks[0].Groups[0] = "changed"
	s.Run.Unmatched = append(s.Run.Unmatched, "x")
	if d := h.disk("S1"); d.Result == "changed" || d.Groups[0] == "changed" {
		t.Fatalf("State() shares memory with the runner: %+v", d)
	}
}

func TestStateAndStepRunConcurrently(t *testing.T) {
	h := mirror2(t, nil)
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 200; i++ {
			h.r.Step(t0.Add(time.Duration(i) * time.Second))
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 200; i++ {
			_ = h.r.State()
			_ = h.r.LastError()
		}
	}()
	wg.Wait()
}

func TestInvalidDeviceNameNeverReachesSmartctl(t *testing.T) {
	ran := 0
	s := ExecSmartctl{Run: func(string, ...string) ([]byte, []byte, int, error) {
		ran++
		return []byte(`{}`), nil, 0, nil
	}}
	for _, dev := range []string{"", "../etc/passwd", "sda/../sdb", "sda;ls", "sd a", "sda\n"} {
		if ValidDeviceName(dev) {
			t.Errorf("%q accepted", dev)
		}
		if err := s.Start(dev, "", "long"); err == nil {
			t.Errorf("Start(%q) accepted", dev)
		}
		if _, err := s.Status(dev, ""); err == nil {
			t.Errorf("Status(%q) accepted", dev)
		}
		if err := s.Abort(dev, ""); err == nil {
			t.Errorf("Abort(%q) accepted", dev)
		}
		if _, _, err := s.Report(dev, ""); err == nil {
			t.Errorf("Report(%q) accepted", dev)
		}
	}
	if ran != 0 {
		t.Fatalf("smartctl ran %d times for invalid names", ran)
	}
	for _, dev := range []string{"sda", "nvme0n1", "nvme0n1p1", "disk-abc_1"} {
		if !ValidDeviceName(dev) {
			t.Errorf("%q rejected", dev)
		}
	}
}

func TestOpenFailureIsAnErrorNotSkipped(t *testing.T) {
	s := ExecSmartctl{Run: func(string, ...string) ([]byte, []byte, int, error) {
		return nil, []byte("Smartctl open device: /dev/sda failed: Invalid argument"), 2, nil
	}}
	err := s.Start("sda", "", "long")
	var ce *CommandError
	if errors.Is(err, ErrNotSupported) || !errors.As(err, &ce) {
		t.Fatalf("err = %v, want a command error", err)
	}
}

func TestSysBusyArrayWithoutSyncAction(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "md0", "md"), 0o755); err != nil { // raid0 or linear
		t.Fatal(err)
	}
	b := SysBusy{SysBlock: dir, ZpoolStatus: func(string) (string, error) { return "", errors.New("no zpool") }}
	if busy, why := b.ArrayBusy("md0"); busy {
		t.Fatalf("an array without sync_action reported busy: %q", why)
	}
	if busy, _ := b.ArrayBusy("md9"); !busy {
		t.Fatalf("an unknown name with no pool must still count as busy")
	}
}
