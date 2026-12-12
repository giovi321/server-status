package smarttest

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"
)

func sampleState() RunState {
	lba := int64(1234)
	return RunState{
		State: State{
			LastScheduledStart: t0,
			LastError:          "status: boom",
			Run: &Run{
				ID: "2026-12-01T01:00:00Z", Type: "long", Started: t0, Scheduled: true, State: RunRunning,
				Unmatched: []string{"md9"},
				Disks: []RunDisk{
					{Component: "disk-s1", Serial: "S1", WWN: "0x5000s1", Device: "sda", Model: "EXAMPLE HDD",
						Groups: []string{"md0"}, State: StateTesting, Started: t0, StartHours: 1000,
						Deadline: t0.Add(80 * time.Minute), Progress: 40, Retries: 1,
						StartEntry: &LogEntry{Type: "long", Status: "passed", Hours: 400, LBA: &lba, Detail: "Completed without error"}},
					{Component: "disk-s2", Serial: "S2", Device: "sdb", Groups: []string{"md0"},
						State: StateWaiting, Reason: ReasonGroup, Foreign: true},
				},
			},
		},
		Unpublished: []Result{{Component: "disk-s9", Serial: "S9", Type: "long", Result: ResultFailed,
			Started: t0, Ended: t0.Add(time.Hour), LBAFirstError: &lba, PowerOnHours: 5000}},
	}
}

func TestStateRoundTrip(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "state", "nested")
	want := sampleState()
	if err := SaveState(dir, want); err != nil {
		t.Fatal(err)
	}
	got, ok, err := LoadState(dir)
	if err != nil || !ok {
		t.Fatalf("load: ok=%v err=%v", ok, err)
	}
	if got.Version != StateVersion {
		t.Fatalf("version = %d, want %d", got.Version, StateVersion)
	}
	want.Version = StateVersion
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("round trip differs:\n got %+v\nwant %+v", got, want)
	}
}

func TestStateFileModeAndAtomicity(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "state")
	if err := SaveState(dir, sampleState()); err != nil {
		t.Fatal(err)
	}
	if err := SaveState(dir, sampleState()); err != nil {
		t.Fatal(err)
	}
	fi, err := os.Stat(filepath.Join(dir, StateFile))
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0o600 {
		t.Fatalf("file mode = %v", fi.Mode().Perm())
	}
	di, err := os.Stat(dir)
	if err != nil || di.Mode().Perm() != 0o700 {
		t.Fatalf("dir mode = %v err=%v", di.Mode().Perm(), err)
	}
	ents, _ := os.ReadDir(dir)
	if len(ents) != 1 {
		t.Fatalf("leftover files in state dir: %v", ents)
	}
}

func TestLoadStateAbsent(t *testing.T) {
	st, ok, err := LoadState(filepath.Join(t.TempDir(), "none"))
	if ok || err != nil || st.Run != nil {
		t.Fatalf("absent: %+v ok=%v err=%v", st, ok, err)
	}
}

func TestLoadStateCorruptOrNewer(t *testing.T) {
	for name, body := range map[string]string{
		"garbage": "{not json",
		"newer":   `{"version": 99}`,
		"empty":   "",
	} {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, StateFile), []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		_, ok, err := LoadState(dir)
		if err == nil || ok {
			t.Fatalf("%s: ok=%v err=%v, want an error", name, ok, err)
		}
	}
}

func fileRunner(t *testing.T, dir string, h *harness) *Runner {
	t.Helper()
	return NewRunner(h.cfg, time.UTC, h.src, h.ctl, h.busy, &FileStore{Dir: dir})
}

func TestResumeWatchesTesting(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "state")
	h := mirror2(t, nil)
	r1 := fileRunner(t, dir, h)
	evs := r1.Step(t0)
	if len(ofKind(evs, "test_started")) != 1 || h.ctl.count("start") != 1 {
		t.Fatalf("setup: %v %v", kinds(evs), h.ctl.calls)
	}
	// The agent restarts: a new runner over the same file, the drive still tests.
	r2 := fileRunner(t, dir, h)
	if r2.State().Run == nil || r2.State().Run.Disks[0].State != StateTesting {
		t.Fatalf("state not resumed: %+v", r2.State().Run)
	}
	evs = r2.Step(t0.Add(5 * time.Minute))
	if h.ctl.count("start") != 1 || h.ctl.count("abort") != 0 || len(ofKind(evs, "test_started")) != 0 {
		t.Fatalf("restarted or aborted a test in progress: %v %v", kinds(evs), h.ctl.calls)
	}
	// It ends: the resumed runner reports it as its own, using the stored start hours.
	h.ctl.end("S1", "passed", 1001, nil)
	evs = r2.Step(t0.Add(15 * time.Minute))
	fin := ofKind(evs, "test_finished")
	if len(fin) != 1 || fin[0].Outcome != ResultPassed || fin[0].Component != "disk-s1" {
		t.Fatalf("events = %+v", evs)
	}
}

func TestResumeKeepsLastScheduledStart(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "state")
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	r1 := fileRunner(t, dir, h)
	r1.Step(t0)
	h.ctl.end("S1", "passed", 1001, nil)
	if evs := r1.Step(t0.Add(15 * time.Minute)); len(ofKind(evs, "run_finished")) != 1 {
		t.Fatalf("setup: %v", kinds(evs))
	}
	// A restart inside the same window does not repeat the run.
	r2 := fileRunner(t, dir, h)
	if !r2.State().LastScheduledStart.Equal(t0) {
		t.Fatalf("last scheduled start = %v", r2.State().LastScheduledStart)
	}
	evs := r2.Step(t0.Add(time.Hour))
	if len(ofKind(evs, "run_started")) != 0 || h.ctl.count("start") != 1 {
		t.Fatalf("run repeated after restart: %v %v", kinds(evs), h.ctl.calls)
	}
}

func TestNoStateFileTreatsInProgressAsForeign(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "state")
	h := mirror2(t, nil)
	h.ctl.drives["S1"].inProgress = true // running, and no file says it is ours
	r := fileRunner(t, dir, h)
	evs := r.Step(t0)
	if h.ctl.count("start sda") != 0 || h.ctl.count("abort") != 0 {
		t.Fatalf("calls = %v", h.ctl.calls)
	}
	d := r.State().Run.Disks[0]
	if !d.Foreign || d.State != StateWaiting {
		t.Fatalf("disk = %+v", d)
	}
	h.ctl.drives["S1"].inProgress = false
	evs = r.Step(t0.Add(time.Hour))
	if len(ofKind(evs, "test_finished")) != 0 {
		t.Fatalf("foreign test reported as ours: %+v", evs)
	}
}

func TestUnwritableStateIsRunnerError(t *testing.T) {
	// A state dir below a regular file cannot be created, whoever runs the test.
	file := filepath.Join(t.TempDir(), "plain")
	if err := os.WriteFile(file, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(file, "state")
	if err := SaveState(dir, RunState{}); err == nil {
		t.Fatal("SaveState below a regular file succeeded")
	}
	h := mirror2(t, nil)
	r := fileRunner(t, dir, h)
	evs := r.Step(t0)
	// The unreadable dir is reported at load, the failed write at save.
	re := ofKind(evs, "runner_error")
	if len(re) != 2 {
		t.Fatalf("runner errors = %+v, want the load error and the write error", re)
	}
	for _, e := range re {
		if e.Stage != "state" {
			t.Fatalf("runner_error stage = %q", e.Stage)
		}
	}
	if !strings.HasPrefix(r.LastError(), "state: ") {
		t.Fatalf("last error = %q", r.LastError())
	}
	// The agent carries on: the test still started.
	if h.ctl.count("start") != 1 {
		t.Fatalf("calls = %v", h.ctl.calls)
	}
}

func TestCorruptStateReportedAndReplaced(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, StateFile), []byte("{not json"), 0o600); err != nil {
		t.Fatal(err)
	}
	h := mirror2(t, nil)
	r := fileRunner(t, dir, h)
	evs := r.Step(t0)
	re := ofKind(evs, "runner_error")
	if len(re) != 1 || re[0].Stage != "state" {
		t.Fatalf("events = %+v", evs)
	}
	// Fresh start, and the bad file is kept aside for inspection.
	if kept, _ := filepath.Glob(filepath.Join(dir, StateFile+".corrupt-*")); len(kept) != 1 {
		t.Fatalf("corrupt file not kept: %v", kept)
	}
	st, ok, err := LoadState(dir)
	if err != nil || !ok || st.Run == nil {
		t.Fatalf("new state not written: ok=%v err=%v", ok, err)
	}
}

func TestFileStoreKeepsUnpublished(t *testing.T) {
	dir := t.TempDir()
	fs := &FileStore{Dir: dir}
	want := sampleState().Unpublished
	fs.SetUnpublished(want)
	if err := fs.Save(State{}); err != nil {
		t.Fatal(err)
	}
	fs2 := &FileStore{Dir: dir}
	if _, err := fs2.Load(); err != nil {
		t.Fatal(err)
	}
	if got := fs2.Unpublished(); !reflect.DeepEqual(got, want) {
		t.Fatalf("unpublished = %+v", got)
	}
}

// A state path that exists but cannot be read as a file (here a directory,
// EISDIR) is set aside, never overwritten.
func TestUnreadableStateIsSetAsideNotClobbered(t *testing.T) {
	dir := t.TempDir()
	orig := filepath.Join(dir, StateFile)
	if err := os.MkdirAll(orig, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(orig, "marker"), []byte("keep"), 0o600); err != nil {
		t.Fatal(err)
	}
	h := mirror2(t, nil)
	r := fileRunner(t, dir, h)
	evs := r.Step(t0)
	if re := ofKind(evs, "runner_error"); len(re) != 1 || re[0].Stage != "state" {
		t.Fatalf("events = %+v", evs)
	}
	kept, _ := filepath.Glob(orig + ".corrupt-*")
	if len(kept) != 1 {
		t.Fatalf("set-aside copies = %v", kept)
	}
	if data, err := os.ReadFile(filepath.Join(kept[0], "marker")); err != nil || string(data) != "keep" {
		t.Fatalf("original content lost: %q %v", data, err)
	}
	if st, ok, err := LoadState(dir); err != nil || !ok || st.Run == nil {
		t.Fatalf("new state not written: ok=%v err=%v", ok, err)
	}
}

// When the unread file cannot be set aside, Save leaves it untouched until a
// Load succeeds.
func TestSaveRefusesWhileUnreadFileIsInPlace(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, StateFile)
	if err := os.WriteFile(path, []byte("{not json"), 0o600); err != nil {
		t.Fatal(err)
	}
	fs := &FileStore{Dir: dir, rename: func(string, string) error { return errors.New("read-only") }}
	if _, err := fs.Load(); err == nil {
		t.Fatal("load of an unusable file succeeded")
	}
	if err := fs.Save(State{LastError: "x"}); err == nil {
		t.Fatal("Save overwrote a file that was never read")
	}
	if data, _ := os.ReadFile(path); string(data) != "{not json" {
		t.Fatalf("file changed: %q", data)
	}
	// Once it is gone a Load succeeds and saving resumes.
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if _, err := fs.Load(); err != nil {
		t.Fatal(err)
	}
	if err := fs.Save(State{}); err != nil {
		t.Fatalf("Save after a good Load: %v", err)
	}
}

// Two corruptions keep two copies.
func TestSetAsideKeepsEarlierCopies(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, StateFile)
	now := t0
	fs := &FileStore{Dir: dir, Now: func() time.Time { return now }}
	for i, body := range []string{"{first", "{second", "{third"} {
		if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		if i == 2 {
			now = now.Add(time.Hour)
		}
		if _, err := fs.Load(); err == nil {
			t.Fatal("load of a corrupt file succeeded")
		}
	}
	kept, _ := filepath.Glob(path + ".corrupt-*")
	if len(kept) != 3 {
		t.Fatalf("copies = %v, want 3 (same second included)", kept)
	}
	seen := map[string]bool{}
	for _, k := range kept {
		data, _ := os.ReadFile(k)
		seen[string(data)] = true
	}
	if len(seen) != 3 {
		t.Fatalf("copies share content: %v", seen)
	}
}

// The v1 file uses snake_case keys all through, runner types included.
func TestStateFileKeysAreSnakeCase(t *testing.T) {
	dir := t.TempDir()
	if err := SaveState(dir, sampleState()); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(dir, StateFile))
	if err != nil {
		t.Fatal(err)
	}
	var generic any
	if err := json.Unmarshal(data, &generic); err != nil {
		t.Fatal(err)
	}
	good := regexp.MustCompile(`^[a-z][a-z0-9_]*$`)
	var walk func(path string, v any)
	walk = func(path string, v any) {
		switch x := v.(type) {
		case map[string]any:
			for k, c := range x {
				if !good.MatchString(k) {
					t.Errorf("key %q at %s is not snake_case", k, path)
				}
				walk(path+"."+k, c)
			}
		case []any:
			for _, c := range x {
				walk(path+"[]", c)
			}
		}
	}
	walk("$", generic)
	for _, k := range []string{"last_scheduled_start", "run", "last_error", "unpublished", "version"} {
		if !strings.Contains(string(data), `"`+k+`"`) {
			t.Errorf("key %q missing", k)
		}
	}
}

func TestFileStoreConcurrentUse(t *testing.T) {
	fs := &FileStore{Dir: t.TempDir()}
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			for j := 0; j < 25; j++ {
				fs.SetUnpublished([]Result{{Serial: "S1"}})
				_ = fs.Unpublished()
				if err := fs.Save(State{}); err != nil {
					t.Error(err)
				}
				_, _ = fs.Load()
			}
		}(i)
	}
	wg.Wait()
}
