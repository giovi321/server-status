package smarttest

import (
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/panopticon"
)

// Results of one disk in one run.
const (
	ResultPassed  = "passed"
	ResultFailed  = "failed"
	ResultAborted = "aborted"
	ResultTimeout = "timeout"
	ResultSkipped = "skipped"
	ResultError   = "error"
)

// Reasons a disk waits. They go into test_deferred events and the run state.
const (
	ReasonGroup       = "group busy"
	ReasonArrayBusy   = "array busy"
	ReasonMaintenance = "maintenance"
	ReasonForeign     = "self-test already running"
	ReasonNotPresent  = "disk not present"
	ReasonRetry       = "retry after interrupted test"
	ReasonMaxParallel = "max parallel reached"
	ReasonStagger     = "stagger"
	ReasonTopology    = "topology unavailable"
)

// Disk and run states.
const (
	StateWaiting = "waiting"
	StateTesting = "testing"
	StateDone    = "done"
	RunRunning   = "running"
	RunFinished  = "finished"
)

const (
	retryAfter    = time.Hour
	noEstimateLng = 24 * time.Hour
	noEstimateSht = time.Hour
)

// Source gives the runner the live system: the storage topology and the set
// of disks the SMART collector publishes (kernel name to component). Both are
// read at every step, so a disk is found by serial each time.
type Source interface {
	Topology() (panopticon.StoragePayload, error)
	SmartDisks() map[string]string
}

// Result is the outcome of one disk in one run.
type Result struct {
	Run           string    `json:"run"`
	Component     string    `json:"component"`
	Device        string    `json:"device"`
	Serial        string    `json:"serial"`
	Model         string    `json:"model"`
	Type          string    `json:"type"`
	Result        string    `json:"result"`
	Detail        string    `json:"detail"`
	Groups        []string  `json:"groups"`
	Started       time.Time `json:"started"`
	Ended         time.Time `json:"ended"`
	LBAFirstError *int64    `json:"lba_first_error"`
	PowerOnHours  int64     `json:"power_on_hours"`
	Retries       int       `json:"retries"`
	// ExitBits is the non-fatal part of smartctl's exit status for the report
	// read after the test (bits 2 to 7); 0 when none is set.
	ExitBits int `json:"exit_bits,omitempty"`
}

// Event is something the runner reports. Kind is one of run_started,
// test_started, test_deferred, test_finished, run_finished and runner_error.
type Event struct {
	Kind      string
	At        time.Time
	Run       string
	Component string
	Device    string
	Type      string
	Reason    string
	Detail    string
	Outcome   string // test_finished: the result name
	Estimate  time.Duration
	Disks     []string       // run_started: components in order
	Counts    map[string]int // run_finished: disks per result
	Stage     string         // runner_error
	Command   string         // runner_error
	Exit      int            // runner_error
	Stderr    string         // runner_error, at most 1000 bytes
	Result    *Result        // test_finished
	// Report is the full smartctl report read right after a test ended, on
	// test_finished.
	Report []byte
}

// RunDisk is one disk of a run.
type RunDisk struct {
	Component  string    `json:"component"`
	Serial     string    `json:"serial"`
	WWN        string    `json:"wwn"`
	Device     string    `json:"device"`
	Model      string    `json:"model"`
	Groups     []string  `json:"groups"`
	State      string    `json:"state"`
	Reason     string    `json:"reason"`
	Foreign    bool      `json:"foreign"` // a test started by hand is running; not ours
	Progress   int       `json:"progress"`
	Started    time.Time `json:"started"`
	StartHours int64     `json:"start_hours"`
	// StartEntry is the newest self-test log entry when the test started. A
	// test counts as finished only when the log has a different newest entry.
	StartEntry *LogEntry `json:"start_entry"`
	Deadline   time.Time `json:"deadline"`
	Retries    int       `json:"retries"`
	RetryAt    time.Time `json:"retry_at"`
	LastPoll   time.Time `json:"last_poll"`
	Result     string    `json:"result"`
	Detail     string    `json:"detail"`
	Ended      time.Time `json:"ended"`
	// HealthBits are the smartctl health exit bits (8 and 16) seen on any
	// status read of this disk during the run; they go into the result.
	HealthBits int `json:"health_bits,omitempty"`
}

// Run is a queue of disks, kept in the state so a restart carries on.
type Run struct {
	ID        string    `json:"id"`
	Type      string    `json:"type"`
	Started   time.Time `json:"started"`
	Scheduled bool      `json:"scheduled"`
	State     string    `json:"state"`
	Disks     []RunDisk `json:"disks"`
	Unmatched []string  `json:"unmatched"`
	HadError  bool      `json:"had_error"`
	// Aborted is set when the run was stopped by the abort command; AbortedAt
	// is when.
	Aborted   bool      `json:"aborted"`
	AbortedAt time.Time `json:"aborted_at"`
}

// State is everything the runner persists.
type State struct {
	// LastScheduledStart is when the last scheduled run started. It decides
	// whether the current window already ran.
	LastScheduledStart time.Time `json:"last_scheduled_start"`
	Run                *Run      `json:"run"`
	LastError          string    `json:"last_error"`
}

// Store persists the runner state.
type Store interface {
	Load() (State, error)
	Save(State) error
}

// Runner runs the scheduled self-tests. It is driven by Step and holds no
// goroutines or timers of its own.
type Runner struct {
	// mu guards state, pending and lastFail: Step, State and LastError may
	// be called from different goroutines.
	mu       sync.Mutex
	lastFail map[string]string // message of the last runner_error per stage and component; not persisted
	cfg      config.SmartTestsConfig
	loc      *time.Location
	src      Source
	ctl      Smartctl
	busy     Busy
	store    Store
	state    State
	pending  []Event
	// DevType returns the smartctl -d type for a kernel name. Nil means the
	// default for every disk.
	DevType func(dev string) string
}

// NewRunner builds a runner and loads its state. A state that cannot be read
// is reported as a runner_error by the first Step and replaced.
func NewRunner(cfg config.SmartTestsConfig, loc *time.Location, src Source, ctl Smartctl, busy Busy, store Store) *Runner {
	r := &Runner{cfg: cfg, loc: loc, src: src, ctl: ctl, busy: busy, store: store}
	st, err := store.Load()
	if err != nil {
		r.pending = append(r.pending, r.fail(time.Time{}, "state", "", err))
	} else {
		r.state = st
	}
	return r
}

// State returns a deep copy of the persisted state, for the state topic.
func (r *Runner) State() State {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.state.clone()
}

// clone copies the state, including the run and its disks.
func (s State) clone() State {
	if s.Run == nil {
		return s
	}
	run := *s.Run
	run.Unmatched = append([]string(nil), s.Run.Unmatched...)
	run.Disks = make([]RunDisk, len(s.Run.Disks))
	for i, d := range s.Run.Disks {
		d.Groups = append([]string(nil), d.Groups...)
		if d.StartEntry != nil {
			e := *d.StartEntry
			if e.LBA != nil {
				l := *e.LBA
				e.LBA = &l
			}
			d.StartEntry = &e
		}
		run.Disks[i] = d
	}
	s.Run = &run
	return s
}

// LastError is the text of the most recent runner failure, empty when the
// last run was clean.
func (r *Runner) LastError() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.state.LastError
}

func (r *Runner) devType(dev string) string {
	if r.DevType == nil {
		return ""
	}
	return r.DevType(dev)
}

// Step runs one tick: it reads each disk under test, starts what the gates
// allow, ends the run when every disk is done, and saves the state. It is
// deterministic for a given now and system state. A panic is recovered and
// reported as a runner_error.
func (r *Runner) Step(now time.Time) (evs []Event) {
	r.mu.Lock()
	defer r.mu.Unlock()
	defer func() {
		if p := recover(); p != nil {
			evs = append(evs, r.fail(now, "panic", "", fmt.Errorf("panic: %v", p)))
			r.save(now, &evs)
		}
	}()
	if !r.cfg.Enabled {
		return nil
	}
	evs = append(evs, r.pending...)
	r.pending = nil

	fresh, unmatched, terr := r.topology()
	if terr == nil {
		r.topologyRecovered()
	}
	if run := r.state.Run; run == nil || run.State != RunRunning {
		if r.shouldStart(now) {
			if terr != nil {
				evs = append(evs, r.fail(now, "topology", "", terr))
			} else {
				evs = append(evs, r.startRun(now, fresh, unmatched)...)
			}
		}
	}
	if run := r.state.Run; run != nil && run.State == RunRunning {
		for i := range run.Disks {
			refresh(&run.Disks[i], find(fresh, &run.Disks[i]))
		}
		if terr != nil {
			evs = append(evs, r.fail(now, "topology", "", terr))
		}
		evs = append(evs, r.watch(now, run, fresh)...)
		evs = append(evs, r.expire(now, run)...)
		evs = append(evs, r.dispatch(now, run, fresh, terr)...)
		evs = append(evs, r.finish(now, run)...)
	}
	r.save(now, &evs)
	return evs
}

// topology reads the disks and their groups. Any error, including an
// incomplete topology, returns no disks: a missed group could put two
// members of one array under test together.
func (r *Runner) topology() (disks []Disk, unmatched []string, err error) {
	p, err := r.src.Topology()
	if err != nil {
		return nil, nil, err
	}
	if err := TopologyError(p); err != nil {
		return nil, nil, err
	}
	disks, unmatched = Disks(p, r.cfg, r.src.SmartDisks())
	return disks, unmatched, nil
}

// shouldStart is the schedule trigger. A run is due when the clock is in a
// window and the last scheduled start is before that window's start. The
// window that contains now started less than 24 hours ago (a window is
// shorter than a day and two windows are at least a week apart), so it is the
// first one after now minus 24 hours. Asking only for the next window after
// now would miss a restart inside the window.
func (r *Runner) shouldStart(now time.Time) bool {
	if !InWindow(r.cfg.Schedule, now.In(r.loc)) {
		return false
	}
	ws := NextRun(r.cfg.Schedule, now.Add(-24*time.Hour), r.loc)
	return !ws.IsZero() && r.state.LastScheduledStart.Before(ws)
}

func (r *Runner) startRun(now time.Time, fresh []Disk, unmatched []string) []Event {
	r.state.LastScheduledStart = now
	return r.newRun(now, r.cfg.Type, true, fresh, unmatched)
}

// newRun queues a run over the given disks and returns its run_started event.
func (r *Runner) newRun(now time.Time, typ string, scheduled bool, fresh []Disk, unmatched []string) []Event {
	id := now.UTC().Format(time.RFC3339)
	if prev := r.state.Run; prev != nil {
		// A run that follows another in the same second must not reuse its id:
		// results are keyed by run and component.
		if base := id; prev.ID == base || strings.HasPrefix(prev.ID, base+"-") {
			for n := 2; id == base || id == prev.ID; n++ {
				id = fmt.Sprintf("%s-%d", base, n)
			}
		}
	}
	run := &Run{ID: id, Type: typ, Started: now, Scheduled: scheduled,
		State: RunRunning, Unmatched: unmatched}
	for _, d := range fresh {
		run.Disks = append(run.Disks, RunDisk{Component: d.Component, Serial: d.Serial, WWN: d.WWN,
			Device: d.Device, Model: d.Model, Groups: d.Groups, State: StateWaiting})
	}
	r.state.Run = run
	r.lastFail = nil // a fault that lasts into a new run is reported again
	ev := Event{Kind: "run_started", At: now, Run: run.ID, Type: run.Type}
	for _, d := range run.Disks {
		ev.Disks = append(ev.Disks, d.Component)
	}
	if len(unmatched) > 0 {
		ev.Detail = "arrays not found: " + strings.Join(unmatched, ", ")
	}
	return []Event{ev}
}

// find matches a run disk to a current disk by serial, else by WWN.
func find(fresh []Disk, d *RunDisk) *Disk {
	for i := range fresh {
		if d.Serial != "" && strings.EqualFold(fresh[i].Serial, d.Serial) {
			return &fresh[i]
		}
	}
	if d.Serial == "" && d.WWN != "" {
		for i := range fresh {
			if fresh[i].WWN != "" && normWWN(fresh[i].WWN) == normWWN(d.WWN) {
				return &fresh[i]
			}
		}
	}
	return nil
}

// refresh copies the current kernel name, model and groups onto a run disk.
func refresh(d *RunDisk, cur *Disk) {
	if cur == nil {
		return
	}
	d.Device, d.Model, d.Groups = cur.Device, cur.Model, cur.Groups
}

// dispatch starts every waiting disk the gates allow.
func (r *Runner) dispatch(now time.Time, run *Run, fresh []Disk, terr error) []Event {
	var evs []Event
	for i := range run.Disks {
		d := &run.Disks[i]
		if d.State != StateWaiting {
			continue
		}
		cur := find(fresh, d)
		refresh(d, cur)
		kind, detail := r.gate(now, run, d, cur != nil, terr)
		if kind != "" {
			evs = append(evs, r.deferDisk(now, run, d, kind, detail)...)
			continue
		}
		evs = append(evs, r.begin(now, run, d)...)
	}
	return evs
}

// begin reads the drive and starts its test. A test already running is
// waited for, never aborted and never counted as ours.
func (r *Runner) begin(now time.Time, run *Run, d *RunDisk) []Event {
	dt := r.devType(d.Device)
	st, err := r.ctl.Status(d.Device, dt)
	if err != nil {
		return r.diskError(now, run, d, "status", err)
	}
	r.recovered("status", d.Component)
	if st.InProgress {
		d.Foreign = true
		d.LastPoll = now
		return r.deferDisk(now, run, d, ReasonForeign, "")
	}
	if err := r.ctl.Start(d.Device, dt, run.Type); err != nil {
		return r.diskError(now, run, d, "start", err)
	}
	est := st.Estimate
	if run.Type == "short" {
		est = st.EstimateShort
	}
	factor := r.cfg.LimitFactor
	if factor <= 0 {
		factor = 2
	}
	limit := time.Duration(float64(noEstimateLng) * factor / 2)
	if run.Type == "short" {
		limit = time.Duration(float64(noEstimateSht) * factor / 2)
	}
	if est > 0 {
		limit = time.Duration(factor*float64(est)) + r.cfg.LimitExtra
	}
	d.StartEntry = nil
	if len(st.LogEntries) > 0 {
		e := st.LogEntries[0]
		d.StartEntry = &e
	}
	d.State, d.Reason, d.Foreign = StateTesting, "", false
	d.Started, d.LastPoll, d.StartHours, d.Deadline = now, now, st.PowerOnHours, now.Add(limit)
	d.Progress, d.RetryAt = 0, time.Time{}
	return []Event{{Kind: "test_started", At: now, Run: run.ID, Component: d.Component, Device: d.Device,
		Type: run.Type, Estimate: est}}
}

// diskError ends a disk with the result error, or skipped when the drive does
// not support self-tests.
func (r *Runner) diskError(now time.Time, run *Run, d *RunDisk, stage string, err error) []Event {
	if errors.Is(err, ErrNotSupported) {
		return r.complete(now, run, d, ResultSkipped, "not supported", nil, 0)
	}
	run.HadError = true
	evs := []Event{r.fail(now, stage, d.Component, err)}
	return append(evs, r.complete(now, run, d, ResultError, err.Error(), nil, 0)...)
}

// complete ends a disk with a result and reads the drive's report for it.
func (r *Runner) complete(now time.Time, run *Run, d *RunDisk, result, detail string, lba *int64, hours int64) []Event {
	return r.conclude(now, run, d, result, detail, lba, hours, true)
}

// conclude is complete with a choice on reading the report. A disk that is not
// in the topology has no device to read it from.
func (r *Runner) conclude(now time.Time, run *Run, d *RunDisk, result, detail string, lba *int64, hours int64, report bool) []Event {
	d.State, d.Result, d.Detail, d.Ended, d.Foreign = StateDone, result, detail, now, false
	res := &Result{Run: run.ID, Component: d.Component, Device: d.Device, Serial: d.Serial, Model: d.Model, Type: run.Type,
		Result: result, Detail: detail, Groups: d.Groups, Started: d.Started, Ended: now, LBAFirstError: lba,
		PowerOnHours: hours, Retries: d.Retries, ExitBits: d.HealthBits}
	ev := Event{Kind: "test_finished", At: now, Run: run.ID, Component: d.Component, Device: d.Device,
		Type: run.Type, Outcome: result, Detail: detail, Result: res}
	var evs []Event
	if report && !d.Started.IsZero() && result != ResultError {
		rep, bits, err := r.ctl.Report(d.Device, r.devType(d.Device))
		if err != nil {
			run.HadError = true
			evs = append(evs, r.fail(now, "report", d.Component, err))
		} else {
			ev.Report = rep
			res.ExitBits = bits | d.HealthBits
		}
	}
	return append(evs, ev)
}

// finish closes the run when no disk is left.
func (r *Runner) finish(now time.Time, run *Run) []Event {
	counts := map[string]int{}
	for i := range run.Disks {
		d := &run.Disks[i]
		if d.State != StateDone {
			return nil
		}
		counts[d.Result]++
	}
	run.State = RunFinished
	if !run.HadError {
		r.state.LastError = ""
	}
	return []Event{{Kind: "run_finished", At: now, Run: run.ID, Counts: counts}}
}

// fail records a runner failure. It returns a runner_error event unless the
// same failure is already the last one of its stage and component, so a fault that lasts does not repeat
// at every poll.
func (r *Runner) fail(now time.Time, stage, component string, err error) Event {
	// A topology fault does not mark the run: it only defers starts, and it
	// clears itself once the topology reads whole again.
	if run := r.state.Run; run != nil && run.State == RunRunning && stage != "topology" {
		run.HadError = true
	}
	ev := Event{Kind: "runner_error", At: now, Stage: stage, Component: component}
	var ce *CommandError
	if errors.As(err, &ce) {
		ev.Command, ev.Exit, ev.Stderr = ce.Command, ce.Exit, cut(ce.Stderr, 1000)
	} else {
		ev.Stderr = cut(err.Error(), 1000)
	}
	msg := stage + ": " + err.Error()
	if component != "" {
		msg = component + " " + msg
	}
	key := stage + "\x00" + component
	if r.lastFail[key] == msg {
		ev.Kind = ""
	}
	if r.lastFail == nil {
		r.lastFail = map[string]string{}
	}
	r.lastFail[key] = msg
	r.state.LastError = msg
	return ev
}

// topologyPrefix starts the LastError text of a topology fault.
const topologyPrefix = "topology: "

// topologyRecovered clears a topology fault once the topology reads whole
// again, including one kept in the saved state from before a restart.
func (r *Runner) topologyRecovered() {
	r.recovered("topology", "")
	if strings.HasPrefix(r.state.LastError, topologyPrefix) {
		r.state.LastError = ""
	}
}

// recovered forgets the last failure of a stage and component after a
// success, so the same failure coming back later is reported again.
func (r *Runner) recovered(stage, component string) {
	delete(r.lastFail, stage+"\x00"+component)
}

// save writes the state after a change. A failure is reported once.
func (r *Runner) save(now time.Time, evs *[]Event) {
	kept := (*evs)[:0]
	for _, e := range *evs {
		if e.Kind != "" {
			kept = append(kept, e)
		}
	}
	*evs = kept
	if err := r.store.Save(r.state); err != nil {
		if ev := r.fail(now, "state", "", err); ev.Kind != "" {
			*evs = append(*evs, ev)
		}
	}
}
