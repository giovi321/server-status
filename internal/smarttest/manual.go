package smarttest

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"time"

	"github.com/giovi321/server-status/internal/command"
)

// Errors of the manual commands.
var (
	// ErrRunActive refuses a manual run while a run is in progress.
	ErrRunActive = errors.New("a run is already active")
	// ErrNoRun refuses an abort when no run is in progress.
	ErrNoRun = errors.New("no run is active")
)

// maxRequestDisks is the most disk names one request may list.
const maxRequestDisks = 64

// RunRequest is the payload of the smart-test-run command. Both keys are
// optional: no disks means the disks the config selects, no type means the
// configured type.
type RunRequest struct {
	Disks []string `json:"disks,omitempty"`
	Type  string   `json:"type,omitempty"`
}

// Validate checks a request that did not come through ParseRunRequest.
func (q RunRequest) Validate() error {
	switch q.Type {
	case "", "short", "long":
	default:
		return fmt.Errorf("type %q: must be short or long", q.Type)
	}
	if len(q.Disks) > maxRequestDisks {
		return fmt.Errorf("disks: at most %d names", maxRequestDisks)
	}
	seen := map[string]bool{}
	for _, d := range q.Disks {
		if !ValidDeviceName(d) {
			return fmt.Errorf("disks: %q is not a plain device name such as sda or nvme0n1", d)
		}
		if seen[d] {
			return fmt.Errorf("disks: %q listed twice", d)
		}
		seen[d] = true
	}
	return nil
}

// strictObject decodes payload as one JSON object into v. Unknown keys,
// anything after the object and a payload over the command limit are
// refused. An empty payload is not an error and leaves v alone.
func strictObject(payload []byte, v any) error {
	if len(payload) > command.MaxPayloadBytes {
		return fmt.Errorf("payload longer than %d bytes", command.MaxPayloadBytes)
	}
	body := bytes.TrimSpace(payload)
	if len(body) == 0 {
		return nil
	}
	if body[0] != '{' {
		return errors.New("payload must be a JSON object")
	}
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return fmt.Errorf("payload: %v", err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return errors.New("payload: data after the JSON object")
	}
	return nil
}

// ParseRunRequest reads the payload of smart-test-run.
func ParseRunRequest(payload []byte) (RunRequest, error) {
	var q RunRequest
	if err := strictObject(payload, &q); err != nil {
		return RunRequest{}, err
	}
	if err := q.Validate(); err != nil {
		return RunRequest{}, err
	}
	return q, nil
}

// RunSummary describes a manual run that was queued.
type RunSummary struct {
	ID    string
	Type  string
	Disks int
}

// StartManual queues a run now. It ignores the window and honours every other
// gate: the run goes through the same group, busy, maintenance, max_parallel
// and stagger checks as a scheduled one, on the next Step. It is refused while
// a run is active. With disks listed, the run covers those disks (by kernel
// name now) and the config's exclusions; without, the disks the config selects.
func (r *Runner) StartManual(now time.Time, req RunRequest) (RunSummary, error) {
	if !r.cfg.Enabled {
		return RunSummary{}, errors.New("smart tests are not enabled")
	}
	if err := req.Validate(); err != nil {
		return RunSummary{}, err
	}
	typ := req.Type
	if typ == "" {
		typ = r.cfg.Type
	}
	// Read the system before taking the lock: it runs commands.
	sel := r.cfg
	if len(req.Disks) > 0 {
		sel.Disks, sel.Arrays = "all", nil
	}
	p, err := r.src.Topology()
	if err != nil {
		return RunSummary{}, fmt.Errorf("storage topology: %w", err)
	}
	if err := TopologyError(p); err != nil {
		return RunSummary{}, err
	}
	disks, unmatched := Disks(p, sel, r.src.SmartDisks())
	if len(req.Disks) > 0 {
		byName := map[string]Disk{}
		for _, d := range disks {
			byName[d.Device] = d
		}
		var chosen []Disk
		var unknown []string
		for _, name := range req.Disks {
			if d, ok := byName[name]; ok {
				chosen = append(chosen, d)
			} else {
				unknown = append(unknown, name)
			}
		}
		if len(unknown) > 0 {
			return RunSummary{}, fmt.Errorf("unknown or excluded disk: %s", strings.Join(unknown, ", "))
		}
		disks, unmatched = chosen, nil
	}
	if len(disks) == 0 {
		return RunSummary{}, errors.New("no disks to test")
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	if run := r.state.Run; run != nil && run.State == RunRunning {
		return RunSummary{}, ErrRunActive
	}
	before := r.state
	evs := r.newRun(now, typ, false, disks, unmatched)
	if err := r.store.Save(r.state); err != nil {
		r.state = before
		return RunSummary{}, fmt.Errorf("state not saved: %w", err)
	}
	r.pending = append(r.pending, evs...)
	return RunSummary{ID: r.state.Run.ID, Type: typ, Disks: len(disks)}, nil
}

// AbortSummary says what an abort did, by disk component.
type AbortSummary struct {
	Aborted []string // tests the agent started, stopped and marked aborted
	Dropped int      // disks that were still queued
	Failed  []string // tests that could not be stopped; they carry on
	Ended   []string // tests that had already ended; the next step records their real result
}

// Abort stops the tests the agent started in the active run, marks them
// aborted and drops the queue. A test somebody else started is never touched.
// A drive is found by serial in the current topology, never by the kernel
// name stored at start; one that cannot be found or stopped is left running,
// reported in Failed, and still ends by its own result or time limit. The
// abort is recorded in the run.
func (r *Runner) Abort(now time.Time) (AbortSummary, error) {
	var sum AbortSummary
	fresh, _, terr := r.topology() // before the lock: it runs commands
	r.mu.Lock()
	defer r.mu.Unlock()
	run := r.state.Run
	if run == nil || run.State != RunRunning {
		return sum, ErrNoRun
	}
	var evs []Event
	for i := range run.Disks {
		d := &run.Disks[i]
		switch d.State {
		case StateTesting:
			cur := find(fresh, d)
			if terr != nil || cur == nil {
				sum.Failed = append(sum.Failed, d.Component)
				continue
			}
			refresh(d, cur)
			st, err := r.ctl.Status(d.Device, r.devType(d.Device))
			if err != nil {
				evs = append(evs, r.fail(now, "status", d.Component, err))
				sum.Failed = append(sum.Failed, d.Component)
				continue
			}
			if !st.InProgress {
				// The test ended since the last poll: keep its real result.
				d.LastPoll = time.Time{}
				sum.Ended = append(sum.Ended, d.Component)
				continue
			}
			if err := r.ctl.Abort(d.Device, r.devType(d.Device)); err != nil {
				evs = append(evs, r.fail(now, "abort", d.Component, err))
				sum.Failed = append(sum.Failed, d.Component)
				continue
			}
			evs = append(evs, r.conclude(now, run, d, ResultAborted, "aborted by request", nil, 0, true)...)
			sum.Aborted = append(sum.Aborted, d.Component)
		case StateWaiting:
			detail := "run aborted before this disk started"
			if d.Retries > 0 {
				detail = "interrupted; the retry did not start (run aborted)"
			}
			evs = append(evs, r.conclude(now, run, d, ResultSkipped, detail, nil, 0, false)...)
			sum.Dropped++
		}
	}
	run.Aborted, run.AbortedAt = true, now
	evs = append(evs, r.finish(now, run)...)
	r.save(now, &evs)
	r.pending = append(r.pending, evs...)
	return sum, nil
}
