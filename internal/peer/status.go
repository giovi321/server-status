package peer

import "time"

// State is the reachability state of one target.
type State string

const (
	StateUp      State = "up"
	StateDown    State = "down"
	StateUnknown State = "unknown"
)

// TargetStatus is the tracked status of one target.
type TargetStatus struct {
	State   State     `json:"state"`
	Since   time.Time `json:"since"`             // up: when it came up; down: first failure of the streak
	Failing int       `json:"failing,omitempty"` // consecutive all-probe failures
}

// DownAfter is the number of consecutive all-probe failures that turns a target down.
const DownAfter = 3

type trackedTarget struct {
	status      TargetStatus
	streakStart time.Time // first failing cycle of the current streak
}

// Tracker keeps per-target failure streaks. It is not safe for concurrent
// use: the caller (the engine) serialises calls.
type Tracker struct {
	order   []string
	after   map[string][]string
	targets map[string]*trackedTarget
}

// NewTracker returns a tracker for targets, given in dependency order (a target
// comes after every target listed in its after entry). Every target starts unknown.
func NewTracker(targets []string, after map[string][]string) *Tracker {
	t := &Tracker{
		order:   append([]string(nil), targets...),
		after:   make(map[string][]string, len(after)),
		targets: make(map[string]*trackedTarget, len(targets)),
	}
	for n, deps := range after {
		t.after[n] = append([]string(nil), deps...)
	}
	for _, n := range targets {
		t.targets[n] = &trackedTarget{status: TargetStatus{State: StateUnknown}}
	}
	return t
}

// Update applies one probe cycle at now and returns the status of every known
// target. Targets are evaluated in dependency order, so a dependency's new
// state gates its dependents in the same cycle. A target with no results (absent
// or an empty slice) is not probed and keeps its status, unless a dependency
// that is not up gates it to unknown.
func (t *Tracker) Update(now time.Time, results map[string][]ProbeResult) map[string]TargetStatus {
	out := make(map[string]TargetStatus, len(t.order))
	for _, name := range t.order {
		tt := t.targets[name]
		if t.gated(name) {
			tt.status = TargetStatus{State: StateUnknown}
			tt.streakStart = time.Time{}
			out[name] = tt.status
			continue
		}
		res := results[name]
		if len(res) > 0 {
			anyOK := false
			for _, r := range res {
				if r.OK {
					anyOK = true
					break
				}
			}
			if anyOK {
				if tt.status.State != StateUp {
					tt.status.Since = now
				}
				tt.status.State = StateUp
				tt.status.Failing = 0
				tt.streakStart = time.Time{}
			} else {
				if tt.status.Failing == 0 {
					tt.streakStart = now
				}
				tt.status.Failing++
				if tt.status.Failing >= DownAfter {
					if tt.status.State != StateDown {
						tt.status.Since = tt.streakStart
					}
					tt.status.State = StateDown
				}
			}
		}
		out[name] = tt.status
	}
	return out
}

// Abstain is called instead of Update on a cycle whose results do not count
// (this observer's controls failed): every status is kept, and a failure
// streak still in progress is dropped, so failures seen while cut off never
// count toward a down state.
func (t *Tracker) Abstain() {
	for _, tt := range t.targets {
		if tt.status.State != StateDown && tt.status.Failing > 0 {
			tt.status.Failing = 0
			tt.streakStart = time.Time{}
		}
	}
}

func (t *Tracker) gated(name string) bool {
	for _, dep := range t.after[name] {
		d, ok := t.targets[dep]
		if !ok || d.status.State != StateUp {
			return true
		}
	}
	return false
}
