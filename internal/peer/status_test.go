package peer

import (
	"testing"
	"time"
)

var statusT0 = time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)

func failing() map[string][]ProbeResult {
	return map[string][]ProbeResult{"home": {{Name: "tcp", OK: false, Err: "refused"}}}
}

func passing() map[string][]ProbeResult {
	return map[string][]ProbeResult{"home": {{Name: "tcp", OK: true}}}
}

func TestTrackerDownAfterThreeFailures(t *testing.T) {
	tr := NewTracker([]string{"home"}, nil)
	st := tr.Update(statusT0, passing())["home"]
	if st.State != StateUp || !st.Since.Equal(statusT0) {
		t.Fatalf("t0: %+v", st)
	}
	t1, t2, t3 := statusT0.Add(time.Minute), statusT0.Add(2*time.Minute), statusT0.Add(3*time.Minute)
	if st = tr.Update(t1, failing())["home"]; st.State != StateUp || st.Failing != 1 {
		t.Fatalf("t1: %+v", st)
	}
	if st = tr.Update(t2, failing())["home"]; st.State != StateUp || st.Failing != 2 {
		t.Fatalf("t2: %+v", st)
	}
	st = tr.Update(t3, failing())["home"]
	if st.State != StateDown || !st.Since.Equal(t1) || st.Failing != DownAfter {
		t.Fatalf("t3: %+v", st)
	}
}

func TestTrackerUpOnFirstSuccess(t *testing.T) {
	tr := NewTracker([]string{"home"}, nil)
	for i := 0; i < DownAfter; i++ {
		tr.Update(statusT0.Add(time.Duration(i)*time.Minute), failing())
	}
	t5 := statusT0.Add(5 * time.Minute)
	res := map[string][]ProbeResult{"home": {
		{Name: "a", OK: false}, {Name: "b", OK: true}, {Name: "c", OK: false},
	}}
	st := tr.Update(t5, res)["home"]
	if st.State != StateUp || !st.Since.Equal(t5) || st.Failing != 0 {
		t.Fatalf("got %+v", st)
	}
	// stays up: Since is kept
	st = tr.Update(t5.Add(time.Minute), passing())["home"]
	if !st.Since.Equal(t5) {
		t.Fatalf("since moved: %+v", st)
	}
}

func TestTrackerAfterGatesToUnknown(t *testing.T) {
	tr := NewTracker([]string{"tunnel", "panopticon"}, map[string][]string{"panopticon": {"tunnel"}})
	mk := func(tunnelOK bool) map[string][]ProbeResult {
		return map[string][]ProbeResult{
			"tunnel":     {{Name: "wg", OK: tunnelOK}},
			"panopticon": {{Name: "http", OK: false}},
		}
	}
	now := statusT0
	step := func(tunnelOK bool) map[string]TargetStatus {
		now = now.Add(time.Minute)
		return tr.Update(now, mk(tunnelOK))
	}
	// tunnel down: dependent is unknown after 5 cycles of its own failures
	var out map[string]TargetStatus
	for i := 0; i < 5; i++ {
		out = step(false)
	}
	p := out["panopticon"]
	if p.State != StateUnknown || !p.Since.IsZero() || p.Failing != 0 {
		t.Fatalf("gated: %+v", p)
	}
	// tunnel back up: needs 3 fresh failures, same cycle gate lifts
	out = step(true)
	if out["panopticon"].State != StateUnknown || out["panopticon"].Failing != 1 {
		t.Fatalf("fresh 1: %+v", out["panopticon"])
	}
	out = step(true)
	if out["panopticon"].State != StateUnknown || out["panopticon"].Failing != 2 {
		t.Fatalf("fresh 2: %+v", out["panopticon"])
	}
	out = step(true)
	if out["panopticon"].State != StateDown {
		t.Fatalf("fresh 3: %+v", out["panopticon"])
	}
}

func TestTrackerStartsUnknown(t *testing.T) {
	tr := NewTracker([]string{"home", "host1"}, nil)
	out := tr.Update(statusT0, map[string][]ProbeResult{"home": {}})
	for _, n := range []string{"home", "host1"} {
		st, ok := out[n]
		if !ok || st.State != StateUnknown || !st.Since.IsZero() || st.Failing != 0 {
			t.Fatalf("%s: %+v ok=%v", n, st, ok)
		}
	}
}

func TestTrackerRecoversThenFailsAgain(t *testing.T) {
	tr := NewTracker([]string{"home"}, nil)
	at := func(i int) time.Time { return statusT0.Add(time.Duration(i) * time.Minute) }
	for i := 0; i < DownAfter; i++ {
		tr.Update(at(i), failing())
	}
	tr.Update(at(10), passing())
	var st TargetStatus
	for i := 11; i < 11+DownAfter; i++ {
		st = tr.Update(at(i), failing())["home"]
	}
	if st.State != StateDown || !st.Since.Equal(at(11)) {
		t.Fatalf("got %+v", st)
	}
}

func TestTrackerStaysDown(t *testing.T) {
	tr := NewTracker([]string{"home"}, nil)
	at := func(i int) time.Time { return statusT0.Add(time.Duration(i) * time.Minute) }
	var st TargetStatus
	for i := 0; i < DownAfter+2; i++ {
		st = tr.Update(at(i), failing())["home"]
	}
	if st.State != StateDown || !st.Since.Equal(at(0)) || st.Failing != DownAfter+2 {
		t.Fatalf("got %+v", st)
	}
}
