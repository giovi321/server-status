package peer

import (
	"reflect"
	"testing"
	"time"
)

var agreeNow = time.Date(2026, 1, 10, 12, 0, 0, 0, time.UTC)

func agreeStale() time.Time { return agreeNow.Add(-3 * time.Minute) }

// obsView builds a view received at `at` from observer with the given
// controls and target status. A zero state leaves the target out.
func obsView(observer string, at time.Time, controls bool, target string, state State, since time.Time) Received {
	v := View{V: ViewVersion, Observer: observer, At: at, Controls: controls, Targets: map[string]TargetStatus{}}
	if state != "" {
		v.Targets[target] = TargetStatus{State: state, Since: since}
	}
	return Received{View: v, At: at}
}

func TestDecideTable(t *testing.T) {
	obs := []string{"observer-a", "observer-b"}
	early := agreeNow.Add(-10 * time.Minute)
	late := agreeNow.Add(-5 * time.Minute)
	old := agreeNow.Add(-4 * time.Minute)
	cases := []struct {
		name    string
		a, b    Received
		want    Verdict
		noViewB bool
	}{
		{
			name: "both down",
			a:    obsView("observer-a", agreeNow, true, "home", StateDown, late),
			b:    obsView("observer-b", agreeNow, true, "home", StateDown, early),
			want: Verdict{Target: "home", Kind: VerdictDown, Since: early, Down: []string{"observer-a", "observer-b"}},
		},
		{
			name: "split",
			a:    obsView("observer-a", agreeNow, true, "home", StateDown, late),
			b:    obsView("observer-b", agreeNow, true, "home", StateUp, early),
			want: Verdict{Target: "home", Kind: VerdictPath, Since: late, Down: []string{"observer-a"}, Up: []string{"observer-b"}},
		},
		{
			name: "lone, other abstains",
			a:    obsView("observer-a", agreeNow, true, "home", StateDown, late),
			b:    obsView("observer-b", agreeNow, false, "home", StateDown, early),
			want: Verdict{Target: "home", Kind: VerdictDownSingle, Since: late, Down: []string{"observer-a"}, Abstain: []string{"observer-b"}},
		},
		{
			name: "lone, other unreachable",
			a:    obsView("observer-a", agreeNow, true, "home", StateDown, late),
			b:    obsView("observer-b", old, true, "home", StateDown, early),
			want: Verdict{Target: "home", Kind: VerdictDownSingle, Since: late, Down: []string{"observer-a"}, Unreachable: []string{"observer-b"}},
		},
		{
			name:    "lone, other never seen",
			a:       obsView("observer-a", agreeNow, true, "home", StateDown, late),
			noViewB: true,
			want:    Verdict{Target: "home", Kind: VerdictDownSingle, Since: late, Down: []string{"observer-a"}, Unreachable: []string{"observer-b"}},
		},
		{
			name: "all abstain",
			a:    obsView("observer-a", agreeNow, false, "home", StateDown, late),
			b:    obsView("observer-b", agreeNow, false, "home", StateDown, early),
			want: Verdict{Target: "home", Kind: VerdictCutOff, Abstain: []string{"observer-a", "observer-b"}},
		},
		{
			name: "both up",
			a:    obsView("observer-a", agreeNow, true, "home", StateUp, late),
			b:    obsView("observer-b", agreeNow, true, "home", StateUp, early),
			want: Verdict{Target: "home", Kind: VerdictUp, Up: []string{"observer-a", "observer-b"}},
		},
		{
			name: "dependency gated",
			a:    obsView("observer-a", agreeNow, true, "home", StateUnknown, time.Time{}),
			b:    obsView("observer-b", agreeNow, true, "home", StateUnknown, time.Time{}),
			want: Verdict{Target: "home", Kind: VerdictUnknown},
		},
		{
			name: "one unknown, one down",
			a:    obsView("observer-a", agreeNow, true, "home", StateUnknown, time.Time{}),
			b:    obsView("observer-b", agreeNow, true, "home", StateDown, early),
			want: Verdict{Target: "home", Kind: VerdictDownSingle, Since: early, Down: []string{"observer-b"}},
		},
		{
			name: "missing target",
			a:    obsView("observer-a", agreeNow, true, "home", "", time.Time{}),
			b:    obsView("observer-b", agreeNow, true, "home", "", time.Time{}),
			want: Verdict{Target: "home", Kind: VerdictUnknown},
		},
		{
			name: "one abstains, one stale",
			a:    obsView("observer-a", agreeNow, false, "home", StateDown, late),
			b:    obsView("observer-b", old, true, "home", StateDown, early),
			want: Verdict{Target: "home", Kind: VerdictCutOff, Abstain: []string{"observer-a"}, Unreachable: []string{"observer-b"}},
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			views := map[string]Received{"observer-a": c.a}
			if !c.noViewB {
				views["observer-b"] = c.b
			}
			got := Decide("home", obs, views, agreeNow, agreeStale())
			if !verdictEqual(got, c.want) {
				t.Fatalf("got  %+v\nwant %+v", got, c.want)
			}
		})
	}
}

func TestDecideStaleBoundary(t *testing.T) {
	obs := []string{"observer-a", "observer-b"}
	views := map[string]Received{
		"observer-a": obsView("observer-a", agreeNow, true, "home", StateDown, agreeNow),
		"observer-b": obsView("observer-b", agreeStale(), true, "home", StateDown, agreeNow),
	}
	if got := Decide("home", obs, views, agreeNow, agreeStale()); got.Kind != VerdictDown {
		t.Fatalf("a view received exactly at the stale instant is fresh: %+v", got)
	}
}

func TestDecideObserverTarget(t *testing.T) {
	obs := []string{"observer-a", "observer-b"}
	since := agreeNow.Add(-7 * time.Minute)
	views := map[string]Received{
		"observer-a": obsView("observer-a", agreeNow, true, "observer-b", StateDown, since),
		// observer-b claims to see itself up: ignored.
		"observer-b": obsView("observer-b", agreeNow, true, "observer-b", StateUp, since),
	}
	got := Decide("observer-b", obs, views, agreeNow, agreeStale())
	want := Verdict{Target: "observer-b", Kind: VerdictDownSingle, Since: since, Down: []string{"observer-a"}}
	if !verdictEqual(got, want) {
		t.Fatalf("got  %+v\nwant %+v", got, want)
	}
}

func TestDecideThreeObservers(t *testing.T) {
	obs := []string{"observer-c", "observer-a", "observer-b"}
	s1 := agreeNow.Add(-6 * time.Minute)
	s2 := agreeNow.Add(-8 * time.Minute)
	views := map[string]Received{
		"observer-a": obsView("observer-a", agreeNow, true, "home", StateDown, s1),
		"observer-b": obsView("observer-b", agreeNow, true, "home", StateDown, s2),
		"observer-c": obsView("observer-c", agreeNow, true, "home", StateUp, s1),
	}
	got := Decide("home", obs, views, agreeNow, agreeStale())
	want := Verdict{Target: "home", Kind: VerdictPath, Since: s2, Down: []string{"observer-a", "observer-b"}, Up: []string{"observer-c"}}
	if !verdictEqual(got, want) {
		t.Fatalf("2 down 1 up: got %+v", got)
	}
	views["observer-c"] = obsView("observer-c", agreeNow, true, "home", StateDown, s1)
	got = Decide("home", obs, views, agreeNow, agreeStale())
	want = Verdict{Target: "home", Kind: VerdictDown, Since: s2, Down: []string{"observer-a", "observer-b", "observer-c"}}
	if !verdictEqual(got, want) {
		t.Fatalf("3 down: got %+v", got)
	}
}

func verdictEqual(a, b Verdict) bool {
	norm := func(s []string) []string {
		if len(s) == 0 {
			return nil
		}
		return s
	}
	return a.Target == b.Target && a.Kind == b.Kind && a.Since.Equal(b.Since) &&
		reflect.DeepEqual(norm(a.Down), norm(b.Down)) &&
		reflect.DeepEqual(norm(a.Up), norm(b.Up)) &&
		reflect.DeepEqual(norm(a.Abstain), norm(b.Abstain)) &&
		reflect.DeepEqual(norm(a.Unreachable), norm(b.Unreachable)) &&
		reflect.DeepEqual(norm(a.AfterUp), norm(b.AfterUp))
}

func TestDecideFreshnessUsesReceivedAt(t *testing.T) {
	obs := []string{"observer-a", "observer-b"}
	since := agreeNow.Add(-6 * time.Minute)
	a := obsView("observer-a", agreeNow, true, "home", StateDown, since)
	// observer-b's own clock is far behind, but its view arrived just now.
	b := obsView("observer-b", agreeNow, true, "home", StateDown, since)
	b.View.At = agreeNow.Add(-time.Hour)
	got := Decide("home", obs, map[string]Received{"observer-a": a, "observer-b": b}, agreeNow, agreeStale())
	if got.Kind != VerdictDown {
		t.Fatalf("old View.At, fresh receipt: %+v", got)
	}
	// Fresh View.At but received long ago: unreachable.
	b = obsView("observer-b", agreeNow.Add(-time.Hour), true, "home", StateDown, since)
	b.View.At = agreeNow
	got = Decide("home", obs, map[string]Received{"observer-a": a, "observer-b": b}, agreeNow, agreeStale())
	if got.Kind != VerdictDownSingle || len(got.Unreachable) != 1 || got.Unreachable[0] != "observer-b" {
		t.Fatalf("fresh View.At, old receipt: %+v", got)
	}
}
