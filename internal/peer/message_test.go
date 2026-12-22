package peer

import (
	"strings"
	"testing"
	"time"
)

func msgViews(now time.Time) map[string]Received {
	return map[string]Received{
		"observer-a": {View: View{V: 1, Observer: "observer-a", At: now, Controls: true, Targets: map[string]TargetStatus{
			"home": {State: StateDown}, "panopticon": {State: StateUp}, "tunnel": {State: StateUp},
		}}, At: now},
		"observer-b": {View: View{V: 1, Observer: "observer-b", At: now, Controls: true, Targets: map[string]TargetStatus{
			"home": {State: StateDown},
		}}, At: now},
	}
}

func TestFormatMessageDown(t *testing.T) {
	t0 := time.Date(2026, 1, 10, 12, 0, 0, 0, time.UTC)
	v := Verdict{Target: "home", Kind: VerdictDown, Since: t0.Add(-3 * time.Minute), Down: []string{"observer-a", "observer-b"}}
	m := Message{Event: "home-20260110T1157Z", Target: "home", Severity: SeverityPage, Kind: "problem"}
	got := FormatMessage(m, v, msgViews(t0), time.UTC)
	want := strings.Join([]string{
		"Off-site watch: home down",
		"Since 11:57 UTC (3 min)",
		"Down: observer-a, observer-b",
		"observer-a still reaches: panopticon, tunnel, controls",
		"observer-b still reaches: controls",
		"Event home-20260110T1157Z",
	}, "\n")
	if got != want {
		t.Fatalf("got:\n%s\nwant:\n%s", got, want)
	}
	lines := strings.Split(got, "\n")
	if lines[0] != "Off-site watch: home down" || lines[len(lines)-1] != "Event home-20260110T1157Z" {
		t.Fatalf("first/last line: %q", got)
	}
}

func TestFormatMessageVariants(t *testing.T) {
	t0 := time.Date(2026, 1, 10, 12, 0, 0, 0, time.UTC)
	berlin, err := time.LoadLocation("Europe/Berlin")
	if err != nil {
		t.Skip("no tzdata")
	}
	views := msgViews(t0)
	cases := []struct {
		name  string
		m     Message
		v     Verdict
		loc   *time.Location
		first string
		has   []string
		lacks []string
	}{
		{
			name:  "down with after targets up",
			m:     Message{Event: "tunnel-20260110T1157Z", Target: "tunnel", Severity: SeverityPage, Kind: "problem"},
			v:     Verdict{Target: "tunnel", Kind: VerdictDown, Since: t0.Add(-3 * time.Minute), Down: []string{"observer-a", "observer-b"}, AfterUp: []string{"home"}},
			loc:   time.UTC,
			first: "Off-site watch: tunnel down, home up",
		},
		{
			name:  "down single",
			m:     Message{Event: "home-20260110T1150Z", Target: "home", Severity: SeverityPage, Kind: "problem"},
			v:     Verdict{Target: "home", Kind: VerdictDownSingle, Since: t0.Add(-10 * time.Minute), Down: []string{"observer-a"}, Unreachable: []string{"observer-b"}},
			loc:   berlin,
			first: "Off-site watch: home down, seen by one observer",
			has:   []string{"Since 12:50 CET (10 min)", "Down: observer-a"},
			lacks: []string{"observer-b still reaches", "Up:"},
		},
		{
			name:  "path",
			m:     Message{Event: "home-20260110T1157Z", Target: "home", Severity: SeverityNotice, Kind: "problem"},
			v:     Verdict{Target: "home", Kind: VerdictPath, Since: t0.Add(-3 * time.Minute), Down: []string{"observer-a"}, Up: []string{"observer-b"}},
			loc:   time.UTC,
			first: "Off-site watch: path problem to home",
			has:   []string{"Down: observer-a", "Up: observer-b"},
		},
		{
			name:  "recovery",
			m:     Message{Event: "home-20260110T1143Z-r", Target: "home", Severity: SeverityPage, Kind: "recovery"},
			v:     Verdict{Target: "home", Kind: VerdictUp, Since: t0.Add(-17*time.Minute - 20*time.Second), Up: []string{"observer-a", "observer-b"}},
			loc:   time.UTC,
			first: "Off-site watch: home back up after 17 min",
			has:   []string{"Up: observer-a, observer-b", "Event home-20260110T1143Z-r"},
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := FormatMessage(c.m, c.v, views, c.loc)
			if first := strings.SplitN(got, "\n", 2)[0]; first != c.first {
				t.Fatalf("first line %q\nfull:\n%s", first, got)
			}
			for _, s := range c.has {
				if !strings.Contains(got, s) {
					t.Fatalf("missing %q in:\n%s", s, got)
				}
			}
			for _, s := range c.lacks {
				if strings.Contains(got, s) {
					t.Fatalf("unexpected %q in:\n%s", s, got)
				}
			}
		})
	}
}

func TestAlerterSetsAfterUp(t *testing.T) {
	h := newHarness(t, "observer-a")
	h.a.SetAfter(map[string][]string{"tunnel": {"home"}})
	now := alertT0
	views := msgViews(now)
	views["observer-a"].View.Targets["home"] = TargetStatus{State: StateUp}
	v := Verdict{Target: "tunnel", Kind: VerdictDown, Since: now.Add(-3 * time.Minute), Down: []string{"observer-a", "observer-b"}}
	msgs := h.a.Step(now, []Verdict{v}, views, false)
	if len(msgs) != 1 || !strings.HasPrefix(msgs[0].Text, "Off-site watch: tunnel down, home up\n") {
		t.Fatalf("got %+v", msgs)
	}
	views["observer-a"].View.Targets["home"] = TargetStatus{State: StateDown}
	msgs = h.a.Step(now, []Verdict{v}, views, false)
	if len(msgs) != 1 || !strings.HasPrefix(msgs[0].Text, "Off-site watch: tunnel down\n") {
		t.Fatalf("home not up: %+v", msgs)
	}
}

func TestFormatMessageSkipsTargetAndUnreachableViews(t *testing.T) {
	t0 := time.Date(2026, 1, 10, 12, 0, 0, 0, time.UTC)
	up := map[string]TargetStatus{"home": {State: StateUp}}
	views := map[string]Received{
		"observer-a": {View: View{V: 1, Observer: "observer-a", At: t0, Controls: true, Targets: up}, At: t0},
		// The target observer's own view, last received long ago.
		"observer-b": {View: View{V: 1, Observer: "observer-b", At: t0.Add(-8 * time.Minute), Controls: true, Targets: up}, At: t0.Add(-8 * time.Minute)},
		"observer-c": {View: View{V: 1, Observer: "observer-c", At: t0.Add(-9 * time.Minute), Controls: true, Targets: up}, At: t0.Add(-9 * time.Minute)},
	}
	v := Verdict{Target: "observer-b", Kind: VerdictDownSingle, Since: t0.Add(-7 * time.Minute),
		Down: []string{"observer-a"}, Unreachable: []string{"observer-c"}}
	m := Message{Event: "observer-b-20260110T1153Z", Target: "observer-b", Severity: SeverityPage, Kind: "problem"}
	got := FormatMessage(m, v, views, time.UTC)
	want := strings.Join([]string{
		"Off-site watch: observer-b down, seen by one observer",
		"Since 11:53 UTC (7 min)",
		"Down: observer-a",
		"observer-a still reaches: home, controls",
		"Event observer-b-20260110T1153Z",
	}, "\n")
	if got != want {
		t.Fatalf("got:\n%s\nwant:\n%s", got, want)
	}
}

func TestFormatMessageRecoveryEndsWhenUp(t *testing.T) {
	t0 := time.Date(2026, 1, 10, 12, 0, 0, 0, time.UTC)
	v := Verdict{Target: "home", Kind: VerdictUp, Since: t0.Add(-20 * time.Minute), UpAt: t0.Add(-3 * time.Minute),
		Up: []string{"observer-a", "observer-b"}}
	m := Message{Event: "home-20260110T1140Z-r", Target: "home", Severity: SeverityPage, Kind: "recovery"}
	got := FormatMessage(m, v, msgViews(t0), time.UTC)
	lines := strings.Split(got, "\n")
	if lines[0] != "Off-site watch: home back up after 17 min" || lines[1] != "Since 11:40 UTC (17 min)" {
		t.Fatalf("got:\n%s", got)
	}
}
