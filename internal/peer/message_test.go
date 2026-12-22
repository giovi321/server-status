package peer

import (
	"testing"
	"time"
)

func TestJudge(t *testing.T) {
	since := at(-3)
	cases := []struct {
		name     string
		st       TargetStatus
		controls bool
		want     VerdictKind
		since    time.Time
	}{
		{"up", TargetStatus{State: StateUp, Since: since}, true, VerdictUp, since},
		{"down", TargetStatus{State: StateDown, Since: since}, true, VerdictDown, since},
		{"unknown", TargetStatus{State: StateUnknown}, true, VerdictUnknown, time.Time{}},
		{"abstains when down", TargetStatus{State: StateDown, Since: since}, false, VerdictCutOff, time.Time{}},
		{"abstains when up", TargetStatus{State: StateUp, Since: since}, false, VerdictCutOff, time.Time{}},
	}
	for _, c := range cases {
		v := Judge("home", c.st, c.controls)
		if v.Target != "home" || v.Kind != c.want || !v.Since.Equal(c.since) {
			t.Errorf("%s: %+v", c.name, v)
		}
	}
}

func TestFormatMessageDown(t *testing.T) {
	own := View{Observer: "observer-a", Controls: true, Targets: map[string]TargetStatus{
		"home": {State: StateUp}, "tunnel": {State: StateDown}, "panopticon": {State: StateUnknown}}}
	m := Message{Event: "tunnel-20260110T1157Z", Target: "tunnel", Kind: KindProblem, Severity: SeverityPage}
	got := FormatMessage(m, Verdict{Target: "tunnel", Kind: VerdictDown, Since: at(-3), AfterUp: []string{"home"}}, own, at(2), false, time.UTC)
	want := "Off-site watch: tunnel down, home up\n" +
		"Since 11:57 UTC (5 min)\n" +
		"Seen from observer-a, which still reaches: home, controls\n" +
		"Event tunnel-20260110T1157Z"
	if got != want {
		t.Fatalf("got\n%s\nwant\n%s", got, want)
	}
}

func TestFormatMessageCoveringBackup(t *testing.T) {
	own := View{Observer: "observer-b", Targets: map[string]TargetStatus{"home": {State: StateDown}}}
	m := Message{Event: "home-20260110T1200Z", Target: "home", Kind: KindProblem, Severity: SeverityPage}
	got := FormatMessage(m, Verdict{Target: "home", Kind: VerdictDown, Since: at(0)}, own, at(65), true, time.UTC)
	want := "Off-site watch: home down\n" +
		"Since 12:00 UTC (1 h 5 min)\n" +
		"Seen from observer-b\n" +
		coverLine + "\n" +
		"Event home-20260110T1200Z"
	if got != want {
		t.Fatalf("got\n%s\nwant\n%s", got, want)
	}
}

func TestFormatMessageRecoveryEndsWhenUp(t *testing.T) {
	own := View{Observer: "observer-a", Controls: true, Targets: map[string]TargetStatus{"home": {State: StateUp}}}
	m := Message{Event: "home-20260110T1200Z-r", Target: "home", Kind: KindRecovery, Severity: SeverityPage}
	got := FormatMessage(m, Verdict{Target: "home", Since: at(0), UpAt: at(60)}, own, at(75), false, time.UTC)
	want := "Off-site watch: home back up after 1 h\n" +
		"Since 12:00 UTC (1 h)\n" +
		"Seen from observer-a, which still reaches: controls\n" +
		"Event home-20260110T1200Z-r"
	if got != want {
		t.Fatalf("got\n%s\nwant\n%s", got, want)
	}
}

func TestFormatMinutes(t *testing.T) {
	for n, want := range map[int]string{0: "0 min", 59: "59 min", 60: "1 h", 61: "1 h 1 min", 125: "2 h 5 min"} {
		if got := minutes(n); got != want {
			t.Errorf("minutes(%d) = %q, want %q", n, got, want)
		}
	}
}
