package peer

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

var alertT0 = time.Date(2026, 1, 10, 12, 0, 0, 0, time.UTC)

func at(min int) time.Time { return alertT0.Add(time.Duration(min) * time.Minute) }

var alertRank = []string{"observer-a", "observer-b"}

type alertHarness struct {
	t          *testing.T
	a          *Alerter
	ledgerPath string
}

func newHarness(t *testing.T, self string) *alertHarness {
	t.Helper()
	path := filepath.Join(t.TempDir(), "ledger.json")
	return newHarnessAt(t, self, path)
}

func newHarnessAt(t *testing.T, self, path string) *alertHarness {
	t.Helper()
	l, err := OpenLedger(path)
	if err != nil {
		t.Fatalf("OpenLedger: %v", err)
	}
	a := NewAlerter(self, alertRank, map[string]bool{"home": true, "panopticon": true}, DefaultTiming(), l)
	a.SetLocation(time.UTC)
	return &alertHarness{t: t, a: a, ledgerPath: path}
}

// step runs one Step and marks every returned message sent, as the engine does
// after a successful send.
func (h *alertHarness) step(now time.Time, vs []Verdict, views map[string]Received, panUp bool) []Message {
	h.t.Helper()
	msgs := h.a.Step(now, vs, views, panUp)
	for _, m := range msgs {
		if err := h.a.MarkSent(m, now); err != nil {
			h.t.Fatalf("MarkSent: %v", err)
		}
	}
	return msgs
}

func verdict(target string, kind VerdictKind, since time.Time, down, up, abstain []string) Verdict {
	return Verdict{Target: target, Kind: kind, Since: since, Down: down, Up: up, Abstain: abstain}
}

// twoViews returns fresh views of observer-a and observer-b received at now.
func twoViews(now time.Time, sentA ...SentRecord) map[string]Received {
	return map[string]Received{
		"observer-a": {View: View{V: 1, Observer: "observer-a", At: now, Controls: true, Sent: sentA,
			Targets: map[string]TargetStatus{"home": {State: StateDown}}}, At: now},
		"observer-b": {View: View{V: 1, Observer: "observer-b", At: now, Controls: true,
			Targets: map[string]TargetStatus{"home": {State: StateDown}}}, At: now},
	}
}

var both = []string{"observer-a", "observer-b"}

func TestAlerterDownPagesAtOnce(t *testing.T) {
	h := newHarness(t, "observer-a")
	since := at(-3)
	msgs := h.step(at(0), []Verdict{verdict("home", VerdictDown, since, both, nil, nil)}, twoViews(at(0)), false)
	if len(msgs) != 1 || msgs[0].Severity != SeverityPage || msgs[0].Kind != "problem" || msgs[0].Target != "home" {
		t.Fatalf("t0: %+v", msgs)
	}
	if msgs[0].Event != "home-20260110T1157Z" {
		t.Fatalf("event: %q", msgs[0].Event)
	}
	for i := 1; i <= 10; i++ {
		if msgs := h.step(at(i), []Verdict{verdict("home", VerdictDown, since, both, nil, nil)}, twoViews(at(i)), false); len(msgs) != 0 {
			t.Fatalf("+%dm: %+v", i, msgs)
		}
	}
}

func TestAlerterStepIdempotentUntilMarkSent(t *testing.T) {
	h := newHarness(t, "observer-a")
	vs := []Verdict{verdict("home", VerdictDown, at(-3), both, nil, nil)}
	if m := h.a.Step(at(0), vs, twoViews(at(0)), false); len(m) != 1 {
		t.Fatalf("t0: %+v", m)
	}
	m := h.a.Step(at(1), vs, twoViews(at(1)), false)
	if len(m) != 1 {
		t.Fatalf("unsent message not returned again: %+v", m)
	}
	if err := h.a.MarkSent(m[0], at(1)); err != nil {
		t.Fatal(err)
	}
	if m := h.a.Step(at(2), vs, twoViews(at(2)), false); len(m) != 0 {
		t.Fatalf("after MarkSent: %+v", m)
	}
}

func TestAlerterDownSingleAfterFiveMinutes(t *testing.T) {
	h := newHarness(t, "observer-a")
	v := verdict("home", VerdictDownSingle, at(-3), []string{"observer-a"}, nil, []string{"observer-b"})
	for i := 0; i <= 4; i++ {
		if msgs := h.step(at(i), []Verdict{v}, twoViews(at(i)), false); len(msgs) != 0 {
			t.Fatalf("+%dm: %+v", i, msgs)
		}
	}
	msgs := h.step(at(5), []Verdict{v}, twoViews(at(5)), false)
	if len(msgs) != 1 || msgs[0].Severity != SeverityPage {
		t.Fatalf("+5m: %+v", msgs)
	}
	if !strings.Contains(msgs[0].Text, "seen by one observer") {
		t.Fatalf("text: %q", msgs[0].Text)
	}
}

func TestAlerterPathAfterFifteenMinutes(t *testing.T) {
	for _, panUp := range []bool{false, true} {
		h := newHarness(t, "observer-a")
		v := verdict("home", VerdictPath, at(-3), []string{"observer-a"}, []string{"observer-b"}, nil)
		var got []Message
		for i := 0; i <= 30; i++ {
			msgs := h.step(at(i), []Verdict{v}, twoViews(at(i)), panUp)
			if len(msgs) > 0 && i < 15 {
				t.Fatalf("panUp=%v +%dm: %+v", panUp, i, msgs)
			}
			if i == 15 && !panUp && (len(msgs) != 1 || msgs[0].Severity != SeverityNotice) {
				t.Fatalf("+15m: %+v", msgs)
			}
			got = append(got, msgs...)
		}
		want := 1
		if panUp {
			want = 0
		}
		if len(got) != want {
			t.Fatalf("panUp=%v: %d messages: %+v", panUp, len(got), got)
		}
	}
}

func TestAlerterSecondRankWaits(t *testing.T) {
	v := verdict("home", VerdictDown, at(-3), both, nil, nil)
	h := newHarness(t, "observer-b")
	if msgs := h.step(at(0), []Verdict{v}, twoViews(at(0)), false); len(msgs) != 0 {
		t.Fatalf("t0: %+v", msgs)
	}
	if msgs := h.step(at(1), []Verdict{v}, twoViews(at(1)), false); len(msgs) != 0 {
		t.Fatalf("+1m: %+v", msgs)
	}
	if msgs := h.step(at(2), []Verdict{v}, twoViews(at(2)), false); len(msgs) != 1 || msgs[0].Severity != SeverityPage {
		t.Fatalf("+2m: %+v", msgs)
	}

	h = newHarness(t, "observer-b")
	rec := SentRecord{Event: "home-20260110T1157Z", Target: "home", Severity: SeverityPage, Kind: "problem", At: at(1)}
	if msgs := h.step(at(0), []Verdict{v}, twoViews(at(0)), false); len(msgs) != 0 {
		t.Fatalf("t0: %+v", msgs)
	}
	for i := 1; i <= 20; i++ {
		if msgs := h.step(at(i), []Verdict{v}, twoViews(at(i), rec), false); len(msgs) != 0 {
			t.Fatalf("+%dm: %+v", i, msgs)
		}
	}
	// The record is remembered: a later view without it does not send either.
	if msgs := h.step(at(21), []Verdict{v}, twoViews(at(21)), false); len(msgs) != 0 {
		t.Fatalf("after record dropped: %+v", msgs)
	}
}

func TestAlerterOldRecordDoesNotCount(t *testing.T) {
	v := verdict("home", VerdictDown, at(-3), both, nil, nil)
	h := newHarness(t, "observer-b")
	// A record from an earlier episode (before start minus 10 minutes).
	rec := SentRecord{Event: "home-x", Target: "home", Severity: SeverityPage, Kind: "problem", At: at(-14)}
	var got []Message
	for i := 0; i <= 2; i++ {
		got = append(got, h.step(at(i), []Verdict{v}, twoViews(at(i), rec), false)...)
	}
	if len(got) != 1 {
		t.Fatalf("got %+v", got)
	}
}

func TestAlerterFirstRankNotCountingSendsAtOnce(t *testing.T) {
	h := newHarness(t, "observer-b")
	v := verdict("home", VerdictDown, at(-3), []string{"observer-b", "observer-c"}, nil, []string{"observer-a"})
	h.a = NewAlerter("observer-b", []string{"observer-a", "observer-b", "observer-c"}, map[string]bool{"home": true}, DefaultTiming(), h.a.ledger)
	msgs := h.step(at(0), []Verdict{v}, twoViews(at(0)), false)
	if len(msgs) != 1 || msgs[0].Severity != SeverityPage {
		t.Fatalf("t0: %+v", msgs)
	}
}

func TestAlerterNotCountingNeverSends(t *testing.T) {
	h := newHarness(t, "observer-b")
	v := verdict("home", VerdictDownSingle, at(-3), []string{"observer-a"}, nil, []string{"observer-b"})
	for i := 0; i <= 20; i++ {
		if msgs := h.step(at(i), []Verdict{v}, twoViews(at(i)), false); len(msgs) != 0 {
			t.Fatalf("+%dm: %+v", i, msgs)
		}
	}
}

func TestAlerterRecoveryOnce(t *testing.T) {
	h := newHarness(t, "observer-a")
	down := verdict("home", VerdictDown, at(-3), both, nil, nil)
	up := verdict("home", VerdictUp, time.Time{}, nil, both, nil)
	page := h.step(at(0), []Verdict{down}, twoViews(at(0)), false)
	if len(page) != 1 {
		t.Fatalf("page: %+v", page)
	}
	h.step(at(1), []Verdict{down}, twoViews(at(1)), false)
	var got []Message
	for i := 2; i <= 10; i++ {
		got = append(got, h.step(at(i), []Verdict{up}, twoViews(at(i)), false)...)
	}
	if len(got) != 1 || got[0].Kind != "recovery" || got[0].Event != page[0].Event+"-r" || got[0].Severity != SeverityPage {
		t.Fatalf("recovery: %+v", got)
	}
	if !strings.HasPrefix(got[0].Text, "Off-site watch: home back up after 5 min") {
		t.Fatalf("text: %q", got[0].Text)
	}
}

func TestAlerterRecoverySentElsewhere(t *testing.T) {
	h := newHarness(t, "observer-b")
	down := verdict("home", VerdictDown, at(-3), both, nil, nil)
	up := verdict("home", VerdictUp, time.Time{}, nil, both, nil)
	page := SentRecord{Event: "home-20260110T1157Z", Target: "home", Severity: SeverityPage, Kind: "problem", At: at(0)}
	rec := SentRecord{Event: "home-20260110T1157Z-r", Target: "home", Severity: SeverityPage, Kind: "recovery", At: at(3)}
	var got []Message
	got = append(got, h.step(at(0), []Verdict{down}, twoViews(at(0), page), false)...)
	got = append(got, h.step(at(2), []Verdict{up}, twoViews(at(2), page), false)...)
	for i := 3; i <= 10; i++ {
		got = append(got, h.step(at(i), []Verdict{up}, twoViews(at(i), page, rec), false)...)
	}
	if len(got) != 0 {
		t.Fatalf("observer-b sent: %+v", got)
	}
}

func TestAlerterNoRecoveryWithoutProblem(t *testing.T) {
	h := newHarness(t, "observer-a")
	path := verdict("home", VerdictPath, at(-3), []string{"observer-a"}, []string{"observer-b"}, nil)
	up := verdict("home", VerdictUp, time.Time{}, nil, both, nil)
	var got []Message
	for i := 0; i < 10; i++ {
		got = append(got, h.step(at(i), []Verdict{path}, twoViews(at(i)), false)...)
	}
	for i := 10; i < 20; i++ {
		got = append(got, h.step(at(i), []Verdict{up}, twoViews(at(i)), false)...)
	}
	if len(got) != 0 {
		t.Fatalf("got %+v", got)
	}
}

func TestAlerterNoticeThenPage(t *testing.T) {
	h := newHarness(t, "observer-a")
	path := verdict("home", VerdictPath, at(-3), []string{"observer-a"}, []string{"observer-b"}, nil)
	down := verdict("home", VerdictDown, at(-3), both, nil, nil)
	single := verdict("home", VerdictDownSingle, at(-3), []string{"observer-a"}, nil, []string{"observer-b"})
	var got []Message
	for i := 0; i <= 15; i++ {
		got = append(got, h.step(at(i), []Verdict{path}, twoViews(at(i)), false)...)
	}
	if len(got) != 1 || got[0].Severity != SeverityNotice {
		t.Fatalf("notice: %+v", got)
	}
	msgs := h.step(at(16), []Verdict{down}, twoViews(at(16)), false)
	if len(msgs) != 1 || msgs[0].Severity != SeverityPage {
		t.Fatalf("page: %+v", msgs)
	}
	for i := 17; i <= 40; i++ {
		if msgs := h.step(at(i), []Verdict{single}, twoViews(at(i)), false); len(msgs) != 0 {
			t.Fatalf("+%dm: %+v", i, msgs)
		}
	}
	// back to path: a notice after a page is not allowed
	for i := 41; i <= 70; i++ {
		if msgs := h.step(at(i), []Verdict{path}, twoViews(at(i)), false); len(msgs) != 0 {
			t.Fatalf("+%dm: %+v", i, msgs)
		}
	}
}

func TestAlerterFallbackSuppressedWhenPanopticonUp(t *testing.T) {
	single := verdict("observer-b", VerdictDownSingle, at(-3), []string{"observer-a"}, nil, nil)
	run := func(target string, v Verdict, panUp bool) []Message {
		h := newHarness(t, "observer-a")
		var got []Message
		for i := 0; i <= 10; i++ {
			msgs := h.step(at(i), []Verdict{v}, twoViews(at(i)), panUp)
			if len(msgs) > 0 && i != 5 {
				t.Fatalf("%s panUp=%v +%dm: %+v", target, panUp, i, msgs)
			}
			got = append(got, msgs...)
		}
		return got
	}
	if got := run("observer-b", single, true); len(got) != 0 {
		t.Fatalf("fallback with panopticon up: %+v", got)
	}
	if got := run("observer-b", single, false); len(got) != 1 {
		t.Fatalf("fallback with panopticon down: %+v", got)
	}
	home := verdict("home", VerdictDownSingle, at(-3), []string{"observer-a"}, nil, nil)
	for _, panUp := range []bool{true, false} {
		if got := run("home", home, panUp); len(got) != 1 {
			t.Fatalf("home panUp=%v: %+v", panUp, got)
		}
	}
}

func TestAlerterCutOffSendsNothing(t *testing.T) {
	h := newHarness(t, "observer-a")
	v := verdict("home", VerdictCutOff, time.Time{}, nil, nil, both)
	for i := 0; i <= 30; i++ {
		if msgs := h.step(at(i), []Verdict{v}, twoViews(at(i)), false); len(msgs) != 0 {
			t.Fatalf("+%dm: %+v", i, msgs)
		}
	}
}

func TestAlerterLateReport(t *testing.T) {
	h := newHarness(t, "observer-a")
	for i := 0; i < 6; i++ {
		if m := h.a.SelfControls(at(i), false); len(m) != 0 {
			t.Fatalf("+%dm: %+v", i, m)
		}
	}
	m := h.a.SelfControls(at(6), true)
	if len(m) != 1 || m[0].Kind != "late_report" || m[0].Severity != SeverityNotice || m[0].Target != "observer-a" {
		t.Fatalf("late report: %+v", m)
	}
	if m[0].Event != "observer-a-cutoff-20260110T1200Z" {
		t.Fatalf("event: %q", m[0].Event)
	}
	if !strings.HasPrefix(m[0].Text, "Off-site watch: observer-a was cut off from 12:00 UTC to 12:06 UTC, its checks did not count") {
		t.Fatalf("text: %q", m[0].Text)
	}
	// idempotent until MarkSent
	if again := h.a.SelfControls(at(7), true); len(again) != 1 {
		t.Fatalf("not repeated before MarkSent: %+v", again)
	}
	if err := h.a.MarkSent(m[0], at(7)); err != nil {
		t.Fatal(err)
	}
	if again := h.a.SelfControls(at(8), true); len(again) != 0 {
		t.Fatalf("after MarkSent: %+v", again)
	}

	h = newHarness(t, "observer-a")
	for i := 0; i < 3; i++ {
		h.a.SelfControls(at(i), false)
	}
	if m := h.a.SelfControls(at(3), true); len(m) != 0 {
		t.Fatalf("short abstention: %+v", m)
	}
}

func TestAlerterRestartDoesNotResend(t *testing.T) {
	h := newHarness(t, "observer-a")
	down := verdict("home", VerdictDown, at(-3), both, nil, nil)
	up := verdict("home", VerdictUp, time.Time{}, nil, both, nil)
	if msgs := h.step(at(0), []Verdict{down}, twoViews(at(0)), false); len(msgs) != 1 {
		t.Fatalf("page: %+v", msgs)
	}
	h2 := newHarnessAt(t, "observer-a", h.ledgerPath)
	if recs := h2.a.Records(); len(recs) != 1 || recs[0].Kind != "problem" {
		t.Fatalf("records after restart: %+v", recs)
	}
	if msgs := h2.step(at(1), []Verdict{down}, twoViews(at(1)), false); len(msgs) != 0 {
		t.Fatalf("resent after restart: %+v", msgs)
	}
	var got []Message
	for i := 2; i <= 6; i++ {
		got = append(got, h2.step(at(i), []Verdict{up}, twoViews(at(i)), false)...)
	}
	if len(got) != 1 || got[0].Kind != "recovery" {
		t.Fatalf("recovery after restart: %+v", got)
	}
	info, err := os.Stat(h.ledgerPath)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("ledger mode %v", info.Mode().Perm())
	}
}

func TestAlerterRecordsKeepsLastTwenty(t *testing.T) {
	h := newHarness(t, "observer-a")
	for i := 0; i < 25; i++ {
		m := Message{Event: "e" + string(rune('a'+i)), Target: "x", Severity: SeverityNotice, Kind: "problem"}
		if err := h.a.MarkSent(m, at(i)); err != nil {
			t.Fatal(err)
		}
	}
	recs := h.a.Records()
	if len(recs) != 20 || !recs[19].At.Equal(at(24)) || !recs[0].At.Equal(at(5)) {
		t.Fatalf("records: %d %+v", len(recs), recs)
	}
}

func TestLedgerCorruptFileStartsEmpty(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.json")
	if err := os.WriteFile(path, []byte("{not json"), 0o600); err != nil {
		t.Fatal(err)
	}
	l, err := OpenLedger(path)
	if err != nil {
		t.Fatalf("OpenLedger: %v", err)
	}
	if len(l.Records) != 0 || len(l.Episodes) != 0 {
		t.Fatalf("not empty: %+v", l)
	}
	if _, err := os.Stat(path + ".corrupt"); err != nil {
		t.Fatalf("no .corrupt file: %v", err)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("corrupt file still in place: %v", err)
	}
}

func TestLedgerMissingFileIsEmpty(t *testing.T) {
	l, err := OpenLedger(filepath.Join(t.TempDir(), "none.json"))
	if err != nil || len(l.Records) != 0 {
		t.Fatalf("got %+v, %v", l, err)
	}
}

// viewsWith returns twoViews where observer-a abstains (controls false).
func viewsAbstainA(now time.Time, sentA ...SentRecord) map[string]Received {
	v := twoViews(now, sentA...)
	ra := v["observer-a"]
	ra.View.Controls = false
	v["observer-a"] = ra
	return v
}

func TestAlerterFlapAfterRecoveryPagesAgain(t *testing.T) {
	h := newHarness(t, "observer-b")
	down := verdict("home", VerdictDown, at(-3), both, nil, nil)
	up := verdict("home", VerdictUp, time.Time{}, nil, both, nil)
	oldPage := SentRecord{Event: "home-20260110T1157Z", Target: "home", Severity: SeverityPage, Kind: "problem", At: at(0)}
	oldRec := SentRecord{Event: "home-20260110T1157Z-r", Target: "home", Severity: SeverityPage, Kind: "recovery", At: at(5)}
	var got []Message
	got = append(got, h.step(at(0), []Verdict{down}, twoViews(at(0), oldPage), false)...)
	got = append(got, h.step(at(5), []Verdict{up}, twoViews(at(5), oldPage, oldRec), false)...)
	if len(got) != 0 {
		t.Fatalf("first episode: observer-b sent %+v", got)
	}
	// Back down within 10 minutes; observer-a abstains but its view still
	// carries the old page and recovery records.
	single := verdict("home", VerdictDownSingle, at(7), []string{"observer-b"}, nil, []string{"observer-a"})
	for i := 8; i <= 20; i++ {
		msgs := h.step(at(i), []Verdict{single}, viewsAbstainA(at(i), oldPage, oldRec), false)
		if i < 13 && len(msgs) != 0 {
			t.Fatalf("+%dm: %+v", i, msgs)
		}
		if i == 13 && (len(msgs) != 1 || msgs[0].Severity != SeverityPage || msgs[0].Event != "home-20260110T1207Z") {
			t.Fatalf("+13m: want page, got %+v", msgs)
		}
		got = append(got, msgs...)
	}
	upB := verdict("home", VerdictUp, time.Time{}, nil, []string{"observer-b"}, []string{"observer-a"})
	var rec []Message
	for i := 21; i <= 30; i++ {
		rec = append(rec, h.step(at(i), []Verdict{upB}, viewsAbstainA(at(i), oldPage, oldRec), false)...)
	}
	if len(rec) != 1 || rec[0].Kind != "recovery" || rec[0].Event != "home-20260110T1207Z-r" {
		t.Fatalf("recovery: %+v", rec)
	}
}

func TestAlerterRecoveryRecordAnySeverity(t *testing.T) {
	h := newHarness(t, "observer-b")
	down := verdict("home", VerdictDown, at(-3), both, nil, nil)
	up := verdict("home", VerdictUp, time.Time{}, nil, both, nil)
	page := SentRecord{Event: "home-20260110T1157Z", Target: "home", Severity: SeverityPage, Kind: "problem", At: at(0)}
	rec := SentRecord{Event: "home-20260110T1157Z-r", Target: "home", Severity: SeverityNotice, Kind: "recovery", At: at(3)}
	var got []Message
	got = append(got, h.step(at(0), []Verdict{down}, twoViews(at(0), page), false)...)
	got = append(got, h.step(at(2), []Verdict{up}, twoViews(at(2), page), false)...)
	for i := 3; i <= 10; i++ {
		got = append(got, h.step(at(i), []Verdict{up}, twoViews(at(i), page, rec), false)...)
	}
	if len(got) != 0 {
		t.Fatalf("observer-b sent: %+v", got)
	}
}

func TestAlerterAdoptsOtherObserversEventID(t *testing.T) {
	h := newHarness(t, "observer-b")
	down := verdict("home", VerdictDown, at(-3), both, nil, nil)
	up := verdict("home", VerdictUp, time.Time{}, nil, both, nil)
	// observer-a derived its id from a Since one minute earlier.
	page := SentRecord{Event: "home-20260110T1156Z", Target: "home", Severity: SeverityPage, Kind: "problem", At: at(0)}
	if msgs := h.step(at(0), []Verdict{down}, twoViews(at(0), page), false); len(msgs) != 0 {
		t.Fatalf("t0: %+v", msgs)
	}
	var got []Message
	for i := 2; i <= 6; i++ {
		got = append(got, h.step(at(i), []Verdict{up}, twoViews(at(i), page), false)...)
	}
	if len(got) != 1 || got[0].Event != "home-20260110T1156Z-r" {
		t.Fatalf("recovery: %+v", got)
	}
}

func TestAlerterHomeDownBothSee(t *testing.T) {
	for _, arrive := range []int{4, 5} {
		h := newHarness(t, "observer-b")
		path := verdict("home", VerdictPath, at(1), []string{"observer-b"}, []string{"observer-a"}, nil)
		down := verdict("home", VerdictDown, at(1), both, nil, nil)
		page := SentRecord{Event: "home-20260110T1201Z", Target: "home", Severity: SeverityPage, Kind: "problem", At: at(4)}
		var got []Message
		got = append(got, h.step(at(3), []Verdict{path}, twoViews(at(3)), false)...)
		for i := 4; i <= 20; i++ {
			views := twoViews(at(i))
			if i >= arrive {
				views = twoViews(at(i), page)
			}
			got = append(got, h.step(at(i), []Verdict{down}, views, false)...)
		}
		if len(got) != 0 {
			t.Fatalf("record arriving at +%dm: observer-b sent %+v", arrive, got)
		}
	}
}

func TestFormatMinutes(t *testing.T) {
	for n, want := range map[int]string{0: "0 min", 17: "17 min", 60: "1 h", 65: "1 h 5 min", 130: "2 h 10 min"} {
		if got := minutes(n); got != want {
			t.Fatalf("minutes(%d) = %q, want %q", n, got, want)
		}
	}
}

func TestAlerterRecoveryToleratesClockSkew(t *testing.T) {
	h := newHarness(t, "observer-a")
	down := verdict("home", VerdictDown, at(-3), both, nil, nil)
	up := verdict("home", VerdictUp, time.Time{}, nil, both, nil)
	page := h.step(at(0), []Verdict{down}, twoViews(at(0)), false)
	if len(page) != 1 {
		t.Fatalf("page: %+v", page)
	}
	// observer-b's clock runs behind: its recovery record is stamped 50s
	// before this observer's page.
	rec := SentRecord{Event: page[0].Event + "-r", Target: "home", Severity: SeverityPage, Kind: "recovery", At: at(0).Add(-50 * time.Second)}
	var got []Message
	for i := 1; i <= 10; i++ {
		v := twoViews(at(i))
		rb := v["observer-b"]
		rb.View.Sent = []SentRecord{rec}
		v["observer-b"] = rb
		got = append(got, h.step(at(i), []Verdict{up}, v, false)...)
	}
	if len(got) != 0 {
		t.Fatalf("observer-a sent a second recovery: %+v", got)
	}
}

func TestAlerterRecoveryIgnoresRecordBeforePreviousClose(t *testing.T) {
	h := newHarness(t, "observer-a")
	down1 := verdict("home", VerdictDown, at(-3), both, nil, nil)
	up := verdict("home", VerdictUp, time.Time{}, nil, both, nil)
	if p := h.step(at(0), []Verdict{down1}, twoViews(at(0)), false); len(p) != 1 {
		t.Fatalf("first page: %+v", p)
	}
	// Recovery of the first episode goes out at +1m: Closed[home] = +1m.
	if r := h.step(at(1), []Verdict{up}, twoViews(at(1)), false); len(r) != 1 || r[0].Kind != "recovery" {
		t.Fatalf("first recovery: %+v", r)
	}
	// A leftover recovery record from observer-b, inside the 2 minute slack
	// of the new episode's first page (+2m) but before the previous close.
	stale := SentRecord{Event: "home-old-r", Target: "home", Severity: SeverityPage, Kind: "recovery", At: at(0).Add(30 * time.Second)}
	withStale := func(now time.Time) map[string]Received {
		v := twoViews(now)
		rb := v["observer-b"]
		rb.View.Sent = []SentRecord{stale}
		v["observer-b"] = rb
		return v
	}
	down2 := verdict("home", VerdictDown, at(2), both, nil, nil)
	if p := h.step(at(2), []Verdict{down2}, withStale(at(2)), false); len(p) != 1 {
		t.Fatalf("second page: %+v", p)
	}
	r := h.step(at(3), []Verdict{up}, withStale(at(3)), false)
	if len(r) != 1 || r[0].Kind != "recovery" {
		t.Fatalf("this observer must send its own recovery: %+v", r)
	}
}

// upViews returns fresh views of both observers seeing home up since upSince
// (zero: no since).
func upViews(now, upSince time.Time) map[string]Received {
	st := map[string]TargetStatus{"home": {State: StateUp, Since: upSince}}
	return map[string]Received{
		"observer-a": {View: View{V: 1, Observer: "observer-a", At: now, Controls: true, Targets: st}, At: now},
		"observer-b": {View: View{V: 1, Observer: "observer-b", At: now, Controls: true, Targets: st}, At: now},
	}
}

func TestAlerterRecoveryDurationEndsWhenUp(t *testing.T) {
	for _, c := range []struct {
		name    string
		upSince time.Time
		want    string
	}{
		{"from the statuses", at(1), "Off-site watch: home back up after 4 min\nSince 11:57 UTC (4 min)\n"},
		{"first seen up", time.Time{}, "Off-site watch: home back up after 5 min\nSince 11:57 UTC (5 min)\n"},
	} {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, "observer-b")
			down := verdict("home", VerdictDown, at(-3), both, nil, nil)
			up := verdict("home", VerdictUp, time.Time{}, nil, both, nil)
			rec := SentRecord{Event: "home-20260110T1157Z", Target: "home", Severity: SeverityPage, Kind: "problem", At: at(0)}
			if msgs := h.step(at(0), []Verdict{down}, twoViews(at(0), rec), false); len(msgs) != 0 {
				t.Fatalf("t0: %+v", msgs)
			}
			// First seen up at +2m; second in rank, so the recovery waits to +4m.
			if msgs := h.step(at(2), []Verdict{up}, upViews(at(2), c.upSince), false); len(msgs) != 0 {
				t.Fatalf("+2m: %+v", msgs)
			}
			h = newHarnessAt(t, "observer-b", h.ledgerPath) // the up instant survives a restart
			if msgs := h.step(at(3), []Verdict{up}, upViews(at(3), c.upSince), false); len(msgs) != 0 {
				t.Fatalf("+3m: %+v", msgs)
			}
			msgs := h.step(at(4), []Verdict{up}, upViews(at(4), c.upSince), false)
			if len(msgs) != 1 || msgs[0].Kind != "recovery" || !strings.HasPrefix(msgs[0].Text, c.want) {
				t.Fatalf("+4m: %+v", msgs)
			}
		})
	}
}

func TestAlerterUpAtSkipsSinceOutsideEpisode(t *testing.T) {
	h := newHarness(t, "observer-a")
	down := verdict("home", VerdictDown, at(-3), both, nil, nil)
	up := verdict("home", VerdictUp, time.Time{}, nil, both, nil)
	if msgs := h.step(at(0), []Verdict{down}, twoViews(at(0)), false); len(msgs) != 1 {
		t.Fatalf("page: %+v", msgs)
	}
	// observer-b's clock runs far ahead: its Since is after now and is skipped,
	// so observer-a's own Since (+1m) is the up instant.
	views := upViews(at(2), at(1))
	b := views["observer-b"]
	b.View.Targets = map[string]TargetStatus{"home": {State: StateUp, Since: at(90)}}
	views["observer-b"] = b
	msgs := h.step(at(2), []Verdict{up}, views, false)
	if len(msgs) != 1 || !strings.HasPrefix(msgs[0].Text, "Off-site watch: home back up after 4 min\n") {
		t.Fatalf("recovery: %+v", msgs)
	}
}

func TestAlerterDryRunRecordsStayLocal(t *testing.T) {
	h := newHarness(t, "observer-a")
	down := verdict("home", VerdictDown, at(-3), both, nil, nil)
	msgs := h.a.Step(at(0), []Verdict{down}, twoViews(at(0)), false)
	if len(msgs) != 1 {
		t.Fatalf("page: %+v", msgs)
	}
	if err := h.a.MarkDryRun(msgs[0], at(0)); err != nil {
		t.Fatal(err)
	}
	if recs := h.a.Records(); len(recs) != 0 {
		t.Fatalf("dry-run record published: %+v", recs)
	}
	if again := h.a.Step(at(1), []Verdict{down}, twoViews(at(1)), false); len(again) != 0 {
		t.Fatalf("dry-run page due again: %+v", again)
	}
	h2 := newHarnessAt(t, "observer-a", h.ledgerPath)
	if len(h2.a.ledger.Records) != 1 || !h2.a.ledger.Records[0].DryRun || len(h2.a.Records()) != 0 {
		t.Fatalf("ledger after restart: %+v", h2.a.ledger.Records)
	}
}

func TestAlerterPartialUpHeldThenCloses(t *testing.T) {
	// home down for both and paged by observer-b (rank 2, after its wait);
	// then only observer-b counts it up. observer-b holds that partial up as
	// unknown for 15 minutes, then recovers.
	h := newHarness(t, "observer-b")
	since := at(-3)
	sent := 0
	for m := 0; m <= 2; m++ {
		sent += len(h.step(at(m), []Verdict{verdict("home", VerdictDown, since, both, nil, nil)}, twoViews(at(m)), false))
	}
	if sent != 1 {
		t.Fatalf("pages: %d", sent)
	}
	partial := verdict("home", VerdictUp, time.Time{}, nil, []string{"observer-b"}, []string{"observer-a"})
	for m := 3; m <= 18; m++ {
		if msgs := h.step(at(m), []Verdict{partial}, upViews(at(m), at(3)), false); len(msgs) != 0 {
			t.Fatalf("minute %d: partial up sent %+v", m, msgs)
		}
		if h.a.ledger.Episodes["home"] == nil {
			t.Fatalf("minute %d: partial up closed the episode", m)
		}
	}
	// Missing for more than 15 minutes: the partial up recovers normally.
	msgs := h.step(at(19), []Verdict{partial}, upViews(at(19), at(3)), false)
	if len(msgs) != 1 || msgs[0].Kind != KindRecovery {
		t.Fatalf("minute 19: %+v", msgs)
	}
}

func TestAlerterPartialUpClockResetsOnDown(t *testing.T) {
	h := newHarness(t, "observer-a")
	since := at(-3)
	h.step(at(0), []Verdict{verdict("home", VerdictDown, since, both, nil, nil)}, twoViews(at(0)), false)
	partial := verdict("home", VerdictUp, time.Time{}, nil, []string{"observer-b"}, nil)
	h.step(at(1), []Verdict{partial}, upViews(at(1), at(1)), false)
	// Back down at minute 10 restarts the missing clock.
	h.step(at(10), []Verdict{verdict("home", VerdictDown, since, both, nil, nil)}, twoViews(at(10)), false)
	if msgs := h.step(at(20), []Verdict{partial}, upViews(at(20), at(20)), false); len(msgs) != 0 {
		t.Fatalf("minute 20: %+v", msgs)
	}
	// Every observer counted down is back up: recovery at once.
	full := verdict("home", VerdictUp, time.Time{}, nil, both, nil)
	if msgs := h.step(at(21), []Verdict{full}, upViews(at(21), at(21)), false); len(msgs) != 1 || msgs[0].Kind != KindRecovery {
		t.Fatalf("minute 21: %+v", msgs)
	}
}

func TestLedgerWithoutDownSeenLoads(t *testing.T) {
	// A ledger written before down_seen existed: its episode closes on the
	// first up verdict, as before.
	path := filepath.Join(t.TempDir(), "ledger.json")
	old := `{"episodes":{"home":{"start":"2026-01-10T11:57:00Z","event":"home-20260110T1157Z","first_sent":"2026-01-10T12:00:00Z","kind":"down","kind_seen":"2026-01-10T12:00:00Z","sent":{"problem/page":"here"}}}}`
	if err := os.WriteFile(path, []byte(old), 0o600); err != nil {
		t.Fatal(err)
	}
	h := newHarnessAt(t, "observer-b", path)
	ep := h.a.ledger.Episodes["home"]
	if ep == nil || len(ep.DownSeen) != 0 || !ep.MissingSince.IsZero() {
		t.Fatalf("episode: %+v", ep)
	}
	partial := verdict("home", VerdictUp, time.Time{}, nil, []string{"observer-b"}, nil)
	if msgs := h.step(at(5), []Verdict{partial}, upViews(at(5), at(5)), false); len(msgs) != 1 || msgs[0].Kind != KindRecovery {
		t.Fatalf("recovery: %+v", msgs)
	}
}

func TestLedgerKeepsDownSeen(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.json")
	h := newHarnessAt(t, "observer-a", path)
	h.step(at(0), []Verdict{verdict("home", VerdictDownSingle, at(0), []string{"observer-b"}, nil, nil)}, twoViews(at(0)), false)
	h.step(at(1), []Verdict{verdict("home", VerdictDown, at(0), both, nil, nil)}, twoViews(at(1)), false)
	h.step(at(2), []Verdict{verdict("home", VerdictUp, time.Time{}, nil, []string{"observer-b"}, nil)}, upViews(at(2), at(2)), false)
	h2 := newHarnessAt(t, "observer-a", path)
	ep := h2.a.ledger.Episodes["home"]
	if ep == nil || strings.Join(ep.DownSeen, ",") != "observer-a,observer-b" || !ep.MissingSince.Equal(at(2)) {
		t.Fatalf("reloaded episode: %+v", ep)
	}
}
