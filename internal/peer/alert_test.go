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

type alertHarness struct {
	t          *testing.T
	a          *Alerter
	ledgerPath string
}

func newHarness(t *testing.T, self string, backup bool) *alertHarness {
	t.Helper()
	return newHarnessAt(t, self, backup, filepath.Join(t.TempDir(), "ledger.json"))
}

func newHarnessAt(t *testing.T, self string, backup bool, path string) *alertHarness {
	t.Helper()
	l, err := OpenLedger(path)
	if err != nil {
		t.Fatalf("OpenLedger: %v", err)
	}
	a := NewAlerter(self, backup, map[string]bool{"home": true, "panopticon": true}, DefaultTiming(), l)
	a.SetAfter(map[string][]string{"tunnel": {"home"}})
	a.SetLocation(time.UTC)
	return &alertHarness{t: t, a: a, ledgerPath: path}
}

// step runs one Step and marks every returned message as the engine does:
// deferred ones as deferred, the others as sent.
func (h *alertHarness) step(now time.Time, vs []Verdict, panUp, primaryUp bool) []Message {
	h.t.Helper()
	msgs := h.a.Step(now, vs, ownView("observer-a"), panUp, primaryUp)
	for _, m := range msgs {
		mark := h.a.MarkSent
		if m.Defer {
			mark = h.a.MarkDeferred
		}
		if err := mark(m, now); err != nil {
			h.t.Fatalf("mark: %v", err)
		}
	}
	return msgs
}

func ownView(name string) View {
	return View{Observer: name, Controls: true, Targets: map[string]TargetStatus{
		"home": {State: StateUp}, "panopticon": {State: StateDown}}}
}

func down(target string, since time.Time) []Verdict {
	return []Verdict{{Target: target, Kind: VerdictDown, Since: since}}
}

func up(target string, since time.Time) []Verdict {
	return []Verdict{{Target: target, Kind: VerdictUp, Since: since}}
}

func TestAlerterPagesAfterHold(t *testing.T) {
	h := newHarness(t, "observer-a", false)
	since := at(0)
	for i := 0; i < 5; i++ {
		if m := h.step(at(i), down("home", since), false, true); len(m) != 0 {
			t.Fatalf("+%dm: page before the hold: %+v", i, m)
		}
	}
	m := h.step(at(5), down("home", since), false, true)
	if len(m) != 1 || m[0].Severity != SeverityPage || m[0].Kind != KindProblem || m[0].Defer {
		t.Fatalf("+5m: %+v", m)
	}
	if m[0].Event != "home-20260110T1200Z" {
		t.Fatalf("event %q", m[0].Event)
	}
	for i := 6; i < 20; i++ {
		if m := h.step(at(i), down("home", since), false, true); len(m) != 0 {
			t.Fatalf("+%dm: paged twice: %+v", i, m)
		}
	}
}

func TestAlerterStepIdempotentUntilMarked(t *testing.T) {
	h := newHarness(t, "observer-a", false)
	own := ownView("observer-a")
	for i := 5; i < 8; i++ {
		if m := h.a.Step(at(i), down("home", at(0)), own, false, true); len(m) != 1 {
			t.Fatalf("+%dm: %+v", i, m)
		}
	}
}

func TestAlerterFallbackSuppressedWhenPanopticonUp(t *testing.T) {
	h := newHarness(t, "observer-a", false)
	for i := 0; i < 10; i++ {
		if m := h.step(at(i), down("tunnel", at(0)), true, true); len(m) != 0 {
			t.Fatalf("+%dm: fallback target sent with Panopticon up: %+v", i, m)
		}
	}
	// Up again: nothing went out, so the episode closes silently.
	if m := h.step(at(10), up("tunnel", at(10)), true, true); len(m) != 0 {
		t.Fatalf("recovery without a page: %+v", m)
	}
	if len(h.a.ledger.Episodes) != 0 {
		t.Fatalf("episode left open: %+v", h.a.ledger.Episodes)
	}
	// An always target pages with Panopticon up.
	if m := h.step(at(20), down("home", at(15)), true, true); len(m) != 1 {
		t.Fatalf("always target: %+v", m)
	}
}

func TestAlerterCutOffAndUnknownSendNothing(t *testing.T) {
	h := newHarness(t, "observer-a", false)
	h.step(at(0), down("home", at(0)), false, true)
	for i := 1; i < 30; i++ {
		v := []Verdict{{Target: "home", Kind: VerdictCutOff}}
		if i%2 == 0 {
			v[0].Kind = VerdictUnknown
		}
		if m := h.step(at(i), v, false, true); len(m) != 0 {
			t.Fatalf("+%dm: %+v", i, m)
		}
	}
	if h.a.ledger.Episodes["home"] == nil {
		t.Fatal("cut_off or unknown closed the episode")
	}
}

func TestAlerterRecoveryOnce(t *testing.T) {
	h := newHarness(t, "observer-a", false)
	h.step(at(5), down("home", at(0)), false, true)
	m := h.step(at(12), up("home", at(11)), false, true)
	if len(m) != 1 || m[0].Kind != KindRecovery || m[0].Event != "home-20260110T1200Z-r" {
		t.Fatalf("recovery: %+v", m)
	}
	if !strings.HasPrefix(m[0].Text, "Off-site watch: home back up after 11 min") {
		t.Fatalf("recovery measures to the up time: %q", m[0].Text)
	}
	if m := h.step(at(13), up("home", at(11)), false, true); len(m) != 0 {
		t.Fatalf("recovery twice: %+v", m)
	}
	// A new outage is a new episode with a new page.
	h.step(at(20), down("home", at(20)), false, true)
	if m := h.step(at(25), down("home", at(20)), false, true); len(m) != 1 || m[0].Event != "home-20260110T1220Z" {
		t.Fatalf("second episode: %+v", m)
	}
}

func TestAlerterBackDownBeforeRecoverySent(t *testing.T) {
	h := newHarness(t, "observer-a", false)
	h.step(at(5), down("home", at(0)), false, true)
	own := ownView("observer-a")
	if m := h.a.Step(at(6), up("home", at(6)), own, false, true); len(m) != 1 {
		t.Fatalf("recovery due: %+v", m)
	}
	// The send failed (not marked) and home is down again: no new page.
	if m := h.step(at(7), down("home", at(7)), false, true); len(m) != 0 {
		t.Fatalf("new page inside the same episode: %+v", m)
	}
	if ep := h.a.ledger.Episodes["home"]; ep == nil || ep.Recovering || !ep.Start.Equal(at(0)) {
		t.Fatalf("episode: %+v", ep)
	}
}

func TestAlerterUpAtOutsideEpisodeIsNow(t *testing.T) {
	h := newHarness(t, "observer-a", false)
	h.step(at(5), down("home", at(0)), false, true)
	m := h.step(at(9), up("home", at(-30)), false, true)
	if len(m) != 1 || !strings.HasPrefix(m[0].Text, "Off-site watch: home back up after 9 min") {
		t.Fatalf("recovery: %+v", m)
	}
}

func TestAlerterBackupDefersWhilePrimaryAnswers(t *testing.T) {
	h := newHarness(t, "observer-b", true)
	m := h.step(at(5), down("home", at(0)), false, true)
	if len(m) != 1 || !m[0].Defer || strings.Contains(m[0].Text, coverLine) {
		t.Fatalf("page: %+v", m)
	}
	// Deferred once: not retried when the primary stops answering later.
	if m := h.step(at(6), down("home", at(0)), false, false); len(m) != 0 {
		t.Fatalf("deferred page retried: %+v", m)
	}
	// The recovery of a deferred episode follows the same rule: the
	// primary does not answer now, so the backup sends it.
	m = h.step(at(10), up("home", at(10)), false, false)
	if len(m) != 1 || m[0].Kind != KindRecovery || m[0].Defer || !strings.Contains(m[0].Text, coverLine) {
		t.Fatalf("recovery: %+v", m)
	}
	recs := h.a.Records()
	if len(recs) != 2 || !recs[0].Deferred || recs[1].Deferred {
		t.Fatalf("records: %+v", recs)
	}
}

func TestAlerterBackupDeferredRecoveryWhilePrimaryAnswers(t *testing.T) {
	h := newHarness(t, "observer-b", true)
	h.step(at(5), down("home", at(0)), false, true)
	m := h.step(at(10), up("home", at(10)), false, true)
	if len(m) != 1 || !m[0].Defer {
		t.Fatalf("recovery: %+v", m)
	}
	if len(h.a.ledger.Episodes) != 0 {
		t.Fatal("deferred recovery left the episode open")
	}
}

func TestAlerterBackupSendsWhenPrimaryDown(t *testing.T) {
	h := newHarness(t, "observer-b", true)
	m := h.step(at(5), down("home", at(0)), false, false)
	if len(m) != 1 || m[0].Defer || !strings.Contains(m[0].Text, coverLine) {
		t.Fatalf("page: %+v", m)
	}
	// The primary is back mid-episode: the backup still closes the episode
	// it opened, without the cover line.
	m = h.step(at(10), up("home", at(10)), false, true)
	if len(m) != 1 || m[0].Kind != KindRecovery || m[0].Defer || strings.Contains(m[0].Text, coverLine) {
		t.Fatalf("recovery: %+v", m)
	}
}

func TestAlerterPrimaryIgnoresPrimaryUp(t *testing.T) {
	h := newHarness(t, "observer-a", false)
	if m := h.step(at(5), down("home", at(0)), false, true); len(m) != 1 || m[0].Defer {
		t.Fatalf("primary deferred: %+v", m)
	}
}

func TestAlerterLateReport(t *testing.T) {
	h := newHarness(t, "observer-a", false)
	for i := 0; i < 6; i++ {
		if m := h.a.SelfControls(at(i), false, true); len(m) != 0 {
			t.Fatalf("+%dm: %+v", i, m)
		}
	}
	m := h.a.SelfControls(at(6), true, true)
	if len(m) != 1 || m[0].Kind != KindLateReport || m[0].Severity != SeverityNotice || m[0].Target != "observer-a" || m[0].Defer {
		t.Fatalf("late report: %+v", m)
	}
	if m[0].Event != "observer-a-cutoff-20260110T1200Z" {
		t.Fatalf("event: %q", m[0].Event)
	}
	if !strings.HasPrefix(m[0].Text, "Off-site watch: observer-a was cut off from 12:00 UTC to 12:06 UTC, its checks did not count") {
		t.Fatalf("text: %q", m[0].Text)
	}
	if again := h.a.SelfControls(at(7), true, true); len(again) != 1 {
		t.Fatalf("not repeated before marking: %+v", again)
	}
	if err := h.a.MarkSent(m[0], at(7)); err != nil {
		t.Fatal(err)
	}
	if again := h.a.SelfControls(at(8), true, true); len(again) != 0 {
		t.Fatalf("after MarkSent: %+v", again)
	}

	h = newHarness(t, "observer-a", false)
	for i := 0; i < 3; i++ {
		h.a.SelfControls(at(i), false, true)
	}
	if m := h.a.SelfControls(at(3), true, true); len(m) != 0 {
		t.Fatalf("short abstention: %+v", m)
	}

	h = newHarness(t, "observer-b", true)
	for i := 0; i < 6; i++ {
		h.a.SelfControls(at(i), false, false)
	}
	if m := h.a.SelfControls(at(6), true, true); len(m) != 1 || !m[0].Defer {
		t.Fatalf("backup late report with the primary up: %+v", m)
	}
}

func TestAlerterRestartDoesNotResend(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.json")
	h := newHarnessAt(t, "observer-a", false, path)
	if m := h.step(at(5), down("home", at(0)), false, true); len(m) != 1 {
		t.Fatalf("page: %+v", m)
	}
	h = newHarnessAt(t, "observer-a", false, path)
	if m := h.step(at(6), down("home", at(0)), false, true); len(m) != 0 {
		t.Fatalf("resent after restart: %+v", m)
	}
	if m := h.step(at(8), up("home", at(8)), false, true); len(m) != 1 || m[0].Kind != KindRecovery {
		t.Fatalf("recovery after restart: %+v", m)
	}
}

func TestAlerterRecordsKeepLastTwenty(t *testing.T) {
	h := newHarness(t, "observer-a", false)
	for i := 0; i < 30; i++ {
		m := Message{Event: "e", Target: "home", Severity: SeverityPage, Kind: KindProblem}
		if err := h.a.MarkDryRun(m, at(i)); err != nil {
			t.Fatal(err)
		}
	}
	recs := h.a.Records()
	if len(recs) != MaxRecords || !recs[MaxRecords-1].At.Equal(at(29)) || !recs[0].DryRun {
		t.Fatalf("records: %d, last %v", len(recs), recs[len(recs)-1])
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
}

func TestLedgerMissingFileIsEmpty(t *testing.T) {
	l, err := OpenLedger(filepath.Join(t.TempDir(), "none.json"))
	if err != nil || len(l.Episodes) != 0 || len(l.Records) != 0 {
		t.Fatalf("ledger %+v, %v", l, err)
	}
}
