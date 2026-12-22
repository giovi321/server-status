package peer

import (
	"sort"
	"time"
)

// Timing holds the alerter's holds.
type Timing struct {
	DownHold      time.Duration // a down target pages once its down streak is this old
	LateReportMin time.Duration // shortest own abstention that earns a late report
}

// DefaultTiming returns 5m and 5m.
func DefaultTiming() Timing {
	return Timing{DownHold: 5 * time.Minute, LateReportMin: 5 * time.Minute}
}

// Alerter turns this observer's verdicts into the messages it should send. It
// works alone: observers do not exchange views. On a backup every message is
// marked Defer while the primary answers, except the recovery of an episode
// whose page the backup sent itself. Its state lives in a Ledger, so a
// restart does not resend. It is not safe for concurrent use: the engine
// serialises calls.
type Alerter struct {
	self   string
	backup bool
	always map[string]bool
	timing Timing
	ledger *Ledger
	after  map[string][]string
	loc    *time.Location
}

// NewAlerter returns an alerter for observer self; backup is true on a backup
// observer. always marks the targets whose alert is "always" (every other
// target is "fallback" and is skipped while Panopticon is up).
func NewAlerter(self string, backup bool, always map[string]bool, timing Timing, ledger *Ledger) *Alerter {
	if ledger.Episodes == nil {
		ledger.Episodes = map[string]*episode{}
	}
	a := &Alerter{
		self:   self,
		backup: backup,
		always: make(map[string]bool, len(always)),
		timing: timing,
		ledger: ledger,
		loc:    time.Local,
	}
	for k, v := range always {
		a.always[k] = v
	}
	return a
}

// SetAfter gives each target's after-targets, so a down message can say which
// of them are still up ("tunnel down, home up").
func (a *Alerter) SetAfter(after map[string][]string) {
	a.after = make(map[string][]string, len(after))
	for k, v := range after {
		a.after[k] = append([]string(nil), v...)
	}
}

// SetLocation sets the time zone of message times. The default is time.Local.
func (a *Alerter) SetLocation(loc *time.Location) {
	if loc != nil {
		a.loc = loc
	}
}

// Step returns the messages this observer should handle now. own is this
// observer's view; panopticonUp is the verdict of peers.panopticon_target
// being up, which suppresses "fallback" targets; primaryUp is whether a
// primary probe answered this step (read on a backup only). A due message is
// returned on every Step until one of the Mark methods records it.
func (a *Alerter) Step(now time.Time, verdicts []Verdict, own View, panopticonUp, primaryUp bool) []Message {
	var out []Message
	for _, v := range verdicts {
		if m, ok := a.stepTarget(now, v, own, panopticonUp, primaryUp); ok {
			out = append(out, m)
		}
	}
	// Best effort: the Mark methods report save errors, and the next Step retries.
	_ = a.ledger.Save()
	return out
}

func (a *Alerter) stepTarget(now time.Time, v Verdict, own View, panopticonUp, primaryUp bool) (Message, bool) {
	ep := a.ledger.Episodes[v.Target]
	switch v.Kind {
	case VerdictUp:
		if ep == nil {
			return Message{}, false
		}
		if ep.Problem == "" {
			// Nothing went out for this episode (held, or suppressed while
			// Panopticon was up): it closes without a message.
			delete(a.ledger.Episodes, v.Target)
			return Message{}, false
		}
		if !ep.Recovering {
			ep.Recovering = true
			ep.UpAt = now
			if !v.Since.Before(ep.Start) && !v.Since.After(now) {
				ep.UpAt = v.Since
			}
		}
		m := Message{Event: eventID(v.Target, ep.Start) + "-r", Target: v.Target, Severity: SeverityPage, Kind: KindRecovery}
		// The backup always closes an episode it opened, even when its
		// primary is back.
		m.Defer = a.backup && primaryUp && ep.Problem != sentHere
		rv := v
		rv.Since = ep.Start
		rv.UpAt = ep.UpAt
		m.Text = FormatMessage(m, rv, own, now, a.backup && !primaryUp, a.loc)
		return m, true

	case VerdictDown:
		if ep == nil {
			start := v.Since
			if start.IsZero() || start.After(now) {
				start = now
			}
			ep = &episode{Start: start}
			a.ledger.Episodes[v.Target] = ep
		}
		if ep.Recovering {
			// Back down before the recovery went out: same episode, no new page.
			ep.Recovering = false
			ep.UpAt = time.Time{}
		}
		if ep.Problem != "" || now.Sub(ep.Start) < a.timing.DownHold {
			return Message{}, false
		}
		if !a.always[v.Target] && panopticonUp {
			return Message{}, false
		}
		m := Message{Event: eventID(v.Target, ep.Start), Target: v.Target, Severity: SeverityPage, Kind: KindProblem}
		m.Defer = a.backup && primaryUp
		fv := v
		fv.Since = ep.Start
		fv.AfterUp = a.afterUp(v.Target, own)
		m.Text = FormatMessage(m, fv, own, now, a.backup && !primaryUp, a.loc)
		return m, true
	}
	// unknown and cut_off neither open nor close an episode, and send nothing.
	return Message{}, false
}

// afterUp returns target's after-targets when this observer sees every one of
// them up, nil otherwise.
func (a *Alerter) afterUp(target string, own View) []string {
	deps := a.after[target]
	if len(deps) == 0 {
		return nil
	}
	for _, d := range deps {
		if own.Targets[d].State != StateUp {
			return nil
		}
	}
	out := append([]string(nil), deps...)
	sort.Strings(out)
	return out
}

// SelfControls tracks this observer's own controls. When they come back after
// failing for at least LateReportMin it returns one late_report notice, again
// on every call until a Mark method records it. On a backup the notice is
// deferred while the primary answers.
func (a *Alerter) SelfControls(now time.Time, ok, primaryUp bool) []Message {
	l := a.ledger
	if !ok {
		if l.Late == nil {
			l.Late = &lateReport{Start: now}
			_ = l.Save()
		}
		if l.Late.End.IsZero() {
			return nil
		}
		// Controls failing again while a report is still unsent: the new
		// abstention is folded away and the pending report still goes out;
		// tracking resumes after it is marked (accepted limit).
	} else if l.Late != nil && l.Late.End.IsZero() {
		if now.Sub(l.Late.Start) < a.timing.LateReportMin {
			l.Late = nil
			_ = l.Save()
			return nil
		}
		l.Late.End = now
		_ = l.Save()
	}
	if l.Late == nil || l.Late.End.IsZero() {
		return nil
	}
	m := Message{
		Event:    a.self + "-cutoff-" + l.Late.Start.UTC().Format("20060102T1504Z"),
		Target:   a.self,
		Severity: SeverityNotice,
		Kind:     KindLateReport,
		Defer:    a.backup && primaryUp,
	}
	m.Text = FormatMessage(m, Verdict{Target: a.self, Since: l.Late.Start}, View{Observer: a.self},
		l.Late.End, a.backup && !primaryUp, a.loc)
	return []Message{m}
}

// MarkSent records that m went out at at, and persists the ledger.
func (a *Alerter) MarkSent(m Message, at time.Time) error { return a.mark(m, at, false, false) }

// MarkDryRun records m as logged in dry run at at: the episode moves on as
// after MarkSent, so the message is not logged twice.
func (a *Alerter) MarkDryRun(m Message, at time.Time) error { return a.mark(m, at, true, false) }

// MarkDeferred records that a backup logged m at at instead of sending it,
// because its primary answered. A deferred page is not retried later in the
// episode, even if the primary stops answering.
func (a *Alerter) MarkDeferred(m Message, at time.Time) error { return a.mark(m, at, false, true) }

func (a *Alerter) mark(m Message, at time.Time, dry, deferred bool) error {
	l := a.ledger
	l.addRecord(SentRecord{Event: m.Event, Target: m.Target, Severity: m.Severity, Kind: m.Kind, At: at,
		DryRun: dry, Deferred: deferred})
	switch m.Kind {
	case KindProblem:
		if ep := l.Episodes[m.Target]; ep != nil {
			ep.Problem = sentHere
			if deferred {
				ep.Problem = sentDeferred
			}
		}
	case KindRecovery:
		delete(l.Episodes, m.Target)
	case KindLateReport:
		if l.Late != nil && !l.Late.End.IsZero() {
			l.Late = nil
		}
	}
	return l.Save()
}

// Records returns the last handled records, newest last.
func (a *Alerter) Records() []SentRecord {
	return append([]SentRecord(nil), a.ledger.Records...)
}
