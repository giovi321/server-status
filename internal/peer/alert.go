package peer

import (
	"sort"
	"time"
)

// Timing holds the alerter's holds and waits.
type Timing struct {
	SingleHold    time.Duration // down_single pages after this
	PathHold      time.Duration // path notices after this
	SenderWait    time.Duration // per higher-ranked counting observer
	LateReportMin time.Duration // shortest own abstention that earns a late report
}

// DefaultTiming returns the design's holds: 5m, 15m, 2m and 5m.
func DefaultTiming() Timing {
	return Timing{
		SingleHold:    5 * time.Minute,
		PathHold:      15 * time.Minute,
		SenderWait:    2 * time.Minute,
		LateReportMin: 5 * time.Minute,
	}
}

// recordSlack is how far before an episode's start a matching sent record
// still counts for that episode.
const recordSlack = 10 * time.Minute

// Message keys within an episode.
const (
	keyPage     = KindProblem + "/" + string(SeverityPage)
	keyNotice   = KindProblem + "/" + string(SeverityNotice)
	keyRecovery = KindRecovery
)

// Alerter turns verdicts into the messages this observer should send: one per
// event across all observers, with holds, sender ranking and recovery. Its
// state lives in a Ledger, so a restart does not resend. It is not safe for
// concurrent use: the engine serialises calls.
type Alerter struct {
	self   string
	rank   []string
	always map[string]bool
	timing Timing
	ledger *Ledger
	after  map[string][]string
	loc    *time.Location
}

// NewAlerter returns an alerter for observer self. rank is the fixed sender
// order; always marks the targets whose alert is "always" (every other target
// is "fallback" and is skipped while Panopticon is up).
func NewAlerter(self string, rank []string, always map[string]bool, timing Timing, ledger *Ledger) *Alerter {
	if ledger.Episodes == nil {
		ledger.Episodes = map[string]*episode{}
	}
	a := &Alerter{
		self:   self,
		rank:   append([]string(nil), rank...),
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

// Step returns the messages this observer should send now. panopticonUp is the
// verdict of peers.panopticon_target being up; it suppresses "fallback" targets
// and every path notice. A due message is returned on every Step until MarkSent
// records it.
func (a *Alerter) Step(now time.Time, verdicts []Verdict, views map[string]Received, panopticonUp bool) []Message {
	var out []Message
	for _, v := range verdicts {
		if m, ok := a.stepTarget(now, v, views, panopticonUp); ok {
			out = append(out, m)
		}
	}
	// Best effort: MarkSent reports save errors, and the next Step retries.
	_ = a.ledger.Save()
	return out
}

func (a *Alerter) stepTarget(now time.Time, v Verdict, views map[string]Received, panopticonUp bool) (Message, bool) {
	ep := a.ledger.Episodes[v.Target]
	switch v.Kind {
	case VerdictUp:
		if ep == nil {
			return Message{}, false
		}
		a.syncSent(ep, v.Target, views)
		sev, ok := ep.problemSeverity()
		if !ok {
			delete(a.ledger.Episodes, v.Target)
			return Message{}, false
		}
		ep.Recovering = true
		if a.sentElsewhere(views, v.Target, sev, KindRecovery, ep.Start) {
			delete(a.ledger.Episodes, v.Target)
			return Message{}, false
		}
		if !a.mayQueue(now, ep, keyRecovery, v) {
			return Message{}, false
		}
		m := Message{Event: eventID(v.Target, ep.Start) + "-r", Target: v.Target, Severity: sev, Kind: KindRecovery}
		rv := v
		rv.Since = ep.Start
		m.Text = FormatMessage(m, rv, views, a.loc)
		return m, true

	case VerdictDown, VerdictDownSingle, VerdictPath:
		if ep == nil {
			start := v.Since
			if start.IsZero() {
				start = now
			}
			ep = &episode{Start: start, Kind: v.Kind, KindSeen: now}
			ep.init()
			a.ledger.Episodes[v.Target] = ep
		}
		if ep.Recovering {
			// Back down before the recovery went out: same episode, no new page.
			ep.Recovering = false
			delete(ep.Due, keyRecovery)
		}
		if ep.Kind != v.Kind {
			ep.Kind = v.Kind
			ep.KindSeen = now
		}
		a.syncSent(ep, v.Target, views)

		var sev Severity
		switch v.Kind {
		case VerdictDown:
			sev = SeverityPage
		case VerdictDownSingle:
			if now.Sub(ep.KindSeen) >= a.timing.SingleHold {
				sev = SeverityPage
			}
		case VerdictPath:
			if now.Sub(ep.KindSeen) >= a.timing.PathHold && !panopticonUp && ep.Sent[keyPage] == "" {
				sev = SeverityNotice
			}
		}
		if !a.always[v.Target] && panopticonUp {
			sev = ""
		}
		want := ""
		if sev != "" && ep.Sent[problemKey(sev)] == "" {
			want = problemKey(sev)
		}
		for _, k := range []string{keyPage, keyNotice} {
			if k != want {
				delete(ep.Due, k)
			}
		}
		if want == "" || !a.mayQueue(now, ep, want, v) {
			return Message{}, false
		}
		m := Message{Event: eventID(v.Target, ep.Start), Target: v.Target, Severity: sev, Kind: KindProblem}
		fv := v
		if v.Kind == VerdictDown {
			fv.AfterUp = a.afterUp(v.Target, views)
		}
		m.Text = FormatMessage(m, fv, views, a.loc)
		return m, true
	}
	// unknown and cut_off neither open nor close an episode, and send nothing.
	return Message{}, false
}

// mayQueue applies the sender ranking: it reports whether this observer sends
// message key now. The message first becomes due here at this step; this
// observer sends once SenderWait times its position among the counting
// observers has passed since then.
func (a *Alerter) mayQueue(now time.Time, ep *episode, key string, v Verdict) bool {
	pos := a.position(v)
	if pos < 0 {
		delete(ep.Due, key)
		return false
	}
	due, ok := ep.Due[key]
	if !ok {
		due = now
		ep.Due[key] = now
	}
	return now.Sub(due) >= a.timing.SenderWait*time.Duration(pos)
}

// position is this observer's 0-based place among the counting observers of v
// ordered by rank (observers missing from rank come after, by name), or -1
// when it does not count.
func (a *Alerter) position(v Verdict) int {
	counting := make([]string, 0, len(v.Down)+len(v.Up))
	counting = append(counting, v.Down...)
	counting = append(counting, v.Up...)
	idx := make(map[string]int, len(a.rank))
	for i, o := range a.rank {
		if _, ok := idx[o]; !ok {
			idx[o] = i
		}
	}
	order := func(o string) int {
		if i, ok := idx[o]; ok {
			return i
		}
		return len(a.rank)
	}
	sort.Slice(counting, func(i, j int) bool {
		oi, oj := order(counting[i]), order(counting[j])
		if oi != oj {
			return oi < oj
		}
		return counting[i] < counting[j]
	})
	for i, o := range counting {
		if o == a.self {
			return i
		}
	}
	return -1
}

// syncSent marks the episode's problem messages that another observer has
// published as sent.
func (a *Alerter) syncSent(ep *episode, target string, views map[string]Received) {
	for _, sev := range []Severity{SeverityPage, SeverityNotice} {
		key := problemKey(sev)
		if ep.Sent[key] == "" && a.sentElsewhere(views, target, sev, KindProblem, ep.Start) {
			ep.Sent[key] = sentElsewhere
		}
	}
}

// sentElsewhere reports whether another observer's view (fresh or stale)
// carries a record for this target, severity and kind from this episode.
func (a *Alerter) sentElsewhere(views map[string]Received, target string, sev Severity, kind string, start time.Time) bool {
	from := start.Add(-recordSlack)
	for o, r := range views {
		if o == a.self || r.View.Observer == a.self {
			continue
		}
		for _, rec := range r.View.Sent {
			if rec.Target == target && rec.Severity == sev && rec.Kind == kind && !rec.At.Before(from) {
				return true
			}
		}
	}
	return false
}

// afterUp returns target's after-targets when this observer's own view sees
// every one of them up, nil otherwise.
func (a *Alerter) afterUp(target string, views map[string]Received) []string {
	deps := a.after[target]
	if len(deps) == 0 {
		return nil
	}
	own, ok := views[a.self]
	if !ok {
		return nil
	}
	for _, d := range deps {
		if own.View.Targets[d].State != StateUp {
			return nil
		}
	}
	out := append([]string(nil), deps...)
	sort.Strings(out)
	return out
}

// SelfControls tracks this observer's own controls. When they come back after
// failing for at least LateReportMin it returns one late_report notice, again on
// every call until MarkSent records it.
func (a *Alerter) SelfControls(now time.Time, ok bool) []Message {
	l := a.ledger
	if !ok {
		if l.Late == nil {
			l.Late = &lateReport{Start: now}
			_ = l.Save()
		}
		if l.Late.End.IsZero() {
			return nil
		}
		// A new abstention while a report is pending: still send the pending one.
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
	}
	m.Text = FormatMessage(m, Verdict{Target: a.self, Since: l.Late.Start},
		map[string]Received{a.self: {At: l.Late.End}}, a.loc)
	return []Message{m}
}

// MarkSent records that m went out at at, and persists the ledger.
func (a *Alerter) MarkSent(m Message, at time.Time) error {
	l := a.ledger
	l.addRecord(SentRecord{Event: m.Event, Target: m.Target, Severity: m.Severity, Kind: m.Kind, At: at})
	switch m.Kind {
	case KindProblem:
		if ep := l.Episodes[m.Target]; ep != nil {
			key := problemKey(m.Severity)
			ep.Sent[key] = sentHere
			delete(ep.Due, key)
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

// Records returns the last sent records, newest last, for the outgoing view.
func (a *Alerter) Records() []SentRecord {
	return append([]SentRecord(nil), a.ledger.Records...)
}

func problemKey(sev Severity) string { return KindProblem + "/" + string(sev) }

// problemSeverity returns the highest severity of a problem message sent in
// the episode, here or elsewhere.
func (ep *episode) problemSeverity() (Severity, bool) {
	if ep.Sent[keyPage] != "" {
		return SeverityPage, true
	}
	if ep.Sent[keyNotice] != "" {
		return SeverityNotice, true
	}
	return "", false
}
