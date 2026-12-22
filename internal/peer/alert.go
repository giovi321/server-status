package peer

import (
	"slices"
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

// recoverySlack is how far before this episode's first problem message a
// recovery record from another observer still counts, to absorb clock skew.
const recoverySlack = 2 * time.Minute

// partialUpHold is how long an up verdict that lacks an observer counted down
// earlier in the episode is held as unknown before it closes the episode.
const partialUpHold = 15 * time.Minute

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
		if ep.heldPartialUp(now, v) {
			// An observer that saw the target down is not back up yet: it
			// restarted, abstains or its view went stale. Treat the step as
			// unknown, so the other observers alone do not recover it.
			return Message{}, false
		}
		a.syncSent(ep, v.Target, views)
		sev, ok := ep.problemSeverity()
		if !ok {
			a.close(v.Target, now)
			return Message{}, false
		}
		if !ep.Recovering {
			ep.Recovering = true
			ep.UpAt = upAt(v, views, ep.Start, now)
		}
		// A recovery record matches on target and kind only, and only from
		// the first problem message of this episode on, less a slack for
		// clock skew between observers, and never from before the target's
		// previous close.
		from := ep.FirstSent.Add(-recoverySlack)
		if c := a.ledger.Closed[v.Target]; c.After(from) {
			from = c
		}
		if a.findRecord(views, v.Target, KindRecovery, "", from) != nil {
			a.close(v.Target, now)
			return Message{}, false
		}
		if !a.mayQueue(now, ep, keyRecovery, v) {
			return Message{}, false
		}
		m := Message{Event: a.eventOf(v.Target, ep) + "-r", Target: v.Target, Severity: sev, Kind: KindRecovery}
		rv := v
		rv.Since = ep.Start
		rv.UpAt = ep.UpAt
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
			ep.UpAt = time.Time{}
			delete(ep.Due, keyRecovery)
		}
		// Known limit: a kind that oscillates (down_single <-> path) restarts
		// its hold on every change.
		if ep.Kind != v.Kind {
			ep.Kind = v.Kind
			ep.KindSeen = now
		}
		ep.noteDown(v.Down)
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
		m := Message{Event: a.eventOf(v.Target, ep), Target: v.Target, Severity: sev, Kind: KindProblem}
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

// upAt is when target came back up: the latest Since among the counting
// observers' up statuses (the verdict is up once all of them are), else now,
// the step that first sees the verdict up. A Since outside start..now is not
// trusted and is skipped.
func upAt(v Verdict, views map[string]Received, start, now time.Time) time.Time {
	var t time.Time
	for _, o := range v.Up {
		st := views[o].View.Targets[v.Target]
		if st.State != StateUp || st.Since.Before(start) || st.Since.After(now) {
			continue
		}
		if st.Since.After(t) {
			t = st.Since
		}
	}
	if t.IsZero() {
		return now
	}
	return t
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

// syncSent adopts the episode's problem messages that another observer has
// published as sent. A problem record belongs to this episode when it is no
// older than the episode start minus recordSlack and not older than the
// target's previous episode close, so records of a closed episode never
// suppress the next one.
func (a *Alerter) syncSent(ep *episode, target string, views map[string]Received) {
	from := ep.Start.Add(-recordSlack)
	if c := a.ledger.Closed[target]; c.After(from) {
		from = c
	}
	for _, sev := range []Severity{SeverityPage, SeverityNotice} {
		key := problemKey(sev)
		if ep.Sent[key] != "" {
			continue
		}
		if rec := a.findRecord(views, target, KindProblem, sev, from); rec != nil {
			ep.Sent[key] = sentElsewhere
			ep.noteSent(rec.Event, rec.At)
		}
	}
}

// findRecord returns the earliest record in another observer's view (fresh or
// stale) for target and kind with At at or after from; sev "" matches any
// severity.
func (a *Alerter) findRecord(views map[string]Received, target, kind string, sev Severity, from time.Time) *SentRecord {
	var found *SentRecord
	for o, r := range views {
		if o == a.self || r.View.Observer == a.self {
			continue
		}
		for i := range r.View.Sent {
			rec := r.View.Sent[i]
			if rec.Target != target || rec.Kind != kind || (sev != "" && rec.Severity != sev) || rec.At.Before(from) {
				continue
			}
			if found == nil || rec.At.Before(found.At) {
				found = &rec
			}
		}
	}
	return found
}

// close ends target's episode at now and remembers when, to bound record
// matching for the next episode.
func (a *Alerter) close(target string, now time.Time) {
	delete(a.ledger.Episodes, target)
	if a.ledger.Closed == nil {
		a.ledger.Closed = map[string]time.Time{}
	}
	a.ledger.Closed[target] = now
}

// eventOf is the episode's event id: the id of its first problem message sent
// by anyone, so every observer uses the same one, else one derived from start.
func (a *Alerter) eventOf(target string, ep *episode) string {
	if ep.Event != "" {
		return ep.Event
	}
	return eventID(target, ep.Start)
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
		// Controls failing again while a report is still unsent: the new
		// abstention is folded away and the pending report still goes out;
		// tracking resumes after MarkSent (accepted limit).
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
func (a *Alerter) MarkSent(m Message, at time.Time) error { return a.mark(m, at, false) }

// MarkDryRun records m as handled in dry run at at: the episode moves on as
// after MarkSent, so the message is not logged twice, but the record stays in
// the ledger and is never published in the view, so a dry-run observer never
// suppresses a live peer.
func (a *Alerter) MarkDryRun(m Message, at time.Time) error { return a.mark(m, at, true) }

func (a *Alerter) mark(m Message, at time.Time, dry bool) error {
	l := a.ledger
	l.addRecord(SentRecord{Event: m.Event, Target: m.Target, Severity: m.Severity, Kind: m.Kind, At: at, DryRun: dry})
	switch m.Kind {
	case KindProblem:
		if ep := l.Episodes[m.Target]; ep != nil {
			key := problemKey(m.Severity)
			ep.Sent[key] = sentHere
			delete(ep.Due, key)
			ep.noteSent(m.Event, at)
		}
	case KindRecovery:
		if l.Episodes[m.Target] != nil {
			a.close(m.Target, at)
		}
	case KindLateReport:
		if l.Late != nil && !l.Late.End.IsZero() {
			l.Late = nil
		}
	}
	return l.Save()
}

// Records returns the last sent records, newest last, for the outgoing view.
// Dry-run records are left out.
func (a *Alerter) Records() []SentRecord {
	out := make([]SentRecord, 0, len(a.ledger.Records))
	for _, r := range a.ledger.Records {
		if !r.DryRun {
			out = append(out, r)
		}
	}
	return out
}

// noteSent records a problem message of the episode sent at at: the first one
// fixes the episode's event id and the earliest send time.
func (ep *episode) noteSent(event string, at time.Time) {
	if ep.Event == "" {
		ep.Event = event
	}
	if ep.FirstSent.IsZero() || at.Before(ep.FirstSent) {
		ep.FirstSent = at
	}
}

// noteDown adds the observers counting the target down to the episode's
// DownSeen, and clears MissingSince: the episode is plainly still open.
func (ep *episode) noteDown(down []string) {
	ep.MissingSince = time.Time{}
	for _, o := range down {
		i := sort.SearchStrings(ep.DownSeen, o)
		if i < len(ep.DownSeen) && ep.DownSeen[i] == o {
			continue
		}
		ep.DownSeen = append(ep.DownSeen, "")
		copy(ep.DownSeen[i+1:], ep.DownSeen[i:])
		ep.DownSeen[i] = o
	}
}

// heldPartialUp reports whether the up verdict v must be held as unknown: an
// observer in DownSeen does not count up in v, and has been missing for no
// more than partialUpHold. Past that the partial up closes the episode.
func (ep *episode) heldPartialUp(now time.Time, v Verdict) bool {
	for _, o := range ep.DownSeen {
		if !slices.Contains(v.Up, o) {
			if ep.MissingSince.IsZero() {
				ep.MissingSince = now
			}
			return now.Sub(ep.MissingSince) <= partialUpHold
		}
	}
	ep.MissingSince = time.Time{}
	return false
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
