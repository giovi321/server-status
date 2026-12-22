package peer

import (
	"fmt"
	"sort"
	"strings"
	"time"
)

// Message kinds.
const (
	KindProblem    = "problem"
	KindRecovery   = "recovery"
	KindLateReport = "late_report"
)

// MessagePrefix starts every direct message, so it reads apart from
// Panopticon's own pages.
const MessagePrefix = "Off-site watch: "

// Message is one alert this observer should send.
type Message struct {
	Event    string
	Target   string
	Severity Severity
	Kind     string // "problem", "recovery", "late_report"
	Text     string
}

// FormatMessage builds the text of m from the verdict it is about and the views
// it was decided from. "Now" is the latest receipt time in views. For a
// recovery, v.Since is the episode start; for a late report, v.Since is when
// the abstention began and now is when it ended.
func FormatMessage(m Message, v Verdict, views map[string]Received, loc *time.Location) string {
	if loc == nil {
		loc = time.UTC
	}
	var now time.Time
	for _, r := range views {
		if r.At.After(now) {
			now = r.At
		}
	}
	clock := func(t time.Time) string { return t.In(loc).Format("15:04 MST") }
	// A recovery measures the outage up to when the target came back, not
	// up to when the message goes out.
	if m.Kind == KindRecovery && !v.UpAt.IsZero() {
		now = v.UpAt
	}

	var lines []string
	switch {
	case m.Kind == KindLateReport:
		lines = append(lines, fmt.Sprintf("%s%s was cut off from %s to %s, its checks did not count",
			MessagePrefix, m.Target, clock(v.Since), clock(now)))
		lines = append(lines, "Event "+m.Event)
		return strings.Join(lines, "\n")
	case m.Kind == KindRecovery:
		lines = append(lines, fmt.Sprintf("%s%s back up after %s", MessagePrefix, m.Target,
			minutes(int(now.Sub(v.Since).Round(time.Minute)/time.Minute))))
	case v.Kind == VerdictDownSingle:
		lines = append(lines, MessagePrefix+m.Target+" down, seen by one observer")
	case v.Kind == VerdictPath:
		lines = append(lines, MessagePrefix+"path problem to "+m.Target)
	default:
		first := MessagePrefix + m.Target + " down"
		if len(v.AfterUp) > 0 {
			first += ", " + strings.Join(v.AfterUp, ", ") + " up"
		}
		lines = append(lines, first)
	}

	if !v.Since.IsZero() {
		lines = append(lines, fmt.Sprintf("Since %s (%s)", clock(v.Since), minutes(int(now.Sub(v.Since)/time.Minute))))
	}
	if len(v.Down) > 0 {
		lines = append(lines, "Down: "+strings.Join(v.Down, ", "))
	}
	if len(v.Up) > 0 {
		lines = append(lines, "Up: "+strings.Join(v.Up, ", "))
	}

	// Only fresh views are shown: an unreachable observer's view is old, and
	// so may be the view of the observer the message is about.
	skip := make(map[string]bool, len(v.Unreachable)+1)
	for _, o := range v.Unreachable {
		skip[o] = true
	}
	skip[v.Target] = true
	observers := make([]string, 0, len(views))
	for o := range views {
		if !skip[o] {
			observers = append(observers, o)
		}
	}
	sort.Strings(observers)
	for _, o := range observers {
		view := views[o].View
		var reach []string
		for t, st := range view.Targets {
			if st.State == StateUp {
				reach = append(reach, t)
			}
		}
		sort.Strings(reach)
		if view.Controls {
			reach = append(reach, "controls")
		}
		if len(reach) > 0 {
			lines = append(lines, o+" still reaches: "+strings.Join(reach, ", "))
		}
	}
	lines = append(lines, "Event "+m.Event)
	return strings.Join(lines, "\n")
}

// minutes writes a duration in whole minutes as "17 min", "1 h" or "1 h 5 min".
func minutes(n int) string {
	if n < 60 {
		return fmt.Sprintf("%d min", n)
	}
	if n%60 == 0 {
		return fmt.Sprintf("%d h", n/60)
	}
	return fmt.Sprintf("%d h %d min", n/60, n%60)
}

func eventID(target string, start time.Time) string {
	return target + "-" + start.UTC().Format("20060102T1504Z")
}
