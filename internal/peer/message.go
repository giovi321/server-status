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

// coverLine ends a message a backup sends because its primary does not answer.
const coverLine = "Sent by the backup observer: the primary does not answer"

// Message is one alert this observer should send.
type Message struct {
	Event    string
	Target   string
	Severity Severity
	Kind     string // "problem", "recovery", "late_report"
	Text     string
	// Defer is set on a backup while its primary answers: the message is
	// logged and recorded, not sent.
	Defer bool
}

// FormatMessage builds the text of m. v is the verdict it is about, own is
// this observer's view and now the time of the step. For a recovery, v.Since
// is the episode start and v.UpAt when the target came back; for a late
// report, v.Since is when the abstention began and now is when it ended.
// covering marks a backup sending because its primary does not answer.
func FormatMessage(m Message, v Verdict, own View, now time.Time, covering bool, loc *time.Location) string {
	if loc == nil {
		loc = time.UTC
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
	case m.Kind == KindRecovery:
		lines = append(lines, fmt.Sprintf("%s%s back up after %s", MessagePrefix, m.Target,
			minutes(int(now.Sub(v.Since).Round(time.Minute)/time.Minute))))
	default:
		first := MessagePrefix + m.Target + " down"
		if len(v.AfterUp) > 0 {
			first += ", " + strings.Join(v.AfterUp, ", ") + " up"
		}
		lines = append(lines, first)
	}

	if m.Kind != KindLateReport {
		if !v.Since.IsZero() {
			lines = append(lines, fmt.Sprintf("Since %s (%s)", clock(v.Since), minutes(int(now.Sub(v.Since)/time.Minute))))
		}
		var reach []string
		for t, st := range own.Targets {
			if t != m.Target && st.State == StateUp {
				reach = append(reach, t)
			}
		}
		sort.Strings(reach)
		if own.Controls {
			reach = append(reach, "controls")
		}
		seen := "Seen from " + own.Observer
		if len(reach) > 0 {
			seen += ", which still reaches: " + strings.Join(reach, ", ")
		}
		lines = append(lines, seen)
	}
	if covering {
		lines = append(lines, coverLine)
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
