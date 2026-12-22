package peer

import (
	"sort"
	"time"
)

// VerdictKind is the agreed state of one target across all observers.
type VerdictKind string

const (
	VerdictUp         VerdictKind = "up"
	VerdictDown       VerdictKind = "down"        // all counting observers (2 or more) see it down
	VerdictDownSingle VerdictKind = "down_single" // the only counting observer sees it down
	VerdictPath       VerdictKind = "path"        // some down, some up
	VerdictCutOff     VerdictKind = "cut_off"     // every fresh observer abstains
	VerdictUnknown    VerdictKind = "unknown"     // no counting observer has a judgement (dependency gated, no data)
)

// Verdict is the outcome of Decide for one target.
type Verdict struct {
	Target      string
	Kind        VerdictKind
	Since       time.Time // earliest Since among counting "down" statuses; zero if no down status carries one
	Down, Up    []string  // counting observers, sorted
	Abstain     []string  // fresh views with Controls false
	Unreachable []string  // no view or a stale one
	// AfterUp lists the target's after-targets when all are up. Decide never
	// fills it; the alerter sets it before formatting a down message.
	AfterUp []string
	// UpAt is when the target came back up. Decide never fills it; the
	// alerter sets it before formatting a recovery message.
	UpAt time.Time
}

// Received is a view as this observer holds it. At is the receiver's clock at
// receipt (for the observer's own view: now).
type Received struct {
	View View
	At   time.Time
}

// Decide computes the verdict for target from every observer's view. observers
// includes this observer and views holds this observer's own view too, so
// every observer derives the same verdict from the same views. A view received
// before stale counts as unreachable. An observer never counts for itself as a
// target. A counting observer is fresh, has Controls true and holds an up or
// down status for the target; a fresh observer with Controls true but no
// judgement for the target is in none of the lists. Freshness uses Received.At
// (the receiver's clock), never View.At. now is unused, kept for signature
// stability.
func Decide(target string, observers []string, views map[string]Received, now, stale time.Time) Verdict {
	v := Verdict{Target: target}
	fresh := 0
	for _, o := range observers {
		if o == target {
			continue
		}
		r, ok := views[o]
		if !ok || r.At.Before(stale) {
			v.Unreachable = append(v.Unreachable, o)
			continue
		}
		fresh++
		if !r.View.Controls {
			v.Abstain = append(v.Abstain, o)
			continue
		}
		st, ok := r.View.Targets[target]
		if !ok {
			continue
		}
		switch st.State {
		case StateUp:
			v.Up = append(v.Up, o)
		case StateDown:
			v.Down = append(v.Down, o)
			if !st.Since.IsZero() && (v.Since.IsZero() || st.Since.Before(v.Since)) {
				v.Since = st.Since
			}
		}
	}
	sort.Strings(v.Down)
	sort.Strings(v.Up)
	sort.Strings(v.Abstain)
	sort.Strings(v.Unreachable)

	counting := len(v.Down) + len(v.Up)
	switch {
	case counting == 0 && fresh > 0 && len(v.Abstain) == fresh:
		v.Kind = VerdictCutOff
	case counting == 0:
		v.Kind = VerdictUnknown
	case len(v.Up) == 0 && len(v.Down) >= 2:
		v.Kind = VerdictDown
	case len(v.Up) == 0:
		v.Kind = VerdictDownSingle
	case len(v.Down) > 0:
		v.Kind = VerdictPath
	default:
		v.Kind = VerdictUp
	}
	if v.Kind == VerdictUp {
		v.Since = time.Time{}
	}
	return v
}
