package peer

import "time"

// VerdictKind is this observer's judgement of one target.
type VerdictKind string

const (
	VerdictUp      VerdictKind = "up"
	VerdictDown    VerdictKind = "down"
	VerdictCutOff  VerdictKind = "cut_off" // this observer's controls fail: it abstains
	VerdictUnknown VerdictKind = "unknown" // no judgement yet, or gated by a target it depends on
)

// Verdict is the outcome of Judge for one target.
type Verdict struct {
	Target string
	Kind   VerdictKind
	Since  time.Time // down: first failure of the streak; up: when it came up; zero otherwise
	// AfterUp lists the target's after-targets when all are up. Judge never
	// fills it; the alerter sets it before formatting a down message.
	AfterUp []string
	// UpAt is when the target came back up. Judge never fills it; the
	// alerter sets it before formatting a recovery message.
	UpAt time.Time
}

// Judge returns this observer's verdict on target from its own tracked status.
// Observers do not exchange views: an observer whose controls fail abstains,
// and its results do not count.
func Judge(target string, st TargetStatus, controls bool) Verdict {
	v := Verdict{Target: target}
	switch {
	case !controls:
		v.Kind = VerdictCutOff
	case st.State == StateUp:
		v.Kind, v.Since = VerdictUp, st.Since
	case st.State == StateDown:
		v.Kind, v.Since = VerdictDown, st.Since
	default:
		v.Kind = VerdictUnknown
	}
	return v
}
