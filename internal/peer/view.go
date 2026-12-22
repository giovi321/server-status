package peer

import "time"

// View is this observer's latest state: its targets, its controls and the
// messages it handled. It stays on this host; "peers status" prints it.
type View struct {
	Observer string                  `json:"observer"`
	Role     string                  `json:"role,omitempty"`
	At       time.Time               `json:"at"`
	Controls bool                    `json:"controls"`             // false = this observer abstains
	Primary  *bool                   `json:"primary_up,omitempty"` // backup only: whether a primary probe answered
	Targets  map[string]TargetStatus `json:"targets"`
	Sent     []SentRecord            `json:"sent,omitempty"` // last MaxRecords, newest last
}

// Severity is the urgency of an alert.
type Severity string

const (
	SeverityPage   Severity = "page"
	SeverityNotice Severity = "notice"
)

// SentRecord is one message this observer handled.
type SentRecord struct {
	Event    string    `json:"event"`
	Target   string    `json:"target"`
	Severity Severity  `json:"severity"`
	Kind     string    `json:"kind"` // "problem", "recovery" or "late_report"
	At       time.Time `json:"at"`
	// DryRun marks a message only logged because of dry_run.
	DryRun bool `json:"dry_run,omitempty"`
	// Deferred marks a message a backup only logged because its primary answered.
	Deferred bool `json:"deferred,omitempty"`
}
