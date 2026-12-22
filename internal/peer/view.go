package peer

import (
	"encoding/json"
	"fmt"
	"time"
)

// ViewVersion is the highest view format version this build understands.
const ViewVersion = 1

// MaxViewBytes bounds the size of a view body.
const MaxViewBytes = 64 << 10

// View is what one observer tells its peers about the targets it sees.
type View struct {
	V        int                     `json:"v"`
	Observer string                  `json:"observer"`
	At       time.Time               `json:"at"`
	Controls bool                    `json:"controls"` // false = this observer abstains
	Targets  map[string]TargetStatus `json:"targets"`
	Sent     []SentRecord            `json:"sent,omitempty"` // last 20, newest last
}

// Severity is the urgency of a sent alert.
type Severity string

const (
	SeverityPage   Severity = "page"
	SeverityNotice Severity = "notice"
)

// SentRecord is one alert an observer sent.
type SentRecord struct {
	Event    string    `json:"event"`
	Target   string    `json:"target"`
	Severity Severity  `json:"severity"`
	Kind     string    `json:"kind"` // "problem" or "recovery"
	At       time.Time `json:"at"`
	// DryRun marks a record kept in the local ledger only; Alerter.Records
	// never publishes it.
	DryRun bool `json:"dry_run,omitempty"`
}

// DecodeView parses a view body. It rejects bodies over MaxViewBytes, versions
// newer than ViewVersion and views without an observer name.
func DecodeView(body []byte) (View, error) {
	var v View
	if len(body) > MaxViewBytes {
		return v, fmt.Errorf("view body too large: %d bytes", len(body))
	}
	if err := json.Unmarshal(body, &v); err != nil {
		return View{}, fmt.Errorf("decode view: %w", err)
	}
	if v.V < 1 || v.V > ViewVersion {
		return View{}, fmt.Errorf("unsupported view version %d", v.V)
	}
	if v.Observer == "" {
		return View{}, fmt.Errorf("view has no observer")
	}
	return v, nil
}
