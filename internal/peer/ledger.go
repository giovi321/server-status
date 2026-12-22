package peer

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"time"
)

// MaxRecords is how many sent records the ledger keeps and a view carries.
const MaxRecords = 20

// Where a message of an episode was sent.
const (
	sentHere      = "here"
	sentElsewhere = "elsewhere"
)

// episode is the alerting state of one target between leaving up and coming
// back. Fields are exported for the JSON ledger only.
type episode struct {
	Start      time.Time            `json:"start"`
	Event      string               `json:"event,omitempty"`      // id of the first problem message sent by anyone
	FirstSent  time.Time            `json:"first_sent,omitempty"` // earliest problem message of the episode, here or elsewhere
	Kind       VerdictKind          `json:"kind"`
	KindSeen   time.Time            `json:"kind_seen"`            // when this observer's Step first saw Kind
	Recovering bool                 `json:"recovering,omitempty"` // verdict is back up, recovery pending
	UpAt       time.Time            `json:"up_at,omitempty"`      // when the target came back up, set when Recovering starts
	Due        map[string]time.Time `json:"due,omitempty"`        // message key -> step it first became due here
	Sent       map[string]string    `json:"sent,omitempty"`       // message key -> sentHere or sentElsewhere
	// DownSeen lists every observer counted down at any step of the episode,
	// sorted; an up verdict closes the episode only once all of them count up.
	DownSeen []string `json:"down_seen,omitempty"`
	// MissingSince is the first up step at which a DownSeen observer did not
	// count up; zero while none is missing.
	MissingSince time.Time `json:"missing_since,omitempty"`
}

// lateReport is this observer's own abstention, open or waiting to be reported.
type lateReport struct {
	Start time.Time `json:"start"`
	End   time.Time `json:"end,omitempty"` // zero while controls still fail
}

// Ledger is the alerter's state on disk, so a restart neither resends nor
// forgets an open episode. It is not safe for concurrent use.
type Ledger struct {
	Path     string               `json:"-"`
	Episodes map[string]*episode  `json:"episodes,omitempty"`
	Records  []SentRecord         `json:"records,omitempty"` // last MaxRecords, newest last
	Closed   map[string]time.Time `json:"closed,omitempty"`  // per target, when its last episode closed
	Late     *lateReport          `json:"late,omitempty"`
}

// OpenLedger loads the ledger at path. A missing file gives an empty ledger; a
// file that does not parse is renamed to path + ".corrupt" and an empty ledger
// is returned.
func OpenLedger(path string) (*Ledger, error) {
	l := &Ledger{Path: path, Episodes: map[string]*episode{}}
	b, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return l, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read ledger: %w", err)
	}
	if err := json.Unmarshal(b, l); err != nil {
		if rerr := os.Rename(path, path+".corrupt"); rerr != nil {
			return nil, fmt.Errorf("set aside corrupt ledger: %w", rerr)
		}
		return &Ledger{Path: path, Episodes: map[string]*episode{}}, nil
	}
	if l.Episodes == nil {
		l.Episodes = map[string]*episode{}
	}
	for _, ep := range l.Episodes {
		ep.init()
	}
	return l, nil
}

// Save writes the ledger to a temporary file in the same directory, mode 0600,
// and renames it over Path.
func (l *Ledger) Save() error {
	b, err := json.Marshal(l)
	if err != nil {
		return fmt.Errorf("encode ledger: %w", err)
	}
	dir := filepath.Dir(l.Path)
	f, err := os.CreateTemp(dir, filepath.Base(l.Path)+".tmp*")
	if err != nil {
		return fmt.Errorf("save ledger: %w", err)
	}
	tmp := f.Name()
	fail := func(err error) error {
		f.Close()
		os.Remove(tmp)
		return fmt.Errorf("save ledger: %w", err)
	}
	if err := f.Chmod(0o600); err != nil {
		return fail(err)
	}
	if _, err := f.Write(b); err != nil {
		return fail(err)
	}
	if err := f.Sync(); err != nil {
		return fail(err)
	}
	if err := f.Close(); err != nil {
		os.Remove(tmp)
		return fmt.Errorf("save ledger: %w", err)
	}
	if err := os.Rename(tmp, l.Path); err != nil {
		os.Remove(tmp)
		return fmt.Errorf("save ledger: %w", err)
	}
	return nil
}

func (l *Ledger) addRecord(r SentRecord) {
	l.Records = append(l.Records, r)
	if n := len(l.Records); n > MaxRecords {
		l.Records = append([]SentRecord(nil), l.Records[n-MaxRecords:]...)
	}
}

func (ep *episode) init() {
	if ep.Due == nil {
		ep.Due = map[string]time.Time{}
	}
	if ep.Sent == nil {
		ep.Sent = map[string]string{}
	}
}
