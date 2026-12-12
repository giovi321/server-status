package smarttest

import (
	"bytes"
	"encoding/json"
	"sync"
	"time"

	"github.com/giovi321/server-status/internal/panopticon"
)

// ---- maintenance topic ----

// MaintenanceState follows the node's retained maintenance request. It is
// fed by the maintenance topic; without Panopticon nothing feeds it and On is
// always false.
type MaintenanceState struct {
	// Now gives the time; time.Now when nil.
	Now func() time.Time

	mu    sync.Mutex
	on    bool
	until time.Time
	seen  chan struct{}
	done  bool
}

// Seen returns a channel that is closed once the first message of the
// maintenance topic has arrived, whatever it says.
func (m *MaintenanceState) Seen() <-chan struct{} {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.seen == nil {
		m.seen = make(chan struct{})
	}
	return m.seen
}

// Set reads the payload of the maintenance topic. An empty payload (the
// request was cleared) and one that cannot be read both mean off; a payload
// of a newer contract is ignored.
func (m *MaintenanceState) Set(payload []byte) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.seen == nil {
		m.seen = make(chan struct{})
	}
	if !m.done {
		m.done = true
		close(m.seen)
	}
	if len(bytes.TrimSpace(payload)) == 0 {
		m.on = false
		return
	}
	var req panopticon.Maintenance
	if err := json.Unmarshal(payload, &req); err != nil {
		m.on = false
		return
	}
	if req.V > panopticon.V {
		return
	}
	m.on, m.until = req.On, time.Time{}
	if req.Until != "" {
		if t, err := time.Parse(time.RFC3339, req.Until); err == nil {
			m.until = t
		}
	}
}

// On reports whether maintenance is on now: requested, and not past its end.
func (m *MaintenanceState) On() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.on {
		return false
	}
	now := time.Now
	if m.Now != nil {
		now = m.Now
	}
	return m.until.IsZero() || now().Before(m.until)
}
