// Package peer holds the probes and resolvers of the peer mesh.
package peer

import (
	"context"
	"errors"
	"fmt"
	"net"
	"sync"
	"time"
)

const (
	// attemptBudget caps how long one DNS exchange waits, so Go's resolver
	// retry reaches the next server well inside ProbeTimeout.
	attemptBudget = 1500 * time.Millisecond
	// failMemory is how long a server that stayed silent is tried last.
	failMemory = 30 * time.Second
)

// dnsServers tracks which configured servers recently went silent.
type dnsServers struct {
	addrs []string
	mu    sync.Mutex
	fail  map[string]time.Time
	now   func() time.Time
}

// order lists healthy servers first, then recently failed ones, each group in
// configured order.
func (d *dnsServers) order() []string {
	d.mu.Lock()
	defer d.mu.Unlock()
	var good, bad []string
	for _, s := range d.addrs {
		if t, ok := d.fail[s]; ok && d.now().Sub(t) < failMemory {
			bad = append(bad, s)
		} else {
			good = append(good, s)
		}
	}
	return append(good, bad...)
}

func (d *dnsServers) mark(s string, failed bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if failed {
		d.fail[s] = d.now()
	} else {
		delete(d.fail, s)
	}
}

// NewResolver returns a resolver that asks the given ip:port DNS servers
// instead of the system ones. A server that stays silent for one attempt is
// tried last for a while, so a black-holed first server costs one attempt
// budget, not the whole probe timeout. It returns nil when servers is empty,
// which callers treat as the system resolver.
func NewResolver(servers []string) *net.Resolver {
	if len(servers) == 0 {
		return nil
	}
	st := &dnsServers{addrs: append([]string(nil), servers...), fail: map[string]time.Time{}, now: time.Now}
	d := &net.Dialer{Timeout: ProbeTimeout}
	dial := func(ctx context.Context, network, addr string) (net.Conn, error) {
		c, err := d.DialContext(ctx, network, addr)
		if err != nil {
			return nil, err
		}
		return &budgetConn{Conn: c, st: st, server: addr}, nil
	}
	return &net.Resolver{
		PreferGo: true,
		Dial: func(ctx context.Context, network, _ string) (net.Conn, error) {
			return dialFirst(ctx, network, st.order(), dial)
		},
	}
}

// budgetConn caps every deadline at attemptBudget from now and reports whether
// the server answered.
type budgetConn struct {
	net.Conn
	st     *dnsServers
	server string
}

func (b *budgetConn) capped(t time.Time) time.Time {
	limit := time.Now().Add(attemptBudget)
	if t.IsZero() || t.After(limit) {
		return limit
	}
	return t
}

func (b *budgetConn) SetDeadline(t time.Time) error     { return b.Conn.SetDeadline(b.capped(t)) }
func (b *budgetConn) SetReadDeadline(t time.Time) error { return b.Conn.SetReadDeadline(b.capped(t)) }
func (b *budgetConn) SetWriteDeadline(t time.Time) error {
	return b.Conn.SetWriteDeadline(b.capped(t))
}

func (b *budgetConn) Read(p []byte) (int, error) {
	n, err := b.Conn.Read(p)
	if err != nil {
		var ne net.Error
		if errors.As(err, &ne) && ne.Timeout() {
			b.st.mark(b.server, true)
		}
	} else {
		b.st.mark(b.server, false)
	}
	return n, err
}

// dialFirst dials each server in order and returns the first connection made.
func dialFirst(ctx context.Context, network string, servers []string,
	dial func(ctx context.Context, network, addr string) (net.Conn, error)) (net.Conn, error) {
	var errs []error
	for _, s := range servers {
		c, err := dial(ctx, network, s)
		if err == nil {
			return c, nil
		}
		errs = append(errs, fmt.Errorf("%s: %w", s, err))
		if ctx.Err() != nil {
			break
		}
	}
	if len(errs) == 0 {
		return nil, errors.New("no DNS servers configured")
	}
	return nil, errors.Join(errs...)
}
