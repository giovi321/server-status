// Package peer holds the probes and resolvers of the peer mesh.
package peer

import (
	"context"
	"errors"
	"fmt"
	"net"
)

// NewResolver returns a resolver that asks the given ip:port DNS servers, in
// order, instead of the system ones. It returns nil when servers is empty, which
// callers treat as the system resolver.
func NewResolver(servers []string) *net.Resolver {
	if len(servers) == 0 {
		return nil
	}
	servers = append([]string(nil), servers...)
	d := &net.Dialer{Timeout: ProbeTimeout}
	return &net.Resolver{
		PreferGo: true,
		Dial: func(ctx context.Context, network, _ string) (net.Conn, error) {
			return dialFirst(ctx, network, servers, d.DialContext)
		},
	}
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
