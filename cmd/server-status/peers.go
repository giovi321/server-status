package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/peer"
)

const peersUsage = "usage: peers status|test-message"

// peerLogf logs with the "peers: " prefix.
func peerLogf(format string, args ...any) {
	log.Printf("peers: "+format, args...)
}

// peerBindRetry is how often a failed listener bind is tried again.
var peerBindRetry = 30 * time.Second

// startPeers returns nil, nil when peers is not enabled. It starts the listener
// when peers.listen is set and runs the engine in a goroutine until ctx ends.
// The engine never runs without its listener: when the bind fails (the
// address is not up yet, or the port is still held), the failure is logged and
// the bind is retried in the background every peerBindRetry; the engine starts
// once it succeeds. The returned engine's collector reports nothing until then.
// A config error is returned, and main runs without peers. The engine's zero
// Deps fields are the production defaults: system time, probes with the
// configured resolvers and wg show, a 10s proxy-less swap client keyed by the
// mesh secrets, and Telegram.
func startPeers(ctx context.Context, cfg config.Config, node string) (*peer.Engine, error) {
	if !cfg.Peers.Enabled {
		return nil, nil
	}
	eng, err := peer.New(cfg.Peers, node, cfg.StateDir, peer.Deps{Now: time.Now, Logf: peerLogf})
	if err != nil {
		return nil, err
	}
	if cfg.Peers.Listen == "" {
		go eng.Run(ctx)
		return eng, nil
	}
	keys := peer.Keys{Current: []byte(cfg.Peers.Secret)}
	if cfg.Peers.PreviousSecret != "" {
		keys.Previous = []byte(cfg.Peers.PreviousSecret)
	}
	var allowed []string
	for _, o := range cfg.Peers.Observers {
		allowed = append(allowed, o.Name)
	}
	l := &peer.Listener{
		Addr: cfg.Peers.Listen, Keys: keys, Self: eng.Name(), Allowed: allowed,
		Accept: eng.Accept, Now: time.Now, Logf: peerLogf,
	}
	err = l.Start(ctx)
	if err == nil {
		go eng.Run(ctx)
		return eng, nil
	}
	every := peerBindRetry
	peerLogf("listener %s: %v; retrying every %s, the engine waits for it", cfg.Peers.Listen, err, every)
	go func() {
		t := time.NewTicker(every)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-t.C:
			}
			if err := l.Start(ctx); err != nil {
				peerLogf("listener %s: %v; retrying in %s", cfg.Peers.Listen, err, every)
				continue
			}
			peerLogf("listener %s: up, starting the engine", cfg.Peers.Listen)
			eng.Run(ctx)
			return
		}
	}()
	return eng, nil
}

// runPeersCLI handles "peers status" (one Tick without sending, prints the
// own view as indented JSON; it never swaps with a peer) and "peers test-message" (sends a test message
// through Telegram, ignoring dry_run).
func runPeersCLI(cfg config.Config, node string, args []string) error {
	if len(args) != 1 {
		return errors.New(peersUsage)
	}
	name := cfg.Peers.Name
	if name == "" {
		name = node
	}
	switch args[0] {
	case "status":
		if !cfg.Peers.Enabled {
			return errors.New("peers not enabled")
		}
		dir, err := os.MkdirTemp("", "server-status-peers-")
		if err != nil {
			return err
		}
		defer os.RemoveAll(dir)
		pc := cfg.Peers
		pc.DryRun = true
		eng, err := peer.New(pc, node, dir, peer.Deps{
			Now:  time.Now,
			Logf: func(string, ...any) {},
			Swap: func(context.Context, string, peer.View) (peer.View, error) {
				return peer.View{}, errors.New("not swapped by peers status")
			},
		})
		if err != nil {
			return err
		}
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		eng.Tick(ctx)
		out, err := json.MarshalIndent(eng.View(), "", "  ")
		if err != nil {
			return err
		}
		fmt.Fprintln(os.Stderr, "peers: peer reachability is not checked by this command; nothing was sent to peers")
		fmt.Println(string(out))
		return nil
	case "test-message":
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		tg := peer.NewTelegram(cfg.Peers.Telegram, peer.NewResolver(cfg.Peers.Resolvers))
		if err := tg.Send(ctx, "Off-site watch: test from "+name); err != nil {
			return err
		}
		fmt.Println("sent")
		return nil
	}
	return errors.New(peersUsage)
}
