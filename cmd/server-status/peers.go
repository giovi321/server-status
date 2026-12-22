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

// startPeers returns nil, nil when peers is not enabled. Otherwise it runs the
// engine in a goroutine until ctx ends. A config error is returned, and main
// runs without peers. The engine's zero Deps fields are the production
// defaults: system time, probes with the configured resolvers and wg show,
// and Telegram.
func startPeers(ctx context.Context, cfg config.Config, node string) (*peer.Engine, error) {
	if !cfg.Peers.Enabled {
		return nil, nil
	}
	eng, err := peer.New(cfg.Peers, node, cfg.StateDir, peer.Deps{Now: time.Now, Logf: peerLogf})
	if err != nil {
		return nil, err
	}
	go eng.Run(ctx)
	return eng, nil
}

// runPeersCLI handles "peers status" (one Tick in dry run with a throwaway
// ledger, prints the own view as indented JSON; nothing is sent) and
// "peers test-message" (sends a test message through Telegram, ignoring
// dry_run).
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
		eng, err := peer.New(pc, node, dir, peer.Deps{Now: time.Now, Logf: func(string, ...any) {}})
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
		fmt.Fprintln(os.Stderr, "peers: one check in dry run; nothing was sent")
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
