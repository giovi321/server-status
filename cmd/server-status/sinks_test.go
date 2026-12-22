package main

import (
	"context"
	"errors"
	"net"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/model"
	"github.com/giovi321/server-status/internal/sink"
)

// unreachableMQTT returns an MQTT sink for a closed port on 127.0.0.1.
// freeAddr returns a local address nothing listens on.
func freeAddr(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	a := ln.Addr().String()
	ln.Close()
	return a
}

func unreachableMQTT(t *testing.T) *sink.MQTT {
	t.Helper()
	_, port, err := net.SplitHostPort(freeAddr(t))
	if err != nil {
		t.Fatal(err)
	}
	p, _ := strconv.Atoi(port)
	return sink.NewMQTT(config.SinkConfig{Type: "mqtt", Host: "127.0.0.1", Port: p, BaseTopic: "server-status"},
		model.Device{Node: "host1"}, nil)
}

func TestPeersRunWithoutSinks(t *testing.T) {
	// The order of main: peers start, then the only sink, an MQTT broker
	// that cannot be reached, fails to connect. The agent keeps running and
	// the peer watch ticks.
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	cfg := config.Config{StateDir: t.TempDir()}
	cfg.Peers = config.PeersConfig{Enabled: true, Name: "observer-a", Interval: 60 * time.Second}
	eng, err := startPeers(ctx, cfg, "host1")
	if err != nil || eng == nil {
		t.Fatalf("startPeers: %v, %v", eng, err)
	}
	set := &sinkSet{}
	if err := connectSinks(ctx, set, []sink.Sink{unreachableMQTT(t)}, true, true, nil); err != nil {
		t.Fatalf("connectSinks with the peer watch on: %v", err)
	}
	if n := len(set.list()); n != 0 {
		t.Fatalf("%d sinks connected", n)
	}
	deadline := time.Now().Add(5 * time.Second)
	for len(eng.Metrics()) == 0 {
		if time.Now().After(deadline) {
			t.Fatal("engine never ticked")
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func TestConnectSinksNoneWithoutPeers(t *testing.T) {
	err := connectSinks(context.Background(), &sinkSet{}, []sink.Sink{unreachableMQTT(t)}, false, false, nil)
	if !errors.Is(err, errNoSinkConnected) {
		t.Fatalf("error: %v", err)
	}
}

// flakySink fails its first fails connects.
type flakySink struct {
	fails    int32
	connects atomic.Int32
}

func (f *flakySink) Connect() error {
	if f.connects.Add(1) <= f.fails {
		return errors.New("connection refused")
	}
	return nil
}
func (f *flakySink) Publish(model.Snapshot) error { return nil }
func (f *flakySink) Close() error                 { return nil }

func TestConnectSinksRetryJoins(t *testing.T) {
	old := sinkRetry
	sinkRetry = 20 * time.Millisecond
	defer func() { sinkRetry = old }()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	ok := &flakySink{}
	late := &flakySink{fails: 3}
	var joined atomic.Int32
	set := &sinkSet{}
	if err := connectSinks(ctx, set, []sink.Sink{ok, late}, true, false, func() { joined.Add(1) }); err != nil {
		t.Fatalf("connectSinks: %v", err)
	}
	if got := set.list(); len(got) != 1 || got[0] != ok {
		t.Fatalf("first connect: %v", got)
	}
	deadline := time.Now().Add(5 * time.Second)
	for len(set.list()) < 2 || joined.Load() == 0 {
		if time.Now().After(deadline) {
			t.Fatalf("late sink never joined after %d connects", late.connects.Load())
		}
		time.Sleep(10 * time.Millisecond)
	}
	if late.connects.Load() != 4 || joined.Load() != 1 {
		t.Fatalf("connects %d, joined %d", late.connects.Load(), joined.Load())
	}
	time.Sleep(100 * time.Millisecond) // the retry has stopped
	if late.connects.Load() != 4 || len(set.list()) != 2 {
		t.Fatalf("after join: connects %d, sinks %d", late.connects.Load(), len(set.list()))
	}
}

func TestConnectSinksNoRetry(t *testing.T) {
	old := sinkRetry
	sinkRetry = 10 * time.Millisecond
	defer func() { sinkRetry = old }()
	late := &flakySink{fails: 1}
	if err := connectSinks(context.Background(), &sinkSet{}, []sink.Sink{&flakySink{}, late}, false, false, nil); err != nil {
		t.Fatal(err)
	}
	time.Sleep(60 * time.Millisecond)
	if n := late.connects.Load(); n != 1 {
		t.Fatalf("connects without retry: %d", n)
	}
}
