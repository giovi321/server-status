package main

import (
	"context"
	"errors"
	"log"
	"sync"
	"time"

	"github.com/giovi321/server-status/internal/sink"
)

// sinkRetry is how often a sink that failed its first connect is tried again.
var sinkRetry = 60 * time.Second

// sinkSet holds the connected sinks. A sink that failed its first connect
// joins it later from a background retry, so readers take a snapshot with
// list or mqtt on every use.
type sinkSet struct {
	mu  sync.Mutex
	all []sink.Sink
}

func (s *sinkSet) add(sk sink.Sink) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.all = append(s.all, sk)
}

// list returns the connected sinks.
func (s *sinkSet) list() []sink.Sink {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]sink.Sink(nil), s.all...)
}

// mqtt returns the connected MQTT sinks.
func (s *sinkSet) mqtt() []*sink.MQTT {
	var out []*sink.MQTT
	for _, sk := range s.list() {
		if mq, ok := sk.(*sink.MQTT); ok {
			out = append(out, mq)
		}
	}
	return out
}

// errNoSinkConnected is returned by connectSinks when no sink connected and
// nothing else (the peer watch) keeps the agent useful.
var errNoSinkConnected = errors.New("all sinks failed to connect")

// connectSinks connects every sink. Those that connect join set. With retry,
// each sink that failed is tried again in the background every sinkRetry until it connects (it then joins the set and joined runs) or ctx
// ends. With no sink connected it returns errNoSinkConnected, unless
// keepRunning (the peer watch runs and needs no sink), in which case it logs
// and carries on. The set is shared, so callers built before the connect see
// the sinks that join later.
func connectSinks(ctx context.Context, set *sinkSet, sinks []sink.Sink, retry, keepRunning bool, joined func()) error {
	var failed []sink.Sink
	for _, sk := range sinks {
		if err := sk.Connect(); err != nil {
			log.Printf("sink %T connect failed: %v", sk, err)
			_ = sk.Close()
			failed = append(failed, sk)
			continue
		}
		set.add(sk)
	}
	if len(set.list()) == 0 {
		if !keepRunning {
			return errNoSinkConnected
		}
		log.Print("all sinks failed to connect; the peer watch runs without them")
	}
	if !retry {
		return nil
	}
	every := sinkRetry
	for _, sk := range failed {
		go retrySink(ctx, sk, set, every, joined)
	}
	return nil
}

// retrySink tries sk again every every until it connects or ctx ends.
func retrySink(ctx context.Context, sk sink.Sink, set *sinkSet, every time.Duration, joined func()) {
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		if err := sk.Connect(); err != nil {
			log.Printf("sink %T connect retry failed: %v", sk, err)
			_ = sk.Close()
			continue
		}
		if ctx.Err() != nil {
			_ = sk.Close()
			return
		}
		log.Printf("sink %T connected", sk)
		set.add(sk)
		if joined != nil {
			joined()
		}
		return
	}
}
