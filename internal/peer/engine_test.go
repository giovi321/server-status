package peer

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/model"
)

var engT0 = time.Date(2026, 1, 10, 12, 0, 0, 0, time.UTC)

// fakeClock is a settable clock shared by engines, probes and listeners.
type fakeClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *fakeClock) now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *fakeClock) set(t time.Time) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = t
}

// fnProbe is a probe whose result comes from a function.
type fnProbe struct {
	name string
	fn   func(ctx context.Context, name string) error
}

func (p *fnProbe) Name() string                    { return p.name }
func (p *fnProbe) Check(ctx context.Context) error { return p.fn(ctx, p.name) }

// probeSet answers fake probes by probe name; a name not in fail is reached.
type probeSet struct {
	mu    sync.Mutex
	fail  map[string]bool
	block chan struct{} // when set, every probe waits on it (or ctx)
	enter chan struct{} // signalled once per blocked probe
}

func newProbeSet() *probeSet { return &probeSet{fail: map[string]bool{}} }

func (s *probeSet) setFail(name string, f bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.fail[name] = f
}

func (s *probeSet) check(ctx context.Context, name string) error {
	s.mu.Lock()
	block, enter, fail := s.block, s.enter, s.fail[name]
	s.mu.Unlock()
	if block != nil {
		if enter != nil {
			select {
			case enter <- struct{}{}:
			default:
			}
		}
		select {
		case <-block:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	if fail {
		return errors.New("connection refused")
	}
	return nil
}

func (s *probeSet) factory(p config.PeerProbe) (Probe, error) {
	return &fnProbe{name: p.Name, fn: s.check}, nil
}

func tcpCfg(name, addr string) config.PeerProbe {
	return config.PeerProbe{Name: name, Type: "tcp", Address: addr}
}

// engCfg is an observer config with home, tunnel (after home) and panopticon
// (after home and tunnel) as targets.
func engCfg(name string, observers ...config.PeerObserver) config.PeersConfig {
	return config.PeersConfig{
		Enabled:          true,
		Observer:         true,
		Name:             name,
		Interval:         time.Minute,
		Rank:             []string{"observer-a", "observer-b"},
		Secret:           strings.Repeat("s", 32),
		PanopticonTarget: "panopticon",
		Controls:         []config.PeerProbe{tcpCfg("ctl", "192.0.2.1:443")},
		Observers:        observers,
		Targets: []config.PeerTarget{
			{Name: "home", Alert: "always", Probes: []config.PeerProbe{tcpCfg("home", "198.51.100.1:443")}},
			{Name: "tunnel", Alert: "fallback", After: []string{"home"}, Probes: []config.PeerProbe{tcpCfg("tunnel", "198.51.100.1:51820")}},
			{Name: "panopticon", Alert: "always", After: []string{"home", "tunnel"}, Probes: []config.PeerProbe{tcpCfg("panopticon", "198.51.100.2:443")}},
		},
	}
}

func findMetric(ms []model.Metric, key, inst string) (model.Metric, bool) {
	for _, m := range ms {
		if m.Key == key && m.Instance == inst {
			return m, true
		}
	}
	return model.Metric{}, false
}

// remoteDown is observer-b's view seeing home down since engT0.
func remoteDown(at time.Time) View {
	return View{V: 1, Observer: "observer-b", At: at, Controls: true,
		Targets: map[string]TargetStatus{"home": {State: StateDown, Since: engT0}}}
}

func TestEngineMetricsShape(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ps.setFail("tunnel", true) // first failure: tunnel stays unknown, panopticon is gated
	e, err := New(engCfg("observer-a", config.PeerObserver{Name: "observer-b"}), "node1", t.TempDir(),
		Deps{Now: clock.now, Probe: ps.factory, Send: func(context.Context, string) error { return nil }, Logf: t.Logf})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	e.Tick(context.Background())
	ms := e.Metrics()
	m, ok := findMetric(ms, "home", "reachable")
	if !ok || m.Component != "peer" || m.ComponentName != "Peer watch" || m.Value != true || m.Kind != model.KindBinarySensor {
		t.Fatalf("home reachable: %+v (found %v)", m, ok)
	}
	if m, ok := findMetric(ms, "home", "since"); !ok || m.Value != engT0.Format(time.RFC3339) || m.Kind != model.KindText {
		t.Fatalf("home since: %+v", m)
	}
	if m, ok := findMetric(ms, "home", "verdict"); !ok || m.Value != string(VerdictUp) || m.Kind != model.KindText {
		t.Fatalf("home verdict: %+v", m)
	}
	if m, ok := findMetric(ms, "controls", ""); !ok || m.Value != true || m.Kind != model.KindBinarySensor || m.Component != "peer" {
		t.Fatalf("controls: %+v", m)
	}
	for _, k := range []string{"tunnel", "panopticon", "observer-b"} {
		if m, ok := findMetric(ms, k, "reachable"); ok {
			t.Fatalf("%s reachable present while unknown: %+v", k, m)
		}
		if m, ok := findMetric(ms, k, "since"); !ok || m.Value != "" {
			t.Fatalf("%s since: %+v", k, m)
		}
	}
	got, err := e.Collector().Collect(context.Background())
	if err != nil || len(got) != len(ms) {
		t.Fatalf("Collect: %d metrics, %v", len(got), err)
	}
	if c := e.Collector(); c.Name() != "peer" || !c.Available() {
		t.Fatalf("collector name %q available %v", c.Name(), c.Available())
	}
}

// pageTicks drives an engine whose home probe fails while observer-b's
// view also says home down, for ticks at minutes from..to-1.
func pageTicks(e *Engine, clock *fakeClock, from, to int) {
	for m := from; m < to; m++ {
		now := engT0.Add(time.Duration(m) * time.Minute)
		clock.set(now)
		e.Accept(remoteDown(now), now)
		e.Tick(context.Background())
	}
}

func TestEngineDryRunLogsInsteadOfSending(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ps.setFail("home", true)
	cfg := engCfg("observer-a", config.PeerObserver{Name: "observer-b"})
	cfg.DryRun = true
	var mu sync.Mutex
	var lines []string
	sends := 0
	e, err := New(cfg, "node1", t.TempDir(), Deps{Now: clock.now, Probe: ps.factory,
		Send: func(context.Context, string) error { mu.Lock(); sends++; mu.Unlock(); return nil },
		Logf: func(f string, a ...any) { mu.Lock(); lines = append(lines, fmt.Sprintf(f, a...)); mu.Unlock() }})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	pageTicks(e, clock, 0, 6)
	mu.Lock()
	defer mu.Unlock()
	if sends != 0 {
		t.Fatalf("Send called %d times in dry run", sends)
	}
	dry := 0
	for _, l := range lines {
		if strings.HasPrefix(l, "dry run: Off-site watch:") {
			dry++
		}
	}
	if dry != 1 {
		t.Fatalf("dry run lines: %d, log %q", dry, lines)
	}
	// Recorded locally, so it never logs twice, but never published.
	if v := e.View(); len(v.Sent) != 0 {
		t.Fatalf("own view publishes a dry-run record: %+v", v.Sent)
	}
	l, err := OpenLedger(filepath.Join(e.stateDir, "peer-ledger.json"))
	if err != nil || len(l.Records) != 1 || !l.Records[0].DryRun {
		t.Fatalf("ledger after dry run: %+v, %v", l.Records, err)
	}
}

// guarded runs f and reports whether it returned within two seconds; a panic
// in f counts as returned.
func guarded(f func()) bool {
	done := make(chan struct{})
	go func() {
		defer close(done)
		defer func() { _ = recover() }()
		f()
	}()
	select {
	case <-done:
		return true
	case <-time.After(2 * time.Second):
		return false
	}
}

func TestEngineSurvivesPanicInLockedSection(t *testing.T) {
	ps := newProbeSet()
	var mu sync.Mutex
	panicked := false
	logf := func(f string, a ...any) {
		mu.Lock()
		first := !panicked && strings.HasPrefix(f, "peer: swap with")
		if first {
			panicked = true
		}
		mu.Unlock()
		if first {
			panic("log sink broke") // inside the locked swap section
		}
	}
	e, err := New(engCfg("observer-b", config.PeerObserver{Name: "observer-a", URL: "http://192.0.2.10:7700"}), "node1", t.TempDir(),
		Deps{Probe: ps.factory, Logf: logf, Send: func(context.Context, string) error { return nil },
			Swap: func(context.Context, string, View) (View, error) { return View{}, errors.New("swap: no route") }})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if !guarded(func() { e.Tick(context.Background()) }) {
		t.Fatal("first Tick hung")
	}
	if !panicked {
		t.Fatal("hook did not panic")
	}
	if !guarded(func() { e.Tick(context.Background()) }) {
		t.Fatal("Tick hangs after a panic")
	}
	if !guarded(func() { e.Accept(View{V: 1, Observer: "observer-a", At: time.Now()}, time.Now()) }) {
		t.Fatal("Accept hangs after a panic")
	}
	if !guarded(func() { _, _ = e.Collector().Collect(context.Background()) }) {
		t.Fatal("Collect hangs after a panic")
	}
	if !guarded(func() { _ = e.View() }) {
		t.Fatal("View hangs after a panic")
	}
}

func TestEngineSurvivesSendPanic(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ps.setFail("home", true)
	var mu sync.Mutex
	calls := 0
	e, err := New(engCfg("observer-a", config.PeerObserver{Name: "observer-b"}), "node1", t.TempDir(), Deps{Now: clock.now, Probe: ps.factory,
		Send: func(context.Context, string) error {
			mu.Lock()
			calls++
			n := calls
			mu.Unlock()
			if n == 1 {
				panic("sender broke")
			}
			return nil
		}, Logf: t.Logf})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	for m := 0; m < 5; m++ {
		now := engT0.Add(time.Duration(m) * time.Minute)
		clock.set(now)
		if !guarded(func() { e.Accept(remoteDown(now), now); e.Tick(context.Background()) }) {
			t.Fatalf("minute %d hung", m)
		}
	}
	mu.Lock()
	defer mu.Unlock()
	if calls != 2 {
		t.Fatalf("send calls %d, want the panicking one and one retry", calls)
	}
	if v := e.View(); len(v.Sent) != 1 {
		t.Fatalf("records after retry: %+v", v.Sent)
	}
}

func TestEngineRecoversProbeAndSwapPanics(t *testing.T) {
	res := RunProbes(context.Background(), []Probe{&fnProbe{name: "p", fn: func(context.Context, string) error { panic("probe broke") }}})
	if len(res) != 1 || res[0].OK || !strings.Contains(res[0].Err, "panic") {
		t.Fatalf("panicking probe: %+v", res)
	}
	ps := newProbeSet()
	var mu sync.Mutex
	var lines []string
	e, err := New(engCfg("observer-b", config.PeerObserver{Name: "observer-a", URL: "http://192.0.2.10:7700"}), "node1", t.TempDir(),
		Deps{Probe: ps.factory, Send: func(context.Context, string) error { return nil },
			Logf: func(f string, a ...any) { mu.Lock(); lines = append(lines, fmt.Sprintf(f, a...)); mu.Unlock() },
			Swap: func(context.Context, string, View) (View, error) { panic("swap broke") }})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	e.Tick(context.Background()) // must not panic
	mu.Lock()
	defer mu.Unlock()
	if len(lines) != 1 || !strings.Contains(lines[0], "panic") {
		t.Fatalf("log: %q", lines)
	}
}

// A valid reply counts as reached even when its view is not newer than the one
// held (peers on different intervals, a clock stepped back); only a newer view
// replaces the held one.
func TestSwapReplyNotNewerStillReached(t *testing.T) {
	for _, c := range []struct {
		name string
		at   time.Time
	}{{"unchanged", engT0}, {"older", engT0.Add(-time.Minute)}} {
		t.Run(c.name, func(t *testing.T) {
			clock := &fakeClock{t: engT0}
			ps := newProbeSet()
			first := View{V: 1, Observer: "observer-a", At: engT0, Controls: true,
				Targets: map[string]TargetStatus{"home": {State: StateDown, Since: engT0}}}
			later := View{V: 1, Observer: "observer-a", At: c.at, Controls: true,
				Targets: map[string]TargetStatus{"home": {State: StateUp, Since: engT0}}}
			calls := 0
			e, err := New(engCfg("observer-b", config.PeerObserver{Name: "observer-a", URL: "http://192.0.2.10:7700"}), "node1", t.TempDir(),
				Deps{Now: clock.now, Probe: ps.factory, Send: func(context.Context, string) error { return nil }, Logf: t.Logf,
					Swap: func(context.Context, string, View) (View, error) {
						calls++
						if calls == 1 {
							return first, nil
						}
						return later, nil
					}})
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			for m := 0; m <= 3; m++ {
				clock.set(engT0.Add(time.Duration(m) * time.Minute))
				e.Tick(context.Background())
				if m == 1 {
					if v, _ := findMetric(e.Metrics(), "home", "verdict"); v.Value != string(VerdictPath) {
						t.Fatalf("held view replaced by a reply that is not newer: verdict %+v", v)
					}
				}
			}
			if m, ok := findMetric(e.Metrics(), "observer-a", "reachable"); !ok || m.Value != true {
				t.Fatalf("observer-a after valid replies: %+v (found %v)", m, ok)
			}
		})
	}
}

func TestEngineViewIsACopy(t *testing.T) {
	ps := newProbeSet()
	e, err := New(engCfg("observer-a", config.PeerObserver{Name: "observer-b"}), "node1", t.TempDir(),
		Deps{Probe: ps.factory, Send: func(context.Context, string) error { return nil }, Logf: t.Logf})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	e.Tick(context.Background())
	v := e.View()
	if v.Observer != "observer-a" || !v.Controls || v.Targets["home"].State != StateUp {
		t.Fatalf("view: %+v", v)
	}
	v.Targets["home"] = TargetStatus{State: StateDown}
	if e.View().Targets["home"].State != StateUp {
		t.Fatal("View shares its Targets map with the engine")
	}
}

func TestEngineSendFailureRetriesNextTick(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ps.setFail("home", true)
	dir := t.TempDir()
	var mu sync.Mutex
	calls, ok := 0, 0
	e, err := New(engCfg("observer-a", config.PeerObserver{Name: "observer-b"}), "node1", dir, Deps{Now: clock.now, Probe: ps.factory,
		Send: func(context.Context, string) error {
			mu.Lock()
			defer mu.Unlock()
			calls++
			if calls == 1 {
				return errors.New("telegram: HTTP 502")
			}
			ok++
			return nil
		}, Logf: t.Logf})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	pageTicks(e, clock, 0, 3) // page due at minute 2, send fails
	mu.Lock()
	if calls != 1 || ok != 0 {
		t.Fatalf("after first page tick: calls %d ok %d", calls, ok)
	}
	mu.Unlock()
	l, err := OpenLedger(filepath.Join(dir, "peer-ledger.json"))
	if err != nil || len(l.Records) != 0 {
		t.Fatalf("ledger after failed send: %+v, %v", l.Records, err)
	}
	pageTicks(e, clock, 3, 6)
	mu.Lock()
	if calls != 2 || ok != 1 {
		t.Fatalf("after retry: calls %d ok %d", calls, ok)
	}
	mu.Unlock()
	l, err = OpenLedger(filepath.Join(dir, "peer-ledger.json"))
	if err != nil || len(l.Records) != 1 || l.Records[0].Target != "home" || l.Records[0].Severity != SeverityPage {
		t.Fatalf("ledger after retry: %+v, %v", l.Records, err)
	}
}

func TestTickBoundedWithBlackholedProbes(t *testing.T) {
	ps := newProbeSet()
	ps.block = make(chan struct{}) // never closed: probes block until ctx ends
	cfg := engCfg("observer-b", config.PeerObserver{Name: "observer-a", URL: "http://192.0.2.10:7700"})
	cfg.Controls = []config.PeerProbe{tcpCfg("ctl1", "192.0.2.1:443"), tcpCfg("ctl2", "192.0.2.2:443")}
	cfg.Targets[0].Probes = append(cfg.Targets[0].Probes, tcpCfg("home2", "198.51.100.3:443"))
	n := len(cfg.Controls)
	for _, tg := range cfg.Targets {
		n += len(tg.Probes)
	}
	if n != 6 {
		t.Fatalf("want six probes, have %d", n)
	}
	e, err := New(cfg, "node1", t.TempDir(), Deps{Probe: ps.factory,
		Swap: func(context.Context, string, View) (View, error) { return View{}, errors.New("swap: no route") },
		Send: func(context.Context, string) error { return nil }, Logf: t.Logf})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	start := time.Now()
	e.Tick(context.Background())
	if d := time.Since(start); d >= 7*time.Second {
		t.Fatalf("Tick took %v", d)
	}
	if m, ok := findMetric(e.Metrics(), "controls", ""); !ok || m.Value != false {
		t.Fatalf("controls after blackholed tick: %+v", m)
	}
}

func TestCollectDoesNotBlock(t *testing.T) {
	ps := newProbeSet()
	e, err := New(engCfg("observer-a", config.PeerObserver{Name: "observer-b"}), "node1", t.TempDir(),
		Deps{Probe: ps.factory, Send: func(context.Context, string) error { return nil }, Logf: t.Logf})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	e.Tick(context.Background())
	first := e.Metrics()
	if len(first) == 0 {
		t.Fatal("no metrics after first tick")
	}
	release := make(chan struct{})
	ps.mu.Lock()
	ps.block, ps.enter = release, make(chan struct{}, 1)
	enter := ps.enter
	ps.mu.Unlock()
	done := make(chan struct{})
	go func() { e.Tick(context.Background()); close(done) }()
	<-enter
	start := time.Now()
	got, err := e.Collector().Collect(context.Background())
	if d := time.Since(start); d > time.Second || err != nil {
		t.Fatalf("Collect took %v, err %v", d, err)
	}
	if len(got) != len(first) {
		t.Fatalf("Collect returned %d metrics, want the last %d", len(got), len(first))
	}
	close(release)
	<-done
}

func TestSkewedViewStillFresh(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	cfg := engCfg("observer-a", config.PeerObserver{Name: "observer-b"})
	cfg.Interval = 15 * time.Second // stale after 45s, less than the 90s skew
	e, err := New(cfg, "node1", t.TempDir(), Deps{Now: clock.now, Probe: ps.factory,
		Send: func(context.Context, string) error { return nil }, Logf: t.Logf})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	e.Accept(remoteDown(engT0.Add(-90*time.Second)), engT0)
	e.Tick(context.Background())
	if m, ok := findMetric(e.Metrics(), "home", "verdict"); !ok || m.Value != string(VerdictPath) {
		t.Fatalf("home verdict with a skewed but fresh view: %+v", m)
	}
}

func TestAcceptNotNewerStillReached(t *testing.T) {
	for _, c := range []struct {
		name string
		back time.Duration
	}{{"unchanged", 0}, {"older", time.Minute}} {
		t.Run(c.name, func(t *testing.T) {
			clock := &fakeClock{t: engT0}
			ps := newProbeSet()
			e, err := New(engCfg("observer-a", config.PeerObserver{Name: "observer-b"}), "node1", t.TempDir(),
				Deps{Now: clock.now, Probe: ps.factory, Send: func(context.Context, string) error { return nil }, Logf: t.Logf})
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			held := remoteDown(engT0)
			e.Accept(held, engT0)
			e.Tick(context.Background())
			for m := 1; m <= 3; m++ {
				now := engT0.Add(time.Duration(m) * time.Minute)
				clock.set(now)
				stale := held
				stale.At = engT0.Add(-c.back)
				stale.Targets = map[string]TargetStatus{"home": {State: StateUp, Since: engT0}}
				if reply := e.Accept(stale, now); reply.Observer != "observer-a" {
					t.Fatalf("reply: %+v", reply)
				}
				e.Tick(context.Background())
				if m == 1 {
					if v, _ := findMetric(e.Metrics(), "home", "verdict"); v.Value != string(VerdictPath) {
						t.Fatalf("held view replaced by a view that is not newer: verdict %+v", v)
					}
				}
			}
			if m, ok := findMetric(e.Metrics(), "observer-b", "reachable"); !ok || m.Value != true {
				t.Fatalf("observer-b after valid requests: %+v (found %v)", m, ok)
			}
		})
	}
}

func TestSwapRejectsWrongObserver(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	for _, name := range []string{"observer-c", "observer-b"} { // another name, then our own
		e, err := New(engCfg("observer-b", config.PeerObserver{Name: "observer-a", URL: "http://192.0.2.10:7700"}), "node1", t.TempDir(),
			Deps{Now: clock.now, Probe: ps.factory, Send: func(context.Context, string) error { return nil }, Logf: t.Logf,
				Swap: func(context.Context, string, View) (View, error) {
					v := remoteDown(clock.now())
					v.Observer = name
					return v, nil
				}})
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		e.Tick(context.Background())
		if m, _ := findMetric(e.Metrics(), "home", "verdict"); m.Value != string(VerdictUp) {
			t.Fatalf("reply from %q counted: home verdict %+v", name, m)
		}
	}
}

func TestAcceptEqualAtRefreshesReceipt(t *testing.T) {
	for _, c := range []struct {
		name string
		back time.Duration
		want VerdictKind
	}{{"equal refreshes", 0, VerdictPath}, {"older does not", time.Second, VerdictUp}} {
		t.Run(c.name, func(t *testing.T) {
			clock := &fakeClock{t: engT0}
			ps := newProbeSet()
			cfg := engCfg("observer-a", config.PeerObserver{Name: "observer-b"})
			cfg.Interval = 15 * time.Second // stale after 45s
			e, err := New(cfg, "node1", t.TempDir(), Deps{Now: clock.now, Probe: ps.factory,
				Send: func(context.Context, string) error { return nil }, Logf: t.Logf})
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			e.Accept(remoteDown(engT0), engT0)
			later := engT0.Add(50 * time.Second)
			clock.set(later)
			e.Accept(remoteDown(engT0.Add(-c.back)), later)
			e.Tick(context.Background())
			if m, _ := findMetric(e.Metrics(), "home", "verdict"); m.Value != string(c.want) {
				t.Fatalf("home verdict %+v, want %s", m, c.want)
			}
		})
	}
}

func TestAcceptEqualAtRefreshCapped(t *testing.T) {
	// interval 15s: stale after 45s; an unchanged view refreshes its receipt
	// for at most 3*15s + 5m = 5m45s after it first arrived.
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	cfg := engCfg("observer-a", config.PeerObserver{Name: "observer-b"})
	cfg.Interval = 15 * time.Second
	e, err := New(cfg, "node1", t.TempDir(), Deps{Now: clock.now, Probe: ps.factory,
		Send: func(context.Context, string) error { return nil }, Logf: t.Logf})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	e.Accept(remoteDown(engT0), engT0)
	for _, c := range []struct {
		at   time.Duration
		want VerdictKind
	}{
		{5 * time.Minute, VerdictPath},                // inside the cap: refreshed
		{5*time.Minute + 45*time.Second, VerdictPath}, // at the cap: refreshed
		{7 * time.Minute, VerdictUp},                  // past the cap: not refreshed, the view is stale
	} {
		now := engT0.Add(c.at)
		clock.set(now)
		e.Accept(remoteDown(engT0), now)
		e.Tick(context.Background())
		if m, _ := findMetric(e.Metrics(), "home", "verdict"); m.Value != string(c.want) {
			t.Fatalf("at +%v: home verdict %+v, want %s", c.at, m, c.want)
		}
	}
	// A newer view is taken again and starts a new cap.
	now := engT0.Add(8 * time.Minute)
	clock.set(now)
	e.Accept(remoteDown(now), now)
	e.Tick(context.Background())
	if m, _ := findMetric(e.Metrics(), "home", "verdict"); m.Value != string(VerdictPath) {
		t.Fatalf("newer view: home verdict %+v", m)
	}
}
