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

// fakeClock is a settable clock shared by engines and probes.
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
// (after tunnel) as targets. A backup probes its primary with "primary".
func engCfg(name, role string) config.PeersConfig {
	c := config.PeersConfig{
		Enabled:          true,
		Observer:         true,
		Role:             role,
		Name:             name,
		Interval:         time.Minute,
		PanopticonTarget: "panopticon",
		Controls:         []config.PeerProbe{tcpCfg("ctl", "192.0.2.1:443")},
		Targets: []config.PeerTarget{
			{Name: "home", Alert: "always", Probes: []config.PeerProbe{tcpCfg("home", "198.51.100.1:443")}},
			{Name: "tunnel", Alert: "fallback", After: []string{"home"}, Probes: []config.PeerProbe{tcpCfg("tunnel", "198.51.100.1:51820")}},
			{Name: "panopticon", Alert: "always", After: []string{"tunnel"}, Probes: []config.PeerProbe{tcpCfg("panopticon", "198.51.100.2:443")}},
		},
	}
	if role == config.RoleBackup {
		c.PrimaryProbes = []config.PeerProbe{tcpCfg("primary", "203.0.113.10:443")}
	}
	return c
}

func findMetric(ms []model.Metric, key, inst string) (model.Metric, bool) {
	for _, m := range ms {
		if m.Key == key && m.Instance == inst {
			return m, true
		}
	}
	return model.Metric{}, false
}

// recorder collects sends and log lines.
type recorder struct {
	mu    sync.Mutex
	sent  []string
	lines []string
	fail  int // fail this many sends first
}

func (r *recorder) deps(clock *fakeClock, ps *probeSet) Deps {
	return Deps{Now: clock.now, Probe: ps.factory,
		Send: func(_ context.Context, text string) error {
			r.mu.Lock()
			defer r.mu.Unlock()
			if r.fail > 0 {
				r.fail--
				return errors.New("telegram: HTTP 502")
			}
			r.sent = append(r.sent, text)
			return nil
		},
		Logf: func(f string, a ...any) {
			r.mu.Lock()
			defer r.mu.Unlock()
			r.lines = append(r.lines, fmt.Sprintf(f, a...))
		}}
}

func (r *recorder) sends() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.sent...)
}

func (r *recorder) logged(sub string) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	n := 0
	for _, l := range r.lines {
		if strings.Contains(l, sub) {
			n++
		}
	}
	return n
}

// run ticks every engine once per minute for minutes from..to-1.
func run(clock *fakeClock, from, to int, before func(min int), es ...*Engine) {
	for m := from; m < to; m++ {
		clock.set(engT0.Add(time.Duration(m) * time.Minute))
		if before != nil {
			before(m)
		}
		for _, e := range es {
			e.Tick(context.Background())
		}
	}
}

func newEngine(t *testing.T, cfg config.PeersConfig, d Deps) *Engine {
	t.Helper()
	e, err := New(cfg, "node1", t.TempDir(), d)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	e.alerter.SetLocation(time.UTC)
	return e
}

func TestEngineMetricsShape(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ps.setFail("tunnel", true) // first failure: tunnel stays unknown, panopticon is gated
	r := &recorder{}
	e := newEngine(t, engCfg("observer-b", config.RoleBackup), r.deps(clock, ps))
	e.Tick(context.Background())
	ms := e.Metrics()
	m, ok := findMetric(ms, "home", "reachable")
	if !ok || m.Component != "peer" || m.ComponentName != "Peer watch" || m.Value != true || m.Kind != model.KindBinarySensor {
		t.Fatalf("home reachable: %+v (found %v)", m, ok)
	}
	if m, ok := findMetric(ms, "home", "since"); !ok || m.Value != engT0.Format(time.RFC3339) || m.Kind != model.KindText {
		t.Fatalf("home since: %+v", m)
	}
	if m, ok := findMetric(ms, "home", "verdict"); !ok || m.Value != string(VerdictUp) {
		t.Fatalf("home verdict: %+v", m)
	}
	if m, ok := findMetric(ms, "controls", ""); !ok || m.Value != true || m.Kind != model.KindBinarySensor {
		t.Fatalf("controls: %+v", m)
	}
	if m, ok := findMetric(ms, "primary", ""); !ok || m.Value != true || m.Kind != model.KindBinarySensor {
		t.Fatalf("primary: %+v", m)
	}
	for _, k := range []string{"tunnel", "panopticon"} {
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
	v := e.View()
	if v.Role != config.RoleBackup || v.Primary == nil || !*v.Primary {
		t.Fatalf("view: %+v", v)
	}

	// The primary publishes no primary item.
	p := newEngine(t, engCfg("observer-a", config.RolePrimary), r.deps(clock, ps))
	p.Tick(context.Background())
	if m, ok := findMetric(p.Metrics(), "primary", ""); ok {
		t.Fatalf("primary item on the primary: %+v", m)
	}
	if p.View().Primary != nil {
		t.Fatal("primary_up in the primary's view")
	}
}

func TestEngineNonObserverWatchesTargetsOnly(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ps.setFail("observer-a", true)
	r := &recorder{}
	cfg := config.PeersConfig{Enabled: true, Name: "home", Interval: time.Minute, Targets: []config.PeerTarget{
		{Name: "observer-a", Alert: "fallback", Probes: []config.PeerProbe{tcpCfg("observer-a", "192.0.2.10:22")}},
		{Name: "observer-b", Alert: "fallback", Probes: []config.PeerProbe{tcpCfg("observer-b", "192.0.2.20:22")}},
	}}
	e := newEngine(t, cfg, r.deps(clock, ps))
	run(clock, 0, 30, nil, e)
	ms := e.Metrics()
	if m, ok := findMetric(ms, "observer-a", "reachable"); !ok || m.Value != false {
		t.Fatalf("observer-a: %+v", m)
	}
	if m, ok := findMetric(ms, "observer-b", "reachable"); !ok || m.Value != true {
		t.Fatalf("observer-b: %+v", m)
	}
	if _, ok := findMetric(ms, "observer-a", "verdict"); ok {
		t.Fatal("verdict on a host that is not an observer")
	}
	if len(r.sends()) != 0 || r.logged("dry run") != 0 {
		t.Fatalf("a host that is not an observer handled messages: %v", r.sends())
	}
}

// TestScenarioHomeDown: both observers see home down. The primary pages once
// and recovers once; the backup, whose primary answers, only logs.
func TestScenarioHomeDown(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ra, rb := &recorder{}, &recorder{}
	a := newEngine(t, engCfg("observer-a", config.RolePrimary), ra.deps(clock, ps))
	b := newEngine(t, engCfg("observer-b", config.RoleBackup), rb.deps(clock, ps))
	run(clock, 0, 3, nil, a, b)
	ps.setFail("home", true)
	run(clock, 3, 8, nil, a, b) // first failure at minute 3: down at 5, still held
	if len(ra.sends()) != 0 {
		t.Fatalf("paged before the hold: %v", ra.sends())
	}
	run(clock, 8, 20, nil, a, b)
	if s := ra.sends(); len(s) != 1 || !strings.HasPrefix(s[0], "Off-site watch: home down\nSince 12:03 UTC (5 min)\nSeen from observer-a") {
		t.Fatalf("primary sends: %q", s)
	}
	if len(rb.sends()) != 0 || rb.logged("primary answers, not sending: Off-site watch: home down") != 1 {
		t.Fatalf("backup sent %q, logged %q", rb.sends(), rb.lines)
	}
	ps.setFail("home", false)
	run(clock, 20, 25, nil, a, b)
	if s := ra.sends(); len(s) != 2 || !strings.HasPrefix(s[1], "Off-site watch: home back up after 17 min") {
		t.Fatalf("primary recovery: %q", s)
	}
	if len(rb.sends()) != 0 || rb.logged("primary answers, not sending: Off-site watch: home back up") != 1 {
		t.Fatalf("backup recovery: sent %q, logged %q", rb.sends(), rb.lines)
	}
}

// TestScenarioPrimaryDown: the primary is down as well as home. The backup
// pages; the primary comes back mid-episode and the backup still sends the
// recovery of the episode it opened.
func TestScenarioPrimaryDown(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	rb := &recorder{}
	b := newEngine(t, engCfg("observer-b", config.RoleBackup), rb.deps(clock, ps))
	run(clock, 0, 2, nil, b)
	ps.setFail("home", true)
	ps.setFail("primary", true)
	run(clock, 2, 10, nil, b)
	if s := rb.sends(); len(s) != 1 || !strings.Contains(s[0], "home down") || !strings.Contains(s[0], coverLine) {
		t.Fatalf("backup page: %q", s)
	}
	ps.setFail("primary", false)
	run(clock, 10, 12, nil, b)
	ps.setFail("home", false)
	run(clock, 12, 14, nil, b)
	if s := rb.sends(); len(s) != 2 || !strings.HasPrefix(s[1], "Off-site watch: home back up after 10 min") || strings.Contains(s[1], coverLine) {
		t.Fatalf("backup recovery: %q", s)
	}
	if m, ok := findMetric(b.Metrics(), "primary", ""); !ok || m.Value != true {
		t.Fatalf("primary item: %+v", m)
	}
}

// TestScenarioOwnLinkLoss: the observer's own link fails, so every probe
// fails, controls included. It abstains: no page, one late report after.
func TestScenarioOwnLinkLoss(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ra := &recorder{}
	a := newEngine(t, engCfg("observer-a", config.RolePrimary), ra.deps(clock, ps))
	all := []string{"ctl", "home", "tunnel", "panopticon"}
	run(clock, 0, 2, nil, a)
	for _, n := range all {
		ps.setFail(n, true)
	}
	run(clock, 2, 20, nil, a)
	if len(ra.sends()) != 0 {
		t.Fatalf("sent while cut off: %q", ra.sends())
	}
	if m, ok := findMetric(a.Metrics(), "home", "verdict"); !ok || m.Value != string(VerdictCutOff) {
		t.Fatalf("verdict: %+v", m)
	}
	for _, n := range all {
		ps.setFail(n, false)
	}
	run(clock, 20, 25, nil, a)
	if s := ra.sends(); len(s) != 1 || !strings.HasPrefix(s[0], "Off-site watch: observer-a was cut off from 12:02 UTC to 12:20 UTC") {
		t.Fatalf("late report: %q", s)
	}
}

// TestScenarioControlsBackBeforeTargets: after a cut, the controls answer
// one cycle before the targets do. Failures seen while cut off do not count,
// so the target is down only after 3 counted cycles and pages after a full
// hold from then.
func TestScenarioControlsBackBeforeTargets(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ra := &recorder{}
	a := newEngine(t, engCfg("observer-a", config.RolePrimary), ra.deps(clock, ps))
	run(clock, 0, 2, nil, a)
	ps.setFail("ctl", true)
	ps.setFail("home", true)
	run(clock, 2, 12, nil, a)
	if m, ok := findMetric(a.Metrics(), "home", "reachable"); !ok || m.Value != true {
		t.Fatalf("home while cut off: %+v", m)
	}
	ps.setFail("ctl", false) // home still fails from minute 12
	run(clock, 12, 17, nil, a)
	for _, s := range ra.sends() {
		if strings.Contains(s, "home down") {
			t.Fatalf("paged without a full hold after the cut: %q", ra.sends())
		}
	}
	run(clock, 17, 18, nil, a)
	var pages []string
	for _, s := range ra.sends() {
		if strings.Contains(s, "home down") {
			pages = append(pages, s)
		}
	}
	if len(pages) != 1 || !strings.Contains(pages[0], "Since 12:12 UTC (5 min)") {
		t.Fatalf("pages: %q", pages)
	}
}

// TestScenarioPanopticonDownHomeUp: Panopticon fails with home and the
// tunnel up; it is an always target, so the primary pages.
func TestScenarioPanopticonDownHomeUp(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ra := &recorder{}
	a := newEngine(t, engCfg("observer-a", config.RolePrimary), ra.deps(clock, ps))
	run(clock, 0, 2, nil, a)
	ps.setFail("panopticon", true)
	run(clock, 2, 10, nil, a)
	if s := ra.sends(); len(s) != 1 || !strings.HasPrefix(s[0], "Off-site watch: panopticon down, tunnel up") {
		t.Fatalf("sends: %q", s)
	}
}

// TestScenarioTunnelDownPanopticonGated: the tunnel is down, a fallback
// target. Panopticon behind it turns unknown, so it no longer suppresses
// fallback messages, and the tunnel pages.
func TestScenarioTunnelDownPanopticonGated(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ra := &recorder{}
	a := newEngine(t, engCfg("observer-a", config.RolePrimary), ra.deps(clock, ps))
	run(clock, 0, 2, nil, a)
	ps.setFail("tunnel", true)
	run(clock, 2, 10, nil, a)
	if s := ra.sends(); len(s) != 1 || !strings.HasPrefix(s[0], "Off-site watch: tunnel down, home up") {
		t.Fatalf("sends: %q", s)
	}
}

func TestEngineDryRunLogsOnce(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ps.setFail("home", true)
	ra := &recorder{}
	cfg := engCfg("observer-a", config.RolePrimary)
	cfg.DryRun = true
	a := newEngine(t, cfg, ra.deps(clock, ps))
	run(clock, 0, 10, nil, a)
	ps.setFail("home", false)
	run(clock, 10, 15, nil, a)
	if len(ra.sends()) != 0 {
		t.Fatalf("sent in dry run: %q", ra.sends())
	}
	if ra.logged("dry run: Off-site watch: home down") != 1 || ra.logged("dry run: Off-site watch: home back up") != 1 {
		t.Fatalf("log: %q", ra.lines)
	}
	if v := a.View(); len(v.Sent) != 2 || !v.Sent[0].DryRun {
		t.Fatalf("records: %+v", v.Sent)
	}
}

func TestEngineSendFailureRetriesNextTick(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ps.setFail("home", true)
	dir := t.TempDir()
	ra := &recorder{fail: 1}
	a, err := New(engCfg("observer-a", config.RolePrimary), "node1", dir, ra.deps(clock, ps))
	if err != nil {
		t.Fatal(err)
	}
	run(clock, 0, 6, nil, a) // page due at minute 5, the send fails
	if len(ra.sends()) != 0 || ra.logged("peer: send home-") != 1 {
		t.Fatalf("after the failed send: %q %q", ra.sends(), ra.lines)
	}
	l, err := OpenLedger(filepath.Join(dir, "peer-ledger.json"))
	if err != nil || len(l.Records) != 0 {
		t.Fatalf("ledger after failed send: %+v, %v", l.Records, err)
	}
	run(clock, 6, 9, nil, a)
	if len(ra.sends()) != 1 {
		t.Fatalf("after retry: %q", ra.sends())
	}
	l, err = OpenLedger(filepath.Join(dir, "peer-ledger.json"))
	if err != nil || len(l.Records) != 1 || l.Records[0].Target != "home" || l.Records[0].Severity != SeverityPage {
		t.Fatalf("ledger after retry: %+v, %v", l.Records, err)
	}
}

func TestEngineRestartMidEventDoesNotResend(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ps.setFail("home", true)
	dir := t.TempDir()
	ra := &recorder{}
	a, err := New(engCfg("observer-a", config.RolePrimary), "node1", dir, ra.deps(clock, ps))
	if err != nil {
		t.Fatal(err)
	}
	run(clock, 0, 8, nil, a)
	a, err = New(engCfg("observer-a", config.RolePrimary), "node1", dir, ra.deps(clock, ps))
	if err != nil {
		t.Fatal(err)
	}
	run(clock, 8, 20, nil, a)
	if s := ra.sends(); len(s) != 1 {
		t.Fatalf("sends across a restart: %q", s)
	}
}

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

func TestEngineSurvivesSendPanic(t *testing.T) {
	clock := &fakeClock{t: engT0}
	ps := newProbeSet()
	ps.setFail("home", true)
	var mu sync.Mutex
	calls := 0
	a := newEngine(t, engCfg("observer-a", config.RolePrimary), Deps{Now: clock.now, Probe: ps.factory,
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
	for m := 0; m < 8; m++ {
		clock.set(engT0.Add(time.Duration(m) * time.Minute))
		if !guarded(func() { a.Tick(context.Background()) }) {
			t.Fatalf("minute %d hung", m)
		}
	}
	mu.Lock()
	defer mu.Unlock()
	if calls != 2 {
		t.Fatalf("send calls %d, want the panicking one and one retry", calls)
	}
	if v := a.View(); len(v.Sent) != 1 {
		t.Fatalf("records after retry: %+v", v.Sent)
	}
	if !guarded(func() { _, _ = a.Collector().Collect(context.Background()) }) {
		t.Fatal("Collect hangs after a panic")
	}
}

func TestRunProbesRecoversPanic(t *testing.T) {
	res := RunProbes(context.Background(), []Probe{&fnProbe{name: "p", fn: func(context.Context, string) error { panic("probe broke") }}})
	if len(res) != 1 || res[0].OK || !strings.Contains(res[0].Err, "panic") {
		t.Fatalf("panicking probe: %+v", res)
	}
}

func TestEngineViewIsACopy(t *testing.T) {
	ps := newProbeSet()
	r := &recorder{}
	e := newEngine(t, engCfg("observer-b", config.RoleBackup), r.deps(&fakeClock{t: engT0}, ps))
	e.Tick(context.Background())
	v := e.View()
	v.Targets["home"] = TargetStatus{State: StateDown}
	*v.Primary = false
	w := e.View()
	if w.Targets["home"].State != StateUp || !*w.Primary {
		t.Fatalf("View shares state: %+v", w)
	}
}

func TestTickBoundedWithBlackholedProbes(t *testing.T) {
	ps := newProbeSet()
	ps.block = make(chan struct{}) // never closed: probes block until ctx ends
	cfg := engCfg("observer-b", config.RoleBackup)
	cfg.Controls = append(cfg.Controls, tcpCfg("ctl2", "192.0.2.2:443"))
	e := newEngine(t, cfg, Deps{Probe: ps.factory, Send: func(context.Context, string) error { return nil }, Logf: t.Logf})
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
	e := newEngine(t, engCfg("observer-a", config.RolePrimary),
		Deps{Probe: ps.factory, Send: func(context.Context, string) error { return nil }, Logf: t.Logf})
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
