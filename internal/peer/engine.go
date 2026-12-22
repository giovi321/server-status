package peer

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/model"
)

// ledgerFile is the alerter ledger's name in the state directory.
const ledgerFile = "peer-ledger.json"

// Deps are the engine's outside effects, replaceable in tests. Zero fields get
// the production defaults.
type Deps struct {
	Now   func() time.Time
	Probe func(config.PeerProbe) (Probe, error) // default NewProbe with the outside resolver and ExecWGShow
	Send  func(ctx context.Context, text string) error
	Logf  func(format string, args ...any)
}

// probeSpan is the range of one target's probes in the engine's probe list.
type probeSpan struct {
	name       string
	start, end int
}

// Engine runs the peer watch on one host: it probes, tracks every target and,
// on observers, decides verdicts and sends the messages. Observers do not talk
// to each other. One mutex guards its state; it is never held while probing
// or sending.
type Engine struct {
	cfg      config.PeersConfig
	stateDir string
	d        Deps
	tracked  []string // configured targets in config order
	probes   []Probe  // controls, then primary probes, then each span
	nControl int
	nPrimary int
	spans    []probeSpan
	backup   bool

	mu       sync.Mutex
	tracker  *Tracker
	alerter  *Alerter
	statuses map[string]TargetStatus
	controls bool
	primary  bool
	own      View
	metrics  []model.Metric
}

// New builds an engine for cfg on this node, with its alerter ledger at
// <stateDir>/peer-ledger.json.
func New(cfg config.PeersConfig, node, stateDir string, d Deps) (*Engine, error) {
	if cfg.Name == "" {
		cfg.Name = node
	}
	if cfg.Interval <= 0 {
		cfg.Interval = 60 * time.Second
	}
	if d.Now == nil {
		d.Now = time.Now
	}
	if d.Logf == nil {
		d.Logf = log.Printf
	}
	resolver := NewResolver(cfg.Resolvers)
	if d.Probe == nil {
		d.Probe = func(p config.PeerProbe) (Probe, error) { return NewProbe(p, resolver, ExecWGShow) }
	}
	if d.Send == nil {
		d.Send = NewTelegram(cfg.Telegram, resolver).Send
	}

	e := &Engine{
		cfg:      cfg,
		stateDir: stateDir,
		d:        d,
		backup:   cfg.Observer && cfg.Role == config.RoleBackup,
	}
	addAll := func(what string, ps []config.PeerProbe) error {
		for _, pc := range ps {
			p, err := d.Probe(pc)
			if err != nil {
				return fmt.Errorf("peers %s probe %q: %w", what, pc.Name, err)
			}
			e.probes = append(e.probes, p)
		}
		return nil
	}
	if err := addAll("control", cfg.Controls); err != nil {
		return nil, err
	}
	e.nControl = len(e.probes)
	if e.backup {
		if err := addAll("primary", cfg.PrimaryProbes); err != nil {
			return nil, err
		}
	}
	e.nPrimary = len(e.probes) - e.nControl

	after := map[string][]string{}
	always := map[string]bool{}
	for _, t := range cfg.Targets {
		e.tracked = append(e.tracked, t.Name)
		if len(t.After) > 0 {
			after[t.Name] = append([]string(nil), t.After...)
		}
		if t.Alert == "always" {
			always[t.Name] = true
		}
		span := probeSpan{name: t.Name, start: len(e.probes)}
		if err := addAll(t.Name, t.Probes); err != nil {
			return nil, err
		}
		span.end = len(e.probes)
		e.spans = append(e.spans, span)
	}

	if err := os.MkdirAll(stateDir, 0o700); err != nil {
		return nil, fmt.Errorf("peers state dir: %w", err)
	}
	ledger, err := OpenLedger(filepath.Join(stateDir, ledgerFile))
	if err != nil {
		return nil, fmt.Errorf("peers ledger: %w", err)
	}
	e.tracker = NewTracker(e.tracked, after)
	e.alerter = NewAlerter(cfg.Name, e.backup, always, DefaultTiming(), ledger)
	e.alerter.SetAfter(after)
	e.alerter.SetLocation(time.Local)
	e.statuses = make(map[string]TargetStatus, len(e.tracked))
	for _, n := range e.tracked {
		e.statuses[n] = TargetStatus{State: StateUnknown}
	}
	// Until the first tick this observer abstains: it has checked nothing.
	e.own = e.buildView(d.Now())
	return e, nil
}

// buildView returns the own view from the current state. Caller holds mu.
func (e *Engine) buildView(now time.Time) View {
	targets := make(map[string]TargetStatus, len(e.statuses))
	for k, v := range e.statuses {
		targets[k] = v
	}
	v := View{Observer: e.cfg.Name, At: now, Controls: e.controls, Targets: targets, Sent: e.alerter.Records()}
	if e.cfg.Observer {
		v.Role = e.cfg.Role
	}
	if e.backup {
		up := e.primary
		v.Primary = &up
	}
	return v
}

// Tick runs one cycle: probes, tracking and, on observers, verdicts and
// messages. Every step that touches engine state runs in its own method that
// holds mu with a deferred unlock, so a panic in one tick never leaves the
// engine locked.
func (e *Engine) Tick(ctx context.Context) {
	now := e.d.Now()
	res := RunProbes(ctx, e.probes)
	// A host with no controls (not an observer) always counts its checks.
	controls := e.nControl == 0
	for _, r := range res[:e.nControl] {
		controls = controls || r.OK
	}
	primary := false
	for _, r := range res[e.nControl : e.nControl+e.nPrimary] {
		primary = primary || r.OK
	}
	results := make(map[string][]ProbeResult, len(e.spans))
	for _, s := range e.spans {
		results[s.name] = res[s.start:s.end]
	}

	msgs := e.apply(now, results, controls, primary)
	if len(msgs) == 0 {
		return
	}
	for _, m := range msgs {
		e.deliver(ctx, m)
	}
	e.refreshSent()
}

// apply feeds the probe results to the tracker, rebuilds the own view and the
// metrics and returns the messages due on an observer.
func (e *Engine) apply(now time.Time, results map[string][]ProbeResult, controls, primary bool) []Message {
	e.mu.Lock()
	defer e.mu.Unlock()
	if controls {
		e.statuses = e.tracker.Update(now, results)
	} else {
		// Cut off: this cycle's failures say nothing about the targets.
		e.tracker.Abstain()
		e.statuses = e.tracker.Update(now, nil)
	}
	e.controls = controls
	e.primary = primary
	e.own = e.buildView(now)
	if !e.cfg.Observer {
		e.metrics = e.buildMetrics(nil)
		return nil
	}
	verdicts := make([]Verdict, 0, len(e.tracked))
	byName := make(map[string]Verdict, len(e.tracked))
	for _, t := range e.tracked {
		v := Judge(t, e.statuses[t], controls)
		verdicts = append(verdicts, v)
		byName[t] = v
	}
	e.metrics = e.buildMetrics(byName)
	panUp := e.cfg.PanopticonTarget != "" && byName[e.cfg.PanopticonTarget].Kind == VerdictUp
	msgs := e.alerter.SelfControls(now, controls, primary)
	return append(msgs, e.alerter.Step(now, verdicts, e.own, panUp, primary)...)
}

// refreshSent puts this tick's handled records in the own view.
func (e *Engine) refreshSent() {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.own.Sent = e.alerter.Records()
}

// deliver handles one message: a deferred one (a backup whose primary
// answers) and one in dry run are logged, any other is sent. It is recorded
// on success. A failed send is logged and comes due again on the next tick.
func (e *Engine) deliver(ctx context.Context, m Message) {
	switch {
	case m.Defer:
		e.d.Logf("peer: primary answers, not sending: %s", strings.ReplaceAll(m.Text, "\n", " | "))
	case e.cfg.DryRun:
		e.d.Logf("dry run: %s", m.Text)
	default:
		sctx, cancel := context.WithTimeout(ctx, telegramTimeout)
		err := e.d.Send(sctx, m.Text)
		cancel()
		if err != nil {
			e.d.Logf("peer: send %s: %v", m.Event, err)
			return
		}
	}
	if err := e.mark(m, e.d.Now()); err != nil {
		e.d.Logf("peer: %v", err)
	}
}

func (e *Engine) mark(m Message, at time.Time) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	switch {
	case m.Defer:
		return e.alerter.MarkDeferred(m, at)
	case e.cfg.DryRun:
		return e.alerter.MarkDryRun(m, at)
	}
	return e.alerter.MarkSent(m, at)
}

// Name is this observer's name.
func (e *Engine) Name() string { return e.cfg.Name }

// View returns a copy of the latest own view.
func (e *Engine) View() View {
	e.mu.Lock()
	defer e.mu.Unlock()
	v := e.own
	v.Targets = make(map[string]TargetStatus, len(e.own.Targets))
	for k, s := range e.own.Targets {
		v.Targets[k] = s
	}
	if e.own.Primary != nil {
		up := *e.own.Primary
		v.Primary = &up
	}
	v.Sent = append([]SentRecord(nil), e.own.Sent...)
	return v
}

// Run ticks now and then every interval until ctx ends. A panic in one tick is
// logged and the next tick runs as usual.
func (e *Engine) Run(ctx context.Context) {
	t := time.NewTicker(e.cfg.Interval)
	defer t.Stop()
	for {
		e.safeTick(ctx)
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

func (e *Engine) safeTick(ctx context.Context) {
	defer func() {
		if r := recover(); r != nil {
			e.d.Logf("peer: panic: %v", r)
		}
	}()
	e.Tick(ctx)
}

// Metrics returns the metrics of the last tick. It never waits on the network.
func (e *Engine) Metrics() []model.Metric {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]model.Metric(nil), e.metrics...)
}

// buildMetrics returns the peer metrics from the current statuses; verdicts is
// nil on hosts that are not observers. Caller holds mu.
func (e *Engine) buildMetrics(verdicts map[string]Verdict) []model.Metric {
	const comp, compName = "peer", "Peer watch"
	out := make([]model.Metric, 0, 3*len(e.tracked)+2)
	for _, n := range e.tracked {
		st := e.statuses[n]
		if st.State == StateUp || st.State == StateDown {
			out = append(out, model.Metric{Key: n, Component: comp, ComponentName: compName, Instance: "reachable",
				Name: n + " reachable", Value: st.State == StateUp, DeviceClass: "connectivity",
				Kind: model.KindBinarySensor, Category: "primary"})
		}
		since := ""
		if st.State != StateUnknown && !st.Since.IsZero() {
			since = st.Since.UTC().Format(time.RFC3339)
		}
		out = append(out, model.Metric{Key: n, Component: comp, ComponentName: compName, Instance: "since",
			Name: n + " since", Value: since, Kind: model.KindText, Category: "diagnostic"})
		if verdicts != nil {
			out = append(out, model.Metric{Key: n, Component: comp, ComponentName: compName, Instance: "verdict",
				Name: n + " verdict", Value: string(verdicts[n].Kind), Kind: model.KindText, Category: "diagnostic"})
		}
	}
	out = append(out, model.Metric{Key: "controls", Component: comp, ComponentName: compName,
		Name: "Controls reachable", Value: e.controls, DeviceClass: "connectivity",
		Kind: model.KindBinarySensor, Category: "diagnostic"})
	if e.backup {
		out = append(out, model.Metric{Key: "primary", Component: comp, ComponentName: compName,
			Name: "Primary observer reachable", Value: e.primary, DeviceClass: "connectivity",
			Kind: model.KindBinarySensor, Category: "diagnostic"})
	}
	return out
}

// Collector returns the collector that publishes this engine's metrics.
func (e *Engine) Collector() *PeerCollector { return &PeerCollector{e: e} }

var errNoEngine = errors.New("peer collector has no engine")
