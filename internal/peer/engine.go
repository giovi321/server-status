package peer

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/model"
)

// swapTimeout bounds one view swap.
const swapTimeout = 10 * time.Second

// staleAfter is how many intervals a received view stays fresh.
const staleAfter = 3

// ledgerFile is the alerter ledger's name in the state directory.
const ledgerFile = "peer-ledger.json"

// Deps are the engine's outside effects, replaceable in tests. Zero fields get
// the production defaults.
type Deps struct {
	Now   func() time.Time
	Probe func(config.PeerProbe) (Probe, error)                         // default NewProbe with the outside resolver and ExecWGShow
	Swap  func(ctx context.Context, url string, own View) (View, error) // default Swap with Keys and a 10s client
	Send  func(ctx context.Context, text string) error                  // default Telegram.Send; DryRun replaces it with a log line
	Logf  func(format string, args ...any)
}

// probeSpan is the range of one owner's probes in the engine's probe list.
type probeSpan struct {
	name       string
	start, end int
}

// Engine runs the peer mesh on one host: it probes, swaps views with the other
// observers, tracks every target and, on observers, decides verdicts and sends
// the messages. One mutex guards its state; it is never held while probing,
// swapping or sending.
type Engine struct {
	cfg       config.PeersConfig
	d         Deps
	tracked   []string // configured targets in config order, then the other observers
	observers []string // own name, then the configured observers: Decide's observer list
	probes    []Probe  // controls first, then each span
	nControls int
	spans     []probeSpan
	dial      []config.PeerObserver // observers this host swaps with (observers with a URL, on an observer)
	always    map[string]bool

	mu       sync.Mutex
	tracker  *Tracker
	alerter  *Alerter
	received map[string]Received // other observers' views, by configured name
	reached  map[string]bool     // observers whose view Accept took since the previous tick
	statuses map[string]TargetStatus
	controls bool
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
	if d.Swap == nil {
		keys := Keys{Current: []byte(cfg.Secret)}
		if cfg.PreviousSecret != "" {
			keys.Previous = []byte(cfg.PreviousSecret)
		}
		client := &http.Client{
			Timeout:       swapTimeout,
			Transport:     &http.Transport{Proxy: nil, DisableKeepAlives: true, TLSHandshakeTimeout: swapTimeout},
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		}
		now := d.Now
		d.Swap = func(ctx context.Context, url string, own View) (View, error) {
			return Swap(ctx, client, url, keys, own, now())
		}
	}
	if d.Send == nil {
		d.Send = NewTelegram(cfg.Telegram, resolver).Send
	}

	e := &Engine{
		cfg:      cfg,
		d:        d,
		always:   map[string]bool{},
		received: map[string]Received{},
		reached:  map[string]bool{},
	}
	add := func(name string, ps []config.PeerProbe) error {
		span := probeSpan{name: name, start: len(e.probes)}
		for _, pc := range ps {
			p, err := d.Probe(pc)
			if err != nil {
				return fmt.Errorf("peers %s probe %q: %w", name, pc.Name, err)
			}
			e.probes = append(e.probes, p)
		}
		span.end = len(e.probes)
		e.spans = append(e.spans, span)
		return nil
	}
	for _, pc := range cfg.Controls {
		p, err := d.Probe(pc)
		if err != nil {
			return nil, fmt.Errorf("peers control probe %q: %w", pc.Name, err)
		}
		e.probes = append(e.probes, p)
	}
	e.nControls = len(e.probes)

	after := map[string][]string{}
	for _, t := range cfg.Targets {
		e.tracked = append(e.tracked, t.Name)
		if len(t.After) > 0 {
			after[t.Name] = append([]string(nil), t.After...)
		}
		if t.Alert == "always" {
			e.always[t.Name] = true
		}
		if err := add(t.Name, t.Probes); err != nil {
			return nil, err
		}
	}
	e.observers = []string{cfg.Name}
	for _, o := range cfg.Observers {
		e.tracked = append(e.tracked, o.Name)
		e.observers = append(e.observers, o.Name)
		switch {
		case cfg.Observer && o.URL != "":
			e.dial = append(e.dial, o)
		case !cfg.Observer && o.Probe != nil:
			if err := add(o.Name, []config.PeerProbe{*o.Probe}); err != nil {
				return nil, err
			}
		}
	}

	if err := os.MkdirAll(stateDir, 0o700); err != nil {
		return nil, fmt.Errorf("peers state dir: %w", err)
	}
	ledger, err := OpenLedger(filepath.Join(stateDir, ledgerFile))
	if err != nil {
		return nil, fmt.Errorf("peers ledger: %w", err)
	}
	e.tracker = NewTracker(e.tracked, after)
	e.alerter = NewAlerter(cfg.Name, cfg.Rank, e.always, DefaultTiming(), ledger)
	e.alerter.SetAfter(after)
	e.alerter.SetLocation(time.Local)
	e.statuses = make(map[string]TargetStatus, len(e.tracked))
	for _, n := range e.tracked {
		e.statuses[n] = TargetStatus{State: StateUnknown}
	}
	// Until the first tick this observer abstains: it has checked nothing.
	e.own = e.buildView(d.Now(), false)
	return e, nil
}

// buildView returns the own view from the current statuses. Caller holds mu.
func (e *Engine) buildView(now time.Time, controls bool) View {
	targets := make(map[string]TargetStatus, len(e.statuses))
	for k, v := range e.statuses {
		targets[k] = v
	}
	return View{V: ViewVersion, Observer: e.cfg.Name, At: now, Controls: controls,
		Targets: targets, Sent: e.alerter.Records()}
}

func (e *Engine) isObserver(name string) bool {
	for _, o := range e.cfg.Observers {
		if o.Name == name {
			return true
		}
	}
	return false
}

// Accept stores a view another observer pushed (received at at) and returns
// this observer's current view. A view that is not newer than the one already
// held from the same observer is ignored (a replay), but still answered.
func (e *Engine) Accept(remote View, at time.Time) View {
	e.mu.Lock()
	defer e.mu.Unlock()
	if remote.Observer != e.cfg.Name && e.isObserver(remote.Observer) {
		if prev, ok := e.received[remote.Observer]; !ok || remote.At.After(prev.View.At) {
			e.received[remote.Observer] = Received{View: remote, At: at}
			e.reached[remote.Observer] = true
		}
	}
	return e.own
}

type swapResult struct {
	name string
	view View
	at   time.Time
	err  error
}

// Tick runs one cycle: probes, view swaps, tracking and, on observers,
// verdicts and messages.
func (e *Engine) Tick(ctx context.Context) {
	now := e.d.Now()
	e.mu.Lock()
	reached := e.reached
	e.reached = map[string]bool{}
	e.mu.Unlock()

	res := RunProbes(ctx, e.probes)
	// A host with no controls (not an observer) always counts its checks.
	controls := e.nControls == 0
	for _, r := range res[:e.nControls] {
		controls = controls || r.OK
	}
	results := make(map[string][]ProbeResult, len(e.spans)+len(e.cfg.Observers))
	for _, s := range e.spans {
		results[s.name] = res[s.start:s.end]
	}
	if e.cfg.Observer {
		for _, o := range e.cfg.Observers {
			if o.URL == "" {
				results[o.Name] = []ProbeResult{{Name: "view", OK: reached[o.Name]}}
			}
		}
	}

	e.mu.Lock()
	e.statuses = e.tracker.Update(now, results)
	e.controls = controls
	e.own = e.buildView(now, controls)
	own := e.own
	e.mu.Unlock()

	// The swap runs after the probes and posts this tick's view, so the peer
	// decides on fresh statuses. Worst case a tick takes ProbeTimeout plus
	// swapTimeout (about 15s), inside the shortest interval.
	swaps := e.swap(ctx, own)

	e.mu.Lock()
	if len(e.dial) > 0 {
		dialled := make(map[string][]ProbeResult, len(swaps))
		for _, s := range swaps {
			dialled[s.name] = []ProbeResult{{Name: "swap", OK: s.err == nil}}
			if s.err != nil {
				e.d.Logf("peer: swap with %s: %v", s.name, s.err)
				continue
			}
			if prev, ok := e.received[s.name]; !ok || s.view.At.After(prev.View.At) {
				e.received[s.name] = Received{View: s.view, At: s.at}
			}
		}
		e.statuses = e.tracker.Update(now, dialled)
		e.own = e.buildView(now, controls)
	}
	if !e.cfg.Observer {
		e.metrics = e.buildMetrics(nil)
		e.mu.Unlock()
		return
	}
	views := make(map[string]Received, len(e.received)+1)
	for k, v := range e.received {
		views[k] = v
	}
	views[e.cfg.Name] = Received{View: e.own, At: now}
	stale := now.Add(-staleAfter * e.cfg.Interval)
	verdicts := make([]Verdict, 0, len(e.tracked))
	byName := make(map[string]Verdict, len(e.tracked))
	for _, t := range e.tracked {
		v := Decide(t, e.observers, views, now, stale)
		verdicts = append(verdicts, v)
		byName[t] = v
	}
	panUp := e.cfg.PanopticonTarget != "" && byName[e.cfg.PanopticonTarget].Kind == VerdictUp
	msgs := e.alerter.SelfControls(now, controls)
	msgs = append(msgs, e.alerter.Step(now, verdicts, views, panUp)...)
	e.metrics = e.buildMetrics(byName)
	e.mu.Unlock()

	if len(msgs) == 0 {
		return
	}
	for _, m := range msgs {
		e.deliver(ctx, m)
	}
	e.mu.Lock()
	e.own.Sent = e.alerter.Records()
	e.mu.Unlock()
}

// swap exchanges own with every dialled observer at once and returns the
// results in config order. A reply must come from the dialled observer.
func (e *Engine) swap(ctx context.Context, own View) []swapResult {
	out := make([]swapResult, len(e.dial))
	var wg sync.WaitGroup
	for i, o := range e.dial {
		wg.Add(1)
		go func(i int, o config.PeerObserver) {
			defer wg.Done()
			r := swapResult{name: o.Name}
			sctx, cancel := context.WithTimeout(ctx, swapTimeout)
			defer cancel()
			v, err := e.d.Swap(sctx, strings.TrimRight(o.URL, "/")+SwapPath, own)
			r.at = e.d.Now()
			switch {
			case err != nil:
				r.err = err
			case v.Observer != o.Name || v.Observer == e.cfg.Name:
				r.err = fmt.Errorf("reply from %q, want %q", v.Observer, o.Name)
			default:
				r.view = v
			}
			out[i] = r
		}(i, o)
	}
	wg.Wait()
	return out
}

// deliver sends one message, or logs it in dry run, and records it as sent on
// success. A failed send is logged and comes due again on the next tick.
func (e *Engine) deliver(ctx context.Context, m Message) {
	if e.cfg.DryRun {
		e.d.Logf("dry run: %s", m.Text)
	} else {
		sctx, cancel := context.WithTimeout(ctx, telegramTimeout)
		err := e.d.Send(sctx, m.Text)
		cancel()
		if err != nil {
			e.d.Logf("peer: send %s: %v", m.Event, err)
			return
		}
	}
	e.mu.Lock()
	err := e.alerter.MarkSent(m, e.d.Now())
	e.mu.Unlock()
	if err != nil {
		e.d.Logf("peer: %v", err)
	}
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
	out := make([]model.Metric, 0, 3*len(e.tracked)+1)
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
	return out
}

// Collector returns the collector that publishes this engine's metrics.
func (e *Engine) Collector() *PeerCollector { return &PeerCollector{e: e} }

var errNoEngine = errors.New("peer collector has no engine")
