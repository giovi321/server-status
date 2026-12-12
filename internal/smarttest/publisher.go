package smarttest

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/panopticon"
)

// ---- publisher ----

// Transport carries the payloads to the broker. A method returns an error
// when the payload was not sent.
type Transport interface {
	// Result publishes the retained result of one disk.
	Result(component string, body []byte) error
	// Event publishes a live event.
	Event(body []byte) error
	// State publishes the retained runner state.
	State(body []byte) error
}

// ResultStore keeps the results that were not published yet, in the runner's
// state file. FileStore implements it.
type ResultStore interface {
	Unpublished() []Result
	SetUnpublished([]Result)
	Save(State) error
}

// Publisher drives a Runner and publishes what it reports: results (retained,
// per disk), events (live) and the state (retained, on change and on
// connect). Results the broker did not take are kept in the store and sent
// again at the next tick and on reconnect. It never exits the agent: a panic
// is recovered and reported like any runner failure.
type Publisher struct {
	Runner *Runner
	Store  ResultStore
	// Out is nil when Panopticon is off: tests still run, nothing is
	// published and no results are kept.
	Out Transport
	// Syslog writes one line at daemon.err. Nil writes nothing.
	Syslog func(line string)
	// SyncAction reads the sync action of an md array; nil reads sysfs.
	SyncAction func(name string) string
	// ResultsDir holds the built result payloads that are not published yet.
	ResultsDir string
	// Now gives the time for the run and abort commands; time.Now when nil.
	Now func() time.Time

	mu        sync.Mutex
	wake      chan struct{}
	resync    atomic.Bool       // set by Connected without the lock: a Tick holds mu for a whole Step
	lastState []byte            // state payload as last published, without its timestamp
	bodies    map[string][]byte // result payloads not published yet, by resultKey
	pubErr    string            // a publisher failure, shown as last_error until a clean run ends
	swept     bool              // orphan files in ResultsDir were removed
	runFault  bool              // a fault happened in the current run: its end does not clear pubErr
}

// NewPublisher builds a publisher over a runner.
func NewPublisher(r *Runner, store ResultStore, out Transport) *Publisher {
	return &Publisher{Runner: r, Store: store, Out: out, wake: make(chan struct{}, 1), bodies: map[string][]byte{}}
}

// Wake signals that the broker connected and the state should go out again.
func (p *Publisher) Wake() <-chan struct{} { return p.wake }

// Connected tells the publisher the broker connection is up. It returns at
// once; the next Tick republishes the state and sends kept results.
func (p *Publisher) Connected() {
	p.resync.Store(true)
	select {
	case p.wake <- struct{}{}:
	default:
	}
}

// TickInterval is how often the runner is stepped: the shorter of the stagger
// and the poll interval, at least a second, 30 seconds when neither is set.
func TickInterval(cfg config.SmartTestsConfig) time.Duration {
	d := time.Duration(0)
	for _, v := range []time.Duration{cfg.Stagger, cfg.PollInterval} {
		if v > 0 && (d == 0 || v < d) {
			d = v
		}
	}
	if d == 0 {
		return 30 * time.Second
	}
	return max(d, time.Second)
}

func (p *Publisher) log(line string) {
	if p.Syslog != nil {
		p.Syslog(line)
	}
}

// Tick steps the runner and publishes. It does nothing when the self-tests
// are disabled.
func (p *Publisher) Tick(now time.Time) {
	if !p.Runner.cfg.Enabled {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	defer func() {
		if x := recover(); x != nil {
			p.fault(now, "panic", "", fmt.Errorf("panic: %v", x))
		}
	}()
	if p.resync.Swap(false) {
		p.lastState = nil
	}
	for _, ev := range p.Runner.Step(now) {
		switch {
		case ev.Kind == "runner_error":
			p.report(ev)
			p.runFault = true
			continue
		case ev.Kind == "run_started":
			p.runFault = false
		case ev.Kind == "test_finished" && ev.Result != nil:
			p.keep(now, ev)
		case ev.Kind == "run_finished" && !p.runFault:
			p.pubErr = ""
		}
		p.sendEvent(ev)
	}
	p.flush(now)
	p.publishState(now)
}

// report writes a runner_error to syslog and the event topic.
func (p *Publisher) report(ev Event) {
	line := "server-status smart-tests: runner_error stage=" + ev.Stage
	if ev.Component != "" {
		line += " component=" + ev.Component
	}
	if ev.Command != "" {
		line += fmt.Sprintf(" command=%q exit=%d", ev.Command, ev.Exit)
	}
	line += fmt.Sprintf(" stderr=%q", ev.Stderr)
	p.log(line)
	p.sendEvent(ev)
}

// fault reports a failure of the publisher itself and shows it as last_error
// until a run ends clean. The same failure is reported once until then.
// The runner's own failures are in its state already.
func (p *Publisher) fault(now time.Time, stage, component string, err error) {
	ev := Event{Kind: "runner_error", At: now, Stage: stage, Component: component, Stderr: cut(err.Error(), 1000)}
	msg := stage + ": " + err.Error()
	if component != "" {
		msg = component + " " + msg
	}
	p.runFault = true
	if p.pubErr == msg { // a fault that lasts is reported once
		return
	}
	p.pubErr = msg
	p.report(ev)
}

// sendEvent publishes a live event. One that cannot be sent is lost.
func (p *Publisher) sendEvent(ev Event) {
	if p.Out == nil {
		return
	}
	body, err := eventPayload(ev)
	if err != nil {
		return
	}
	func() {
		defer func() {
			if x := recover(); x != nil {
				p.fault(ev.At, "publish", "", fmt.Errorf("panic: %v", x))
			}
		}()
		_ = p.Out.Event(body)
	}()
}

func resultKey(r Result) string {
	return fmt.Sprintf("%s|%d", r.Component, r.Ended.UnixNano())
}

// MaxUnpublishedPerComponent bounds the results kept for one disk while the
// broker is away: at most 4 payloads of 64 KiB.
const MaxUnpublishedPerComponent = 4

// keep records a finished disk's result as not published yet and saves it
// with the state, so a restart or a broker outage does not lose it. The built
// payload, report included, is stored in ResultsDir next to it. Every
// unpublished result is kept, oldest first, up to MaxUnpublishedPerComponent
// per component: beyond that the oldest passed result goes first, else the
// oldest, and each eviction is logged. It returns false when the payload
// could not be built.
func (p *Publisher) keep(now time.Time, ev Event) bool {
	if p.Out == nil {
		return true
	}
	res := *ev.Result
	ok := true
	var arrays []ArrayState
	if top, err := p.Runner.src.Topology(); err == nil {
		arrays = ArraysFor(top, res.Groups, p.SyncAction)
	}
	body, err := ResultPayload(res, ev.Report, arrays)
	if err != nil {
		ok = false
		p.fault(now, "result", res.Component, err)
		if body, err = ResultPayload(res, nil, arrays); err != nil {
			p.fault(now, "result", res.Component, fmt.Errorf("result dropped: %w", err))
			return false
		}
	}
	p.bodies[resultKey(res)] = body
	if err := p.writeBody(res, body); err != nil {
		p.log("server-status smart-tests: runner_error stage=result stderr=" + fmt.Sprintf("%q", cut(err.Error(), 1000)))
	}
	next := append(p.Store.Unpublished(), res)
	for {
		n, oldest, oldestPassed := 0, -1, -1
		for i, k := range next {
			if k.Component != res.Component {
				continue
			}
			n++
			if oldest < 0 {
				oldest = i
			}
			if oldestPassed < 0 && k.Result == ResultPassed {
				oldestPassed = i
			}
		}
		if n <= MaxUnpublishedPerComponent {
			break
		}
		idx := oldest
		if oldestPassed >= 0 {
			idx = oldestPassed
		}
		gone := next[idx]
		next = append(next[:idx:idx], next[idx+1:]...)
		delete(p.bodies, resultKey(gone))
		p.removeBody(gone)
		p.log(fmt.Sprintf("server-status smart-tests: evicted unpublished %s result of %s (ended %s): more than %d kept",
			gone.Result, gone.Component, stamp(gone.Ended), MaxUnpublishedPerComponent))
	}
	p.Store.SetUnpublished(next)
	if err := p.Store.Save(p.Runner.State()); err != nil {
		p.log("server-status smart-tests: runner_error stage=state stderr=" + fmt.Sprintf("%q", cut(err.Error(), 1000)))
	}
	return ok
}

// flush publishes the kept results in order and stops at the first one the
// broker does not take. A result kept by an earlier run of the agent is read
// from its file; without the file it is rebuilt from the live topology and
// marked report_lost. A result is deleted only after it was published.
func (p *Publisher) flush(now time.Time) {
	if p.Out == nil {
		return
	}
	kept := p.Store.Unpublished()
	if !p.swept {
		p.swept = true
		p.sweepOrphans(kept)
	}
	if len(kept) == 0 {
		return
	}
	sent := 0
	for _, r := range kept {
		body, ok := p.bodies[resultKey(r)]
		if !ok {
			body, ok = p.readBody(r)
		}
		if !ok {
			var arrays []ArrayState
			if top, err := p.Runner.src.Topology(); err == nil {
				arrays = ArraysFor(top, r.Groups, p.SyncAction)
			}
			var err error
			if body, err = resultPayloadLost(r, arrays); err != nil {
				p.removeBody(r)
				sent++ // cannot be built: drop it rather than retry forever
				continue
			}
		}
		if err := p.Out.Result(r.Component, restamp(body, now)); err != nil {
			break
		}
		delete(p.bodies, resultKey(r))
		p.removeBody(r)
		sent++
	}
	if sent == 0 {
		return
	}
	p.Store.SetUnpublished(kept[sent:])
	if err := p.Store.Save(p.Runner.State()); err != nil {
		p.log("server-status smart-tests: runner_error stage=state stderr=" + fmt.Sprintf("%q", cut(err.Error(), 1000)))
	}
}

// restamp sets the at of a stored result payload to the publish time.
func restamp(body []byte, now time.Time) []byte {
	var d resultDoc
	if err := json.Unmarshal(body, &d); err != nil {
		return body
	}
	d.At = stamp(now)
	out, err := json.Marshal(d)
	if err != nil {
		return body
	}
	return out
}

// ---- stored result payloads ----

// fileComponent makes a component usable in a file name.
func fileComponent(c string) string {
	return strings.Map(func(r rune) rune {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '.', r == '_', r == '-':
			return r
		}
		return '_'
	}, c)
}

// bodyFile is the file of a kept result: <component>-<ended unix>.json.
func (p *Publisher) bodyFile(r Result) string {
	if p.ResultsDir == "" {
		return ""
	}
	return filepath.Join(p.ResultsDir, fmt.Sprintf("%s-%d.json", fileComponent(r.Component), r.Ended.Unix()))
}

// writeBody stores a result payload atomically (mode 0600, directory 0700).
func (p *Publisher) writeBody(r Result, body []byte) error {
	name := p.bodyFile(r)
	if name == "" {
		return nil
	}
	if err := os.MkdirAll(p.ResultsDir, 0o700); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(p.ResultsDir, "result-*.tmp")
	if err != nil {
		return err
	}
	_, werr := tmp.Write(body)
	cerr := tmp.Close()
	if err := cmp.Or(werr, cerr, os.Chmod(tmp.Name(), 0o600)); err != nil {
		os.Remove(tmp.Name())
		return err
	}
	if err := os.Rename(tmp.Name(), name); err != nil {
		os.Remove(tmp.Name())
		return err
	}
	return nil
}

// readBody reads the stored payload of a kept result. It is not ok when the
// file is missing or unreadable.
func (p *Publisher) readBody(r Result) ([]byte, bool) {
	name := p.bodyFile(r)
	if name == "" {
		return nil, false
	}
	b, err := os.ReadFile(name)
	if err != nil {
		return nil, false
	}
	var d resultDoc
	if json.Unmarshal(b, &d) != nil || d.Component != r.Component || d.V != panopticon.V {
		return nil, false
	}
	return b, true
}

func (p *Publisher) removeBody(r Result) {
	if name := p.bodyFile(r); name != "" {
		os.Remove(name)
	}
}

// sweepOrphans removes what no kept result refers to: temp files of a write
// that crashed and payload files whose state entry is gone.
func (p *Publisher) sweepOrphans(kept []Result) {
	if p.ResultsDir == "" {
		return
	}
	ents, err := os.ReadDir(p.ResultsDir)
	if err != nil {
		return
	}
	used := map[string]bool{}
	for _, r := range kept {
		used[filepath.Base(p.bodyFile(r))] = true
	}
	for _, e := range ents {
		n := e.Name()
		if e.IsDir() || used[n] {
			continue
		}
		if (strings.HasPrefix(n, "result-") && strings.HasSuffix(n, ".tmp")) || strings.HasSuffix(n, ".json") {
			os.Remove(filepath.Join(p.ResultsDir, n))
		}
	}
}

// publishState sends the state when it changed since the last publish.
func (p *Publisher) publishState(now time.Time) {
	if p.Out == nil {
		return
	}
	st := p.Runner.State()
	doc := stateDoc{V: panopticon.V, Enabled: true}
	if next := NextRun(p.Runner.cfg.Schedule, now, p.Runner.loc); !next.IsZero() {
		s := next.Format(time.RFC3339)
		doc.NextRun = &s
	}
	if st.Run != nil {
		run := &stateRun{ID: st.Run.ID, State: st.Run.State, Disks: []stateDisk{}}
		for _, d := range st.Run.Disks {
			sd := stateDisk{Component: d.Component, State: d.State, Reason: d.Reason, Result: d.Result}
			if d.State == StateTesting {
				pr := d.Progress
				sd.Progress = &pr
			}
			run.Disks = append(run.Disks, sd)
		}
		doc.Run = run
	}
	if msg := st.LastError; msg != "" {
		doc.LastError = &msg
	} else if p.pubErr != "" {
		msg := p.pubErr
		doc.LastError = &msg
	}
	cmp, err := json.Marshal(doc)
	if err != nil || bytes.Equal(cmp, p.lastState) {
		return
	}
	doc.At = stamp(now)
	body, err := json.Marshal(doc)
	if err != nil {
		return
	}
	if err := p.Out.State(body); err == nil {
		p.lastState = cmp
	}
}
