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
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/panopticon"
)

// MaxResultBytes caps a result payload.
const MaxResultBytes = 64 << 10

// resultSections are the top-level sections of `smartctl --json -x` that go
// into a result payload. ata_smart_data is cut to its self_test part and
// smartctl to its exit_status.
var resultSections = []string{
	"device", "model_name", "serial_number", "firmware_version", "user_capacity", "rotation_rate",
	"smart_status", "temperature", "power_on_time", "power_cycle_count", "ata_smart_attributes",
	"ata_smart_data", "ata_smart_self_test_log", "ata_smart_error_log",
	"nvme_smart_health_information_log", "nvme_self_test_log", "nvme_error_information_log", "smartctl",
}

// errorLogs are the sections the cap cuts first; their tables keep the 8
// newest entries even below the cap.
var errorLogs = []string{"ata_smart_error_log", "nvme_error_information_log"}

// selfTestLogs are cut to their 10 newest entries when the payload is still
// over the cap.
var selfTestLogs = []string{"ata_smart_self_test_log", "nvme_self_test_log"}

const (
	errorLogKeep    = 8
	selfTestLogKeep = 10
)

// ArrayMember is one member of an array in a result payload.
type ArrayMember struct {
	Device string `json:"device"`
	Serial string `json:"serial"`
	Role   string `json:"role"`
}

// ArrayState is one redundancy group of a disk at the time of its result.
type ArrayState struct {
	Name       string        `json:"name"`
	Level      string        `json:"level"`
	State      string        `json:"state"`
	SyncAction string        `json:"sync_action,omitempty"`
	Members    []ArrayMember `json:"members"`
}

type resultDoc struct {
	V             int                        `json:"v"`
	Run           string                     `json:"run"`
	Component     string                     `json:"component"`
	Device        string                     `json:"device"`
	Serial        string                     `json:"serial"`
	Model         string                     `json:"model"`
	Groups        []string                   `json:"groups"`
	Type          string                     `json:"type"`
	Started       string                     `json:"started"`
	Ended         string                     `json:"ended"`
	Result        string                     `json:"result"`
	Detail        string                     `json:"detail"`
	LBAFirstError *int64                     `json:"lba_first_error"`
	PowerOnHours  int64                      `json:"power_on_hours"`
	Retries       int                        `json:"retries"`
	Smartctl      map[string]json.RawMessage `json:"smartctl"`
	Arrays        []ArrayState               `json:"arrays"`
	// ReportLost is set when the smartctl report of the result was lost (the
	// agent restarted and the stored payload was gone); smartctl is then
	// empty and arrays are rebuilt from the live topology.
	ReportLost bool   `json:"report_lost,omitempty"`
	At         string `json:"at"`
}

func stamp(t time.Time) string {
	if t.IsZero() {
		return ""
	}
	return t.UTC().Format(time.RFC3339)
}

// ResultPayload renders the retained result of one disk. report is the full
// `smartctl --json -x` output read right after the test (nil when there is
// none). The payload is capped at MaxResultBytes: the error logs are cut
// first, then the self-test log to its 10 newest entries. A report that is
// still too large after both is reduced to the identity sections. The
// payload's at is the end of the test here; the Publisher stamps the publish
// time when it sends the result.
func ResultPayload(r Result, report json.RawMessage, arrays []ArrayState) ([]byte, error) {
	return resultPayload(r, report, arrays, false)
}

// resultPayloadLost renders a result whose smartctl report is gone: the
// report is empty and report_lost is true, so a reader can tell it from a
// drive that reported nothing.
func resultPayloadLost(r Result, arrays []ArrayState) ([]byte, error) {
	return resultPayload(r, nil, arrays, true)
}

func resultPayload(r Result, report json.RawMessage, arrays []ArrayState, lost bool) ([]byte, error) {
	sections, err := reportSections(report)
	if err != nil {
		return nil, err
	}
	doc := resultDoc{V: panopticon.V, Run: r.Run, Component: r.Component, Device: r.Device, Serial: r.Serial,
		Model: r.Model, Groups: append([]string{}, r.Groups...), Type: r.Type, Started: stamp(r.Started),
		Ended: stamp(r.Ended), Result: r.Result, Detail: r.Detail, LBAFirstError: r.LBAFirstError,
		PowerOnHours: r.PowerOnHours, Retries: r.Retries, Smartctl: map[string]json.RawMessage{},
		Arrays: arrays, ReportLost: lost, At: stamp(r.Ended)}
	if doc.Arrays == nil {
		doc.Arrays = []ArrayState{}
	}
	render := func() ([]byte, error) {
		doc.Smartctl = map[string]json.RawMessage{}
		for k, v := range sections {
			b, err := json.Marshal(v)
			if err != nil {
				return nil, err
			}
			doc.Smartctl[k] = b
		}
		return json.Marshal(doc)
	}
	body, err := render()
	if err != nil || len(body) <= MaxResultBytes {
		return body, err
	}
	for _, k := range errorLogs { // 1. the error logs lose their entries, keeping their counts
		if v, ok := sections[k]; ok {
			sections[k] = dropTables(v)
		}
	}
	if body, err = render(); err != nil || len(body) <= MaxResultBytes {
		return body, err
	}
	for _, k := range selfTestLogs { // 2. the self-test log keeps its 10 newest entries
		if v, ok := sections[k]; ok {
			sections[k] = trimTables(v, selfTestLogKeep)
		}
	}
	if body, err = render(); err != nil || len(body) <= MaxResultBytes {
		return body, err
	}
	keep := map[string]bool{"device": true, "model_name": true, "serial_number": true, "firmware_version": true,
		"smart_status": true, "power_on_time": true, "smartctl": true}
	for k := range sections { // 3. last resort: identity and status only
		if !keep[k] {
			delete(sections, k)
		}
	}
	body, err = render()
	if err == nil && len(body) > MaxResultBytes {
		return nil, fmt.Errorf("result payload for %s is %d bytes after cutting, cap is %d", r.Component, len(body), MaxResultBytes)
	}
	return body, err
}

// reportSections parses a smartctl report and keeps the published sections.
func reportSections(report json.RawMessage) (map[string]any, error) {
	out := map[string]any{}
	if len(bytes.TrimSpace(report)) == 0 {
		return out, nil
	}
	dec := json.NewDecoder(bytes.NewReader(report))
	dec.UseNumber()
	var all map[string]any
	if err := dec.Decode(&all); err != nil {
		return nil, fmt.Errorf("smartctl report: %w", err)
	}
	for _, k := range resultSections {
		v, ok := all[k]
		if !ok {
			continue
		}
		switch k {
		case "ata_smart_data":
			m, _ := v.(map[string]any)
			st, ok := m["self_test"]
			if !ok {
				continue
			}
			v = map[string]any{"self_test": st}
		case "smartctl":
			m, _ := v.(map[string]any)
			st, ok := m["exit_status"]
			if !ok {
				continue
			}
			v = map[string]any{"exit_status": st}
		}
		out[k] = v
	}
	for _, k := range errorLogs {
		if v, ok := out[k]; ok {
			out[k] = trimTables(v, errorLogKeep)
		}
	}
	return out, nil
}

// trimTables keeps the first n entries of every "table" list below v. smartctl
// lists the newest entry first.
func trimTables(v any, n int) any {
	switch x := v.(type) {
	case map[string]any:
		for k, e := range x {
			if l, ok := e.([]any); ok && k == "table" {
				if len(l) > n {
					x[k] = l[:n]
				}
				continue
			}
			x[k] = trimTables(e, n)
		}
	}
	return v
}

// dropTables removes every "table" list below v.
func dropTables(v any) any {
	if x, ok := v.(map[string]any); ok {
		for k, e := range x {
			if _, isList := e.([]any); isList && k == "table" {
				delete(x, k)
				continue
			}
			x[k] = dropTables(e)
		}
	}
	return v
}

// ArraysFor describes the redundancy groups of a disk, from the storage
// topology. groups are the ids in Result.Groups; ids the topology does not
// hold are left out. syncAction returns the sync action of an md array (nil
// reads /sys/block/<name>/md/sync_action).
func ArraysFor(p panopticon.StoragePayload, groups []string, syncAction func(name string) string) []ArrayState {
	out := []ArrayState{}
	if syncAction == nil {
		syncAction = sysSyncAction
	}
	byID := make(map[string]panopticon.StorageDevice, len(p.Devices))
	for _, d := range p.Devices {
		byID[d.ID] = d
	}
	// disk walks up from a device to the disk below it.
	var disk func(id string, seen map[string]bool) (panopticon.StorageDevice, bool)
	disk = func(id string, seen map[string]bool) (panopticon.StorageDevice, bool) {
		d, ok := byID[id]
		if !ok || seen[id] {
			return panopticon.StorageDevice{}, false
		}
		seen[id] = true
		if d.Type == "disk" {
			return d, true
		}
		for _, par := range d.Parents {
			if dd, ok := disk(par, seen); ok {
				return dd, true
			}
		}
		return panopticon.StorageDevice{}, false
	}
	member := func(id, role string) ArrayMember {
		m := ArrayMember{Device: id, Role: role}
		if d, ok := disk(id, map[string]bool{}); ok {
			m.Device, m.Serial = d.ID, d.Serial
		}
		return m
	}
	for _, g := range groups {
		d, ok := byID[g]
		if !ok {
			continue
		}
		a := ArrayState{Name: g, Members: []ArrayMember{}}
		switch {
		case d.MD != nil:
			a.Level, a.State, a.SyncAction = d.MD.Level, d.MD.State, syncAction(g)
			for _, m := range d.MD.Members {
				a.Members = append(a.Members, member(m.ID, m.Role))
			}
		case d.Type == "vdev":
			a.Level = d.Vdev
			if d.ZFS != nil {
				a.State = d.ZFS.State
			}
			for _, z := range p.ZFSDevices {
				if z.Vdev == g && z.ID != "" {
					a.Members = append(a.Members, member(z.ID, strings.ToLower(z.State)))
				}
			}
		default:
			continue
		}
		out = append(out, a)
	}
	return out
}

// sysSyncAction reads the sync action of an md array.
func sysSyncAction(name string) string {
	if !ValidDeviceName(name) {
		return ""
	}
	b, err := os.ReadFile(filepath.Join("/sys/block", name, "md", "sync_action"))
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

// ---- events and state ----

type eventDoc struct {
	V         int            `json:"v"`
	Event     string         `json:"event"`
	At        string         `json:"at"`
	Run       string         `json:"run,omitempty"`
	Component string         `json:"component,omitempty"`
	Device    string         `json:"device,omitempty"`
	Type      string         `json:"type,omitempty"`
	Estimate  *int           `json:"estimate,omitempty"` // seconds
	Reason    string         `json:"reason,omitempty"`
	Detail    string         `json:"detail,omitempty"`
	Result    string         `json:"result,omitempty"`
	Disks     []string       `json:"disks,omitempty"`
	Counts    map[string]int `json:"counts,omitempty"`
	Stage     string         `json:"stage,omitempty"`
	Command   string         `json:"command,omitempty"`
	Exit      *int           `json:"exit,omitempty"`
	Stderr    string         `json:"stderr,omitempty"`
}

func eventPayload(e Event) ([]byte, error) {
	d := eventDoc{V: panopticon.V, Event: e.Kind, At: stamp(e.At), Run: e.Run, Component: e.Component,
		Device: e.Device, Type: e.Type, Reason: e.Reason, Detail: e.Detail, Result: e.Outcome, Disks: e.Disks,
		Counts: e.Counts, Stage: e.Stage, Command: e.Command, Stderr: e.Stderr}
	if e.Estimate > 0 {
		s := int(e.Estimate / time.Second)
		d.Estimate = &s
	}
	if e.Command != "" {
		x := e.Exit
		d.Exit = &x
	}
	return json.Marshal(d)
}

type stateDisk struct {
	Component string `json:"component"`
	State     string `json:"state"`
	Progress  *int   `json:"progress,omitempty"`
	Reason    string `json:"reason,omitempty"`
	Result    string `json:"result,omitempty"`
}

type stateRun struct {
	ID    string      `json:"id"`
	State string      `json:"state"`
	Disks []stateDisk `json:"disks"`
}

type stateDoc struct {
	V         int       `json:"v"`
	Enabled   bool      `json:"enabled"`
	NextRun   *string   `json:"next_run"`
	Run       *stateRun `json:"run"`
	LastError *string   `json:"last_error"`
	At        string    `json:"at"`
}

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

	mu        sync.Mutex
	wake      chan struct{}
	resync    bool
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
	p.mu.Lock()
	p.resync = true
	p.mu.Unlock()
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
	if p.resync {
		p.resync, p.lastState = false, nil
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

// ---- maintenance topic ----

// MaintenanceState follows the node's retained maintenance request. It is
// fed by the maintenance topic; without Panopticon nothing feeds it and On is
// always false.
type MaintenanceState struct {
	// Now gives the time; time.Now when nil.
	Now func() time.Time

	mu    sync.Mutex
	on    bool
	until time.Time
}

// Set reads the payload of the maintenance topic. An empty payload (the
// request was cleared) and one that cannot be read both mean off; a payload
// of a newer contract is ignored.
func (m *MaintenanceState) Set(payload []byte) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(bytes.TrimSpace(payload)) == 0 {
		m.on = false
		return
	}
	var req panopticon.Maintenance
	if err := json.Unmarshal(payload, &req); err != nil {
		m.on = false
		return
	}
	if req.V > panopticon.V {
		return
	}
	m.on, m.until = req.On, time.Time{}
	if req.Until != "" {
		if t, err := time.Parse(time.RFC3339, req.Until); err == nil {
			m.until = t
		}
	}
}

// On reports whether maintenance is on now: requested, and not past its end.
func (m *MaintenanceState) On() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.on {
		return false
	}
	now := time.Now
	if m.Now != nil {
		now = m.Now
	}
	return m.until.IsZero() || now().Before(m.until)
}
