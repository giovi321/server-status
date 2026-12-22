package peer

import (
	"context"
	"errors"
	"fmt"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/giovi321/server-status/internal/config"
)

// The scenarios run two engines, observer-a (rank 1, serves the listener) and
// observer-b (rank 2, dials it), on one fake clock that moves a minute per
// step. In each step observer-b ticks first, so the view it posts reaches
// observer-a in the same step, then observer-a ticks.

var scKeys = Keys{Current: []byte(strings.Repeat("s", 32))}

// scScript drives one scenario. Every function is optional; the default is
// "works".
type scScript struct {
	probeFails func(observer string, min int, probe string) bool
	swapFails  func(min int) bool
	sendFails  func(observer string, min int) bool
	noPanTgt   bool          // no panopticon_target: panopticon never counts as up
	restartAt  int           // rebuild observer-a from its ledger before this step (0: never)
	dryRunA    bool          // observer-a runs in dry run
	intervalB  time.Duration // observer-b's peers.interval (0: a minute)
}

type scSent struct {
	min  int
	from string
	text string
}

type scenario struct {
	t      *testing.T
	clock  *fakeClock
	script scScript
	dirA   string
	srv    *httptest.Server

	mu   sync.Mutex
	a, b *Engine
	sent []scSent
	dryA []scSent // observer-a's "dry run:" log lines
}

func (s *scenario) minute() int { return int(s.clock.now().Sub(engT0) / time.Minute) }

func (s *scenario) engineA() *Engine {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.a
}

func (s *scenario) probeFactory(observer string) func(config.PeerProbe) (Probe, error) {
	return func(p config.PeerProbe) (Probe, error) {
		return &fnProbe{name: p.Name, fn: func(context.Context, string) error {
			if s.script.probeFails != nil && s.script.probeFails(observer, s.minute(), p.Name) {
				return errors.New("connection timed out")
			}
			return nil
		}}, nil
	}
}

func (s *scenario) send(observer string) func(context.Context, string) error {
	return func(_ context.Context, text string) error {
		m := s.minute()
		if s.script.sendFails != nil && s.script.sendFails(observer, m) {
			return errors.New("telegram: HTTP 502")
		}
		s.mu.Lock()
		s.sent = append(s.sent, scSent{min: m, from: observer, text: text})
		s.mu.Unlock()
		return nil
	}
}

func (s *scenario) cfg(name string, obs config.PeerObserver) config.PeersConfig {
	c := engCfg(name, obs)
	if s.script.noPanTgt {
		c.PanopticonTarget = ""
	}
	if name == "observer-a" && s.script.dryRunA {
		c.DryRun = true
	}
	if name == "observer-b" && s.script.intervalB > 0 {
		c.Interval = s.script.intervalB
	}
	return c
}

func (s *scenario) newA() *Engine {
	s.t.Helper()
	e, err := New(s.cfg("observer-a", config.PeerObserver{Name: "observer-b"}), "observer-a", s.dirA, Deps{
		Now:   s.clock.now,
		Probe: s.probeFactory("observer-a"),
		Send:  s.send("observer-a"),
		Logf: func(f string, a ...any) {
			if line := fmt.Sprintf(f, a...); strings.HasPrefix(line, "dry run: ") {
				s.mu.Lock()
				s.dryA = append(s.dryA, scSent{min: s.minute(), from: "observer-a", text: line})
				s.mu.Unlock()
			}
		},
	})
	if err != nil {
		s.t.Fatalf("New observer-a: %v", err)
	}
	return e
}

func newScenario(t *testing.T, script scScript) *scenario {
	t.Helper()
	s := &scenario{t: t, clock: &fakeClock{t: engT0}, script: script, dirA: t.TempDir()}
	l := &Listener{
		Keys:    scKeys,
		Self:    "observer-a",
		Allowed: []string{"observer-a", "observer-b"},
		Accept:  func(v View, at time.Time) View { return s.engineA().Accept(v, at) },
		Now:     s.clock.now,
		Logf:    func(string, ...any) {},
	}
	s.srv = httptest.NewServer(l.Handler())
	t.Cleanup(s.srv.Close)
	s.a = s.newA()
	b, err := New(s.cfg("observer-b", config.PeerObserver{Name: "observer-a", URL: s.srv.URL + "/"}), "observer-b", t.TempDir(), Deps{
		Now:   s.clock.now,
		Probe: s.probeFactory("observer-b"),
		Swap: func(ctx context.Context, url string, own View) (View, error) {
			if s.script.swapFails != nil && s.script.swapFails(s.minute()) {
				return View{}, errors.New("swap: dial tcp: i/o timeout")
			}
			return Swap(ctx, s.srv.Client(), url, scKeys, own, s.clock.now())
		},
		Send: s.send("observer-b"),
		Logf: func(string, ...any) {},
	})
	if err != nil {
		t.Fatalf("New observer-b: %v", err)
	}
	s.b = b
	return s
}

// run steps minutes 0..last.
func (s *scenario) run(last int) []scSent {
	for m := 0; m <= last; m++ {
		s.clock.set(engT0.Add(time.Duration(m) * time.Minute))
		if s.script.restartAt > 0 && m == s.script.restartAt {
			a := s.newA()
			s.mu.Lock()
			s.a = a
			s.mu.Unlock()
		}
		s.b.Tick(context.Background())
		s.engineA().Tick(context.Background())
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]scSent(nil), s.sent...)
}

// clk formats minute m as messages do.
func clk(m int) string {
	return engT0.Add(time.Duration(m) * time.Minute).In(time.Local).Format("15:04 MST")
}

func lines(ls ...string) string { return strings.Join(ls, "\n") }

func assertSent(t *testing.T, got, want []scSent) {
	t.Helper()
	ok := len(got) == len(want)
	for i := 0; ok && i < len(got); i++ {
		ok = got[i] == want[i]
	}
	if ok {
		return
	}
	var b strings.Builder
	fmt.Fprintf(&b, "got %d messages:\n", len(got))
	for _, m := range got {
		fmt.Fprintf(&b, "-- minute %d from %s\n%s\n", m.min, m.from, m.text)
	}
	fmt.Fprintf(&b, "want %d messages:\n", len(want))
	for _, m := range want {
		fmt.Fprintf(&b, "-- minute %d from %s\n%s\n", m.min, m.from, m.text)
	}
	t.Fatal(b.String())
}

// homeSite reports whether probe is one of home's site probes.
func homeSite(probe string) bool {
	return probe == "home" || probe == "tunnel" || probe == "panopticon"
}

func between(m, from, to int) bool { return m >= from && m <= to }

var (
	homePageBoth = lines(
		"Off-site watch: home down",
		"Since "+clk(1)+" (2 min)",
		"Down: observer-a, observer-b",
		"observer-a still reaches: observer-b, controls",
		"observer-b still reaches: observer-a, controls",
		"Event home-20260110T1201Z")
	homeRecoveryBoth = lines(
		"Off-site watch: home back up after 19 min",
		"Since "+clk(1)+" (19 min)",
		"Up: observer-a, observer-b",
		"observer-a still reaches: home, observer-b, panopticon, tunnel, controls",
		"observer-b still reaches: home, observer-a, panopticon, tunnel, controls",
		"Event home-20260110T1201Z-r")
)

// homeDownBoth fails home's site for both observers from minute 1 to 19.
func homeDownBoth(_ string, m int, probe string) bool {
	return homeSite(probe) && between(m, 1, 19)
}

func TestScenarioHomeDownBothSee(t *testing.T) {
	s := newScenario(t, scScript{probeFails: homeDownBoth})
	assertSent(t, s.run(26), []scSent{
		{3, "observer-a", homePageBoth},
		{20, "observer-a", homeRecoveryBoth},
	})
}

func TestScenarioFirstSenderCannotReachTelegram(t *testing.T) {
	s := newScenario(t, scScript{
		probeFails: homeDownBoth,
		sendFails:  func(o string, _ int) bool { return o == "observer-a" },
	})
	assertSent(t, s.run(26), []scSent{
		{6, "observer-b", lines(
			"Off-site watch: home down",
			"Since "+clk(1)+" (5 min)",
			"Down: observer-a, observer-b",
			"observer-a still reaches: observer-b, controls",
			"observer-b still reaches: observer-a, controls",
			"Event home-20260110T1201Z")},
		{23, "observer-b", lines(
			"Off-site watch: home back up after 19 min",
			"Since "+clk(1)+" (19 min)",
			"Up: observer-a, observer-b",
			"observer-a still reaches: home, observer-b, panopticon, tunnel, controls",
			"observer-b still reaches: home, observer-a, panopticon, tunnel, controls",
			"Event home-20260110T1201Z-r")},
	})
}

func TestScenarioPathProblem(t *testing.T) {
	onlyB := func(o string, m int, probe string) bool { return o == "observer-b" && homeSite(probe) && m >= 1 }
	t.Run("panopticon not up", func(t *testing.T) {
		s := newScenario(t, scScript{probeFails: onlyB, noPanTgt: true})
		assertSent(t, s.run(25), []scSent{
			{18, "observer-a", lines(
				"Off-site watch: path problem to home",
				"Since "+clk(1)+" (17 min)",
				"Down: observer-b",
				"Up: observer-a",
				"observer-a still reaches: home, observer-b, panopticon, tunnel, controls",
				"observer-b still reaches: observer-a, controls",
				"Event home-20260110T1201Z")},
		})
	})
	t.Run("panopticon up", func(t *testing.T) {
		s := newScenario(t, scScript{probeFails: onlyB})
		assertSent(t, s.run(25), nil)
	})
}

func TestScenarioLoneObserver(t *testing.T) {
	s := newScenario(t, scScript{probeFails: func(o string, m int, probe string) bool {
		if m < 1 {
			return false
		}
		if o == "observer-b" {
			return probe == "ctl"
		}
		return homeSite(probe)
	}})
	assertSent(t, s.run(14), []scSent{
		{8, "observer-a", lines(
			"Off-site watch: home down, seen by one observer",
			"Since "+clk(1)+" (7 min)",
			"Down: observer-a",
			"observer-a still reaches: observer-b, controls",
			"observer-b still reaches: home, observer-a, panopticon, tunnel",
			"Event home-20260110T1201Z")},
	})
}

func TestScenarioOwnLinkLoss(t *testing.T) {
	s := newScenario(t, scScript{
		probeFails: func(o string, m int, _ string) bool { return o == "observer-b" && between(m, 1, 10) },
		swapFails:  func(m int) bool { return between(m, 1, 10) },
	})
	assertSent(t, s.run(20), []scSent{
		{11, "observer-b", lines(
			"Off-site watch: observer-b was cut off from "+clk(1)+" to "+clk(11)+", its checks did not count",
			"Event observer-b-cutoff-20260110T1201Z")},
	})
}

func TestScenarioTunnelBetweenObserversDown(t *testing.T) {
	swapsDown := func(m int) bool { return m >= 1 }
	t.Run("panopticon up", func(t *testing.T) {
		s := newScenario(t, scScript{swapFails: swapsDown})
		assertSent(t, s.run(14), nil)
	})
	t.Run("panopticon not up", func(t *testing.T) {
		s := newScenario(t, scScript{swapFails: swapsDown, noPanTgt: true})
		assertSent(t, s.run(14), []scSent{
			{8, "observer-b", lines(
				"Off-site watch: observer-a down, seen by one observer",
				"Since "+clk(1)+" (7 min)",
				"Down: observer-b",
				"observer-b still reaches: home, panopticon, tunnel, controls",
				"Event observer-a-20260110T1201Z")},
			{8, "observer-a", lines(
				"Off-site watch: observer-b down, seen by one observer",
				"Since "+clk(1)+" (7 min)",
				"Down: observer-a",
				"observer-a still reaches: home, panopticon, tunnel, controls",
				"Event observer-b-20260110T1201Z")},
		})
	})
}

func TestScenarioPanopticonDownHomeUp(t *testing.T) {
	s := newScenario(t, scScript{probeFails: func(_ string, m int, probe string) bool {
		return probe == "panopticon" && m >= 1
	}})
	assertSent(t, s.run(12), []scSent{
		{3, "observer-a", lines(
			"Off-site watch: panopticon down, home, tunnel up",
			"Since "+clk(1)+" (2 min)",
			"Down: observer-a, observer-b",
			"observer-a still reaches: home, observer-b, tunnel, controls",
			"observer-b still reaches: home, observer-a, tunnel, controls",
			"Event panopticon-20260110T1201Z")},
	})
}

func TestScenarioRestartMidEvent(t *testing.T) {
	s := newScenario(t, scScript{probeFails: homeDownBoth, restartAt: 10})
	assertSent(t, s.run(26), []scSent{
		{3, "observer-a", homePageBoth},
		{20, "observer-a", homeRecoveryBoth},
	})
}

func TestScenarioDryRunFirstSenderDoesNotSuppress(t *testing.T) {
	// observer-a (rank 1) only logs; its records stay local, so observer-b,
	// which first sees "down" at minute 4, pages after its SenderWait.
	s := newScenario(t, scScript{probeFails: homeDownBoth, dryRunA: true})
	assertSent(t, s.run(26), []scSent{
		{6, "observer-b", lines(
			"Off-site watch: home down",
			"Since "+clk(1)+" (5 min)",
			"Down: observer-a, observer-b",
			"observer-a still reaches: observer-b, controls",
			"observer-b still reaches: observer-a, controls",
			"Event home-20260110T1201Z")},
		{23, "observer-b", lines(
			"Off-site watch: home back up after 19 min",
			"Since "+clk(1)+" (19 min)",
			"Up: observer-a, observer-b",
			"observer-a still reaches: home, observer-b, panopticon, tunnel, controls",
			"observer-b still reaches: home, observer-a, panopticon, tunnel, controls",
			"Event home-20260110T1201Z-r")},
	})
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.dryA) != 2 || s.dryA[0].min != 3 || !strings.HasPrefix(s.dryA[0].text, "dry run: Off-site watch: home down\n") ||
		s.dryA[1].min != 20 || !strings.HasPrefix(s.dryA[1].text, "dry run: Off-site watch: home back up after 19 min\n") {
		t.Fatalf("observer-a dry-run lines: %+v", s.dryA)
	}
}

func TestScenarioPathNoticeRecovery(t *testing.T) {
	// Only observer-b fails home, from minute 1 to 24: a notice at minute 18,
	// one recovery when observer-b reaches home again at minute 25.
	s := newScenario(t, scScript{noPanTgt: true, probeFails: func(o string, m int, probe string) bool {
		return o == "observer-b" && homeSite(probe) && between(m, 1, 24)
	}})
	assertSent(t, s.run(32), []scSent{
		{18, "observer-a", lines(
			"Off-site watch: path problem to home",
			"Since "+clk(1)+" (17 min)",
			"Down: observer-b",
			"Up: observer-a",
			"observer-a still reaches: home, observer-b, panopticon, tunnel, controls",
			"observer-b still reaches: observer-a, controls",
			"Event home-20260110T1201Z")},
		{25, "observer-a", lines(
			"Off-site watch: home back up after 24 min",
			"Since "+clk(1)+" (24 min)",
			"Up: observer-a, observer-b",
			"observer-a still reaches: home, observer-b, panopticon, tunnel, controls",
			"observer-b still reaches: home, observer-a, panopticon, tunnel, controls",
			"Event home-20260110T1201Z-r")},
	})
}

func TestScenarioLoneObserverRecovery(t *testing.T) {
	// observer-b abstains throughout; home fails for observer-a from minute 1
	// to 14: the lone page at minute 8, one recovery at minute 15.
	s := newScenario(t, scScript{probeFails: func(o string, m int, probe string) bool {
		if m < 1 {
			return false
		}
		if o == "observer-b" {
			return probe == "ctl"
		}
		return homeSite(probe) && m <= 14
	}})
	assertSent(t, s.run(22), []scSent{
		{8, "observer-a", lines(
			"Off-site watch: home down, seen by one observer",
			"Since "+clk(1)+" (7 min)",
			"Down: observer-a",
			"observer-a still reaches: observer-b, controls",
			"observer-b still reaches: home, observer-a, panopticon, tunnel",
			"Event home-20260110T1201Z")},
		{15, "observer-a", lines(
			"Off-site watch: home back up after 14 min",
			"Since "+clk(1)+" (14 min)",
			"Up: observer-a",
			"observer-a still reaches: home, observer-b, panopticon, tunnel, controls",
			"observer-b still reaches: home, observer-a, panopticon, tunnel",
			"Event home-20260110T1201Z-r")},
	})
}

func TestScenarioDifferentIntervalsNeverReadDown(t *testing.T) {
	// observer-b dials every 15s, observer-a ticks every 60s, so three of four
	// replies carry a view observer-b already holds. Neither side may read the
	// other down over ten minutes.
	s := newScenario(t, scScript{intervalB: 15 * time.Second})
	for sec := 0; sec <= 600; sec += 15 {
		s.clock.set(engT0.Add(time.Duration(sec) * time.Second))
		s.b.Tick(context.Background())
		if m, ok := findMetric(s.b.Metrics(), "observer-a", "reachable"); !ok || m.Value != true {
			t.Fatalf("observer-b reads observer-a %+v at %ds", m, sec)
		}
		if sec%60 == 0 {
			s.engineA().Tick(context.Background())
			if m, ok := findMetric(s.engineA().Metrics(), "observer-b", "reachable"); !ok || m.Value != true {
				t.Fatalf("observer-a reads observer-b %+v at %ds", m, sec)
			}
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.sent) != 0 {
		t.Fatalf("messages: %+v", s.sent)
	}
}

func TestScenarioDifferentIntervalsHomeDownStaysDown(t *testing.T) {
	// observer-b dials every 15s; observer-a is configured at 60s but its
	// cycle runs a little long (one tick per 62s, quantised to observer-b's
	// steps), so its view is sometimes 75s old while observer-b's stale cutoff
	// is 45s. Home is down for both from minute 1. observer-b must reach
	// "down" once observer-a's down view arrives and never fall back to
	// down_single because observer-a's unchanged view went stale.
	s := newScenario(t, scScript{intervalB: 15 * time.Second, probeFails: homeDownBoth})
	nextA := 0
	firstDown := -1
	for sec := 0; sec <= 900; sec += 15 {
		s.clock.set(engT0.Add(time.Duration(sec) * time.Second))
		s.b.Tick(context.Background())
		m, _ := findMetric(s.b.Metrics(), "home", "verdict")
		switch {
		case m.Value == string(VerdictDownSingle):
			t.Fatalf("observer-b home verdict down_single at %ds", sec)
		case m.Value == string(VerdictDown) && firstDown < 0:
			firstDown = sec
		case firstDown >= 0 && m.Value != string(VerdictDown) && sec < 20*60:
			t.Fatalf("observer-b home verdict %v at %ds after down at %ds", m.Value, sec, firstDown)
		}
		if sec >= nextA {
			s.engineA().Tick(context.Background())
			nextA += 62
		}
	}
	// observer-a ticks at 75s, 135s, 195s: down at 195s, seen by observer-b
	// at its next step.
	if firstDown != 210 {
		t.Fatalf("observer-b first down at %ds, want 210s", firstDown)
	}
}

// pathHeldScenario runs a path event on home where only downSide fails it,
// from minute 1 to 34, with no Panopticon target, and returns the messages up
// to minute 42.
func pathHeldScenario(t *testing.T, downSide string, script scScript) []scSent {
	t.Helper()
	script.noPanTgt = true
	script.probeFails = func(o string, m int, probe string) bool {
		return o == downSide && homeSite(probe) && between(m, 1, 34)
	}
	return newScenario(t, script).run(42)
}

func TestScenarioPathDownSideRestartHoldsRecovery(t *testing.T) {
	// observer-a is the down side and restarts at minute 20: its tracker
	// starts unknown, so for a few minutes only observer-b counts, and sees
	// home up. That partial up must neither recover nor open a new episode.
	got := pathHeldScenario(t, "observer-a", scScript{restartAt: 20})
	assertSent(t, got, []scSent{
		{18, "observer-a", lines(
			"Off-site watch: path problem to home",
			"Since "+clk(1)+" (17 min)",
			"Down: observer-a",
			"Up: observer-b",
			"observer-a still reaches: observer-b, controls",
			"observer-b still reaches: home, observer-a, panopticon, tunnel, controls",
			"Event home-20260110T1201Z")},
		{35, "observer-a", lines(
			"Off-site watch: home back up after 34 min",
			"Since "+clk(1)+" (34 min)",
			"Up: observer-a, observer-b",
			"observer-a still reaches: home, observer-b, panopticon, tunnel, controls",
			"observer-b still reaches: home, observer-a, panopticon, tunnel, controls",
			"Event home-20260110T1201Z-r")},
	})
}

func TestScenarioPathDownSideStaleHoldsRecovery(t *testing.T) {
	// observer-b is the down side; swaps fail from minute 20 to 23, so each
	// side's copy of the other's view goes stale and observer-a alone sees
	// home up. That partial up must neither recover nor open a new episode.
	got := pathHeldScenario(t, "observer-b", scScript{swapFails: func(m int) bool { return between(m, 20, 23) }})
	assertSent(t, got, []scSent{
		{18, "observer-a", lines(
			"Off-site watch: path problem to home",
			"Since "+clk(1)+" (17 min)",
			"Down: observer-b",
			"Up: observer-a",
			"observer-a still reaches: home, observer-b, panopticon, tunnel, controls",
			"observer-b still reaches: observer-a, controls",
			"Event home-20260110T1201Z")},
		{35, "observer-a", lines(
			"Off-site watch: home back up after 34 min",
			"Since "+clk(1)+" (34 min)",
			"Up: observer-a, observer-b",
			"observer-a still reaches: home, observer-b, panopticon, tunnel, controls",
			"observer-b still reaches: home, observer-a, panopticon, tunnel, controls",
			"Event home-20260110T1201Z-r")},
	})
}
