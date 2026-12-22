// Command server-status publishes host metrics to MQTT with Home Assistant discovery.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"log/syslog"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"sort"
	"syscall"
	"time"

	"github.com/giovi321/server-status/internal/collector"
	"github.com/giovi321/server-status/internal/command"
	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/control"
	"github.com/giovi321/server-status/internal/detect"
	"github.com/giovi321/server-status/internal/ident"
	"github.com/giovi321/server-status/internal/panopticon"
	"github.com/giovi321/server-status/internal/sink"
	"github.com/giovi321/server-status/internal/smarttest"
	"github.com/giovi321/server-status/internal/update"
	"github.com/giovi321/server-status/internal/version"
	"github.com/giovi321/server-status/internal/watchdog"
)

func main() {
	var (
		cfgPath  = flag.String("c", "", "path to YAML config file")
		once     = flag.Bool("once", false, "run one cycle then exit")
		dump     = flag.Bool("dump-detected", false, "print detected collectors and metrics as JSON, then exit")
		showVer  = flag.Bool("version", false, "print version and exit")
		loopSecs = flag.Int("interval", 60, "seconds between cycles")
		purge    = flag.Bool("purge", false, "clear this host's retained MQTT discovery and exit")
	)
	flag.StringVar(cfgPath, "config", "", "path to YAML config file")
	flag.Parse()

	if *showVer {
		fmt.Println(version.Version)
		return
	}
	if *cfgPath == "" {
		log.Fatal("missing -c/--config")
	}

	// A subcommand run from a shell has no systemd EnvironmentFile; read it
	// here, before the config expands its ${VAR} references.
	if flag.NArg() > 0 && readsEnvFile(flag.Arg(0)) {
		loadEnvFile(serviceEnvFile)
	}

	// Hash the file before loading it, so an edit that lands in between shows
	// as a change rather than going unnoticed.
	loadedRaw, _ := os.ReadFile(*cfgPath)
	loadedAt := time.Now()
	cfg, err := config.Load(*cfgPath)
	if err != nil {
		log.Fatalf("config: %v", err)
	}
	hostname, _ := os.Hostname()
	dev := ident.Identify(cfg, hostname)

	if flag.NArg() > 0 {
		switch flag.Arg(0) {
		case "maintenance":
			if err := runMaintenance(cfg, dev.Node, flag.Args()[1:]); err != nil {
				log.Fatalf("maintenance: %v", err)
			}
			return
		case "smart-tests":
			if err := runSmartTestsCLI(cfg, dev.Node, flag.Args()[1:]); err != nil {
				fmt.Fprintf(os.Stderr, "smart-tests: %v\n", err)
				os.Exit(1)
			}
			return
		case "peers":
			if err := runPeersCLI(cfg, dev.Node, flag.Args()[1:]); err != nil {
				fmt.Fprintf(os.Stderr, "peers: %v\n", err)
				os.Exit(1)
			}
			return
		case "storage":
			if err := runStorage(cfg); err != nil {
				fmt.Fprintf(os.Stderr, "storage: %v\n", err)
				os.Exit(1)
			}
			return
		default:
			log.Fatalf("unknown command %q", flag.Arg(0))
		}
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	cols := detect.Available(detect.All(cfg))

	if *dump {
		if err := detect.DumpJSON(os.Stdout, dev, detect.All(cfg), ctx); err != nil {
			log.Fatalf("dump: %v", err)
		}
		return
	}

	// The peer mesh runs only in the long-lived agent, not for -once or
	// -purge. It starts before the sinks connect: an observer's sinks may sit
	// inside the site it watches, and the watch must not wait for them.
	peersOn := false
	if !*once && !*purge {
		eng, err := startPeers(ctx, cfg, dev.Node)
		if err != nil {
			log.Printf("peers disabled: %v", err)
		} else if eng != nil {
			cols = append(cols, eng.Collector())
			peersOn = true
		}
	}

	refreshCh := make(chan struct{}, 1)
	disp := command.New()
	disp.Register("refresh", func(context.Context) command.Result {
		select {
		case refreshCh <- struct{}{}:
		default:
		}
		return command.Result{OK: true, Message: "refresh queued"}
	})
	disp.Register("restart", command.RestartHandler("server-status"))
	assetName := fmt.Sprintf("server-status-linux-%s", runtime.GOARCH)
	checker := update.NewChecker("https://api.github.com", cfg.Update.Repo, assetName,
		time.Duration(cfg.Update.CheckIntervalSeconds)*time.Second)
	disp.Register("update", command.Exclusive("update already in progress", func(ctx context.Context) command.Result {
		// Force a lookup: pressing Install must act on the release that exists
		// now, not on a cached answer up to check_interval_seconds old.
		rel, err := checker.Refresh(ctx)
		if err != nil {
			return command.Result{OK: false, Message: "check failed: " + err.Error()}
		}
		if rel.Version == version.Version {
			return command.Result{OK: true, Message: "already up to date (" + rel.Version + ")"}
		}
		self, err := os.Executable()
		if err != nil {
			return command.Result{OK: false, Message: "executable path: " + err.Error()}
		}
		if err := update.Apply(ctx, nil, rel, self); err != nil {
			return command.Result{OK: false, Message: "apply failed: " + err.Error()}
		}
		go command.RestartHandler("server-status")(context.Background())
		return command.Result{OK: true, Message: "updated to " + rel.Version + ", restarting"}
	}))

	// The Panopticon agent contract (off unless configured): what the agent
	// says about itself in the retained manifest and the lifecycle events.
	started := time.Now()
	pano := panopticon.Info{
		Node: dev.Node, Hostname: hostname, Kind: cfg.Panopticon.Kind, Parent: dev.Parent,
		Address: cfg.Panopticon.Address, Tags: cfg.Panopticon.Tags, Doc: cfg.Panopticon.Doc,
		Version: version.Version, Interval: time.Duration(*loopSecs) * time.Second,
		Started: started, Commands: disp.Names(),
	}
	if bt, ok := panopticon.BootTime(); ok {
		pano.Boot = bt
	}
	panoOn := cfg.Panopticon.Enabled

	// The config topic publishes the effective config, secrets removed.
	var panoConfig *panopticon.ConfigPublisher
	if panoOn {
		pano.Features = append(pano.Features, panopticon.FeatureConfig)
		absPath, err := filepath.Abs(*cfgPath)
		if err != nil {
			absPath = *cfgPath
		}
		panoConfig = &panopticon.ConfigPublisher{
			Config: cfg, Path: absPath, LoadedAt: loadedAt, LoadedSHA: panopticon.FileSHA(loadedRaw),
			Flags: map[string]string{"interval": fmt.Sprintf("%ds", *loopSecs)},
		}
	}

	// The container inventory topic needs the integration and Docker.
	var dockerCol *collector.Docker
	for _, c := range cols {
		if d, ok := c.(*collector.Docker); ok {
			dockerCol = d
		}
	}
	var panoContainers *panopticon.ContainerPublisher
	if panoOn && dockerCol != nil && collector.DockerBinary() != "" {
		pano.Features = append(pano.Features, "containers")
		panoContainers = &panopticon.ContainerPublisher{
			Docker:  panopticon.ExecDocker{Bin: collector.DockerBinary()},
			Labels:  cfg.Panopticon.ContainerLabels,
			Updates: dockerCol.Updates,
			Now:     time.Now,
		}
	}

	// The storage topology topic needs the integration and lsblk.
	var smartCol *collector.Smart
	for _, c := range cols {
		if sm, ok := c.(*collector.Smart); ok {
			smartCol = sm
		}
	}
	var panoStorage *panopticon.StoragePublisher
	if panoOn && collector.LsblkBinary() != "" {
		pano.Features = append(pano.Features, "storage")
		panoStorage = &panopticon.StoragePublisher{Sources: execStorage(), Now: time.Now}
		if smartCol != nil {
			panoStorage.Components = smartCol.Components
		}
	}

	// sinks holds the connected sinks; one that fails its first connect joins
	// later from a background retry.
	sinks := &sinkSet{}

	// Scheduled SMART self-tests (off unless smart_tests.enabled). They run
	// without Panopticon; the topics and the maintenance check need it.
	var smartPub *smarttest.Publisher
	smartOut := &smartTransport{sinks: sinks}
	var smartMaint *smarttest.MaintenanceState
	if cfg.SmartTests.Enabled && !*dump {
		if smartCol == nil {
			log.Print("smart_tests is enabled but smartctl is not available; self-tests stay off")
		} else {
			smartPub, smartMaint = newSmartTests(cfg, smartCol, smartOut, panoOn)
			smartPub.Register(disp)
			pano.Commands = disp.Names()
			pano.Features = panopticon.WithSmartTests(pano.Features, true)
		}
	}

	var configured []sink.Sink
	for _, sc := range cfg.Sinks {
		switch sc.Type {
		case "mqtt":
			mq := sink.NewMQTT(sc, dev, disp)
			if panoOn {
				mq.SetPanopticonPurge()
				if smartCol != nil {
					mq.SetPanopticonSmartPurge(func() []string { return smartComponentList(smartCol.Components()) })
				}
				if !*purge {
					mq.SetPanopticonManifest(func() ([]byte, error) { return pano.Manifest(time.Now()) })
					if smartPub != nil {
						mq.SetPanopticonSmart(smartPub.Connected)
						mq.SetPanopticonMaintenance(smartMaint.Set)
					}
					if panoConfig != nil {
						mq.SetPanopticonConfig(func() ([]byte, error) {
							body, _, err := panoConfig.Render()
							return body, err
						})
					}
				}
			}
			configured = append(configured, mq)
		case "webhook":
			configured = append(configured, sink.NewWebhook(sc))
		default:
			log.Printf("unknown sink type %q, skipping", sc.Type)
		}
	}
	if len(configured) == 0 {
		log.Fatal("no usable sinks configured")
	}

	// publishUpdateState pushes the update entity's state to every MQTT sink. It
	// never touches the network: it publishes whatever the checker already knows,
	// so the entity has an installed version from the first moment rather than
	// sitting unknown while GitHub is queried. It runs again when a sink joins.
	publishUpdateState := func() {
		latest, releaseURL := "", ""
		if rel, ok := checker.Cached(); ok {
			latest, releaseURL = rel.Version, rel.HTMLURL
		}
		for _, mq := range sinks.mqtt() {
			if err := mq.PublishAgentUpdate(version.Version, latest, releaseURL); err != nil {
				log.Printf("agent update state: %v", err)
			}
		}
	}

	// A sink that fails its first connect is retried in the background. With
	// no sink connected the agent stops, unless the peer watch runs.
	if err := connectSinks(ctx, sinks, configured, !*once && !*purge, peersOn, publishUpdateState); err != nil {
		log.Fatal(err)
	}
	defer func() {
		for _, sk := range sinks.list() {
			_ = sk.Close()
		}
	}()

	if *purge {
		snap := detect.Snapshot(ctx, dev, cols)
		for _, sk := range sinks.list() {
			if mq, ok := sk.(*sink.MQTT); ok {
				if err := mq.Purge(snap); err != nil {
					log.Printf("purge: %v", err)
				}
			}
		}
		log.Print("purged retained discovery; exiting")
		return
	}

	var ctrl *control.Server
	if cfg.Control.HTTP.Enabled {
		ctrl = control.NewServer(cfg.Control.HTTP, version.Version)
		if err := ctrl.Start(); err != nil {
			log.Printf("control server disabled: %v", err)
			ctrl = nil
		}
	}
	if ctrl != nil {
		ctrl.SetDispatcher(disp)
	}

	watchdog.Ready()
	if deadline, ok := watchdog.Deadline(); ok {
		if interval := time.Duration(*loopSecs) * time.Second; interval >= deadline {
			log.Printf("WARNING: -interval (%s) is >= the systemd watchdog deadline (%s); systemd will restart the agent every cycle. Raise WatchdogSec in the unit or lower -interval.", interval, deadline)
		}
	}

	publishUpdateState()

	cycle := func(force bool) {
		snap := detect.Snapshot(ctx, dev, cols)
		for _, sk := range sinks.list() {
			if err := sk.Publish(snap); err != nil {
				log.Printf("publish: %v", err)
			}
		}
		if ctrl != nil {
			ctrl.Update(snap)
		}
		watchdog.Ping()
		if panoConfig != nil {
			panoConfig.Publish = func(body []byte) error {
				var first error
				for _, mq := range sinks.mqtt() {
					if err := mq.PublishPanopticonConfig(body); err != nil && first == nil {
						first = err
					}
				}
				return first
			}
			func() {
				defer recoverCycle("config")
				if _, err := panoConfig.Cycle(force); err != nil {
					log.Printf("panopticon config: %v", err)
				}
			}()
		}
		if panoContainers != nil {
			panoContainers.Publish = func(body []byte) error {
				var first error
				for _, mq := range sinks.mqtt() {
					if err := mq.PublishPanopticonContainers(body); err != nil && first == nil {
						first = err
					}
				}
				return first
			}
			cctx, cancel := context.WithTimeout(ctx, 20*time.Second)
			func() {
				defer recoverCycle("containers")
				if _, err := panoContainers.Cycle(cctx); err != nil {
					log.Printf("panopticon containers: %v", err)
				}
			}()
			cancel()
		}
		if panoStorage != nil {
			panoStorage.Publish = func(body []byte) error {
				var first error
				for _, mq := range sinks.mqtt() {
					if err := mq.PublishPanopticonStorage(body); err != nil && first == nil {
						first = err
					}
				}
				return first
			}
			cctx, cancel := context.WithTimeout(ctx, 20*time.Second)
			func() {
				defer recoverCycle("storage")
				if _, err := panoStorage.Cycle(cctx, force); err != nil {
					log.Printf("panopticon storage: %v", err)
				}
			}()
			cancel()
		}
	}

	// panoEvent sends one lifecycle event to every connected MQTT sink.
	panoEvent := func(body []byte, err error) {
		if !panoOn || *once || err != nil {
			return
		}
		for _, mq := range sinks.mqtt() {
			if err := mq.PublishPanopticonEvent(body); err != nil {
				log.Printf("panopticon event: %v", err)
			}
		}
	}
	panoEvent(pano.StartEvent(time.Now()))

	cycle(false)
	if *once {
		return
	}

	if smartPub != nil {
		var hold func(context.Context)
		if panoOn && smartMaint != nil {
			seen := smartMaint.Seen()
			hold = func(ctx context.Context) { awaitMaintenance(ctx, seen, maintenanceGrace) }
		}
		go runSmartTests(ctx, smartPub, smarttest.TickInterval(cfg.SmartTests), hold)
	}

	// Resolve the latest release off the cycle, so a slow GitHub response can
	// delay neither a publish nor the watchdog ping.
	go func() {
		for {
			cctx, cancel := context.WithTimeout(ctx, time.Minute)
			if _, err := checker.Refresh(cctx); err != nil {
				log.Printf("release check: %v", err)
			}
			cancel()
			publishUpdateState()
			select {
			case <-ctx.Done():
				return
			case <-time.After(checker.Interval()):
			}
		}
	}()

	ticker := time.NewTicker(time.Duration(*loopSecs) * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			log.Print("shutting down")
			// Before the deferred Close publishes offline, so Panopticon
			// reads the offline as planned.
			if panoOn {
				panoEvent(panopticon.ShutdownEvent(time.Now(), panopticon.SystemStopping()))
			}
			return
		case <-ticker.C:
			cycle(false)
		case <-refreshCh:
			cycle(true)
		}
	}
}

// recoverCycle keeps a panic in a Panopticon cycle (a parser fed odd command
// output, say) from crashing the agent; it must be deferred.
func recoverCycle(name string) {
	if r := recover(); r != nil {
		log.Printf("panopticon %s: panic: %v", name, r)
	}
}

// execStorage returns the storage sources of the real system.
func execStorage() panopticon.ExecStorage {
	return panopticon.ExecStorage{
		LsblkBin: collector.LsblkBinary(), ZpoolBin: collector.ZpoolBinary(), ZfsBin: collector.ZfsBinary(),
	}
}

// runStorage collects the storage topology once and prints it as indented
// JSON. It needs no sink and no panopticon section.
func runStorage(cfg config.Config) error {
	if collector.LsblkBinary() == "" {
		return fmt.Errorf("lsblk not found")
	}
	// With smartctl, run one SMART collect so a disk's component matches what
	// the daemon publishes. It has its own bounded context; without smartctl
	// the components stay nil and the fallback names are used.
	var comps map[string]string
	if sm := collector.NewSmart(cfg); sm.Available() {
		sctx, scancel := context.WithTimeout(context.Background(), 60*time.Second)
		_, _ = sm.Collect(sctx)
		scancel()
		comps = sm.Components()
		if len(comps) == 0 {
			fmt.Fprintln(os.Stderr, "storage: smartctl returned no disks (usually not run as root); component falls back to serial, WWN or kernel name")
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	pl := panopticon.CollectStorage(ctx, execStorage(), comps, time.Now())
	out, err := json.MarshalIndent(pl, "", "  ")
	if err != nil {
		return err
	}
	fmt.Println(string(out))
	return nil
}

// runMaintenance publishes a planned-maintenance request for this node to
// every MQTT sink: "maintenance on [--for 2h] [--reason text]" or
// "maintenance off". It uses its own MQTT connection, so it works while the
// agent runs and does not disturb it.
func runMaintenance(cfg config.Config, node string, args []string) error {
	if !cfg.Panopticon.Enabled {
		return fmt.Errorf("the panopticon section of the config is not enabled")
	}
	body, err := panopticon.ParseMaintenance(args, time.Now())
	if err != nil {
		return err
	}
	sent := 0
	for _, sc := range cfg.Sinks {
		if sc.Type != "mqtt" {
			continue
		}
		topic := panopticon.MaintenanceTopic(sc.BaseTopic, node)
		if err := sink.PublishOnce(sc, "server-status-"+node+"-cli", topic, body, true); err != nil {
			return fmt.Errorf("%s:%d: %w", sc.Host, sc.Port, err)
		}
		sent++
	}
	if sent == 0 {
		return fmt.Errorf("no mqtt sink configured")
	}
	fmt.Println(string(body))
	return nil
}

// smartTransport sends the SMART topics through every connected MQTT sink.
type smartTransport struct{ sinks *sinkSet }

func (t *smartTransport) each(fn func(*sink.MQTT) error) error {
	var first error
	for _, mq := range t.sinks.mqtt() {
		if err := fn(mq); err != nil && first == nil {
			first = err
		}
	}
	return first
}

func (t *smartTransport) Result(component string, body []byte) error {
	return t.each(func(m *sink.MQTT) error { return m.PublishPanopticonSmartResult(component, body) })
}

func (t *smartTransport) Event(body []byte) error {
	return t.each(func(m *sink.MQTT) error { return m.PublishPanopticonSmartEvent(body) })
}

func (t *smartTransport) State(body []byte) error {
	return t.each(func(m *sink.MQTT) error { return m.PublishPanopticonSmartState(body) })
}

// smartSource gives the runner the live system.
type smartSource struct{ smart *collector.Smart }

func (s smartSource) Topology() (panopticon.StoragePayload, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	return panopticon.CollectStorage(ctx, execStorage(), s.smart.Components(), time.Now()), nil
}

func (s smartSource) SmartDisks() map[string]string { return s.smart.Components() }

// smartComponentList returns the distinct components of a kernel-name map,
// sorted.
func smartComponentList(m map[string]string) []string {
	seen := map[string]bool{}
	var out []string
	for _, c := range m {
		if c != "" && !seen[c] {
			seen[c] = true
			out = append(out, c)
		}
	}
	sort.Strings(out)
	return out
}

// newSmartTests builds the SMART self-test runner and its publisher. With
// Panopticon off the publisher has no transport and the maintenance check
// never sees a request.
func newSmartTests(cfg config.Config, sm *collector.Smart, out *smartTransport, panoOn bool) (*smarttest.Publisher, *smarttest.MaintenanceState) {
	maint := &smarttest.MaintenanceState{}
	busy := smarttest.SysBusy{}
	if panoOn {
		busy.MaintenanceOn = maint.On
	}
	store := &smarttest.FileStore{Dir: cfg.StateDir}
	r := smarttest.NewRunner(cfg.SmartTests, time.Local, smartSource{sm}, smarttest.ExecSmartctl{}, busy, store)
	var transport smarttest.Transport
	if panoOn {
		transport = out
	}
	pub := smarttest.NewPublisher(r, store, transport)
	pub.ResultsDir = filepath.Join(cfg.StateDir, "smart-results")
	if w, err := syslog.New(syslog.LOG_ERR|syslog.LOG_DAEMON, "server-status"); err == nil {
		pub.Syslog = func(line string) { _ = w.Err(line) }
	} else {
		log.Printf("smart tests: syslog unavailable: %v", err)
		pub.Syslog = func(line string) { log.Print(line) }
	}
	return pub, maint
}

// smartStepper is what the loop drives: the publisher.
type smartStepper interface {
	Tick(now time.Time)
	Wake() <-chan struct{}
}

// maintenanceGrace is how long the first step waits for the retained
// maintenance message. A node without a maintenance request has none to send.
const maintenanceGrace = 5 * time.Second

// awaitMaintenance returns when the maintenance message has arrived, the grace
// has passed or ctx ended, so no disk starts before the state is known.
func awaitMaintenance(ctx context.Context, seen <-chan struct{}, grace time.Duration) {
	t := time.NewTimer(grace)
	defer t.Stop()
	select {
	case <-seen:
	case <-t.C:
	case <-ctx.Done():
	}
}

// runSmartTests steps the SMART self-test runner until ctx ends. A panic in a
// step is recovered and the next tick carries on.
func runSmartTests(ctx context.Context, pub smartStepper, every time.Duration, hold func(context.Context)) {
	step := func() {
		defer recoverCycle("smart-tests")
		pub.Tick(time.Now())
	}
	if hold != nil {
		hold(ctx)
		if ctx.Err() != nil {
			return
		}
	}
	step()
	ticker := time.NewTicker(every)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			step()
		case <-pub.Wake():
			step()
		}
	}
}
