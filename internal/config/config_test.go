package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestExpandEnv(t *testing.T) {
	t.Setenv("TEST_MQTT_PASSWORD", "s3cret")
	got := string(ExpandEnv([]byte("password: ${TEST_MQTT_PASSWORD}")))
	if got != "password: s3cret" {
		t.Fatalf("got %q", got)
	}
	// Unset variables expand to empty, and a literal $ that is not ${...} is left alone.
	if string(ExpandEnv([]byte("a: ${NOPE} b: $5"))) != "a:  b: $5" {
		t.Fatalf("unexpected expansion: %q", ExpandEnv([]byte("a: ${NOPE} b: $5")))
	}
}

func TestLoadAppliesDefaults(t *testing.T) {
	t.Setenv("TEST_MQTT_PASSWORD", "s3cret")
	cfg, err := Load("testdata/minimal.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Node != "host1" {
		t.Fatalf("node: %q", cfg.Node)
	}
	if cfg.Hierarchy != "grouped" {
		t.Fatalf("default hierarchy: %q", cfg.Hierarchy)
	}
	if len(cfg.Sinks) != 1 {
		t.Fatalf("sinks: %d", len(cfg.Sinks))
	}
	s := cfg.Sinks[0]
	if s.Host != "192.0.2.10" || s.Port != 1883 {
		t.Fatalf("host/port: %q/%d", s.Host, s.Port)
	}
	if s.Password != "s3cret" {
		t.Fatalf("password not interpolated: %q", s.Password)
	}
	if s.BaseTopic != "server-status" || s.DiscoveryPrefix != "homeassistant" {
		t.Fatalf("topic defaults: %q/%q", s.BaseTopic, s.DiscoveryPrefix)
	}
}

func TestSmartAttributesDefault(t *testing.T) {
	t.Setenv("TEST_MQTT_PASSWORD", "x")
	cfg, err := Load("testdata/disks.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.SmartAttributes != "curated" {
		t.Fatalf("default smart_attributes: %q", cfg.SmartAttributes)
	}
}

func TestLoadDisksAliasMap(t *testing.T) {
	t.Setenv("TEST_MQTT_PASSWORD", "x")
	cfg, err := Load("testdata/disks.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Disks["WD-WMC4N1234567"] != "Parity" {
		t.Fatalf("alias: %q", cfg.Disks["WD-WMC4N1234567"])
	}
	if got := cfg.DiskName("WD-WMC4N1234567", "sda"); got != "Parity" {
		t.Fatalf("DiskName alias: %q", got)
	}
	if got := cfg.DiskName("UNKNOWN", "sdb"); got != "sdb" {
		t.Fatalf("DiskName fallback: %q", got)
	}
}

func TestLoadRsnapshot(t *testing.T) {
	t.Setenv("TEST_MQTT_PASSWORD", "x")
	cfg, err := Load("testdata/rsnapshot.yaml")
	if err != nil {
		t.Fatal(err)
	}
	r := cfg.Rsnapshot
	if r.StuckAfter != "6h" || r.Margin != "4h" {
		t.Fatalf("stuck_after/margin: %q/%q", r.StuckAfter, r.Margin)
	}
	if len(r.Configs) != 2 {
		t.Fatalf("configs: %d", len(r.Configs))
	}
	if r.Configs[0].Path != "/etc/rsnapshot.conf" || r.Configs[0].Name != "" {
		t.Fatalf("configs[0]: %+v", r.Configs[0])
	}
	e := r.Configs[1]
	if e.Path != "/etc/rsnapshot-host1.conf" || e.Name != "host1" {
		t.Fatalf("configs[1]: %+v", e)
	}
	if e.MaxAge["daily"] != "26h" || e.MaxAge["weekly"] != "200h" {
		t.Fatalf("max_age: %+v", e.MaxAge)
	}
}

func TestRsnapshotDefaults(t *testing.T) {
	t.Setenv("TEST_MQTT_PASSWORD", "x")
	cfg, err := Load("testdata/minimal.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Rsnapshot.StuckAfter != "12h" || cfg.Rsnapshot.Margin != "8h" {
		t.Fatalf("rsnapshot defaults: %q/%q", cfg.Rsnapshot.StuckAfter, cfg.Rsnapshot.Margin)
	}
	if len(cfg.Rsnapshot.Configs) != 0 {
		t.Fatalf("configs should default empty: %+v", cfg.Rsnapshot.Configs)
	}
}

func TestLoadWebhookAndControl(t *testing.T) {
	t.Setenv("TEST_MQTT_PASSWORD", "s3cret")
	cfg, err := Load("testdata/webhook.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.Sinks) != 2 {
		t.Fatalf("sinks: %d", len(cfg.Sinks))
	}
	wh := cfg.Sinks[1]
	if wh.Type != "webhook" || wh.URL != "https://n8n.example/webhook/ss" || wh.Token != "s3cret" || !wh.OnChange {
		t.Fatalf("webhook: %+v", wh)
	}
	if !cfg.Control.HTTP.Enabled || cfg.Control.HTTP.Port != 9971 || cfg.Control.HTTP.Token != "s3cret" {
		t.Fatalf("control http: %+v", cfg.Control.HTTP)
	}
}

func TestPanopticonOffByDefault(t *testing.T) {
	t.Setenv("TEST_MQTT_PASSWORD", "x")
	cfg, err := Load("testdata/minimal.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Panopticon.Enabled {
		t.Fatal("panopticon must be off unless the config enables it")
	}
	if len(cfg.Panopticon.ContainerLabels) != 0 {
		t.Fatalf("default container_labels %v", cfg.Panopticon.ContainerLabels)
	}
	if cfg.Panopticon.Kind != "host" {
		t.Fatalf("default kind %q", cfg.Panopticon.Kind)
	}
}

func TestPanopticonSection(t *testing.T) {
	cfg, err := Load("testdata/panopticon.yaml")
	if err != nil {
		t.Fatal(err)
	}
	p := cfg.Panopticon
	if !p.Enabled || p.Kind != "vm" || p.Address != "192.0.2.10" || p.Doc != "docs/hosts/web-vm.md" ||
		len(p.Tags) != 2 || p.Tags[1] != "edge" ||
		len(p.ContainerLabels) != 2 || p.ContainerLabels[1] != "traefik.*" {
		t.Fatalf("panopticon %+v", p)
	}
}

func TestPanopticonRejectsUnknownKind(t *testing.T) {
	if _, err := Load("testdata/panopticon-badkind.yaml"); err == nil {
		t.Fatal("kind site accepted")
	}
}

func loadInline(t *testing.T, body string) (Config, error) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte("node: host1\n"+body), 0o600); err != nil {
		t.Fatal(err)
	}
	return Load(path)
}

func TestSmartTestsDefaults(t *testing.T) {
	cfg, err := Load("testdata/minimal.yaml")
	if err != nil {
		t.Fatal(err)
	}
	s := cfg.SmartTests
	if s.Enabled {
		t.Fatal("smart tests must be off when the block is absent")
	}
	if s.Type != "long" || s.Schedule.Every != "monthly" || s.Schedule.Day != "1" ||
		s.Schedule.Window != "01:00-05:00" || s.Disks != "all" || s.MaxParallel != 0 ||
		s.Stagger != 30*time.Second || s.PollInterval != 10*time.Minute || s.RunLimit != 7*24*time.Hour {
		t.Fatalf("defaults %+v", s)
	}
	if len(s.Arrays) != 0 || len(s.Exclude) != 0 {
		t.Fatalf("default lists %+v", s)
	}
	if cfg.StateDir != "/var/lib/server-status" {
		t.Fatalf("state_dir default %q", cfg.StateDir)
	}
}

func TestSmartTestsBlockWithoutEnabledStaysOff(t *testing.T) {
	cfg, err := loadInline(t, "smart_tests:\n  type: short\n")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.SmartTests.Enabled || cfg.SmartTests.Type != "short" {
		t.Fatalf("%+v", cfg.SmartTests)
	}
}

func TestSmartTestsSection(t *testing.T) {
	cfg, err := Load("testdata/smart-tests.yaml")
	if err != nil {
		t.Fatal(err)
	}
	s := cfg.SmartTests
	if !s.Enabled || s.Type != "short" || s.Schedule.Every != "weekly" || s.Schedule.Day != "wed" ||
		s.Schedule.Window != "22:00-02:30" || s.Disks != "arrays" ||
		len(s.Arrays) != 2 || s.Arrays[1] != "tank" || len(s.Exclude) != 2 || s.Exclude[0] != "ABC123" ||
		s.MaxParallel != 2 || s.Stagger != 45*time.Second || s.PollInterval != 5*time.Minute ||
		s.RunLimit != 72*time.Hour {
		t.Fatalf("section %+v", s)
	}
	if cfg.StateDir != "/var/lib/host1-state" {
		t.Fatalf("state_dir %q", cfg.StateDir)
	}
}

func TestSmartTestsDurations(t *testing.T) {
	cfg, err := loadInline(t, "smart_tests:\n  stagger: 30s\n  poll_interval: 10m\n  run_limit: 7d\n")
	if err != nil {
		t.Fatal(err)
	}
	s := cfg.SmartTests
	if s.Stagger != 30*time.Second || s.PollInterval != 10*time.Minute || s.RunLimit != 7*24*time.Hour {
		t.Fatalf("%+v", s)
	}
}

func TestSmartTestsInvalid(t *testing.T) {
	cases := []struct {
		name, body, key string
	}{
		{"type", "smart_tests:\n  type: medium\n", "smart_tests.type"},
		{"every", "smart_tests:\n  schedule:\n    every: daily\n", "smart_tests.schedule.every"},
		{"disks", "smart_tests:\n  disks: some\n", "smart_tests.disks"},
		{"day high", "smart_tests:\n  schedule:\n    day: 29\n", "smart_tests.schedule.day"},
		{"day zero", "smart_tests:\n  schedule:\n    day: 0\n", "smart_tests.schedule.day"},
		{"window", "smart_tests:\n  schedule:\n    window: \"night\"\n", "smart_tests.schedule.window"},
		{"window hour", "smart_tests:\n  schedule:\n    window: \"01:00-25:00\"\n", "smart_tests.schedule.window"},
		{"window equal", "smart_tests:\n  schedule:\n    window: \"03:00-03:00\"\n", "smart_tests.schedule.window"},
		{"stagger zero", "smart_tests:\n  stagger: 0s\n", "smart_tests.stagger"},
		{"poll_interval zero days", "smart_tests:\n  poll_interval: 0d\n", "smart_tests.poll_interval"},
		{"run_limit overflow", "smart_tests:\n  run_limit: 106752d\n", "smart_tests.run_limit"},
		{"run_limit huge", "smart_tests:\n  run_limit: 99999999999999999999d\n", "smart_tests.run_limit"},
		{"arrays empty", "smart_tests:\n  disks: arrays\n", "smart_tests.arrays"},
		{"stagger", "smart_tests:\n  stagger: soon\n", "smart_tests.stagger"},
		{"poll_interval", "smart_tests:\n  poll_interval: -5m\n", "smart_tests.poll_interval"},
		{"run_limit", "smart_tests:\n  run_limit: 7x\n", "smart_tests.run_limit"},
		{"max_parallel", "smart_tests:\n  max_parallel: -1\n", "smart_tests.max_parallel"},
		{"limit_factor low", "smart_tests:\n  limit_factor: 0.5\n", "smart_tests.limit_factor"},
		{"limit_factor zero", "smart_tests:\n  limit_factor: 0\n", "smart_tests.limit_factor"},
		{"limit_factor high", "smart_tests:\n  limit_factor: 11\n", "smart_tests.limit_factor"},
		{"limit_extra negative", "smart_tests:\n  limit_extra: -1h\n", "smart_tests.limit_extra"},
		{"limit_extra junk", "smart_tests:\n  limit_extra: soon\n", "smart_tests.limit_extra"},
		{"invalid while disabled", "smart_tests:\n  enabled: false\n  type: medium\n", "smart_tests.type"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := loadInline(t, c.body)
			if err == nil {
				t.Fatal("accepted")
			}
			if !strings.Contains(err.Error(), c.key) {
				t.Fatalf("error %q does not name %q", err, c.key)
			}
		})
	}
}

func TestWeeklyDay(t *testing.T) {
	if _, err := loadInline(t, "smart_tests:\n  schedule:\n    every: weekly\n    day: wed\n"); err != nil {
		t.Fatalf("weekday refused: %v", err)
	}
	if _, err := loadInline(t, "smart_tests:\n  schedule:\n    every: weekly\n    day: 15\n"); err == nil {
		t.Fatal("weekly day 15 accepted")
	}
	if _, err := loadInline(t, "smart_tests:\n  schedule:\n    every: monthly\n    day: wed\n"); err == nil {
		t.Fatal("monthly day wed accepted")
	}
	cfg, err := loadInline(t, "smart_tests:\n  schedule:\n    every: weekly\n")
	if err != nil || cfg.SmartTests.Schedule.Day != "sun" {
		t.Fatalf("weekly default day: %v %+v", err, cfg.SmartTests.Schedule)
	}
}

func TestParseDurationDayLimit(t *testing.T) {
	if d, err := parseDuration("106751d"); err != nil || d != 106751*24*time.Hour {
		t.Fatalf("106751d: %v %v", d, err)
	}
	if _, err := parseDuration("106752d"); err == nil {
		t.Fatal("106752d accepted")
	}
}

func TestMonthlyDayNormalised(t *testing.T) {
	cfg, err := loadInline(t, "smart_tests:\n  schedule:\n    every: monthly\n    day: \"01\"\n")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.SmartTests.Schedule.Day != "1" {
		t.Fatalf("day %q", cfg.SmartTests.Schedule.Day)
	}
}

func loadKernelYAML(t *testing.T, body string) (Config, error) {
	t.Helper()
	p := filepath.Join(t.TempDir(), "c.yaml")
	if err := os.WriteFile(p, []byte("node: host1\n"+body), 0o600); err != nil {
		t.Fatal(err)
	}
	return Load(p)
}

func TestKernelLogDefaultsOn(t *testing.T) {
	cfg, err := loadKernelYAML(t, "")
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.KernelLog.On() || cfg.KernelLog.Window != time.Hour {
		t.Fatalf("on=%v window=%v", cfg.KernelLog.On(), cfg.KernelLog.Window)
	}
}

func TestKernelLogExplicitOff(t *testing.T) {
	cfg, err := loadKernelYAML(t, "kernel_log:\n  enabled: false\n")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.KernelLog.On() {
		t.Fatal("enabled: false must turn the collector off")
	}
	cfg, err = loadKernelYAML(t, "kernel_log:\n  window: 2h\n")
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.KernelLog.On() || cfg.KernelLog.Window != 2*time.Hour {
		t.Fatalf("a block without enabled stays on: %v %v", cfg.KernelLog.On(), cfg.KernelLog.Window)
	}
}

func TestKernelLogWindowPerHost(t *testing.T) {
	cfg, err := loadKernelYAML(t, "kernel_log:\n  window: 30m\n")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.KernelLog.Window != 30*time.Minute {
		t.Fatalf("window %v", cfg.KernelLog.Window)
	}
	cfg, err = loadKernelYAML(t, "kernel_log:\n  window: 1d\n")
	if err != nil || cfg.KernelLog.Window != 24*time.Hour {
		t.Fatalf("1d is the upper bound: %v %v", cfg.KernelLog.Window, err)
	}
	_, err = loadKernelYAML(t, "kernel_log:\n  window: 2d\n")
	if err == nil || !strings.Contains(err.Error(), "kernel_log.window") {
		t.Fatalf("2d must be refused naming the key: %v", err)
	}
}

func TestKernelLogWindowRefusesZero(t *testing.T) {
	for _, w := range []string{"0s", "-5m", "soon"} {
		_, err := loadKernelYAML(t, "kernel_log:\n  window: "+w+"\n")
		if err == nil || !strings.Contains(err.Error(), "kernel_log.window") {
			t.Fatalf("window %q: %v", w, err)
		}
	}
}

func TestKernelLogWindowRefusesBelowFiveMinutes(t *testing.T) {
	_, err := loadKernelYAML(t, "kernel_log:\n  window: 4m\n")
	if err == nil || !strings.Contains(err.Error(), "kernel_log.window") || !strings.Contains(err.Error(), "5m") {
		t.Fatalf("4m must be refused naming the key and the bound: %v", err)
	}
	cfg, err := loadKernelYAML(t, "kernel_log:\n  window: 5m\n")
	if err != nil || cfg.KernelLog.Window != 5*time.Minute {
		t.Fatalf("5m is the lower bound: %v %v", cfg.KernelLog.Window, err)
	}
}

func TestSmartTestsLimitKeys(t *testing.T) {
	cfg, err := Load("testdata/minimal.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.SmartTests.LimitFactor != 2 || cfg.SmartTests.LimitExtra != time.Hour {
		t.Fatalf("defaults %v %v", cfg.SmartTests.LimitFactor, cfg.SmartTests.LimitExtra)
	}
	cfg, err = loadInline(t, "smart_tests:\n  limit_factor: 3\n  limit_extra: 0s\n")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.SmartTests.LimitFactor != 3 || cfg.SmartTests.LimitExtra != 0 {
		t.Fatalf("set %v %v", cfg.SmartTests.LimitFactor, cfg.SmartTests.LimitExtra)
	}
	cfg, err = loadInline(t, "smart_tests:\n  limit_factor: 10\n  limit_extra: 1d\n")
	if err != nil || cfg.SmartTests.LimitExtra != 24*time.Hour {
		t.Fatalf("%v %+v", err, cfg.SmartTests)
	}
}

func writeSystemdCfg(t *testing.T, body string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "c.yaml")
	if err := os.WriteFile(p, []byte("node: host1\nsinks: []\n"+body), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestSystemdExcludeLoad(t *testing.T) {
	cfg, err := Load(writeSystemdCfg(t, "systemd:\n  exclude:\n    - \"backup-job@*.service\"\n"))
	if err != nil || len(cfg.Systemd.Exclude) != 1 {
		t.Fatalf("err %v cfg %v", err, cfg.Systemd)
	}
	cfg, err = Load(writeSystemdCfg(t, ""))
	if err != nil || len(cfg.Systemd.Exclude) != 0 {
		t.Fatalf("default: err %v cfg %v", err, cfg.Systemd)
	}
}

func TestSystemdExcludeInvalidPattern(t *testing.T) {
	_, err := Load(writeSystemdCfg(t, "systemd:\n  exclude:\n    - \"bad[\"\n"))
	if err == nil || !strings.Contains(err.Error(), "systemd.exclude") || !strings.Contains(err.Error(), "bad[") {
		t.Fatalf("err %v", err)
	}
}
