package config

import (
	"testing"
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
