package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/panopticon"
	"github.com/giovi321/server-status/internal/smarttest"
)

// planSource is a fixed topology; it reads nothing from the host.
type planSource struct{ p panopticon.StoragePayload }

func (s planSource) Topology() (panopticon.StoragePayload, error) { return s.p, nil }
func (s planSource) SmartDisks() map[string]string {
	m := map[string]string{}
	for _, d := range s.p.Devices {
		if d.Type == "disk" {
			m[d.ID] = d.Component
		}
	}
	return m
}

func planConfig() config.SmartTestsConfig {
	return config.SmartTestsConfig{Enabled: true, Type: "long", Disks: "all",
		Schedule: config.SmartSchedule{Every: "monthly", Day: "1", Window: "01:00-05:00"}}
}

func samplePlanSource(t *testing.T) planSource {
	t.Helper()
	p := panopticon.StoragePayload{Devices: []panopticon.StorageDevice{
		{ID: "sda", Type: "disk", Serial: "ABC123", Model: "EXAMPLE HDD", Component: "disk-abc123"},
		{ID: "sdb", Type: "disk", Serial: "DEF456", Model: "EXAMPLE HDD", Component: "disk-def456"},
		{ID: "md0", Type: "raid1", Parents: []string{"sda", "sdb"}, MD: &panopticon.StorageMD{Level: "raid1", State: "active",
			Members: []panopticon.StorageMDMember{{ID: "sda", Role: "active"}, {ID: "sdb", Role: "active"}}}},
	}}
	return planSource{p}
}

func TestPlanOutput(t *testing.T) {
	cfg := planConfig()
	rep := smarttest.Plan(samplePlanSource(t), cfg, time.Date(2026, 12, 12, 9, 0, 0, 0, time.UTC), time.UTC)
	var out bytes.Buffer
	if err := writeSmartPlan(&out, cfg, rep, time.UTC); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"type: long", "next run: 2027-01-01 01:00 UTC", "1. sda  disk-abc123", "serial ABC123",
		"groups: md0", "2. sdb"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("plan lacks %q:\n%s", want, out.String())
		}
	}
}

func TestPlanDisabledAndProblem(t *testing.T) {
	cfg := planConfig()
	cfg.Enabled = false
	rep := smarttest.PlanReport{Enabled: false, Type: "long", Problem: "storage topology incomplete: md source missing"}
	var out bytes.Buffer
	_ = writeSmartPlan(&out, cfg, rep, time.UTC)
	for _, want := range []string{"not enabled", "a run would not start: storage topology incomplete"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("output lacks %q:\n%s", want, out.String())
		}
	}
}

func TestSmartRunPayload(t *testing.T) {
	cases := []struct {
		args []string
		want string
		bad  bool
	}{
		{nil, `{}`, false},
		{[]string{"--short"}, `{"type":"short"}`, false},
		{[]string{"--disk", "sda", "--disk", "nvme0n1", "--short"}, `{"disks":["sda","nvme0n1"],"type":"short"}`, false},
		{[]string{"--disk", "../sda"}, "", true},
		{[]string{"--disk", "sda;reboot"}, "", true},
		{[]string{"--disk", "sda", "--disk", "sda"}, "", true},
		{[]string{"--disk"}, "", true},
		{[]string{"--long"}, "", true},
		{[]string{"sda"}, "", true},
	}
	for _, c := range cases {
		got, err := smartRunPayload(c.args)
		if c.bad {
			if err == nil {
				t.Errorf("%v: accepted as %s", c.args, got)
			}
			continue
		}
		if err != nil || string(got) != c.want {
			t.Errorf("%v: got %s, %v; want %s", c.args, got, err, c.want)
		}
	}
}

func TestSmartCommandTopic(t *testing.T) {
	if got := smartCommandTopic("serverstatus", "host1", "smart-test-run"); got != "serverstatus/host1/cmd/smart-test-run" {
		t.Fatal(got)
	}
}

func TestSendNeedsSmartTestsEnabled(t *testing.T) {
	if err := sendSmartCommand(config.Config{}, "host1", "smart-test-run", nil); err == nil ||
		!strings.Contains(err.Error(), "not enabled") {
		t.Fatalf("err = %v", err)
	}
	cfg := config.Config{SmartTests: config.SmartTestsConfig{Enabled: true}}
	if err := sendSmartCommand(cfg, "host1", "smart-test-run", nil); err == nil || !strings.Contains(err.Error(), "no mqtt sink") {
		t.Fatalf("err = %v", err)
	}
}

func TestStatusMissingCorruptAndPresent(t *testing.T) {
	dir := t.TempDir()
	var out bytes.Buffer
	if err := writeSmartStatus(&out, dir); err != nil || !strings.Contains(out.String(), "no run has been recorded") {
		t.Fatalf("missing: %v, %q", err, out.String())
	}
	path := filepath.Join(dir, smarttest.StateFile)
	if err := os.WriteFile(path, []byte("{not json"), 0o600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := writeSmartStatus(&out, dir); err == nil || out.Len() != 0 {
		t.Fatalf("corrupt: err %v, output %q", err, out.String())
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("status must leave a damaged file in place: %v", err)
	}
	st := smarttest.RunState{State: smarttest.State{LastError: "example failure"}}
	if err := smarttest.SaveState(dir, st); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := writeSmartStatus(&out, dir); err != nil || !strings.Contains(out.String(), `"last_error": "example failure"`) {
		t.Fatalf("present: %v, %q", err, out.String())
	}
}

type fakeStepper struct {
	ticks chan time.Time
	wake  chan struct{}
}

func (f *fakeStepper) Tick(now time.Time)    { f.ticks <- now }
func (f *fakeStepper) Wake() <-chan struct{} { return f.wake }

func TestFirstStepWaitsForTheMaintenanceHold(t *testing.T) {
	st := &fakeStepper{ticks: make(chan time.Time, 8), wake: make(chan struct{}, 1)}
	hold := make(chan struct{})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go runSmartTests(ctx, st, time.Hour, func(ctx context.Context) {
		select {
		case <-hold:
		case <-ctx.Done():
		}
	})
	select {
	case <-st.ticks:
		t.Fatal("a step ran before the maintenance state was known")
	case <-time.After(200 * time.Millisecond):
	}
	close(hold)
	select {
	case <-st.ticks:
	case <-time.After(2 * time.Second):
		t.Fatal("no step after the hold ended")
	}
}

func TestAwaitMaintenance(t *testing.T) {
	seen := make(chan struct{})
	done := make(chan struct{})
	go func() { awaitMaintenance(context.Background(), seen, time.Hour); close(done) }()
	select {
	case <-done:
		t.Fatal("returned before the message or the grace")
	case <-time.After(100 * time.Millisecond):
	}
	close(seen)
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("did not return on the message")
	}
	// Grace elapses without a message.
	start := time.Now()
	awaitMaintenance(context.Background(), make(chan struct{}), 50*time.Millisecond)
	if time.Since(start) < 40*time.Millisecond {
		t.Fatal("grace not waited")
	}
	// Context end returns at once.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	start = time.Now()
	awaitMaintenance(ctx, make(chan struct{}), time.Hour)
	if time.Since(start) > time.Second {
		t.Fatal("did not return on context end")
	}
}
