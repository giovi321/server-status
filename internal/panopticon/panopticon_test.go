package panopticon

import (
	"encoding/json"
	"reflect"
	"testing"
	"time"
)

var now = time.Date(2026, 12, 7, 10, 0, 0, 0, time.UTC)

func decode(t *testing.T, b []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("payload %s: %v", b, err)
	}
	return m
}

func TestTopics(t *testing.T) {
	if got := ManifestTopic("server-status", "web-vm"); got != "server-status/web-vm/panopticon/manifest" {
		t.Fatalf("manifest topic %q", got)
	}
	if got := EventTopic("server-status", "web-vm"); got != "server-status/web-vm/panopticon/event" {
		t.Fatalf("event topic %q", got)
	}
	if got := MaintenanceTopic("server-status", "web-vm"); got != "server-status/web-vm/panopticon/maintenance" {
		t.Fatalf("maintenance topic %q", got)
	}
}

func TestManifest(t *testing.T) {
	i := Info{Node: "web-vm", Hostname: "web-vm.example", Kind: "vm", Parent: "hv1",
		Address: "192.0.2.10", Tags: []string{"web"}, Doc: "docs/hosts/web-vm.md", Version: "v1.5.0",
		Interval: time.Minute, Boot: now.Add(-time.Hour), Started: now.Add(-time.Minute),
		Commands: []string{"refresh", "restart", "update"}}
	b, err := i.Manifest(now)
	if err != nil {
		t.Fatal(err)
	}
	m := decode(t, b)
	want := map[string]any{
		"v": 1.0, "agent": "server-status", "version": "v1.5.0", "node": "web-vm", "hostname": "web-vm.example",
		"kind": "vm", "parent": "hv1", "address": "192.0.2.10", "tags": []any{"web"},
		"doc": "docs/hosts/web-vm.md", "interval": 60.0, "boot": "2026-12-07T09:00:00Z",
		"started": "2026-12-07T09:59:00Z", "commands": []any{"refresh", "restart", "update"},
		"at": "2026-12-07T10:00:00Z",
	}
	if !reflect.DeepEqual(m, want) {
		t.Fatalf("manifest\n got %v\nwant %v", m, want)
	}
}

// A bare manifest leaves out what the config does not set, rather than
// sending empty strings a consumer would have to tell from real values.
func TestManifestOmitsUnset(t *testing.T) {
	b, err := Info{Node: "h", Kind: "host", Version: "dev", Interval: 30 * time.Second, Started: now}.Manifest(now)
	if err != nil {
		t.Fatal(err)
	}
	m := decode(t, b)
	for _, k := range []string{"hostname", "parent", "address", "tags", "doc", "boot", "commands"} {
		if _, ok := m[k]; ok {
			t.Errorf("%s present in %s", k, b)
		}
	}
	if m["interval"] != 30.0 {
		t.Fatalf("interval %v", m["interval"])
	}
}

func TestEvents(t *testing.T) {
	i := Info{Version: "v1.5.0", Boot: now.Add(-time.Hour), Started: now}
	b, _ := i.StartEvent(now)
	m := decode(t, b)
	if m["v"] != 1.0 || m["event"] != "start" || m["boot"] != "2026-12-07T09:00:00Z" || m["started"] != "2026-12-07T10:00:00Z" || m["version"] != "v1.5.0" {
		t.Fatalf("start %s", b)
	}
	if _, ok := m["system"]; ok {
		t.Fatalf("start carries system: %s", b)
	}
	b, _ = ShutdownEvent(now, false)
	m = decode(t, b)
	if m["event"] != "shutdown" || m["system"] != false || m["at"] != "2026-12-07T10:00:00Z" {
		t.Fatalf("shutdown %s", b)
	}
	b, _ = ShutdownEvent(now, true)
	if decode(t, b)["system"] != true {
		t.Fatalf("shutdown %s", b)
	}
}

func TestParseMaintenance(t *testing.T) {
	cases := []struct {
		args []string
		want map[string]any
	}{
		{[]string{"on"}, map[string]any{"v": 1.0, "on": true, "at": "2026-12-07T10:00:00Z", "until": "2026-12-07T11:00:00Z"}},
		{[]string{"on", "--for", "2h", "--reason", "kernel upgrade"},
			map[string]any{"v": 1.0, "on": true, "at": "2026-12-07T10:00:00Z", "until": "2026-12-07T12:00:00Z", "reason": "kernel upgrade"}},
		{[]string{"on", "--for=45", "-reason=disk swap"},
			map[string]any{"v": 1.0, "on": true, "at": "2026-12-07T10:00:00Z", "until": "2026-12-07T10:45:00Z", "reason": "disk swap"}},
		{[]string{"off"}, map[string]any{"v": 1.0, "on": false, "at": "2026-12-07T10:00:00Z"}},
	}
	for _, c := range cases {
		b, err := ParseMaintenance(c.args, now)
		if err != nil {
			t.Fatalf("%v: %v", c.args, err)
		}
		if got := decode(t, b); !reflect.DeepEqual(got, c.want) {
			t.Fatalf("%v\n got %v\nwant %v", c.args, got, c.want)
		}
	}
	for _, bad := range [][]string{nil, {"maybe"}, {"off", "now"}, {"on", "--for"}, {"on", "--for", "-5m"},
		{"on", "--for", "soon"}, {"on", "--until", "1h"}, {"on", "extra"}} {
		if _, err := ParseMaintenance(bad, now); err == nil {
			t.Errorf("%v: no error", bad)
		}
	}
}

func TestParseBootTime(t *testing.T) {
	stat := "cpu  1 2 3\nintr 5\nbtime 1796634000\nprocesses 9\n"
	got, ok := ParseBootTime(stat)
	if !ok || !got.Equal(time.Unix(1796634000, 0)) {
		t.Fatalf("got %v %v", got, ok)
	}
	if _, ok := ParseBootTime("cpu 1\n"); ok {
		t.Fatal("no btime line should fail")
	}
	if _, ok := ParseBootTime("btime x\n"); ok {
		t.Fatal("bad btime should fail")
	}
}

func TestValidKind(t *testing.T) {
	for _, k := range []string{"host", "vm", "container"} {
		if !ValidKind(k) {
			t.Errorf("%s rejected", k)
		}
	}
	if ValidKind("site") || ValidKind("") {
		t.Fatal("accepted an unknown kind")
	}
}

func TestSmartTopics(t *testing.T) {
	if got := SmartResultTopic("server-status", "host1", "disk-abc123"); got != "server-status/host1/panopticon/smart/result/disk-abc123" {
		t.Fatalf("result topic %q", got)
	}
	if got := SmartEventTopic("server-status", "host1"); got != "server-status/host1/panopticon/smart/event" {
		t.Fatalf("event topic %q", got)
	}
	if got := SmartStateTopic("server-status", "host1"); got != "server-status/host1/panopticon/smart/state" {
		t.Fatalf("state topic %q", got)
	}
}

func TestManifestFeatureOnlyWhenEnabled(t *testing.T) {
	features := func(enabled bool) any {
		fs := WithSmartTests([]string{"config", "storage"}, enabled)
		b, err := Info{Node: "host1", Kind: "host", Version: "dev", Interval: time.Minute, Started: now, Features: fs}.Manifest(now)
		if err != nil {
			t.Fatal(err)
		}
		return decode(t, b)["features"]
	}
	if got := features(false); !reflect.DeepEqual(got, []any{"config", "storage"}) {
		t.Fatalf("disabled: features %v", got)
	}
	if got := features(true); !reflect.DeepEqual(got, []any{"config", "storage", "smart-tests"}) {
		t.Fatalf("enabled: features %v", got)
	}
	// The manifest carries no smart_tests object: the schedule goes through
	// the config topic.
	b, _ := Info{Node: "host1", Kind: "host", Version: "dev", Interval: time.Minute, Started: now,
		Features: WithSmartTests(nil, true)}.Manifest(now)
	if _, ok := decode(t, b)["smart_tests"]; ok {
		t.Fatalf("manifest has a smart_tests object: %s", b)
	}
}
