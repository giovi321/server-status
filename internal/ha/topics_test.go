package ha

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/giovi321/server-status/internal/model"
)

func TestTopics(t *testing.T) {
	if got := StateTopic("server-status", "host1", "", "cpu_usage", ""); got != "server-status/host1/cpu_usage" {
		t.Fatalf("host state topic: %q", got)
	}
	if got := StateTopic("server-status", "host1", "disk-abc", "disk_temperature", ""); got != "server-status/host1/disk-abc/disk_temperature" {
		t.Fatalf("component state topic: %q", got)
	}
	if got := AvailabilityTopic("server-status", "host1"); got != "server-status/host1/availability" {
		t.Fatalf("availability: %q", got)
	}
	if got := ObjectID("host1", "", "cpu_usage", ""); got != "host1_cpu_usage" {
		t.Fatalf("object id host: %q", got)
	}
	if got := ObjectID("host1", "disk-abc", "disk_temperature", ""); got != "host1_disk-abc_disk_temperature" {
		t.Fatalf("object id component: %q", got)
	}
	if got := DiscoveryTopic("homeassistant", model.KindSensor, "host1", "host1_cpu_usage"); got != "homeassistant/sensor/host1/host1_cpu_usage/config" {
		t.Fatalf("discovery topic: %q", got)
	}
}

func TestInstanceSlug(t *testing.T) {
	cases := map[string]string{
		"root":         "root",
		"/dev/sda1":    "dev-sda1",
		"Package id 0": "package-id-0",
		"eth0":         "eth0",
		"/":            "root",
		"---":          "root",
	}
	for in, want := range cases {
		if got := InstanceSlug(in); got != want {
			t.Errorf("InstanceSlug(%q)=%q want %q", in, got, want)
		}
	}
}

func TestTopicsWithInstance(t *testing.T) {
	if got := StateTopic("server-status", "host1", "", "fs_usage", "root"); got != "server-status/host1/fs_usage/root" {
		t.Fatalf("instance state topic: %q", got)
	}
	if got := ObjectID("host1", "", "fs_usage", "root"); got != "host1_fs_usage_root" {
		t.Fatalf("instance object id: %q", got)
	}
	dev := model.Device{Identifier: "server-status-host1"}
	if got := UniqueID(dev, model.Metric{Key: "fs_usage", Instance: "root"}); got != "server-status-host1-fs_usage-root" {
		t.Fatalf("instance unique id: %q", got)
	}
}

func TestStateValue(t *testing.T) {
	if got := StateValue(model.Metric{Value: 42}); got != "42" {
		t.Fatalf("int: %q", got)
	}
	if got := StateValue(model.Metric{Value: 2.5}); got != "2.5" {
		t.Fatalf("float: %q", got)
	}
	if got := StateValue(model.Metric{Kind: model.KindBinarySensor, Value: true}); got != "ON" {
		t.Fatalf("bool true: %q", got)
	}
	if got := StateValue(model.Metric{Kind: model.KindBinarySensor, Value: false}); got != "OFF" {
		t.Fatalf("bool false: %q", got)
	}
}

// Home Assistant rejects the whole update when a state exceeds 255 characters,
// leaving the entity "unknown", so an over-long value must arrive clipped.
func TestStateValueClipsOverlongState(t *testing.T) {
	got := StateValue(model.Metric{Value: strings.Repeat("a", 1603), Kind: model.KindText})
	if len([]rune(got)) != MaxStateLength {
		t.Fatalf("clipped length %d, want %d", len([]rune(got)), MaxStateLength)
	}
	if !strings.HasSuffix(got, "...") {
		t.Fatalf("clipped state should mark the cut: %q", got)
	}
	if short := StateValue(model.Metric{Value: "ok", Kind: model.KindText}); short != "ok" {
		t.Fatalf("short state must pass through: %q", short)
	}
}

// Clipping counts characters, matching Home Assistant, and never splits a rune.
func TestClipStateIsRuneSafe(t *testing.T) {
	got := ClipState(strings.Repeat("é", 400))
	if len([]rune(got)) != MaxStateLength {
		t.Fatalf("rune length %d, want %d", len([]rune(got)), MaxStateLength)
	}
	if !utf8.ValidString(got) {
		t.Fatalf("clip split a rune: %q", got)
	}
}

func TestAttributesTopic(t *testing.T) {
	if got := AttributesTopic("server-status", "host1", "docker", "docker_containers", ""); got != "server-status/host1/docker/docker_containers/attributes" {
		t.Fatalf("attributes topic: %q", got)
	}
	if got := AttributesTopic("server-status", "host1", "", "fs_usage", "root"); got != "server-status/host1/fs_usage/root/attributes" {
		t.Fatalf("instance attributes topic: %q", got)
	}
}

func TestUniqueID(t *testing.T) {
	dev := model.Device{Identifier: "server-status-host1"}
	host := UniqueID(dev, model.Metric{Key: "cpu_usage"})
	if host != "server-status-host1-cpu_usage" {
		t.Fatalf("host unique_id: %q", host)
	}
	comp := UniqueID(dev, model.Metric{Key: "disk_temperature", Component: "disk-abc"})
	if comp != "server-status-host1-disk-abc-disk_temperature" {
		t.Fatalf("component unique_id: %q", comp)
	}
}
