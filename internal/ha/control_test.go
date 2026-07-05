package ha

import (
	"encoding/json"
	"testing"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/model"
)

func TestButtonDiscovery(t *testing.T) {
	dev := model.Device{Node: "host1", Name: "host1", Identifier: "server-status-host1"}
	sc := config.SinkConfig{BaseTopic: "server-status", DiscoveryPrefix: "homeassistant"}
	topic, payload, err := ButtonDiscovery(dev, sc, "refresh", "Refresh")
	if err != nil {
		t.Fatal(err)
	}
	if topic != "homeassistant/button/host1/host1_cmd_refresh/config" {
		t.Fatalf("topic: %q", topic)
	}
	var obj map[string]any
	_ = json.Unmarshal(payload, &obj)
	if obj["command_topic"] != "server-status/host1/cmd/refresh" {
		t.Fatalf("command_topic: %v", obj["command_topic"])
	}
	if obj["payload_press"] != "1" {
		t.Fatalf("payload_press: %v", obj["payload_press"])
	}
}

func TestUpdateDiscovery(t *testing.T) {
	dev := model.Device{Node: "host1", Name: "host1", Identifier: "server-status-host1"}
	sc := config.SinkConfig{BaseTopic: "server-status", DiscoveryPrefix: "homeassistant"}
	topic, payload, err := UpdateDiscovery(dev, sc)
	if err != nil {
		t.Fatal(err)
	}
	if topic != "homeassistant/update/host1/host1_agent/config" {
		t.Fatalf("topic: %q", topic)
	}
	var obj map[string]any
	_ = json.Unmarshal(payload, &obj)
	if obj["command_topic"] != "server-status/host1/cmd/update" {
		t.Fatalf("command_topic: %v", obj["command_topic"])
	}
}
