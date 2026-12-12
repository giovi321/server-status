// Package panopticon builds the opt-in messages that make server-status the
// agent of a Panopticon monitoring core: a retained manifest describing the
// host, lifecycle events, and planned-maintenance requests.
//
// Everything here is off unless the config's panopticon section enables it.
// Home Assistant never reads these topics. Payloads are small JSON objects
// carrying "v": 1; a consumer ignores fields it does not know, and a payload
// whose v is higher than it understands is ignored as a whole.
package panopticon

import (
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"
)

// V is the contract version carried in every payload.
const V = 1

// AgentName identifies the publisher in the manifest.
const AgentName = "server-status"

// Kinds are the node kinds a manifest may declare.
var Kinds = []string{"host", "vm", "container"}

// ValidKind reports whether k is one of Kinds.
func ValidKind(k string) bool {
	for _, v := range Kinds {
		if k == v {
			return true
		}
	}
	return false
}

// ManifestTopic is the retained manifest of a node.
func ManifestTopic(base, node string) string { return base + "/" + node + "/panopticon/manifest" }

// EventTopic carries non-retained lifecycle events.
func EventTopic(base, node string) string { return base + "/" + node + "/panopticon/event" }

// MaintenanceTopic is the retained planned-maintenance request of a node.
func MaintenanceTopic(base, node string) string {
	return base + "/" + node + "/panopticon/maintenance"
}

// ContainersTopic is the retained container inventory of a node.
func ContainersTopic(base, node string) string { return base + "/" + node + "/panopticon/containers" }

// FeatureSmartTests is the manifest feature that announces the SMART
// self-test topics.
const FeatureSmartTests = "smart-tests"

// WithSmartTests adds the smart-tests feature to features when the SMART
// self-tests are enabled, and returns features unchanged otherwise.
func WithSmartTests(features []string, enabled bool) []string {
	if !enabled {
		return features
	}
	return append(features, FeatureSmartTests)
}

// SmartResultTopic is the retained result of the last self-test of one disk.
func SmartResultTopic(base, node, component string) string {
	return base + "/" + node + "/panopticon/smart/result/" + component
}

// SmartEventTopic carries non-retained self-test run events.
func SmartEventTopic(base, node string) string { return base + "/" + node + "/panopticon/smart/event" }

// SmartStateTopic is the retained state of the self-test runner.
func SmartStateTopic(base, node string) string { return base + "/" + node + "/panopticon/smart/state" }

// Info is what the agent knows about itself, from its config and the host.
type Info struct {
	Node     string
	Hostname string
	Kind     string
	Parent   string
	Address  string
	Tags     []string
	Doc      string
	Version  string
	Interval time.Duration
	Boot     time.Time // zero when unknown
	Started  time.Time
	Commands []string
	// Features lists optional agent features, such as "containers".
	Features []string
}

// Manifest is the retained description of the agent and its host.
type Manifest struct {
	V        int      `json:"v"`
	Agent    string   `json:"agent"`
	Version  string   `json:"version"`
	Node     string   `json:"node"`
	Hostname string   `json:"hostname,omitempty"`
	Kind     string   `json:"kind"`
	Parent   string   `json:"parent,omitempty"`
	Address  string   `json:"address,omitempty"`
	Tags     []string `json:"tags,omitempty"`
	Doc      string   `json:"doc,omitempty"`
	Interval int      `json:"interval"`
	Boot     string   `json:"boot,omitempty"`
	Started  string   `json:"started"`
	Commands []string `json:"commands,omitempty"`
	Features []string `json:"features,omitempty"`
	At       string   `json:"at"`
}

// Event is one lifecycle event.
type Event struct {
	V       int    `json:"v"`
	Event   string `json:"event"`
	At      string `json:"at"`
	Version string `json:"version,omitempty"`
	Boot    string `json:"boot,omitempty"`
	Started string `json:"started,omitempty"`
	// System is set on shutdown: true when the whole host is going down,
	// false when only the agent stops.
	System *bool `json:"system,omitempty"`
}

// Maintenance is a planned-maintenance request.
type Maintenance struct {
	V      int    `json:"v"`
	On     bool   `json:"on"`
	At     string `json:"at"`
	Until  string `json:"until,omitempty"`
	Reason string `json:"reason,omitempty"`
}

func stamp(t time.Time) string {
	if t.IsZero() {
		return ""
	}
	return t.UTC().Format(time.RFC3339)
}

// Manifest renders the retained manifest.
func (i Info) Manifest(now time.Time) ([]byte, error) {
	return json.Marshal(Manifest{
		V: V, Agent: AgentName, Version: i.Version, Node: i.Node, Hostname: i.Hostname,
		Kind: i.Kind, Parent: i.Parent, Address: i.Address, Tags: i.Tags, Doc: i.Doc,
		Interval: int(i.Interval / time.Second), Boot: stamp(i.Boot), Started: stamp(i.Started),
		Commands: i.Commands, Features: i.Features, At: stamp(now),
	})
}

// StartEvent renders the event published once per agent start.
func (i Info) StartEvent(now time.Time) ([]byte, error) {
	return json.Marshal(Event{V: V, Event: "start", At: stamp(now), Version: i.Version,
		Boot: stamp(i.Boot), Started: stamp(i.Started)})
}

// ShutdownEvent renders the event published on a clean stop.
func ShutdownEvent(now time.Time, system bool) ([]byte, error) {
	return json.Marshal(Event{V: V, Event: "shutdown", At: stamp(now), System: &system})
}

// DefaultMaintenance is how long "maintenance on" lasts without --for: long
// enough for a package upgrade and a reboot, short enough that a forgotten
// window ends the same hour.
const DefaultMaintenance = time.Hour

// ParseMaintenance reads the arguments of "server-status maintenance":
//
//	on [--for 2h] [--reason "text"]
//	off
//
// and returns the payload to publish retained.
func ParseMaintenance(args []string, now time.Time) ([]byte, error) {
	if len(args) == 0 {
		return nil, errors.New("usage: maintenance on [--for 2h] [--reason text] | maintenance off")
	}
	switch args[0] {
	case "off":
		if len(args) > 1 {
			return nil, fmt.Errorf("maintenance off takes no arguments, got %q", strings.Join(args[1:], " "))
		}
		return json.Marshal(Maintenance{V: V, On: false, At: stamp(now)})
	case "on":
	default:
		return nil, fmt.Errorf("maintenance: want on or off, got %q", args[0])
	}
	dur, reason := DefaultMaintenance, ""
	rest := args[1:]
	for len(rest) > 0 {
		name, val, hasVal := strings.Cut(strings.TrimLeft(rest[0], "-"), "=")
		if !strings.HasPrefix(rest[0], "-") {
			return nil, fmt.Errorf("maintenance on: unexpected argument %q", rest[0])
		}
		if !hasVal {
			if len(rest) < 2 {
				return nil, fmt.Errorf("maintenance on: --%s needs a value", name)
			}
			val, rest = rest[1], rest[2:]
		} else {
			rest = rest[1:]
		}
		switch name {
		case "for":
			d, err := parseDuration(val)
			if err != nil {
				return nil, fmt.Errorf("maintenance on: --for %q: %v", val, err)
			}
			dur = d
		case "reason":
			reason = strings.TrimSpace(val)
			if len(reason) > 200 {
				return nil, errors.New("maintenance on: --reason is limited to 200 characters")
			}
		default:
			return nil, fmt.Errorf("maintenance on: unknown flag --%s", name)
		}
	}
	return json.Marshal(Maintenance{V: V, On: true, At: stamp(now), Until: stamp(now.Add(dur)), Reason: reason})
}

// parseDuration accepts Go durations (90m, 2h) and a plain number of minutes.
func parseDuration(s string) (time.Duration, error) {
	d, err := time.ParseDuration(s)
	if err != nil {
		n, nerr := strconv.Atoi(s)
		if nerr != nil {
			return 0, errors.New("use a duration such as 30m or 2h")
		}
		d = time.Duration(n) * time.Minute
	}
	if d <= 0 {
		return 0, errors.New("must be positive")
	}
	return d, nil
}

// ParseBootTime reads the btime line of /proc/stat (seconds since the epoch).
func ParseBootTime(stat string) (time.Time, bool) {
	for _, line := range strings.Split(stat, "\n") {
		rest, ok := strings.CutPrefix(line, "btime ")
		if !ok {
			continue
		}
		secs, err := strconv.ParseInt(strings.TrimSpace(rest), 10, 64)
		if err != nil || secs <= 0 {
			return time.Time{}, false
		}
		return time.Unix(secs, 0).UTC(), true
	}
	return time.Time{}, false
}
