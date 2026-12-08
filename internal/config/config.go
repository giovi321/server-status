// Package config loads and defaults the agent configuration.
package config

import (
	"fmt"
	"os"
	"regexp"

	"gopkg.in/yaml.v3"
)

// SinkConfig configures one output transport. Phase 1 uses only type "mqtt".
type SinkConfig struct {
	Type            string `yaml:"type"`
	Host            string `yaml:"host"`
	Port            int    `yaml:"port"`
	Username        string `yaml:"username"`
	Password        string `yaml:"password"`
	BaseTopic       string `yaml:"base_topic"`
	DiscoveryPrefix string `yaml:"discovery_prefix"`
	Retain          bool   `yaml:"retain"`
	QoS             int    `yaml:"qos"`
	URL             string `yaml:"url"`
	Token           string `yaml:"token"`
	OnChange        bool   `yaml:"on_change"`
}

// Config is the whole agent configuration.
type Config struct {
	Node            string            `yaml:"node"`
	FriendlyName    string            `yaml:"friendly_name"`
	Parent          string            `yaml:"parent"`
	Hierarchy       string            `yaml:"hierarchy"`
	Sinks           []SinkConfig      `yaml:"sinks"`
	Disks           map[string]string `yaml:"disks"`
	SmartAttributes string            `yaml:"smart_attributes"`
	Control         ControlConfig     `yaml:"control"`
	Update          UpdateConfig      `yaml:"update"`
	Rsnapshot       RsnapshotConfig   `yaml:"rsnapshot"`
	Panopticon      PanopticonConfig  `yaml:"panopticon"`
}

// PanopticonConfig switches on the Panopticon agent contract: a retained
// manifest, lifecycle events and the maintenance command. Off by default;
// with it off the agent publishes nothing Panopticon-specific.
type PanopticonConfig struct {
	Enabled bool `yaml:"enabled"`
	// Kind is host, vm or container. Default host.
	Kind string `yaml:"kind"`
	// Address is how Panopticon reaches the host (IP or DNS name).
	Address string `yaml:"address"`
	// Tags are free labels copied to the Panopticon map node.
	Tags []string `yaml:"tags"`
	// Doc is the path of the documentation note for this host.
	Doc string `yaml:"doc"`
	// ContainerLabels extends the container label allowlist of the
	// panopticon/containers topic. Entries are exact label names, or a prefix
	// ending in "*". Labels starting with "panopticon." are always allowed.
	// Default: none.
	ContainerLabels []string `yaml:"container_labels"`
}

// RsnapshotEntry selects one rsnapshot config file to monitor. Name overrides
// the derived sub-device name; MaxAge overrides per-interval staleness bounds.
type RsnapshotEntry struct {
	Path   string            `yaml:"path"`
	Name   string            `yaml:"name"`
	MaxAge map[string]string `yaml:"max_age"`
}

// RsnapshotConfig configures the rsnapshot collector. An empty Configs list
// means auto-discovery under /etc.
type RsnapshotConfig struct {
	Configs    []RsnapshotEntry `yaml:"configs"`
	StuckAfter string           `yaml:"stuck_after"`
	Margin     string           `yaml:"margin"`
}

// UpdateConfig configures self-update.
type UpdateConfig struct {
	Repo                 string `yaml:"repo"`
	CheckIntervalSeconds int    `yaml:"check_interval_seconds"`
}

// ControlConfig configures the inbound control surface.
type ControlConfig struct {
	HTTP HTTPConfig `yaml:"http"`
}

// HTTPConfig configures the read-only HTTP control server.
type HTTPConfig struct {
	Enabled bool   `yaml:"enabled"`
	Bind    string `yaml:"bind"`
	Port    int    `yaml:"port"`
	Token   string `yaml:"token"`
}

// DiskName returns the configured friendly alias for a disk serial/WWN, or fallback.
func (c Config) DiskName(serial, fallback string) string {
	if alias, ok := c.Disks[serial]; ok && alias != "" {
		return alias
	}
	return fallback
}

var envRefs = regexp.MustCompile(`\$\{([A-Za-z_][A-Za-z0-9_]*)\}`)

// ExpandEnv replaces ${VAR} references with their environment values.
// A bare $ that is not part of ${...} is left untouched.
func ExpandEnv(raw []byte) []byte {
	return envRefs.ReplaceAllFunc(raw, func(m []byte) []byte {
		name := envRefs.FindSubmatch(m)[1]
		return []byte(os.Getenv(string(name)))
	})
}

// Load reads a YAML config file, interpolates ${ENV}, and applies defaults.
func Load(path string) (Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return Config{}, err
	}
	var cfg Config
	if err := yaml.Unmarshal(ExpandEnv(raw), &cfg); err != nil {
		return Config{}, err
	}
	cfg.applyDefaults()
	if err := cfg.validate(); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

func (c Config) validate() error {
	if !c.Panopticon.Enabled {
		return nil
	}
	switch c.Panopticon.Kind {
	case "host", "vm", "container":
	default:
		return fmt.Errorf("panopticon.kind %q: must be host, vm or container", c.Panopticon.Kind)
	}
	return nil
}

func (c *Config) applyDefaults() {
	if c.Hierarchy == "" {
		c.Hierarchy = "grouped"
	}
	if c.SmartAttributes == "" {
		c.SmartAttributes = "curated"
	}
	for i := range c.Sinks {
		s := &c.Sinks[i]
		if s.Port == 0 {
			s.Port = 1883
		}
		if s.BaseTopic == "" {
			s.BaseTopic = "server-status"
		}
		if s.DiscoveryPrefix == "" {
			s.DiscoveryPrefix = "homeassistant"
		}
	}
	if c.Update.Repo == "" {
		c.Update.Repo = "giovi321/server-status-go"
	}
	if c.Update.CheckIntervalSeconds == 0 {
		c.Update.CheckIntervalSeconds = 21600
	}
	if c.Rsnapshot.StuckAfter == "" {
		c.Rsnapshot.StuckAfter = "12h"
	}
	if c.Panopticon.Kind == "" {
		c.Panopticon.Kind = "host"
	}
	if c.Rsnapshot.Margin == "" {
		c.Rsnapshot.Margin = "8h"
	}
}
