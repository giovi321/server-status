// Package config loads and defaults the agent configuration.
package config

import (
	"fmt"
	"os"
	"path"
	"regexp"
	"strconv"
	"strings"
	"time"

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
	SmartTests      SmartTestsConfig  `yaml:"smart_tests"`
	KernelLog       KernelLogConfig   `yaml:"kernel_log"`
	Systemd         SystemdConfig     `yaml:"systemd"`
	// StateDir holds the agent's own state files. Default /var/lib/server-status.
	StateDir string `yaml:"state_dir"`
}

// SmartSchedule says when a scheduled self-test run starts. Day is a day of
// the month (1 to 28) for monthly, or mon..sun for weekly.
type SmartSchedule struct {
	Every  string `yaml:"every"`
	Day    string `yaml:"day"`
	Window string `yaml:"window"`
}

// SmartTestsConfig configures scheduled SMART self-tests. Off unless Enabled
// is true; the other keys are validated whenever the block is present.
type SmartTestsConfig struct {
	Enabled      bool          `yaml:"enabled"`
	Type         string        `yaml:"type"`
	Schedule     SmartSchedule `yaml:"schedule"`
	Disks        string        `yaml:"disks"`
	Arrays       []string      `yaml:"arrays"`
	Exclude      []string      `yaml:"exclude"`
	MaxParallel  int           `yaml:"max_parallel"`
	Stagger      time.Duration `yaml:"stagger"`
	PollInterval time.Duration `yaml:"poll_interval"`
	RunLimit     time.Duration `yaml:"run_limit"`
	// LimitFactor and LimitExtra bound a running test: the limit is
	// LimitFactor times the drive's estimate plus LimitExtra.
	LimitFactor float64       `yaml:"limit_factor"`
	LimitExtra  time.Duration `yaml:"limit_extra"`

	limitFactorSet, limitExtraSet bool
}

// UnmarshalYAML reads the duration keys as text so that a day suffix works.
func (s *SmartTestsConfig) UnmarshalYAML(unmarshal func(interface{}) error) error {
	var raw struct {
		Enabled      bool          `yaml:"enabled"`
		Type         string        `yaml:"type"`
		Schedule     SmartSchedule `yaml:"schedule"`
		Disks        string        `yaml:"disks"`
		Arrays       []string      `yaml:"arrays"`
		Exclude      []string      `yaml:"exclude"`
		MaxParallel  int           `yaml:"max_parallel"`
		Stagger      string        `yaml:"stagger"`
		PollInterval string        `yaml:"poll_interval"`
		RunLimit     string        `yaml:"run_limit"`
		LimitFactor  *float64      `yaml:"limit_factor"`
		LimitExtra   *string       `yaml:"limit_extra"`
	}
	if err := unmarshal(&raw); err != nil {
		return err
	}
	*s = SmartTestsConfig{Enabled: raw.Enabled, Type: raw.Type, Schedule: raw.Schedule, Disks: raw.Disks,
		Arrays: raw.Arrays, Exclude: raw.Exclude, MaxParallel: raw.MaxParallel}
	if raw.LimitFactor != nil {
		s.LimitFactor, s.limitFactorSet = *raw.LimitFactor, true
	}
	if raw.LimitExtra != nil {
		v, err := parseDuration(*raw.LimitExtra)
		if err != nil || v < 0 {
			return fmt.Errorf("smart_tests.limit_extra %q: must be a duration of 0 or more such as 1h, 90m or 1d", *raw.LimitExtra)
		}
		s.LimitExtra, s.limitExtraSet = v, true
	}
	for _, d := range []struct {
		key, text string
		dst       *time.Duration
	}{
		{"stagger", raw.Stagger, &s.Stagger},
		{"poll_interval", raw.PollInterval, &s.PollInterval},
		{"run_limit", raw.RunLimit, &s.RunLimit},
	} {
		if d.text == "" {
			continue
		}
		v, err := parseDuration(d.text)
		if err != nil || v <= 0 {
			return fmt.Errorf("smart_tests.%s %q: must be a positive duration such as 30s, 10m or 7d", d.key, d.text)
		}
		*d.dst = v
	}
	return nil
}

// maxKernelLogWindow bounds kernel_log.window; the collector keeps one
// timestamp per matched line for that long.
const maxKernelLogWindow = 24 * time.Hour

// minKernelLogWindow keeps the window above a few poll cycles, so a burst is
// still inside it when the rules next evaluate.
const minKernelLogWindow = 5 * time.Minute

// KernelLogConfig configures the kernel log collector. It is on unless
// Enabled is set to false, hence the pointer. Window is how far back the
// _recent items count lines; default 1h.
type KernelLogConfig struct {
	Enabled *bool         `yaml:"enabled"`
	Window  time.Duration `yaml:"window"`
}

// On reports whether the collector is switched on. An absent key means on.
func (k KernelLogConfig) On() bool { return k.Enabled == nil || *k.Enabled }

// UnmarshalYAML reads the window as text so that a day suffix works.
func (k *KernelLogConfig) UnmarshalYAML(unmarshal func(interface{}) error) error {
	var raw struct {
		Enabled *bool  `yaml:"enabled"`
		Window  string `yaml:"window"`
	}
	if err := unmarshal(&raw); err != nil {
		return err
	}
	*k = KernelLogConfig{Enabled: raw.Enabled}
	if raw.Window == "" {
		return nil
	}
	v, err := parseDuration(raw.Window)
	if err != nil || v < minKernelLogWindow || v > maxKernelLogWindow {
		return fmt.Errorf("kernel_log.window %q: must be between 5m and 24h, such as 30m or 1h", raw.Window)
	}
	k.Window = v
	return nil
}

// parseDuration is time.ParseDuration plus a whole-day form such as 7d.
func parseDuration(s string) (time.Duration, error) {
	if n, ok := strings.CutSuffix(s, "d"); ok {
		days, err := strconv.Atoi(n)
		// 106751 days is the most a time.Duration can hold.
		if err != nil || days < 0 || days > 106751 {
			return 0, fmt.Errorf("bad day count %q", s)
		}
		return time.Duration(days) * 24 * time.Hour, nil
	}
	return time.ParseDuration(s)
}

var (
	smartWindow  = regexp.MustCompile(`^(\d{2}):(\d{2})-(\d{2}):(\d{2})$`)
	smartWeekday = map[string]bool{"mon": true, "tue": true, "wed": true, "thu": true, "fri": true, "sat": true, "sun": true}
)

func (s SmartTestsConfig) validate() error {
	switch s.Type {
	case "long", "short":
	default:
		return fmt.Errorf("smart_tests.type %q: must be long or short", s.Type)
	}
	switch s.Schedule.Every {
	case "monthly":
		if n, err := strconv.Atoi(s.Schedule.Day); err != nil || n < 1 || n > 28 {
			return fmt.Errorf("smart_tests.schedule.day %q: monthly needs a day of the month from 1 to 28", s.Schedule.Day)
		}
	case "weekly":
		if !smartWeekday[s.Schedule.Day] {
			return fmt.Errorf("smart_tests.schedule.day %q: weekly needs mon, tue, wed, thu, fri, sat or sun", s.Schedule.Day)
		}
	default:
		return fmt.Errorf("smart_tests.schedule.every %q: must be monthly or weekly", s.Schedule.Every)
	}
	m := smartWindow.FindStringSubmatch(s.Schedule.Window)
	if m == nil {
		return fmt.Errorf("smart_tests.schedule.window %q: must look like 01:00-05:00", s.Schedule.Window)
	}
	for i, max := range []int{23, 59, 23, 59} {
		if n, _ := strconv.Atoi(m[i+1]); n > max {
			return fmt.Errorf("smart_tests.schedule.window %q: time out of range", s.Schedule.Window)
		}
	}
	if m[1] == m[3] && m[2] == m[4] {
		return fmt.Errorf("smart_tests.schedule.window %q: start and end are equal", s.Schedule.Window)
	}
	switch s.Disks {
	case "all":
	case "arrays":
		if len(s.Arrays) == 0 {
			return fmt.Errorf("smart_tests.arrays: must list at least one array or pool when disks is arrays")
		}
	default:
		return fmt.Errorf("smart_tests.disks %q: must be all or arrays", s.Disks)
	}
	if s.MaxParallel < 0 {
		return fmt.Errorf("smart_tests.max_parallel %d: must be 0 or more", s.MaxParallel)
	}
	if !(s.LimitFactor >= 1 && s.LimitFactor <= 10) {
		return fmt.Errorf("smart_tests.limit_factor %v: must be from 1 to 10", s.LimitFactor)
	}
	if s.LimitExtra < 0 {
		return fmt.Errorf("smart_tests.limit_extra %v: must be 0 or more", s.LimitExtra)
	}
	return nil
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

// SystemdConfig configures the systemd collector. Exclude lists unit name
// patterns (path.Match style) left out of the failed-unit count.
type SystemdConfig struct {
	Exclude []string `yaml:"exclude"`
}

func (s SystemdConfig) validate() error {
	for _, p := range s.Exclude {
		if _, err := path.Match(p, ""); err != nil {
			return fmt.Errorf("systemd.exclude pattern %q: %v", p, err)
		}
	}
	return nil
}

func (c Config) validate() error {
	if err := c.Systemd.validate(); err != nil {
		return err
	}
	if err := c.SmartTests.validate(); err != nil {
		return err
	}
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
		c.Update.Repo = "giovi321/server-status"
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
	if c.StateDir == "" {
		c.StateDir = "/var/lib/server-status"
	}
	s := &c.SmartTests
	if s.Type == "" {
		s.Type = "long"
	}
	if s.Schedule.Every == "" {
		s.Schedule.Every = "monthly"
	}
	if s.Schedule.Day == "" {
		s.Schedule.Day = "1"
		if s.Schedule.Every == "weekly" {
			s.Schedule.Day = "sun"
		}
	}
	if s.Schedule.Every == "monthly" {
		if n, err := strconv.Atoi(s.Schedule.Day); err == nil {
			s.Schedule.Day = strconv.Itoa(n)
		}
	}
	if s.Schedule.Window == "" {
		s.Schedule.Window = "01:00-05:00"
	}
	if s.Disks == "" {
		s.Disks = "all"
	}
	if s.Stagger == 0 {
		s.Stagger = 30 * time.Second
	}
	if s.PollInterval == 0 {
		s.PollInterval = 10 * time.Minute
	}
	if s.RunLimit == 0 {
		s.RunLimit = 7 * 24 * time.Hour
	}
	if !s.limitFactorSet {
		s.LimitFactor = 2
	}
	if !s.limitExtraSet {
		s.LimitExtra = time.Hour
	}
	if c.KernelLog.Window == 0 {
		c.KernelLog.Window = time.Hour
	}
	if c.Rsnapshot.Margin == "" {
		c.Rsnapshot.Margin = "8h"
	}
}
