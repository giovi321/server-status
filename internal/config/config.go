// Package config loads and defaults the agent configuration.
package config

import (
	"fmt"
	"net"
	"net/url"
	"os"
	"path"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode"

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
	Peers           PeersConfig       `yaml:"peers"`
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
	if err := c.Peers.validate(); err != nil {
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
	c.Peers.applyDefaults(c.Node)
}

// Peer watch bounds and defaults.
const (
	minPeersInterval = 15 * time.Second
	maxPeersInterval = 5 * time.Minute
)

// Observer roles.
const (
	RolePrimary = "primary"
	RoleBackup  = "backup"
)

// PeersConfig configures the peer watch: hosts outside a site that probe a set
// of targets and tell a person when one is down. Observers do not talk to each
// other: each judges the targets from its own probes. The primary sends its
// messages; a backup sends only while its primary probes all fail. Off unless
// Enabled is true; the other keys are validated only when it is, but unknown
// keys are refused either way.
type PeersConfig struct {
	Enabled          bool           `yaml:"enabled"`
	Observer         bool           `yaml:"observer"`
	Name             string         `yaml:"name"`              // default: Config.Node
	Interval         time.Duration  `yaml:"interval"`          // default 60s, allowed 15s..5m
	DryRun           bool           `yaml:"dry_run"`           // log messages instead of sending
	Role             string         `yaml:"role"`              // observers: primary or backup
	PrimaryProbes    []PeerProbe    `yaml:"primary_probe"`     // backup: the primary is down when all fail; one probe or a list
	Resolvers        []string       `yaml:"resolvers"`         // ip:port DNS servers for probes and Telegram; empty = system
	PanopticonTarget string         `yaml:"panopticon_target"` // target whose "up" verdict suppresses fallback messages
	Controls         []PeerProbe    `yaml:"controls"`
	Targets          []PeerTarget   `yaml:"targets"`
	Telegram         TelegramConfig `yaml:"telegram"`
}

// PeerTarget is a thing the watch judges up or down from its probes.
type PeerTarget struct {
	Name   string      `yaml:"name"`
	After  []string    `yaml:"after"` // targets that must be up for this one to be judged
	Alert  string      `yaml:"alert"` // "always" or "fallback" (default)
	Probes []PeerProbe `yaml:"probes"`
}

// PeerProbe is one check: tcp, http or wg_handshake.
type PeerProbe struct {
	Name      string        `yaml:"name"`
	Type      string        `yaml:"type"`      // tcp, http, wg_handshake
	Address   string        `yaml:"address"`   // tcp: host:port
	URL       string        `yaml:"url"`       // http: http:// or https:// URL
	Connect   string        `yaml:"connect"`   // http: optional ip:port dialled instead of the URL host
	Expect    string        `yaml:"expect"`    // http: "any" (default: any response below 500) or "2xx"
	Interface string        `yaml:"interface"` // wg_handshake
	PeerKey   string        `yaml:"peer_key"`  // wg_handshake: the peer's public key
	MaxAge    time.Duration `yaml:"max_age"`   // wg_handshake: default 4m
}

// TelegramConfig is the bot that sends the messages.
type TelegramConfig struct {
	Token  string `yaml:"token"`
	ChatID string `yaml:"chat_id"`
	APIURL string `yaml:"api_url"` // default https://api.telegram.org
}

// removedPeerKeys are keys of the view-exchange design that never shipped.
// They get their own error, so an old config says what changed.
var removedPeerKeys = map[string]bool{
	"listen": true, "secret": true, "previous_secret": true, "rank": true, "observers": true,
}

// checkKeys refuses a mapping key not in allowed. where names the block.
func checkKeys(n *yaml.Node, where string, allowed ...string) error {
	if n.Kind != yaml.MappingNode {
		return nil
	}
	ok := make(map[string]bool, len(allowed))
	for _, a := range allowed {
		ok[a] = true
	}
	for i := 0; i+1 < len(n.Content); i += 2 {
		k := n.Content[i].Value
		if ok[k] {
			continue
		}
		if where == "peers" && removedPeerKeys[k] {
			return fmt.Errorf("peers.%s (line %d): no longer supported: observers do not exchange views; "+
				"use peers.role and, on a backup, peers.primary_probe", k, n.Content[i].Line)
		}
		return fmt.Errorf("%s.%s (line %d): unknown key", where, k, n.Content[i].Line)
	}
	return nil
}

// UnmarshalYAML refuses unknown keys, reads interval as text so that a day
// suffix works, and takes primary_probe as one probe or a list. The interval
// range is checked in validate, and only when the watch is enabled.
func (p *PeersConfig) UnmarshalYAML(n *yaml.Node) error {
	if err := checkKeys(n, "peers", "enabled", "observer", "name", "interval", "dry_run", "role",
		"primary_probe", "resolvers", "panopticon_target", "controls", "targets", "telegram"); err != nil {
		return err
	}
	var raw struct {
		Enabled          bool           `yaml:"enabled"`
		Observer         bool           `yaml:"observer"`
		Name             string         `yaml:"name"`
		Interval         string         `yaml:"interval"`
		DryRun           bool           `yaml:"dry_run"`
		Role             string         `yaml:"role"`
		PrimaryProbe     yaml.Node      `yaml:"primary_probe"`
		Resolvers        []string       `yaml:"resolvers"`
		PanopticonTarget string         `yaml:"panopticon_target"`
		Controls         []PeerProbe    `yaml:"controls"`
		Targets          []PeerTarget   `yaml:"targets"`
		Telegram         TelegramConfig `yaml:"telegram"`
	}
	if err := n.Decode(&raw); err != nil {
		return err
	}
	*p = PeersConfig{Enabled: raw.Enabled, Observer: raw.Observer, Name: raw.Name, DryRun: raw.DryRun,
		Role: raw.Role, Resolvers: raw.Resolvers, PanopticonTarget: raw.PanopticonTarget,
		Controls: raw.Controls, Targets: raw.Targets, Telegram: raw.Telegram}
	pn := &raw.PrimaryProbe
	if pn.Kind == yaml.AliasNode && pn.Alias != nil {
		pn = pn.Alias
	}
	switch pn.Kind {
	case 0:
	case yaml.MappingNode:
		var one PeerProbe
		if err := pn.Decode(&one); err != nil {
			return err
		}
		p.PrimaryProbes = []PeerProbe{one}
	case yaml.SequenceNode:
		if err := pn.Decode(&p.PrimaryProbes); err != nil {
			return err
		}
	default:
		if pn.Tag != "!!null" {
			return fmt.Errorf("peers.primary_probe (line %d): must be a probe or a list of probes", raw.PrimaryProbe.Line)
		}
	}
	if raw.Interval != "" {
		v, err := parseDuration(raw.Interval)
		if err != nil {
			return fmt.Errorf("peers.interval %q: must be a duration such as 60s or 2m", raw.Interval)
		}
		p.Interval = v
	}
	return nil
}

// UnmarshalYAML refuses unknown keys.
func (t *PeerTarget) UnmarshalYAML(n *yaml.Node) error {
	if err := checkKeys(n, "peers.targets[]", "name", "after", "alert", "probes"); err != nil {
		return err
	}
	type plain PeerTarget
	return n.Decode((*plain)(t))
}

// UnmarshalYAML refuses unknown keys.
func (c *TelegramConfig) UnmarshalYAML(n *yaml.Node) error {
	if err := checkKeys(n, "peers.telegram", "token", "chat_id", "api_url"); err != nil {
		return err
	}
	type plain TelegramConfig
	return n.Decode((*plain)(c))
}

// UnmarshalYAML refuses unknown keys and reads max_age as text so that a day
// suffix works.
func (p *PeerProbe) UnmarshalYAML(n *yaml.Node) error {
	if err := checkKeys(n, "peers probe", "name", "type", "address", "url", "connect", "expect",
		"interface", "peer_key", "max_age"); err != nil {
		return err
	}
	var raw struct {
		Name      string `yaml:"name"`
		Type      string `yaml:"type"`
		Address   string `yaml:"address"`
		URL       string `yaml:"url"`
		Connect   string `yaml:"connect"`
		Expect    string `yaml:"expect"`
		Interface string `yaml:"interface"`
		PeerKey   string `yaml:"peer_key"`
		MaxAge    string `yaml:"max_age"`
	}
	if err := n.Decode(&raw); err != nil {
		return err
	}
	*p = PeerProbe{Name: raw.Name, Type: raw.Type, Address: raw.Address, URL: raw.URL,
		Connect: raw.Connect, Expect: raw.Expect, Interface: raw.Interface, PeerKey: raw.PeerKey}
	if raw.MaxAge != "" {
		v, err := parseDuration(raw.MaxAge)
		if err != nil || v <= 0 {
			return fmt.Errorf("peers probe max_age %q: must be a positive duration such as 4m", raw.MaxAge)
		}
		p.MaxAge = v
	}
	return nil
}

func (p *PeerProbe) applyDefaults() {
	switch p.Type {
	case "http":
		if p.Expect == "" {
			p.Expect = "any"
		}
	case "wg_handshake":
		if p.MaxAge == 0 {
			p.MaxAge = 4 * time.Minute
		}
	}
}

func (p *PeersConfig) applyDefaults(node string) {
	if p.Name == "" {
		p.Name = node
	}
	if p.Interval == 0 {
		p.Interval = 60 * time.Second
	}
	if p.Telegram.APIURL == "" {
		p.Telegram.APIURL = "https://api.telegram.org"
	}
	for i := range p.Controls {
		p.Controls[i].applyDefaults()
	}
	for i := range p.PrimaryProbes {
		p.PrimaryProbes[i].applyDefaults()
	}
	for i := range p.Targets {
		t := &p.Targets[i]
		if t.Alert == "" {
			t.Alert = "fallback"
		}
		for j := range t.Probes {
			t.Probes[j].applyDefaults()
		}
	}
}

var peerTargetName = regexp.MustCompile(`^[a-z0-9][a-z0-9-]*$`)

// reservedPeerNames are the keys of the controls and primary items, so no
// target may use them.
var reservedPeerNames = map[string]bool{"controls": true, "primary": true}

// peerHostName checks a name that becomes an MQTT topic segment. Upper case is
// allowed, since host names are.
func peerHostName(key, v string) error {
	if v == "" || strings.ContainsAny(v, "/+#") || strings.IndexFunc(v, unicode.IsSpace) >= 0 {
		return fmt.Errorf("%s %q: must be non-empty with no '/', '+', '#' or whitespace", key, v)
	}
	return nil
}

// ipPort checks a literal ip:port. Wildcard hosts are refused when
// allowWildcard is false.
func ipPort(s string, allowWildcard bool) error {
	host, port, err := net.SplitHostPort(s)
	if err != nil {
		return err
	}
	ip := net.ParseIP(host)
	if ip == nil {
		return fmt.Errorf("host %q is not a literal IP address", host)
	}
	if !allowWildcard && ip.IsUnspecified() {
		return fmt.Errorf("host %q is a wildcard address", host)
	}
	if n, err := strconv.Atoi(port); err != nil || n < 1 || n > 65535 {
		return fmt.Errorf("port %q must be from 1 to 65535", port)
	}
	return nil
}

func httpURL(s string) error {
	u, err := url.Parse(s)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return fmt.Errorf("must be an http:// or https:// URL")
	}
	return nil
}

func (pr PeerProbe) validate(where string) error {
	switch pr.Type {
	case "tcp":
		host, port, err := net.SplitHostPort(pr.Address)
		n, perr := strconv.Atoi(port)
		if err != nil || host == "" || perr != nil || n < 1 || n > 65535 {
			return fmt.Errorf("%s.address %q: tcp probe needs host:port", where, pr.Address)
		}
	case "http":
		if err := httpURL(pr.URL); err != nil {
			return fmt.Errorf("%s.url: %v", where, err)
		}
		if pr.Connect != "" {
			if err := ipPort(pr.Connect, true); err != nil {
				return fmt.Errorf("%s.connect %q: %v", where, pr.Connect, err)
			}
		}
		if pr.Expect != "any" && pr.Expect != "2xx" {
			return fmt.Errorf("%s.expect %q: must be any or 2xx", where, pr.Expect)
		}
	case "wg_handshake":
		if pr.Interface == "" || pr.PeerKey == "" {
			return fmt.Errorf("%s: wg_handshake probe needs interface and peer_key", where)
		}
		if pr.MaxAge <= 0 {
			return fmt.Errorf("%s.max_age: wg_handshake probe needs a positive max_age", where)
		}
	default:
		return fmt.Errorf("%s.type %q: must be tcp, http or wg_handshake", where, pr.Type)
	}
	return nil
}

func (p PeersConfig) validate() error {
	if !p.Enabled {
		return nil
	}
	if p.Name == "" {
		return fmt.Errorf("peers.name: empty, and the config has no node name to default to")
	}
	if err := peerHostName("peers.name", p.Name); err != nil {
		return err
	}
	if p.Interval < minPeersInterval || p.Interval > maxPeersInterval {
		return fmt.Errorf("peers.interval %v: must be between 15s and 5m", p.Interval)
	}
	for _, r := range p.Resolvers {
		if err := ipPort(r, false); err != nil {
			return fmt.Errorf("peers.resolvers %q: must be a specific ip:port: %v", r, err)
		}
	}
	if p.Observer {
		switch p.Role {
		case RolePrimary:
			if len(p.PrimaryProbes) > 0 {
				return fmt.Errorf("peers.primary_probe: only a backup observer probes the primary")
			}
		case RoleBackup:
			if len(p.PrimaryProbes) == 0 {
				return fmt.Errorf("peers.primary_probe: a backup observer needs at least one probe of its primary")
			}
		default:
			return fmt.Errorf("peers.role %q: an observer must be primary or backup", p.Role)
		}
		if len(p.Controls) == 0 {
			return fmt.Errorf("peers.controls: an observer needs at least one control probe")
		}
		if !p.DryRun && (p.Telegram.Token == "" || p.Telegram.ChatID == "") {
			return fmt.Errorf("peers.telegram: an observer that is not in dry_run needs token and chat_id")
		}
	} else {
		if p.Role != "" {
			return fmt.Errorf("peers.role: only an observer has a role")
		}
		if len(p.PrimaryProbes) > 0 {
			return fmt.Errorf("peers.primary_probe: only a backup observer probes the primary")
		}
	}
	if p.telegramURLBad() {
		return fmt.Errorf("peers.telegram.api_url: must be an http:// or https:// URL")
	}
	for i, c := range p.Controls {
		if err := c.validate(fmt.Sprintf("peers.controls[%d]", i)); err != nil {
			return err
		}
	}
	for i, c := range p.PrimaryProbes {
		if err := c.validate(fmt.Sprintf("peers.primary_probe[%d]", i)); err != nil {
			return err
		}
	}
	names := map[string]bool{}
	earlier := map[string]bool{}
	for i, t := range p.Targets {
		if !peerTargetName.MatchString(t.Name) {
			return fmt.Errorf("peers.targets[%d].name %q: must match %s", i, t.Name, peerTargetName)
		}
		if reservedPeerNames[t.Name] {
			return fmt.Errorf("peers.targets[%d].name %q: reserved for the %s item", i, t.Name, t.Name)
		}
		if names[t.Name] {
			return fmt.Errorf("peers.targets[%d].name %q: duplicate of another target", i, t.Name)
		}
		names[t.Name] = true
		switch t.Alert {
		case "always", "fallback":
		default:
			return fmt.Errorf("peers.targets[%d].alert %q: must be always or fallback", i, t.Alert)
		}
		for _, a := range t.After {
			if !earlier[a] {
				return fmt.Errorf("peers.targets[%d].after %q: must name a target listed before this one", i, a)
			}
		}
		if len(t.Probes) == 0 {
			return fmt.Errorf("peers.targets[%d] %q: needs at least one probe", i, t.Name)
		}
		for j, pr := range t.Probes {
			if err := pr.validate(fmt.Sprintf("peers.targets[%d].probes[%d]", i, j)); err != nil {
				return err
			}
		}
		earlier[t.Name] = true
	}
	if p.PanopticonTarget != "" && !earlier[p.PanopticonTarget] {
		return fmt.Errorf("peers.panopticon_target %q: must name a target", p.PanopticonTarget)
	}
	return nil
}

// telegramURLBad reports a set api_url that is not an http or https URL.
func (p PeersConfig) telegramURLBad() bool {
	return p.Telegram.APIURL != "" && httpURL(p.Telegram.APIURL) != nil
}
