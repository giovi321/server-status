package panopticon

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/version"
)

// FeatureConfig is the manifest feature that announces the config topic.
const FeatureConfig = "config"

// ConfigTopic is the retained effective config of a node, secrets removed.
func ConfigTopic(base, node string) string { return base + "/" + node + "/panopticon/config" }

// PublishedSink is the part of a sink that is safe to publish. Credentials
// are never copied, and a URL keeps only its scheme, host and port.
type PublishedSink struct {
	Type            string `json:"type"`
	Host            string `json:"host,omitempty"`
	Port            int    `json:"port,omitempty"`
	BaseTopic       string `json:"base_topic,omitempty"`
	DiscoveryPrefix string `json:"discovery_prefix,omitempty"`
	Retain          bool   `json:"retain"`
	QoS             int    `json:"qos"`
	URL             string `json:"url,omitempty"`
	OnChange        bool   `json:"on_change"`
}

// PublishedHTTP is the control server without its token.
type PublishedHTTP struct {
	Enabled bool   `json:"enabled"`
	Bind    string `json:"bind"`
	Port    int    `json:"port"`
}

// PublishedControl mirrors config.ControlConfig.
type PublishedControl struct {
	HTTP PublishedHTTP `json:"http"`
}

// PublishedRsnapshotEntry mirrors config.RsnapshotEntry.
type PublishedRsnapshotEntry struct {
	Path   string            `json:"path"`
	Name   string            `json:"name,omitempty"`
	MaxAge map[string]string `json:"max_age,omitempty"`
}

// PublishedRsnapshot mirrors config.RsnapshotConfig.
type PublishedRsnapshot struct {
	Configs    []PublishedRsnapshotEntry `json:"configs"`
	StuckAfter string                    `json:"stuck_after"`
	Margin     string                    `json:"margin"`
}

// PublishedUpdate mirrors config.UpdateConfig.
type PublishedUpdate struct {
	Repo                 string `json:"repo"`
	CheckIntervalSeconds int    `json:"check_interval_seconds"`
}

// PublishedPanopticon mirrors config.PanopticonConfig.
type PublishedPanopticon struct {
	Enabled         bool     `json:"enabled"`
	Kind            string   `json:"kind"`
	Address         string   `json:"address,omitempty"`
	Tags            []string `json:"tags,omitempty"`
	Doc             string   `json:"doc,omitempty"`
	ContainerLabels []string `json:"container_labels,omitempty"`
}

// PublishedSmartTests mirrors config.SmartTestsConfig. Durations are text
// such as 30s, 10m or 7d.
type PublishedSmartTests struct {
	Enabled      bool                   `json:"enabled"`
	Type         string                 `json:"type"`
	Schedule     PublishedSmartSchedule `json:"schedule"`
	Disks        string                 `json:"disks"`
	Arrays       []string               `json:"arrays,omitempty"`
	Exclude      []string               `json:"exclude,omitempty"`
	MaxParallel  int                    `json:"max_parallel"`
	Stagger      string                 `json:"stagger"`
	PollInterval string                 `json:"poll_interval"`
	RunLimit     string                 `json:"run_limit"`
	LimitFactor  float64                `json:"limit_factor"`
	LimitExtra   string                 `json:"limit_extra"`
}

// PublishedKernelLog mirrors config.KernelLogConfig. Enabled is the effective
// state: the collector is on unless the config says false.
type PublishedKernelLog struct {
	Enabled bool   `json:"enabled"`
	Window  string `json:"window"`
}

// PublishedSystemd mirrors config.SystemdConfig.
type PublishedSystemd struct {
	Exclude []string `json:"exclude"`
}

// PublishedPeerProbe mirrors config.PeerProbe. The URL keeps only scheme, host
// and port. The peer key is a public key.
type PublishedPeerProbe struct {
	Name      string `json:"name,omitempty"`
	Type      string `json:"type"`
	Address   string `json:"address,omitempty"`
	URL       string `json:"url,omitempty"`
	Connect   string `json:"connect,omitempty"`
	Expect    string `json:"expect,omitempty"`
	Interface string `json:"interface,omitempty"`
	PeerKey   string `json:"peer_key,omitempty"`
	MaxAge    string `json:"max_age,omitempty"`
}

// PublishedPeerObserver mirrors config.PeerObserver.
type PublishedPeerObserver struct {
	Name  string              `json:"name"`
	URL   string              `json:"url,omitempty"`
	Probe *PublishedPeerProbe `json:"probe,omitempty"`
}

// PublishedPeerTarget mirrors config.PeerTarget.
type PublishedPeerTarget struct {
	Name   string               `json:"name"`
	After  []string             `json:"after,omitempty"`
	Alert  string               `json:"alert"`
	Probes []PublishedPeerProbe `json:"probes"`
}

// PublishedTelegram says whether the bot is set up and where it connects.
// Token and chat id are never published.
type PublishedTelegram struct {
	Configured bool   `json:"configured"`
	APIURL     string `json:"api_url,omitempty"`
}

// PublishedPeers mirrors config.PeersConfig without the mesh secrets and the
// Telegram token and chat id.
type PublishedPeers struct {
	Enabled          bool                    `json:"enabled"`
	Observer         bool                    `json:"observer"`
	Name             string                  `json:"name,omitempty"`
	Interval         string                  `json:"interval"`
	DryRun           bool                    `json:"dry_run"`
	Rank             []string                `json:"rank,omitempty"`
	Listen           string                  `json:"listen,omitempty"`
	Resolvers        []string                `json:"resolvers,omitempty"`
	PanopticonTarget string                  `json:"panopticon_target,omitempty"`
	Controls         []PublishedPeerProbe    `json:"controls"`
	Observers        []PublishedPeerObserver `json:"observers"`
	Targets          []PublishedPeerTarget   `json:"targets"`
	Telegram         PublishedTelegram       `json:"telegram"`
}

func publishPeerProbe(p config.PeerProbe) PublishedPeerProbe {
	out := PublishedPeerProbe{Name: p.Name, Type: p.Type, Address: p.Address, URL: cleanURL(p.URL),
		Connect: p.Connect, Expect: p.Expect, Interface: p.Interface, PeerKey: p.PeerKey}
	if p.MaxAge != 0 {
		out.MaxAge = durationText(p.MaxAge)
	}
	return out
}

func publishPeers(c config.PeersConfig) PublishedPeers {
	p := PublishedPeers{
		Enabled: c.Enabled, Observer: c.Observer, Name: c.Name, Interval: durationText(c.Interval),
		DryRun: c.DryRun, Rank: c.Rank, Listen: c.Listen, Resolvers: c.Resolvers,
		PanopticonTarget: c.PanopticonTarget,
		Controls:         make([]PublishedPeerProbe, 0, len(c.Controls)),
		Observers:        make([]PublishedPeerObserver, 0, len(c.Observers)),
		Targets:          make([]PublishedPeerTarget, 0, len(c.Targets)),
		Telegram: PublishedTelegram{Configured: c.Telegram.Token != "" && c.Telegram.ChatID != "",
			APIURL: cleanURL(c.Telegram.APIURL)},
	}
	for _, pr := range c.Controls {
		p.Controls = append(p.Controls, publishPeerProbe(pr))
	}
	for _, o := range c.Observers {
		po := PublishedPeerObserver{Name: o.Name, URL: cleanURL(o.URL)}
		if o.Probe != nil {
			pp := publishPeerProbe(*o.Probe)
			po.Probe = &pp
		}
		p.Observers = append(p.Observers, po)
	}
	for _, t := range c.Targets {
		pt := PublishedPeerTarget{Name: t.Name, After: t.After, Alert: t.Alert,
			Probes: make([]PublishedPeerProbe, 0, len(t.Probes))}
		for _, pr := range t.Probes {
			pt.Probes = append(pt.Probes, publishPeerProbe(pr))
		}
		p.Targets = append(p.Targets, pt)
	}
	return p
}

// PublishedSmartSchedule mirrors config.SmartSchedule.
type PublishedSmartSchedule struct {
	Every  string `json:"every"`
	Day    string `json:"day"`
	Window string `json:"window"`
}

// durationText renders a duration with whole days as Nd, the form the config accepts.
func durationText(d time.Duration) string {
	if d > 0 && d%(24*time.Hour) == 0 {
		return strconv.Itoa(int(d/(24*time.Hour))) + "d"
	}
	s := d.String()
	if strings.HasSuffix(s, "m0s") {
		s = strings.TrimSuffix(s, "0s")
	}
	if strings.HasSuffix(s, "h0m") {
		s = strings.TrimSuffix(s, "0m")
	}
	return s
}

// PublishedConfig is the allowlisted view of config.Config. It is built field
// by field in BuildPublished; nothing is copied by reflection, so a new config
// field stays private until it is added here on purpose.
type PublishedConfig struct {
	Node            string              `json:"node"`
	FriendlyName    string              `json:"friendly_name,omitempty"`
	Parent          string              `json:"parent,omitempty"`
	Hierarchy       string              `json:"hierarchy"`
	Sinks           []PublishedSink     `json:"sinks"`
	Disks           map[string]string   `json:"disks,omitempty"`
	SmartAttributes string              `json:"smart_attributes"`
	Control         PublishedControl    `json:"control"`
	Update          PublishedUpdate     `json:"update"`
	Rsnapshot       PublishedRsnapshot  `json:"rsnapshot"`
	Panopticon      PublishedPanopticon `json:"panopticon"`
	SmartTests      PublishedSmartTests `json:"smart_tests"`
	KernelLog       PublishedKernelLog  `json:"kernel_log"`
	Systemd         PublishedSystemd    `json:"systemd"`
	Peers           PublishedPeers      `json:"peers"`
	StateDir        string              `json:"state_dir"`
}

// cleanURL keeps only scheme, host and port. User info, path, query and
// fragment are dropped, since expanded environment values can put secrets
// in any of them. An unparsable URL is withheld entirely.
func cleanURL(raw string) string {
	if raw == "" {
		return ""
	}
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" {
		return ""
	}
	return (&url.URL{Scheme: u.Scheme, Host: u.Host, Path: "/"}).String()
}

// BuildPublished maps the agent config to what may leave the host.
func BuildPublished(c config.Config) PublishedConfig {
	p := PublishedConfig{
		Node: c.Node, FriendlyName: c.FriendlyName, Parent: c.Parent, Hierarchy: c.Hierarchy,
		Sinks:           make([]PublishedSink, 0, len(c.Sinks)),
		SmartAttributes: c.SmartAttributes,
		Control: PublishedControl{HTTP: PublishedHTTP{
			Enabled: c.Control.HTTP.Enabled, Bind: c.Control.HTTP.Bind, Port: c.Control.HTTP.Port}},
		Update: PublishedUpdate{Repo: c.Update.Repo, CheckIntervalSeconds: c.Update.CheckIntervalSeconds},
		Rsnapshot: PublishedRsnapshot{
			Configs:    make([]PublishedRsnapshotEntry, 0, len(c.Rsnapshot.Configs)),
			StuckAfter: c.Rsnapshot.StuckAfter, Margin: c.Rsnapshot.Margin},
		Panopticon: PublishedPanopticon{
			Enabled: c.Panopticon.Enabled, Kind: c.Panopticon.Kind, Address: c.Panopticon.Address,
			Tags: c.Panopticon.Tags, Doc: c.Panopticon.Doc, ContainerLabels: c.Panopticon.ContainerLabels},
		SmartTests: PublishedSmartTests{
			Enabled: c.SmartTests.Enabled, Type: c.SmartTests.Type,
			Schedule: PublishedSmartSchedule{Every: c.SmartTests.Schedule.Every,
				Day: c.SmartTests.Schedule.Day, Window: c.SmartTests.Schedule.Window},
			Disks: c.SmartTests.Disks, Arrays: c.SmartTests.Arrays, Exclude: c.SmartTests.Exclude,
			MaxParallel: c.SmartTests.MaxParallel, Stagger: durationText(c.SmartTests.Stagger),
			PollInterval: durationText(c.SmartTests.PollInterval), RunLimit: durationText(c.SmartTests.RunLimit),
			LimitFactor: c.SmartTests.LimitFactor, LimitExtra: durationText(c.SmartTests.LimitExtra)},
		KernelLog: PublishedKernelLog{Enabled: c.KernelLog.On(), Window: durationText(c.KernelLog.Window)},
		Systemd:   PublishedSystemd{Exclude: append([]string{}, c.Systemd.Exclude...)},
		Peers:     publishPeers(c.Peers),
		StateDir:  c.StateDir,
	}
	if len(c.Disks) > 0 {
		p.Disks = make(map[string]string, len(c.Disks))
		for k, v := range c.Disks {
			p.Disks[k] = v
		}
	}
	for _, s := range c.Sinks {
		p.Sinks = append(p.Sinks, PublishedSink{
			Type: s.Type, Host: s.Host, Port: s.Port, BaseTopic: s.BaseTopic,
			DiscoveryPrefix: s.DiscoveryPrefix, Retain: s.Retain, QoS: s.QoS,
			URL: cleanURL(s.URL), OnChange: s.OnChange})
	}
	for _, e := range c.Rsnapshot.Configs {
		pe := PublishedRsnapshotEntry{Path: e.Path, Name: e.Name}
		if len(e.MaxAge) > 0 {
			pe.MaxAge = make(map[string]string, len(e.MaxAge))
			for k, v := range e.MaxAge {
				pe.MaxAge[k] = v
			}
		}
		p.Rsnapshot.Configs = append(p.Rsnapshot.Configs, pe)
	}
	return p
}

// ConfigMessage is the retained payload of the config topic.
type ConfigMessage struct {
	V           int               `json:"v"`
	Agent       string            `json:"agent"`
	Version     string            `json:"version"`
	ConfigPath  string            `json:"config_path"`
	LoadedAt    string            `json:"loaded_at"`
	FileSHA256  string            `json:"file_sha256"`
	FileChanged bool              `json:"file_changed"`
	Config      PublishedConfig   `json:"config"`
	Flags       map[string]string `json:"flags"`
}

// ConfigPayload renders the config topic payload. fileSHA is the hash of the
// file as the agent loaded it; changed says the file on disk differs now.
// flags are the command-line values that shape behaviour, already allowlisted
// by the caller.
func ConfigPayload(c config.Config, path string, loadedAt time.Time, fileSHA string, changed bool, flags map[string]string) ([]byte, error) {
	if flags == nil {
		flags = map[string]string{}
	}
	return json.Marshal(ConfigMessage{
		V: V, Agent: AgentName, Version: version.Version, ConfigPath: path,
		LoadedAt: stamp(loadedAt), FileSHA256: fileSHA, FileChanged: changed,
		Config: BuildPublished(c), Flags: flags,
	})
}

// FileSHA is the hex SHA-256 of a config file's bytes.
func FileSHA(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

// ConfigPublisher publishes the config topic: once, then again whenever the
// file on disk starts or stops differing from what the agent loaded. The agent
// has no reload, so a differing file means a restart is due.
type ConfigPublisher struct {
	Config    config.Config
	Path      string
	LoadedAt  time.Time
	LoadedSHA string
	Flags     map[string]string
	// Read returns the current file; nil means os.ReadFile.
	Read func(path string) ([]byte, error)
	// Publish sends the payload to every sink.
	Publish func([]byte) error

	mu   sync.Mutex
	sent string // state of the last payload that went out
}

// Render builds the payload for the file as it is now. When the file cannot be
// read it reports the loaded state rather than a change.
func (p *ConfigPublisher) Render() ([]byte, string, error) {
	changed := false
	read := p.Read
	if read == nil {
		read = os.ReadFile
	}
	if raw, err := read(p.Path); err == nil {
		changed = FileSHA(raw) != p.LoadedSHA
	}
	body, err := ConfigPayload(p.Config, p.Path, p.LoadedAt, p.LoadedSHA, changed, p.Flags)
	state := "loaded"
	if changed {
		state = "changed"
	}
	return body, state, err
}

// Cycle publishes when the state differs from the last one that went out, or
// when force is set. It reports whether a payload was sent.
func (p *ConfigPublisher) Cycle(force bool) (bool, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	body, state, err := p.Render()
	if err != nil {
		return false, err
	}
	if !force && state == p.sent {
		return false, nil
	}
	if p.Publish == nil {
		return false, nil
	}
	if err := p.Publish(body); err != nil {
		return false, err
	}
	p.sent = state
	return true, nil
}
