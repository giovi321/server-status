package panopticon

import (
	"encoding/json"
	"reflect"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/giovi321/server-status/internal/config"
)

// notPublished lists every leaf of config.Config that is deliberately left
// out of the published config, with the reason. Every other leaf must change
// the published config when it changes. A new config field fails
// TestEveryConfigFieldDecided until it is added to one side.
var notPublished = map[string]string{
	"sinks.username":     "credential",
	"sinks.password":     "credential",
	"sinks.token":        "credential",
	"control.http.token": "credential",

	"peers.secret":           "mesh signing key",
	"peers.previous_secret":  "mesh signing key accepted during rotation",
	"peers.telegram.token":   "credential; only whether both token and chat id are set is published",
	"peers.telegram.chat_id": "identifies the private chat; only whether both token and chat id are set is published",
}

// publishedPaths lists the leaves that are mapped into PublishedConfig.
var publishedPaths = []string{
	"node", "friendly_name", "parent", "hierarchy",
	"sinks.type", "sinks.host", "sinks.port", "sinks.base_topic", "sinks.discovery_prefix",
	"sinks.retain", "sinks.qos", "sinks.url", "sinks.on_change",
	"disks", "smart_attributes",
	"control.http.enabled", "control.http.bind", "control.http.port",
	"update.repo", "update.check_interval_seconds",
	"rsnapshot.configs.path", "rsnapshot.configs.name", "rsnapshot.configs.max_age",
	"rsnapshot.stuck_after", "rsnapshot.margin",
	"panopticon.enabled", "panopticon.kind", "panopticon.address", "panopticon.tags",
	"panopticon.doc", "panopticon.container_labels",
	"state_dir",
	"peers.enabled", "peers.observer", "peers.name", "peers.interval", "peers.dry_run", "peers.rank",
	"peers.listen", "peers.resolvers", "peers.panopticon_target",
	"peers.controls.name", "peers.controls.type", "peers.controls.address", "peers.controls.url",
	"peers.controls.connect", "peers.controls.expect", "peers.controls.interface", "peers.controls.peer_key",
	"peers.controls.max_age",
	"peers.observers.name", "peers.observers.url", "peers.observers.probe.name", "peers.observers.probe.type",
	"peers.observers.probe.address", "peers.observers.probe.url", "peers.observers.probe.connect",
	"peers.observers.probe.expect", "peers.observers.probe.interface", "peers.observers.probe.peer_key",
	"peers.observers.probe.max_age",
	"peers.targets.name", "peers.targets.after", "peers.targets.alert",
	"peers.targets.probes.name", "peers.targets.probes.type", "peers.targets.probes.address",
	"peers.targets.probes.url", "peers.targets.probes.connect", "peers.targets.probes.expect",
	"peers.targets.probes.interface", "peers.targets.probes.peer_key", "peers.targets.probes.max_age",
	"peers.telegram.api_url",
	"kernel_log.enabled", "kernel_log.window", "systemd.exclude",
	"smart_tests.enabled", "smart_tests.type", "smart_tests.schedule.every", "smart_tests.schedule.day",
	"smart_tests.schedule.window", "smart_tests.disks", "smart_tests.arrays", "smart_tests.exclude",
	"smart_tests.max_parallel", "smart_tests.stagger", "smart_tests.poll_interval", "smart_tests.run_limit",
	"smart_tests.limit_factor", "smart_tests.limit_extra",
}

// leaves returns the yaml path of every leaf field of t. A struct or a slice
// of structs is walked; maps and slices of scalars are leaves.
func leaves(t reflect.Type, prefix string) []string {
	var out []string
	for i := 0; i < t.NumField(); i++ {
		f := t.Field(i)
		if !f.IsExported() {
			continue // bookkeeping, not a config key
		}
		name, _, _ := strings.Cut(f.Tag.Get("yaml"), ",")
		if name == "" || name == "-" {
			name = strings.ToLower(f.Name)
		}
		path := prefix + name
		ft := f.Type
		if ft.Kind() == reflect.Slice && ft.Elem().Kind() == reflect.Struct {
			ft = ft.Elem()
		}
		if ft.Kind() == reflect.Ptr && ft.Elem().Kind() == reflect.Struct {
			ft = ft.Elem()
		}
		if ft.Kind() == reflect.Struct {
			out = append(out, leaves(ft, path+".")...)
			continue
		}
		out = append(out, path)
	}
	return out
}

// setLeaf walks cfg along path, creating one-element slices on the way, and
// sets the leaf to a non-zero value when set is true.
func setLeaf(v reflect.Value, parts []string, set bool) {
	t := v.Type()
	for i := 0; i < t.NumField(); i++ {
		f := t.Field(i)
		name, _, _ := strings.Cut(f.Tag.Get("yaml"), ",")
		if name != parts[0] {
			continue
		}
		fv := v.Field(i)
		if f.Type.Kind() == reflect.Slice && f.Type.Elem().Kind() == reflect.Struct {
			if fv.Len() == 0 {
				fv.Set(reflect.MakeSlice(f.Type, 1, 1))
			}
			setLeaf(fv.Index(0), parts[1:], set)
			return
		}
		if f.Type.Kind() == reflect.Struct {
			setLeaf(fv, parts[1:], set)
			return
		}
		if f.Type.Kind() == reflect.Ptr && f.Type.Elem().Kind() == reflect.Struct {
			if fv.IsNil() {
				fv.Set(reflect.New(f.Type.Elem()))
			}
			setLeaf(fv.Elem(), parts[1:], set)
			return
		}
		if !set {
			return
		}
		switch f.Type.Kind() {
		case reflect.Ptr:
			// *bool: the collector default is true, so the changed value is false.
			fv.Set(reflect.ValueOf(new(bool)))
		case reflect.String:
			fv.SetString("https://example.net/x")
		case reflect.Bool:
			fv.SetBool(true)
		case reflect.Int, reflect.Int64:
			fv.SetInt(4242)
		case reflect.Float64:
			fv.SetFloat(4.5)
		case reflect.Slice:
			fv.Set(reflect.ValueOf([]string{"x"}))
		case reflect.Map:
			fv.Set(reflect.ValueOf(map[string]string{"k": "v"}))
		default:
			panic("unhandled kind " + f.Type.Kind().String())
		}
		return
	}
	panic("no field " + parts[0])
}

func publishedJSON(t *testing.T, c config.Config) string {
	t.Helper()
	b, err := json.Marshal(BuildPublished(c))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestEveryConfigFieldDecided(t *testing.T) {
	pub := map[string]bool{}
	for _, p := range publishedPaths {
		pub[p] = true
	}
	secretName := regexp.MustCompile(`(?i)(password|passwd|passphrase|secret|token|api[_-]?key|apikey|access[_-]?key|private[_-]?key|authorization|credential)`)
	seen := map[string]bool{}
	for _, path := range leaves(reflect.TypeOf(config.Config{}), "") {
		seen[path] = true
		_, np := notPublished[path]
		if np == pub[path] {
			t.Errorf("config field %q must be in exactly one of publishedPaths and notPublished", path)
			continue
		}
		var base, with config.Config
		setLeaf(reflect.ValueOf(&base).Elem(), strings.Split(path, "."), false)
		setLeaf(reflect.ValueOf(&with).Elem(), strings.Split(path, "."), true)
		differs := publishedJSON(t, base) != publishedJSON(t, with)
		switch {
		case pub[path] && !differs:
			t.Errorf("field %q is listed as published but does not reach the payload", path)
		case np && differs:
			t.Errorf("field %q is listed as not published but reaches the payload", path)
		}
		if pub[path] && secretName.MatchString(path) {
			t.Errorf("field %q matches the secret name pattern and must not be published", path)
		}
		if np && notPublished[path] == "" {
			t.Errorf("notPublished %q needs a reason", path)
		}
	}
	for p := range pub {
		if !seen[p] {
			t.Errorf("publishedPaths names %q, which is not a config field", p)
		}
	}
	for p := range notPublished {
		if !seen[p] {
			t.Errorf("notPublished names %q, which is not a config field", p)
		}
	}
}

// Secret shapes, as Panopticon strips them from text.
var (
	secretKeyVal = regexp.MustCompile(`(?i)(password|passwd|passphrase|secret|token|api[_-]?key|apikey|access[_-]?key|private[_-]?key|client[_-]?secret|authorization|bearer|credentials?)["'*` + "`" + `\]]*\s*[:=]\s*\S`)
	secretShapes = []*regexp.Regexp{
		regexp.MustCompile(`sk-ant-[A-Za-z0-9_-]{8,}`),
		regexp.MustCompile(`gh[pousr]_[A-Za-z0-9]{20,}`),
		regexp.MustCompile(`github_pat_[A-Za-z0-9_]{20,}`),
		regexp.MustCompile(`xox[abposr]-[A-Za-z0-9-]{10,}`),
		regexp.MustCompile(`AKIA[0-9A-Z]{16}`),
		regexp.MustCompile(`eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}`),
		regexp.MustCompile(`\$2[aby]\$\d\d\$[./A-Za-z0-9]{53}`),
		regexp.MustCompile(`(?i)bearer\s+[A-Za-z0-9._~+/=-]{16,}`),
	}
	urlCreds = regexp.MustCompile(`://[^/\s:@]+:[^/\s@]+@`)
)

func cfgFixture() config.Config {
	return config.Config{
		Node: "host1", FriendlyName: "Host One", Parent: "host2", Hierarchy: "grouped",
		Sinks: []config.SinkConfig{
			{Type: "mqtt", Host: "192.0.2.5", Port: 1883, Username: "mqttuser", Password: "hunter2-secret",
				BaseTopic: "server-status", DiscoveryPrefix: "homeassistant", Retain: true, QoS: 1, OnChange: true},
			{Type: "webhook", URL: "https://hookuser:hookpass@example.net/in?key=tok_abcdef123456#frag",
				Token: "tok_abcdef123456"},
		},
		Disks:           map[string]string{"WD-0001": "data1"},
		SmartAttributes: "curated",
		Control: config.ControlConfig{HTTP: config.HTTPConfig{Enabled: true, Bind: "127.0.0.1", Port: 8080,
			Token: "tok_abcdef123456"}},
		Update:    config.UpdateConfig{Repo: "example/server-status", CheckIntervalSeconds: 21600},
		Rsnapshot: config.RsnapshotConfig{Configs: []config.RsnapshotEntry{{Path: "/etc/rsnapshot.conf", Name: "main", MaxAge: map[string]string{"daily": "30h"}}}, StuckAfter: "12h", Margin: "8h"},
		Panopticon: config.PanopticonConfig{Enabled: true, Kind: "host", Address: "192.0.2.10",
			Tags: []string{"web"}, Doc: "docs/hosts/host1.md", ContainerLabels: []string{"app.*"}},
		Peers: config.PeersConfig{Enabled: true, Observer: true, Name: "host1", Interval: time.Minute,
			Secret: "mesh_secret_value_0123456789abcdef", PreviousSecret: "old_mesh_secret_0123456789abcdef",
			Telegram: config.TelegramConfig{Token: "123456:tg_token_value", ChatID: "-100777",
				APIURL: "https://api.telegram.org"},
			Observers: []config.PeerObserver{{Name: "observer-b", URL: "http://192.0.2.20:9465/x?y=z"}},
		},
	}
}

func TestNoSecretShapes(t *testing.T) {
	loaded := time.Date(2026, 12, 11, 10, 0, 0, 0, time.UTC)
	b, err := ConfigPayload(cfgFixture(), "/etc/server-status/config.yaml", loaded, "abc", false,
		map[string]string{"interval": "60s"})
	if err != nil {
		t.Fatal(err)
	}
	s := string(b)
	for _, bad := range []string{"hunter2-secret", "tok_abcdef123456", "hookpass", "hookuser", "mqttuser", "key=", "frag",
		"mesh_secret_value_0123456789abcdef", "old_mesh_secret_0123456789abcdef", "123456:tg_token_value", "-100777"} {
		if strings.Contains(s, bad) {
			t.Errorf("payload contains %q: %s", bad, s)
		}
	}
	if secretKeyVal.MatchString(s) {
		t.Errorf("payload matches the secret key pattern: %s", s)
	}
	if urlCreds.MatchString(s) {
		t.Errorf("payload has URL credentials: %s", s)
	}
	for _, re := range secretShapes {
		if re.MatchString(s) {
			t.Errorf("payload matches secret shape %v: %s", re, s)
		}
	}
	// What should be there is there.
	for _, want := range []string{"192.0.2.5", "server-status", "example.net", "data1", "/etc/rsnapshot.conf", "docs/hosts/host1.md", "192.0.2.20"} {
		if !strings.Contains(s, want) {
			t.Errorf("payload lacks %q: %s", want, s)
		}
	}
}

func TestURLCleaned(t *testing.T) {
	cases := map[string]string{
		"https://u:p@example.net/hook?token=abc&x=1#f": "https://example.net/",
		"https://example.net/hook":                     "https://example.net/",
		"http://user@example.net:8080/a/b?q=1":         "http://example.net:8080/",
		"mqtt://user:pw@192.0.2.5:1883/?token=x":       "mqtt://192.0.2.5:1883/",
		"https://hooks.example.net/T000/secretpath":    "https://hooks.example.net/",
		"":               "",
		"://bad url\x7f": "",
	}
	for in, want := range cases {
		if got := cleanURL(in); got != want {
			t.Errorf("cleanURL(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestConfigTopic(t *testing.T) {
	if got := ConfigTopic("server-status", "host1"); got != "server-status/host1/panopticon/config" {
		t.Fatal(got)
	}
}

func TestConfigPayloadShape(t *testing.T) {
	loaded := time.Date(2026, 12, 11, 10, 0, 0, 0, time.UTC)
	b, err := ConfigPayload(cfgFixture(), "/etc/server-status/config.yaml", loaded, "abc", false,
		map[string]string{"interval": "60s"})
	if err != nil {
		t.Fatal(err)
	}
	m := decode(t, b)
	for k, want := range map[string]any{
		"v": 1.0, "agent": "server-status", "config_path": "/etc/server-status/config.yaml",
		"loaded_at": "2026-12-11T10:00:00Z", "file_sha256": "abc", "file_changed": false,
	} {
		if !reflect.DeepEqual(m[k], want) {
			t.Errorf("%s = %v, want %v", k, m[k], want)
		}
	}
	if _, ok := m["version"]; !ok {
		t.Error("no version")
	}
	if !reflect.DeepEqual(m["flags"], map[string]any{"interval": "60s"}) {
		t.Errorf("flags %v", m["flags"])
	}
	if _, ok := m["config"].(map[string]any); !ok {
		t.Errorf("config %v", m["config"])
	}
}

func TestFileChangedRepublish(t *testing.T) {
	content := "node: a"
	var sent []string
	p := &ConfigPublisher{
		Config: cfgFixture(), Path: "/etc/server-status/config.yaml",
		LoadedAt:  time.Date(2026, 12, 11, 10, 0, 0, 0, time.UTC),
		LoadedSHA: FileSHA([]byte("node: a")),
		Flags:     map[string]string{"interval": "60s"},
		Read:      func(string) ([]byte, error) { return []byte(content), nil },
		Publish:   func(b []byte) error { sent = append(sent, string(b)); return nil },
	}
	if ok, err := p.Cycle(false); err != nil || !ok {
		t.Fatalf("first cycle: %v %v", ok, err)
	}
	if ok, _ := p.Cycle(false); ok {
		t.Fatal("republished an unchanged config")
	}
	content = "node: b"
	if ok, err := p.Cycle(false); err != nil || !ok {
		t.Fatalf("changed cycle: %v %v", ok, err)
	}
	if ok, _ := p.Cycle(false); ok {
		t.Fatal("republished the same changed file twice")
	}
	if len(sent) != 2 {
		t.Fatalf("sent %d", len(sent))
	}
	if m := decode(t, []byte(sent[0])); m["file_changed"] != false {
		t.Errorf("first payload file_changed %v", m["file_changed"])
	}
	m := decode(t, []byte(sent[1]))
	if m["file_changed"] != true {
		t.Errorf("second payload file_changed %v", m["file_changed"])
	}
	if m["file_sha256"] != FileSHA([]byte("node: a")) {
		t.Errorf("file_sha256 must stay the hash of the loaded file, got %v", m["file_sha256"])
	}
	// Editing back to the loaded content clears the flag.
	content = "node: a"
	if ok, _ := p.Cycle(false); !ok {
		t.Fatal("no republish when the file matches the loaded config again")
	}
	if m := decode(t, []byte(sent[len(sent)-1])); m["file_changed"] != false {
		t.Errorf("file_changed %v", m["file_changed"])
	}
	// A failed publish is retried.
	content = "node: c"
	fail := true
	p.Publish = func(b []byte) error {
		if fail {
			return strconv.ErrSyntax
		}
		return nil
	}
	if ok, _ := p.Cycle(false); ok {
		t.Fatal("reported success on a failed publish")
	}
	fail = false
	if ok, _ := p.Cycle(false); !ok {
		t.Fatal("no retry after a failed publish")
	}
}

func TestManifestHasConfigFeature(t *testing.T) {
	if FeatureConfig != "config" {
		t.Fatalf("feature name %q", FeatureConfig)
	}
	b, _ := Info{Node: "n", Kind: "host", Interval: time.Minute, Features: []string{FeatureConfig}}.Manifest(time.Unix(1, 0))
	if !strings.Contains(string(b), `"features":["config"]`) {
		t.Fatal(string(b))
	}
}

func TestPublishedSmartDurationText(t *testing.T) {
	cfg, err := config.Load("../config/testdata/minimal.yaml")
	if err != nil {
		t.Fatal(err)
	}
	p := BuildPublished(cfg).SmartTests
	if p.RunLimit != "7d" || p.Stagger != "30s" || p.PollInterval != "10m" {
		t.Fatalf("published durations %q %q %q", p.RunLimit, p.Stagger, p.PollInterval)
	}
}

func TestDurationText(t *testing.T) {
	cases := map[time.Duration]string{
		10 * time.Minute:           "10m",
		2 * time.Hour:              "2h",
		time.Hour + 30*time.Minute: "1h30m",
		time.Hour + 30*time.Second: "1h0m30s",
		30 * time.Second:           "30s",
		1500 * time.Millisecond:    "1.5s",
		7 * 24 * time.Hour:         "7d",
	}
	for d, want := range cases {
		if got := durationText(d); got != want {
			t.Errorf("durationText(%v) = %q, want %q", d, got, want)
		}
	}
}
