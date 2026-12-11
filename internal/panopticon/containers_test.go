package panopticon

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"
)

type fakeDocker struct {
	ids        []string
	idsErr     error
	inspectOut string
	inspectErr error
	version    string
	calls      int
}

func (f *fakeDocker) IDs(context.Context) ([]string, error) { return f.ids, f.idsErr }
func (f *fakeDocker) Inspect(_ context.Context, ids []string) ([]byte, error) {
	f.calls++
	return []byte(f.inspectOut), f.inspectErr
}
func (f *fakeDocker) Version(context.Context) (string, error) { return f.version, nil }

type clock struct{ t time.Time }

func (c *clock) now() time.Time { return c.t }

const fullID = "3f2a9c1e7b4d5a6b7c8d9e0f1a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d"

const nextcloud = `[{
 "Id": "` + fullID + `", "Name": "/nextcloud-app-1", "Created": "2026-12-01T09:00:00.123456789Z",
 "State": {"Status": "running", "ExitCode": 0, "StartedAt": "2026-12-07T08:13:10.5Z",
           "FinishedAt": "0001-01-01T00:00:00Z", "Health": {"Status": "healthy"}},
 "RestartCount": 2,
 "HostConfig": {"RestartPolicy": {"Name": "unless-stopped"}},
 "Config": {"Image": "nextcloud:30",
   "Env": ["DB_PASSWORD=hunter2"],
   "Labels": {"com.docker.compose.project": "nextcloud", "com.docker.compose.service": "app",
     "com.docker.compose.oneoff": "False", "com.docker.compose.project.working_dir": "/root/nextcloud",
     "panopticon.watch": "true", "traefik.http.routers.x.rule": "Host(` + "`secret.example`" + `)",
     "org.example.team": "infra"}}
}]`

func newPub(f *fakeDocker, c *clock, published *[]string) *ContainerPublisher {
	return &ContainerPublisher{
		Docker: f, Now: c.now,
		Publish: func(b []byte) error { *published = append(*published, string(b)); return nil },
	}
}

func TestContainersPayloadShape(t *testing.T) {
	f := &fakeDocker{ids: []string{fullID}, inspectOut: nextcloud, version: "27.3.1"}
	c := &clock{time.Date(2026, 12, 7, 10, 0, 0, 0, time.UTC)}
	var pub []string
	p := newPub(f, c, &pub)
	p.Updates = func() map[string]bool { return map[string]bool{"nextcloud:30": true} }
	if ok, err := p.Cycle(context.Background()); !ok || err != nil {
		t.Fatalf("cycle: %v %v", ok, err)
	}
	var m map[string]any
	if err := json.Unmarshal([]byte(pub[0]), &m); err != nil {
		t.Fatal(err)
	}
	if m["v"] != 1.0 || m["complete"] != true || m["engine"] != "27.3.1" || m["at"] != "2026-12-07T10:00:00Z" {
		t.Fatalf("header %s", pub[0])
	}
	if _, ok := m["error"]; ok {
		t.Fatalf("error on a good list: %s", pub[0])
	}
	cs := m["containers"].([]any)
	if len(cs) != 1 {
		t.Fatalf("containers %s", pub[0])
	}
	got := cs[0].(map[string]any)
	want := map[string]any{
		"id": "3f2a9c1e7b4d", "name": "nextcloud-app-1", "image": "nextcloud:30", "state": "running",
		"health": "healthy", "exit_code": 0.0, "restart_policy": "unless-stopped", "restart_count": 2.0,
		"created": "2026-12-01T09:00:00Z", "started": "2026-12-07T08:13:10Z",
		"project": "nextcloud", "service": "app", "oneoff": false, "working_dir": "/root/nextcloud",
		"update": true,
	}
	for k, v := range want {
		if got[k] != v {
			t.Errorf("%s = %v, want %v", k, got[k], v)
		}
	}
	if _, ok := got["finished"]; ok {
		t.Errorf("zero finished time was sent: %s", pub[0])
	}
}

func TestContainersLabelAllowlist(t *testing.T) {
	f := &fakeDocker{ids: []string{fullID}, inspectOut: nextcloud}
	var pub []string
	c := &clock{time.Unix(1796634000, 0)}
	p := newPub(f, c, &pub)

	// Default: only panopticon.* labels. Compose labels are fields, not labels.
	p.Cycle(context.Background())
	var pl ContainersPayload
	json.Unmarshal([]byte(pub[0]), &pl)
	if l := pl.Containers[0].Labels; len(l) != 1 || l["panopticon.watch"] != "true" {
		t.Fatalf("default labels %v", l)
	}
	for _, leak := range []string{"hunter2", "DB_PASSWORD", "secret.example", "traefik", "org.example"} {
		if strings.Contains(pub[0], leak) {
			t.Fatalf("%q leaked: %s", leak, pub[0])
		}
	}

	// Configured exact name and prefix.
	p2 := newPub(f, c, &pub)
	p2.Labels = []string{"org.example.team", "traefik.*"}
	pub = nil
	p2.Cycle(context.Background())
	json.Unmarshal([]byte(pub[0]), &pl)
	l := pl.Containers[0].Labels
	if len(l) != 3 || l["org.example.team"] != "infra" || l["panopticon.watch"] != "true" ||
		l["traefik.http.routers.x.rule"] == "" {
		t.Fatalf("configured labels %v", l)
	}
}

func TestContainersLabelBounds(t *testing.T) {
	var sb strings.Builder
	sb.WriteString(`[{"Id":"` + fullID + `","Name":"/a","State":{"Status":"running"},"Config":{"Image":"i","Labels":{`)
	for i := 0; i < 40; i++ {
		fmt.Fprintf(&sb, `"panopticon.k%02d":"%s",`, i, strings.Repeat("x", 1000))
	}
	sb.WriteString(`"panopticon.z":"1"}}}]`)
	f := &fakeDocker{ids: []string{fullID}, inspectOut: sb.String()}
	var pub []string
	newPub(f, &clock{time.Unix(1, 0)}, &pub).Cycle(context.Background())
	var pl ContainersPayload
	json.Unmarshal([]byte(pub[0]), &pl)
	l := pl.Containers[0].Labels
	if len(l) != MaxLabels {
		t.Fatalf("%d labels", len(l))
	}
	for k, v := range l {
		if len(v) > MaxLabelValue || len(k) > MaxLabelKey {
			t.Fatalf("unbounded label %s", k)
		}
	}
	if pl.Containers[0].RestartPolicy != "no" || pl.Containers[0].Health != "none" {
		t.Fatalf("defaults %+v", pl.Containers[0])
	}
}

func TestContainersIncompleteOnDockerError(t *testing.T) {
	c := &clock{time.Unix(1796634000, 0)}
	for name, f := range map[string]*fakeDocker{
		"ps fails":      {idsErr: errors.New("cannot connect to daemon")},
		"inspect fails": {ids: []string{fullID}, inspectErr: errors.New("exit 1")},
		"id missing":    {ids: []string{fullID, strings.Repeat("a", 64)}, inspectOut: nextcloud},
	} {
		var pub []string
		p := newPub(f, c, &pub)
		if ok, err := p.Cycle(context.Background()); !ok || err != nil {
			t.Fatalf("%s: %v %v", name, ok, err)
		}
		var pl ContainersPayload
		json.Unmarshal([]byte(pub[0]), &pl)
		if pl.Complete || pl.Error == "" {
			t.Errorf("%s: complete list reported: %s", name, pub[0])
		}
		if strings.Contains(pub[0], "daemon") {
			t.Errorf("%s: raw error text leaked: %s", name, pub[0])
		}
		if name == "ps fails" && (pl.Containers == nil || len(pl.Containers) != 0) {
			t.Errorf("%s: containers must be an empty array, got %s", name, pub[0])
		}
	}
}

func TestContainersEmptyHostIsComplete(t *testing.T) {
	f := &fakeDocker{}
	var pub []string
	newPub(f, &clock{time.Unix(1, 0)}, &pub).Cycle(context.Background())
	var pl ContainersPayload
	json.Unmarshal([]byte(pub[0]), &pl)
	if !pl.Complete || len(pl.Containers) != 0 || f.calls != 0 {
		t.Fatalf("%s calls=%d", pub[0], f.calls)
	}
}

func TestContainersCap(t *testing.T) {
	var ids []string
	var parts []string
	for i := 0; i < MaxContainers+5; i++ {
		id := fmt.Sprintf("%064x", i)
		ids = append(ids, id)
		parts = append(parts, fmt.Sprintf(`{"Id":"%s","Name":"/c%05d","State":{"Status":"running"},"Config":{"Image":"i"}}`, id, i))
	}
	// One inspect call per batch returns the same full list; the fake
	// ignores the batch, so dedupe by serving only the batch ids.
	f := &batchFake{ids: ids, parts: parts}
	var pub []string
	p := &ContainerPublisher{Docker: f, Now: func() time.Time { return time.Unix(1, 0) },
		Publish: func(b []byte) error { pub = append(pub, string(b)); return nil }}
	p.Cycle(context.Background())
	var pl ContainersPayload
	json.Unmarshal([]byte(pub[0]), &pl)
	if len(pl.Containers) != MaxContainers || pl.Omitted != 5 || pl.Complete {
		t.Fatalf("len %d omitted %d complete %v", len(pl.Containers), pl.Omitted, pl.Complete)
	}
}

type batchFake struct {
	ids   []string
	parts []string
}

func (b *batchFake) IDs(context.Context) ([]string, error)   { return b.ids, nil }
func (b *batchFake) Version(context.Context) (string, error) { return "", errors.New("x") }
func (b *batchFake) Inspect(_ context.Context, ids []string) ([]byte, error) {
	want := map[string]bool{}
	for _, id := range ids {
		want[id] = true
	}
	var out []string
	for i, id := range b.ids {
		if want[id] {
			out = append(out, b.parts[i])
		}
	}
	return []byte("[" + strings.Join(out, ",") + "]"), nil
}

func TestContainersChangeDetectionAndRepublish(t *testing.T) {
	f := &fakeDocker{ids: []string{fullID}, inspectOut: nextcloud}
	c := &clock{time.Date(2026, 12, 7, 10, 0, 0, 0, time.UTC)}
	var pub []string
	p := newPub(f, c, &pub)
	ctx := context.Background()

	if ok, _ := p.Cycle(ctx); !ok {
		t.Fatal("first cycle must publish")
	}
	// Unchanged cycles, with the clock moving a minute each time, publish
	// nothing until RepublishCycles of them have passed.
	for i := 1; i < RepublishCycles; i++ {
		c.t = c.t.Add(time.Minute)
		if ok, _ := p.Cycle(ctx); ok {
			t.Fatalf("cycle %d republished early", i)
		}
	}
	c.t = c.t.Add(time.Minute)
	if ok, _ := p.Cycle(ctx); !ok {
		t.Fatalf("cycle %d must republish", RepublishCycles)
	}
	if !strings.Contains(pub[1], `"at":"2026-12-07T10:10:00Z"`) {
		t.Fatalf("republish at: %s", pub[1])
	}
	if len(pub) != 2 {
		t.Fatalf("%d publishes", len(pub))
	}

	// A change publishes at once, and resets the counter.
	f.inspectOut = strings.Replace(nextcloud, `"RestartCount": 2`, `"RestartCount": 3`, 1)
	c.t = c.t.Add(time.Minute)
	if ok, _ := p.Cycle(ctx); !ok {
		t.Fatal("restart count change must publish")
	}
	if !strings.Contains(pub[2], `"restart_count":3`) {
		t.Fatalf("payload %s", pub[2])
	}
	c.t = c.t.Add(time.Minute)
	if ok, _ := p.Cycle(ctx); ok {
		t.Fatal("unchanged cycle after a change published")
	}

	// Going incomplete is a change too.
	f.idsErr = errors.New("down")
	if ok, _ := p.Cycle(ctx); !ok || !strings.Contains(pub[3], `"complete":false`) {
		t.Fatalf("incomplete not published: %v", pub)
	}
}

func TestContainersPublishFailureRetries(t *testing.T) {
	f := &fakeDocker{ids: []string{fullID}, inspectOut: nextcloud}
	fail := true
	var sent int
	p := &ContainerPublisher{Docker: f, Now: func() time.Time { return time.Unix(1, 0) },
		Publish: func([]byte) error {
			if fail {
				return errors.New("not connected")
			}
			sent++
			return nil
		}}
	ctx := context.Background()
	if ok, err := p.Cycle(ctx); ok || err == nil {
		t.Fatal("failure not reported")
	}
	fail = false
	if ok, _ := p.Cycle(ctx); !ok || sent != 1 {
		t.Fatal("did not retry after a failed publish")
	}
}

func TestManifestFeatures(t *testing.T) {
	b, _ := Info{Node: "n", Kind: "host", Interval: time.Minute, Features: []string{"containers"}}.Manifest(time.Unix(1, 0))
	if !strings.Contains(string(b), `"features":["containers"]`) {
		t.Fatal(string(b))
	}
	b, _ = Info{Node: "n", Kind: "host", Interval: time.Minute}.Manifest(time.Unix(1, 0))
	if strings.Contains(string(b), "features") {
		t.Fatal(string(b))
	}
}

func TestContainersTopic(t *testing.T) {
	if got := ContainersTopic("server-status", "web-vm"); got != "server-status/web-vm/panopticon/containers" {
		t.Fatal(got)
	}
}
