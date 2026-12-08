package panopticon

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os/exec"
	"sort"
	"strings"
	"time"
)

// Limits that keep the containers payload bounded.
const (
	// MaxContainers is the most containers one payload carries. Beyond it the
	// list is cut, "omitted" says by how many, and "complete" is false.
	MaxContainers = 1000
	// MaxLabels is the most allowlisted labels kept per container.
	MaxLabels = 20
	// MaxLabelKey and MaxLabelValue cut a label's key and value.
	MaxLabelKey   = 128
	MaxLabelValue = 256
	// RepublishCycles is how many unchanged cycles pass before the retained
	// topic is published again, so a consumer can tell the agent is alive.
	RepublishCycles = 10

	inspectBatch = 100
	maxText      = 256
)

// Compose labels that become fields of their own.
const (
	labelProject    = "com.docker.compose.project"
	labelService    = "com.docker.compose.service"
	labelOneOff     = "com.docker.compose.oneoff"
	labelWorkingDir = "com.docker.compose.project.working_dir"
	// WatchPrefix is the label prefix that is always allowed through.
	WatchPrefix = "panopticon."
)

// Container is one entry of the containers payload.
type Container struct {
	ID            string            `json:"id"`
	Name          string            `json:"name"`
	Image         string            `json:"image"`
	State         string            `json:"state"`
	Health        string            `json:"health"`
	ExitCode      int               `json:"exit_code"`
	RestartPolicy string            `json:"restart_policy"`
	RestartCount  int               `json:"restart_count"`
	Created       string            `json:"created,omitempty"`
	Started       string            `json:"started,omitempty"`
	Finished      string            `json:"finished,omitempty"`
	Project       string            `json:"project,omitempty"`
	Service       string            `json:"service,omitempty"`
	OneOff        bool              `json:"oneoff"`
	WorkingDir    string            `json:"working_dir,omitempty"`
	Update        *bool             `json:"update,omitempty"`
	Labels        map[string]string `json:"labels,omitempty"`
}

// ContainersPayload is the retained panopticon/containers message.
type ContainersPayload struct {
	V          int         `json:"v"`
	At         string      `json:"at"`
	Complete   bool        `json:"complete"`
	Engine     string      `json:"engine,omitempty"`
	Error      string      `json:"error,omitempty"`
	Omitted    int         `json:"omitted,omitempty"`
	Containers []Container `json:"containers"`
}

// DockerClient is the part of Docker the publisher needs. The real one runs
// the docker CLI; tests use a fake.
type DockerClient interface {
	// IDs lists the ids of all containers, running or not.
	IDs(ctx context.Context) ([]string, error)
	// Inspect returns the JSON array of `docker inspect` for the ids. Like
	// the CLI it may return output together with an error when some ids no
	// longer exist.
	Inspect(ctx context.Context, ids []string) ([]byte, error)
	// Version returns the engine version, or an error.
	Version(ctx context.Context) (string, error)
}

// ContainerPublisher renders the containers payload each cycle and publishes
// it when it changed, and at least every RepublishCycles cycles otherwise.
type ContainerPublisher struct {
	// Docker reads the engine.
	Docker DockerClient
	// Labels extends the label allowlist: exact names, or a prefix ending in "*".
	Labels []string
	// Updates, when set, returns the image-update flags keyed by image.
	Updates func() map[string]bool
	// Publish sends the payload retained. A failure leaves the change
	// detection untouched so the next cycle tries again.
	Publish func(body []byte) error
	// Now is the clock.
	Now func() time.Time

	engine    string
	last      []byte // the last published payload without "at"
	unchanged int
}

// Cycle collects, and publishes when due. It reports whether it published.
func (p *ContainerPublisher) Cycle(ctx context.Context) (bool, error) {
	pl := p.Collect(ctx)
	key, err := json.Marshal(withoutAt(pl))
	if err != nil {
		return false, err
	}
	if p.last != nil && bytes.Equal(key, p.last) {
		p.unchanged++
		if p.unchanged < RepublishCycles {
			return false, nil
		}
	}
	body, err := json.Marshal(pl)
	if err != nil {
		return false, err
	}
	if err := p.Publish(body); err != nil {
		return false, err
	}
	p.last, p.unchanged = key, 0
	return true, nil
}

func withoutAt(pl ContainersPayload) ContainersPayload {
	pl.At = ""
	return pl
}

// Collect builds the payload. A Docker failure gives complete=false and never
// a list that reads as "no containers": the list is empty only with
// complete=false, or when Docker answered that there are none.
func (p *ContainerPublisher) Collect(ctx context.Context) ContainersPayload {
	pl := ContainersPayload{V: V, At: stamp(p.Now()), Complete: true, Containers: []Container{}}
	ids, err := p.Docker.IDs(ctx)
	if err != nil {
		pl.Complete, pl.Error = false, "docker ps failed"
		return pl
	}
	if p.engine == "" {
		if v, err := p.Docker.Version(ctx); err == nil {
			p.engine = clip(v, 64)
		}
	}
	pl.Engine = p.engine

	got := map[string]bool{}
	var updates map[string]bool
	if p.Updates != nil {
		updates = p.Updates()
	}
	for start := 0; start < len(ids); start += inspectBatch {
		end := min(start+inspectBatch, len(ids))
		out, err := p.Docker.Inspect(ctx, ids[start:end])
		if err != nil {
			pl.Complete, pl.Error = false, "docker inspect failed"
		}
		for _, c := range parseInspect(out, p.allowed, updates) {
			got[c.ID] = true
			pl.Containers = append(pl.Containers, c)
		}
	}
	for _, id := range ids {
		if !got[shortID(id)] {
			// Listed but not inspected, for example removed in between.
			pl.Complete = false
			if pl.Error == "" {
				pl.Error = "docker inspect incomplete"
			}
			break
		}
	}
	sort.Slice(pl.Containers, func(i, j int) bool { return pl.Containers[i].Name < pl.Containers[j].Name })
	if len(pl.Containers) > MaxContainers {
		pl.Omitted = len(pl.Containers) - MaxContainers
		pl.Containers = pl.Containers[:MaxContainers]
		pl.Complete = false
	}
	return pl
}

// allowed reports whether a label may leave the host.
func (p *ContainerPublisher) allowed(key string) bool {
	if strings.HasPrefix(key, WatchPrefix) {
		return true
	}
	for _, a := range p.Labels {
		if prefix, ok := strings.CutSuffix(a, "*"); ok {
			if strings.HasPrefix(key, prefix) {
				return true
			}
		} else if key == a {
			return true
		}
	}
	return false
}

func shortID(id string) string {
	if len(id) > 12 {
		return id[:12]
	}
	return id
}

func clip(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return strings.ToValidUTF8(s[:n], "")
}

// inspected is the part of `docker inspect` that is read. It deliberately has
// no field for the environment, so it can never be copied out.
type inspected struct {
	ID      string `json:"Id"`
	Name    string `json:"Name"`
	Created string `json:"Created"`
	State   struct {
		Status     string `json:"Status"`
		ExitCode   int    `json:"ExitCode"`
		StartedAt  string `json:"StartedAt"`
		FinishedAt string `json:"FinishedAt"`
		Health     *struct {
			Status string `json:"Status"`
		} `json:"Health"`
	} `json:"State"`
	RestartCount int `json:"RestartCount"`
	HostConfig   struct {
		RestartPolicy struct {
			Name string `json:"Name"`
		} `json:"RestartPolicy"`
	} `json:"HostConfig"`
	Config struct {
		Image  string            `json:"Image"`
		Labels map[string]string `json:"Labels"`
	} `json:"Config"`
}

func parseInspect(out []byte, allowed func(string) bool, updates map[string]bool) []Container {
	var raw []inspected
	if err := json.Unmarshal(out, &raw); err != nil {
		return nil
	}
	cs := make([]Container, 0, len(raw))
	for _, r := range raw {
		c := Container{
			ID:            shortID(r.ID),
			Name:          clip(strings.TrimPrefix(r.Name, "/"), maxText),
			Image:         clip(r.Config.Image, maxText),
			State:         r.State.Status,
			Health:        "none",
			ExitCode:      r.State.ExitCode,
			RestartPolicy: r.HostConfig.RestartPolicy.Name,
			RestartCount:  r.RestartCount,
			Created:       dockerTime(r.Created),
			Started:       dockerTime(r.State.StartedAt),
			Finished:      dockerTime(r.State.FinishedAt),
		}
		if c.RestartPolicy == "" {
			c.RestartPolicy = "no"
		}
		if r.State.Health != nil && r.State.Health.Status != "" {
			c.Health = r.State.Health.Status
		}
		l := r.Config.Labels
		c.Project, c.Service = clip(l[labelProject], maxText), clip(l[labelService], maxText)
		c.OneOff = strings.EqualFold(l[labelOneOff], "true")
		c.WorkingDir = clip(l[labelWorkingDir], maxText)
		if updates != nil {
			up := updates[r.Config.Image]
			c.Update = &up
		}
		keys := make([]string, 0, len(l))
		for k := range l {
			if allowed(k) {
				keys = append(keys, k)
			}
		}
		sort.Strings(keys)
		if len(keys) > MaxLabels {
			keys = keys[:MaxLabels]
		}
		if len(keys) > 0 {
			c.Labels = make(map[string]string, len(keys))
			for _, k := range keys {
				c.Labels[clip(k, MaxLabelKey)] = clip(l[k], MaxLabelValue)
			}
		}
		cs = append(cs, c)
	}
	return cs
}

// dockerTime normalizes a Docker timestamp to RFC 3339 UTC, and drops the
// zero time Docker reports for "never".
func dockerTime(s string) string {
	t, err := time.Parse(time.RFC3339Nano, s)
	if err != nil || t.Year() <= 1 {
		return ""
	}
	return stamp(t)
}

// ExecDocker is the DockerClient that runs the docker CLI.
type ExecDocker struct{ Bin string }

func (d ExecDocker) IDs(ctx context.Context) ([]string, error) {
	out, err := exec.CommandContext(ctx, d.Bin, "ps", "-a", "--no-trunc", "--format", "{{.ID}}").Output()
	if err != nil {
		return nil, err
	}
	var ids []string
	for _, l := range strings.Split(string(out), "\n") {
		if l = strings.TrimSpace(l); l != "" {
			ids = append(ids, l)
		}
	}
	return ids, nil
}

func (d ExecDocker) Inspect(ctx context.Context, ids []string) ([]byte, error) {
	if len(ids) == 0 {
		return nil, errors.New("no ids")
	}
	return exec.CommandContext(ctx, d.Bin, append([]string{"inspect"}, ids...)...).Output()
}

func (d ExecDocker) Version(ctx context.Context) (string, error) {
	out, err := exec.CommandContext(ctx, d.Bin, "version", "--format", "{{.Server.Version}}").Output()
	return strings.TrimSpace(string(out)), err
}
