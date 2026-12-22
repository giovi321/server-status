package peer

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/giovi321/server-status/internal/config"
)

// ProbeTimeout bounds one probe check.
const ProbeTimeout = 5 * time.Second

const defaultHandshakeAge = 4 * time.Minute

// Probe is one reachability check.
type Probe interface {
	Name() string
	Check(ctx context.Context) error // nil = reached
}

// ProbeResult is the outcome of one probe.
type ProbeResult struct {
	Name string
	OK   bool
	Err  string
}

// WGShow returns the output of `wg show <iface> latest-handshakes`.
type WGShow func(ctx context.Context, iface string) (string, error)

// ExecWGShow runs `wg show <iface> latest-handshakes`.
func ExecWGShow(ctx context.Context, iface string) (string, error) {
	cmd := exec.CommandContext(ctx, "wg", "show", iface, "latest-handshakes")
	cmd.WaitDelay = time.Second
	out, err := cmd.Output()
	if err != nil {
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			if line, _, _ := strings.Cut(strings.TrimSpace(string(ee.Stderr)), "\n"); line != "" {
				return "", fmt.Errorf("wg show %s: %w: %s", iface, err, line)
			}
		}
		return "", fmt.Errorf("wg show %s: %w", iface, err)
	}
	return string(out), nil
}

// NewProbe builds a probe from its config. r may be nil (system resolver). wg
// is used by wg_handshake probes and defaults to ExecWGShow.
func NewProbe(p config.PeerProbe, r *net.Resolver, wg WGShow) (Probe, error) {
	switch p.Type {
	case "tcp":
		if p.Address == "" {
			return nil, errors.New("tcp probe needs an address")
		}
		return &tcpProbe{name: label(p.Name, "tcp "+p.Address), addr: p.Address, dialer: net.Dialer{Resolver: r}}, nil
	case "http":
		return newHTTPProbe(p, r)
	case "wg_handshake":
		if p.Interface == "" || p.PeerKey == "" {
			return nil, errors.New("wg_handshake probe needs interface and peer_key")
		}
		if wg == nil {
			wg = ExecWGShow
		}
		max := p.MaxAge
		if max <= 0 {
			max = defaultHandshakeAge
		}
		return &wgProbe{name: label(p.Name, "wg "+p.Interface), iface: p.Interface, key: p.PeerKey, max: max, show: wg, now: time.Now}, nil
	}
	return nil, fmt.Errorf("unknown probe type %q", p.Type)
}

func label(name, generated string) string {
	if name != "" {
		return name
	}
	return generated
}

// RunProbes checks all probes concurrently, each bounded by ProbeTimeout, and
// returns the results in input order.
func RunProbes(ctx context.Context, probes []Probe) []ProbeResult {
	res := make([]ProbeResult, len(probes))
	var wg sync.WaitGroup
	for i, p := range probes {
		wg.Add(1)
		go func(i int, p Probe) {
			defer wg.Done()
			// A panicking probe is a failed probe, not a dead agent.
			defer func() {
				if r := recover(); r != nil {
					res[i] = ProbeResult{Name: res[i].Name, Err: fmt.Sprintf("panic: %v", r)}
				}
			}()
			cctx, cancel := context.WithTimeout(ctx, ProbeTimeout)
			defer cancel()
			res[i] = ProbeResult{Name: p.Name()}
			r := ProbeResult{Name: res[i].Name, OK: true}
			if err := p.Check(cctx); err != nil {
				r.OK, r.Err = false, err.Error()
			}
			res[i] = r
		}(i, p)
	}
	wg.Wait()
	return res
}

type tcpProbe struct {
	name, addr string
	dialer     net.Dialer
}

func (t *tcpProbe) Name() string { return t.name }

func (t *tcpProbe) Check(ctx context.Context) error {
	c, err := t.dialer.DialContext(ctx, "tcp", t.addr)
	if err != nil {
		return err
	}
	return c.Close()
}

type httpProbe struct {
	name    string
	url     string
	display string // scheme://host/path, no query
	expect2 bool
	client  *http.Client
}

func newHTTPProbe(p config.PeerProbe, r *net.Resolver) (Probe, error) {
	u, err := url.Parse(p.URL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return nil, errors.New("http probe needs an http:// or https:// url")
	}
	switch p.Expect {
	case "", "any", "2xx":
	default:
		return nil, fmt.Errorf("http probe expect %q: must be any or 2xx", p.Expect)
	}
	d := &net.Dialer{Resolver: r}
	connect := p.Connect
	tr := &http.Transport{
		DisableKeepAlives: true,
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			if connect != "" {
				addr = connect
			}
			return d.DialContext(ctx, network, addr)
		},
		TLSHandshakeTimeout: ProbeTimeout,
	}
	display := (&url.URL{Scheme: u.Scheme, Host: u.Host, Path: u.Path}).String()
	return &httpProbe{
		name:    label(p.Name, "http "+u.Host),
		url:     p.URL,
		display: display,
		expect2: p.Expect == "2xx",
		client: &http.Client{
			Transport:     tr,
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
	}, nil
}

func (h *httpProbe) Name() string { return h.name }

func (h *httpProbe) Check(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, h.url, nil)
	if err != nil {
		return fmt.Errorf("GET %s: bad request", h.display)
	}
	resp, err := h.client.Do(req)
	if err != nil {
		var ue *url.Error
		if errors.As(err, &ue) {
			err = ue.Err
		}
		return fmt.Errorf("GET %s: %w", h.display, err)
	}
	defer resp.Body.Close()
	_, _ = io.CopyN(io.Discard, resp.Body, 4096)
	code := resp.StatusCode
	if h.expect2 {
		if code < 200 || code > 299 {
			return fmt.Errorf("GET %s: status %d, want 2xx", h.display, code)
		}
	} else if code >= 500 {
		return fmt.Errorf("GET %s: status %d", h.display, code)
	}
	return nil
}

type wgProbe struct {
	name, iface, key string
	max              time.Duration
	show             WGShow
	now              func() time.Time
}

func (w *wgProbe) Name() string { return w.name }

func (w *wgProbe) Check(ctx context.Context) error {
	out, err := w.show(ctx, w.iface)
	if err != nil {
		return err
	}
	for _, line := range strings.Split(out, "\n") {
		key, ts, ok := strings.Cut(strings.TrimSpace(line), "\t")
		if !ok || key != w.key {
			continue
		}
		unix, err := strconv.ParseInt(strings.TrimSpace(ts), 10, 64)
		if err != nil {
			return fmt.Errorf("bad handshake time %q", ts)
		}
		if unix == 0 {
			return errors.New("no handshake")
		}
		age := time.Duration(w.now().Unix()-unix) * time.Second
		if age > w.max {
			return fmt.Errorf("handshake %v ago", age)
		}
		return nil
	}
	return errors.New("peer not on interface")
}
