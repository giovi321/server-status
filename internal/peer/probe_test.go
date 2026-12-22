package peer

import (
	"context"
	"crypto/tls"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/giovi321/server-status/internal/config"
)

func TestTCPProbe(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	p, err := NewProbe(config.PeerProbe{Type: "tcp", Address: addr}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Check(context.Background()); err != nil {
		t.Fatalf("open port: %v", err)
	}
	ln.Close()
	if err := p.Check(context.Background()); err == nil {
		t.Fatal("closed port: want error")
	}
	if got := p.Name(); got != "tcp "+addr {
		t.Fatalf("name %q", got)
	}
}

func TestHTTPProbeAnyAndExpect2xx(t *testing.T) {
	codes := map[string]int{"/302": 302, "/404": 404, "/503": 503, "/200": 200}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if c, ok := codes[r.URL.Path]; ok {
			if c == 302 {
				w.Header().Set("Location", "/200")
			}
			w.WriteHeader(c)
		}
	}))
	defer srv.Close()
	cases := []struct {
		path, expect string
		ok           bool
	}{
		{"/302", "any", true}, {"/404", "any", true}, {"/503", "any", false},
		{"/302", "2xx", false}, {"/200", "2xx", true}, {"/404", "2xx", false},
		{"/200", "", true},
	}
	for _, c := range cases {
		p, err := NewProbe(config.PeerProbe{Type: "http", URL: srv.URL + c.path + "?token=secret", Expect: c.expect}, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		err = p.Check(context.Background())
		if (err == nil) != c.ok {
			t.Errorf("%s %s: err=%v want ok=%v", c.path, c.expect, err, c.ok)
		}
		if err != nil && strings.Contains(err.Error(), "secret") {
			t.Errorf("error leaks query: %v", err)
		}
	}
}

func TestHTTPProbeConnectOverride(t *testing.T) {
	var host string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { host = r.Host }))
	defer srv.Close()
	_, port, _ := net.SplitHostPort(srv.Listener.Addr().String())
	p, err := NewProbe(config.PeerProbe{Type: "http", URL: "http://home.example.org:" + port + "/",
		Connect: "127.0.0.1:" + port, Expect: "any"}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Check(context.Background()); err != nil {
		t.Fatal(err)
	}
	if host != "home.example.org:"+port {
		t.Fatalf("host %q", host)
	}
}

func TestWGHandshakeProbe(t *testing.T) {
	now := int64(1_800_000_000)
	show := func(ctx context.Context, iface string) (string, error) {
		if iface != "wg-test" {
			return "", fmt.Errorf("bad iface %s", iface)
		}
		return fmt.Sprintf("PUBKEY_A\t%d\nPUBKEY_B\t0\nPUBKEY_C\t%d\n", now-60, now-300), nil
	}
	cases := []struct {
		key, wantErr string
	}{
		{"PUBKEY_A", ""},
		{"PUBKEY_C", "handshake 5m0s ago"},
		{"PUBKEY_B", "no handshake"},
		{"PUBKEY_Z", "peer not on interface"},
	}
	for _, c := range cases {
		p, err := NewProbe(config.PeerProbe{Type: "wg_handshake", Interface: "wg-test", PeerKey: c.key, MaxAge: 4 * time.Minute}, nil, show)
		if err != nil {
			t.Fatal(err)
		}
		p.(*wgProbe).now = func() time.Time { return time.Unix(now, 0).Add(700 * time.Millisecond) }
		err = p.Check(context.Background())
		switch {
		case c.wantErr == "" && err != nil:
			t.Errorf("%s: %v", c.key, err)
		case c.wantErr != "" && (err == nil || !strings.Contains(err.Error(), c.wantErr)):
			t.Errorf("%s: err=%v want %q", c.key, err, c.wantErr)
		}
	}
	p, _ := NewProbe(config.PeerProbe{Type: "wg_handshake", Interface: "wg-test", PeerKey: "PUBKEY_A"}, nil, show)
	if p.Name() != "wg wg-test" {
		t.Fatalf("name %q", p.Name())
	}
}

type sleepProbe struct{ name string }

func (s sleepProbe) Name() string { return s.name }
func (s sleepProbe) Check(ctx context.Context) error {
	time.Sleep(2 * time.Second)
	if s.name == "b" {
		return fmt.Errorf("boom")
	}
	return nil
}

func TestRunProbesConcurrent(t *testing.T) {
	start := time.Now()
	res := RunProbes(context.Background(), []Probe{sleepProbe{"a"}, sleepProbe{"b"}, sleepProbe{"c"}})
	if d := time.Since(start); d >= 3*time.Second {
		t.Fatalf("took %v", d)
	}
	if len(res) != 3 || res[0].Name != "a" || res[1].Name != "b" || res[2].Name != "c" {
		t.Fatalf("order %+v", res)
	}
	if !res[0].OK || res[1].OK || res[1].Err != "boom" || !res[2].OK {
		t.Fatalf("results %+v", res)
	}
}

func TestNewProbeUnknownType(t *testing.T) {
	if _, err := NewProbe(config.PeerProbe{Type: "icmp"}, nil, nil); err == nil {
		t.Fatal("want error")
	}
}

func TestHTTPSProbeConnectOverrideKeepsSNI(t *testing.T) {
	var mu sync.Mutex
	var sni string
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	srv.TLS = &tls.Config{GetConfigForClient: func(h *tls.ClientHelloInfo) (*tls.Config, error) {
		mu.Lock()
		sni = h.ServerName
		mu.Unlock()
		return nil, nil
	}}
	srv.StartTLS()
	defer srv.Close()
	_, port, _ := net.SplitHostPort(srv.Listener.Addr().String())
	p, err := NewProbe(config.PeerProbe{Type: "http", URL: "https://example.com:" + port + "/",
		Connect: "127.0.0.1:" + port}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Check(context.Background()); err == nil {
		t.Fatal("untrusted certificate: want verification error")
	}
	mu.Lock()
	defer mu.Unlock()
	if sni != "example.com" {
		t.Fatalf("SNI %q", sni)
	}
}
