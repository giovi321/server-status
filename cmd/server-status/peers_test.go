package main

import (
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/giovi321/server-status/internal/config"
)

func TestStartPeersDisabled(t *testing.T) {
	eng, err := startPeers(context.Background(), config.Config{}, "host1")
	if eng != nil || err != nil {
		t.Fatalf("got %v, %v", eng, err)
	}
}

func TestStartPeersBindRetry(t *testing.T) {
	// The port is held at start: startPeers returns the engine, which does
	// not tick until the retried bind succeeds after the port is released.
	old := peerBindRetry
	peerBindRetry = 50 * time.Millisecond
	defer func() { peerBindRetry = old }()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	cfg := config.Config{StateDir: t.TempDir()}
	cfg.Peers = config.PeersConfig{Enabled: true, Name: "observer-a", Listen: addr, Secret: "s", Interval: 60 * time.Second}
	eng, err := startPeers(ctx, cfg, "host1")
	if err != nil || eng == nil {
		t.Fatalf("startPeers: %v, %v", eng, err)
	}
	time.Sleep(200 * time.Millisecond) // several failed retries
	if m := eng.Metrics(); len(m) != 0 {
		t.Fatalf("engine ticked without its listener: %v", m)
	}
	ln.Close()
	deadline := time.Now().Add(5 * time.Second)
	for {
		c, err := net.DialTimeout("tcp", addr, time.Second)
		if err == nil && len(eng.Metrics()) > 0 {
			c.Close()
			break
		}
		if c != nil {
			c.Close()
		}
		if time.Now().After(deadline) {
			t.Fatalf("listener or engine not up after the port was released: dial %v, metrics %d", err, len(eng.Metrics()))
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func TestRunPeersCLIUnknown(t *testing.T) {
	err := runPeersCLI(config.Config{}, "host1", []string{"bogus"})
	if err == nil || err.Error() != "usage: peers status|test-message" {
		t.Fatalf("error: %v", err)
	}
	if err := runPeersCLI(config.Config{}, "host1", nil); err == nil || err.Error() != "usage: peers status|test-message" {
		t.Fatalf("error: %v", err)
	}
}

func TestRunPeersCLITestMessage(t *testing.T) {
	var text string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = r.ParseForm()
		text = r.PostForm.Get("text")
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer srv.Close()
	cfg := config.Config{}
	cfg.Peers = config.PeersConfig{Name: "observer-a", DryRun: true,
		Telegram: config.TelegramConfig{APIURL: srv.URL, Token: "123:abc", ChatID: "-100"}}
	if err := runPeersCLI(cfg, "host1", []string{"test-message"}); err != nil {
		t.Fatalf("test-message: %v", err)
	}
	if text != "Off-site watch: test from observer-a" {
		t.Fatalf("text %q", text)
	}
}

func TestReadsEnvFilePeers(t *testing.T) {
	if !readsEnvFile("peers") {
		t.Fatal("peers does not read the env file")
	}
}

func freeAddr(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	a := ln.Addr().String()
	ln.Close()
	return a
}

func TestStartPeersListens(t *testing.T) {
	addr := freeAddr(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	cfg := config.Config{StateDir: t.TempDir()}
	cfg.Peers = config.PeersConfig{Enabled: true, Name: "observer-a", Listen: addr, Secret: "s", Interval: 60 * time.Second}
	eng, err := startPeers(ctx, cfg, "host1")
	if err != nil || eng == nil {
		t.Fatalf("startPeers: %v, %v", eng, err)
	}
	c, err := net.DialTimeout("tcp", addr, time.Second)
	if err != nil {
		t.Fatalf("listener not up: %v", err)
	}
	c.Close()
	cancel()
	deadline := time.Now().Add(5 * time.Second)
	for {
		ln, err := net.Listen("tcp", addr)
		if err == nil {
			ln.Close()
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("port still held after cancel: %v", err)
		}
		time.Sleep(50 * time.Millisecond)
	}
}

func TestPeersStatusNotEnabled(t *testing.T) {
	err := runPeersCLI(config.Config{}, "host1", []string{"status"})
	if err == nil || err.Error() != "peers not enabled" {
		t.Fatalf("error: %v", err)
	}
}

func TestPeersStatusPrintsViewNoSwapNoState(t *testing.T) {
	hits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { hits++ }))
	defer srv.Close()
	state := t.TempDir()
	cfg := config.Config{StateDir: state}
	cfg.Peers = config.PeersConfig{Enabled: true, Name: "observer-a", Secret: "s", Interval: 60 * time.Second,
		Observers: []config.PeerObserver{{Name: "observer-b", URL: srv.URL}}}
	r, w, _ := os.Pipe()
	old := os.Stdout
	os.Stdout = w
	err := runPeersCLI(cfg, "host1", []string{"status"})
	os.Stdout = old
	w.Close()
	out, _ := io.ReadAll(r)
	if err != nil {
		t.Fatalf("status: %v", err)
	}
	if !strings.Contains(string(out), `"observer"`) {
		t.Fatalf("output: %s", out)
	}
	if hits != 0 {
		t.Fatalf("peer received %d requests", hits)
	}
	if ents, _ := os.ReadDir(state); len(ents) != 0 {
		t.Fatalf("state dir written: %v", ents)
	}
}
