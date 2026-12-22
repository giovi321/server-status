package main

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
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

func TestStartPeersRuns(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	cfg := config.Config{StateDir: t.TempDir()}
	cfg.Peers = config.PeersConfig{Enabled: true, Name: "home", Interval: 60 * time.Second}
	eng, err := startPeers(ctx, cfg, "host1")
	if err != nil || eng == nil {
		t.Fatalf("startPeers: %v, %v", eng, err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for len(eng.Metrics()) == 0 {
		if time.Now().After(deadline) {
			t.Fatal("engine did not tick")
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

func TestPeersStatusNotEnabled(t *testing.T) {
	err := runPeersCLI(config.Config{}, "host1", []string{"status"})
	if err == nil || err.Error() != "peers not enabled" {
		t.Fatalf("error: %v", err)
	}
}

func TestPeersStatusPrintsViewNoState(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { hits.Add(1) }))
	defer srv.Close()
	state := t.TempDir()
	cfg := config.Config{StateDir: state}
	// A backup observer whose primary probe fails and whose controls answer:
	// even so, status sends nothing.
	cfg.Peers = config.PeersConfig{Enabled: true, Observer: true, Role: config.RoleBackup, Name: "observer-b",
		Interval: 60 * time.Second, PanopticonTarget: "",
		Controls:      []config.PeerProbe{{Name: "ctl", Type: "http", URL: srv.URL, Expect: "any"}},
		PrimaryProbes: []config.PeerProbe{{Name: "primary", Type: "tcp", Address: "127.0.0.1:1"}},
		Telegram:      config.TelegramConfig{APIURL: srv.URL, Token: "123:abc", ChatID: "-100"}}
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
	if !strings.Contains(string(out), `"observer": "observer-b"`) || !strings.Contains(string(out), `"primary_up": false`) {
		t.Fatalf("output: %s", out)
	}
	if n := hits.Load(); n != 1 {
		t.Fatalf("server received %d requests, want the control probe only", n)
	}
	if ents, _ := os.ReadDir(state); len(ents) != 0 {
		t.Fatalf("state dir written: %v", ents)
	}
}
