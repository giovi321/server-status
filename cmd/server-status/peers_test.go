package main

import (
	"context"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/giovi321/server-status/internal/config"
)

func TestStartPeersDisabled(t *testing.T) {
	eng, err := startPeers(context.Background(), config.Config{}, "host1")
	if eng != nil || err != nil {
		t.Fatalf("got %v, %v", eng, err)
	}
}

func TestStartPeersBindFailure(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	addr := ln.Addr().String()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	cfg := config.Config{StateDir: t.TempDir()}
	cfg.Peers = config.PeersConfig{Enabled: true, Name: "observer-a", Listen: addr, Secret: "s"}
	eng, err := startPeers(ctx, cfg, "host1")
	if err == nil || !strings.Contains(err.Error(), addr) {
		t.Fatalf("error: %v", err)
	}
	if eng != nil {
		t.Fatal("engine returned with a bind error")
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
