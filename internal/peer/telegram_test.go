package peer

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/giovi321/server-status/internal/config"
)

func TestTelegramSend(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/bot123:abc/sendMessage" {
			t.Errorf("request: %s %s", r.Method, r.URL.Path)
		}
		if err := r.ParseForm(); err != nil {
			t.Errorf("ParseForm: %v", err)
		}
		if r.PostForm.Get("chat_id") != "-100" || r.PostForm.Get("text") != "hello" ||
			r.PostForm.Get("disable_web_page_preview") != "true" {
			t.Errorf("form: %v", r.PostForm)
		}
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer srv.Close()
	// A trailing slash on the API URL must not double up.
	tg := NewTelegram(config.TelegramConfig{APIURL: srv.URL + "/", Token: "123:abc", ChatID: "-100"}, nil)
	if err := tg.Send(context.Background(), "hello"); err != nil {
		t.Fatalf("Send: %v", err)
	}
}

func TestTelegramAPIError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"ok":false,"description":"chat not found"}`))
	}))
	defer srv.Close()
	tg := NewTelegram(config.TelegramConfig{APIURL: srv.URL, Token: "123:abc", ChatID: "-100"}, nil)
	err := tg.Send(context.Background(), "hello")
	if err == nil || !strings.Contains(err.Error(), "chat not found") || !strings.Contains(err.Error(), "400") {
		t.Fatalf("error: %v", err)
	}
}

func TestTelegramErrorHidesToken(t *testing.T) {
	// Dial failure: a port that was just closed.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	closed := "http://" + ln.Addr().String()
	ln.Close()
	tg := NewTelegram(config.TelegramConfig{APIURL: closed, Token: "123:abc", ChatID: "-100"}, nil)
	err = tg.Send(context.Background(), "hello")
	if err == nil {
		t.Fatal("dial failure: want error")
	}
	for _, secret := range []string{"123:abc", "-100", closed, "/bot"} {
		if strings.Contains(err.Error(), secret) {
			t.Fatalf("dial error leaks %q: %v", secret, err)
		}
	}

	// HTTP 500 whose body echoes the secrets.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte("failure at " + r.URL.Path + " chat -100"))
	}))
	defer srv.Close()
	tg = NewTelegram(config.TelegramConfig{APIURL: srv.URL, Token: "123:abc", ChatID: "-100"}, nil)
	err = tg.Send(context.Background(), "hello")
	if err == nil || !strings.Contains(err.Error(), "500") {
		t.Fatalf("500: %v", err)
	}
	for _, secret := range []string{"123:abc", "-100", srv.URL, "/bot"} {
		if strings.Contains(err.Error(), secret) {
			t.Fatalf("500 error leaks %q: %v", secret, err)
		}
	}
}

func TestTelegramOKFalseWith200(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"ok":false}`))
	}))
	defer srv.Close()
	tg := NewTelegram(config.TelegramConfig{APIURL: srv.URL, Token: "123:abc", ChatID: "-100"}, nil)
	if err := tg.Send(context.Background(), "hello"); err == nil {
		t.Fatal("want error")
	}
}

func TestTelegramRedirectIsAnError(t *testing.T) {
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("redirect was followed")
	}))
	defer target.Close()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL, http.StatusFound)
	}))
	defer srv.Close()
	tg := NewTelegram(config.TelegramConfig{APIURL: srv.URL, Token: "123:abc", ChatID: "-100"}, nil)
	err := tg.Send(context.Background(), "hello")
	if err == nil || !strings.Contains(err.Error(), "302") {
		t.Fatalf("error: %v", err)
	}
}

func TestTelegramDescriptionBounded(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		desc := "a\nb\x1b[31m" + strings.Repeat("x", 1000)
		b, _ := json.Marshal(map[string]any{"ok": false, "description": desc})
		_, _ = w.Write(b)
	}))
	defer srv.Close()
	tg := NewTelegram(config.TelegramConfig{APIURL: srv.URL, Token: "123:abc", ChatID: "-100"}, nil)
	err := tg.Send(context.Background(), "hello")
	if err == nil {
		t.Fatal("want error")
	}
	msg := err.Error()
	if strings.ContainsAny(msg, "\n\x1b") || len([]rune(msg)) > 200+len("telegram: HTTP 400: ") {
		t.Fatalf("description not cleaned or bounded: %q", msg)
	}
}

func TestTelegramFormattingRedacts(t *testing.T) {
	tg := NewTelegram(config.TelegramConfig{APIURL: "https://api.example.org", Token: "123:abc", ChatID: "-100777"}, nil)
	out := fmt.Sprintf("%v %+v %#v %s", tg, tg, tg, tg)
	for _, secret := range []string{"123:abc", "-100777"} {
		if strings.Contains(out, secret) {
			t.Fatalf("formatted sender leaks %q: %s", secret, out)
		}
	}
}
