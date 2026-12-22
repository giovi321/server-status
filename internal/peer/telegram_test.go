package peer

import (
	"context"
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
