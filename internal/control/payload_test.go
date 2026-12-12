package control

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/giovi321/server-status/internal/command"
	"github.com/giovi321/server-status/internal/config"
)

func TestPostCommandPassesBody(t *testing.T) {
	s := NewServer(config.HTTPConfig{Token: "tok"}, "v1")
	disp := command.New()
	var got []byte
	disp.RegisterPayload("run", func(_ context.Context, p []byte) command.Result {
		got = p
		return command.Result{OK: true}
	})
	s.SetDispatcher(disp)
	post := func(body string) *httptest.ResponseRecorder {
		rr := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/command/run", strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer tok")
		s.Handler().ServeHTTP(rr, req)
		return rr
	}
	if rr := post(`{"type":"short"}`); rr.Code != http.StatusOK || string(got) != `{"type":"short"}` {
		t.Fatalf("code %d, payload %q", rr.Code, got)
	}
	// A body past the limit reaches the handler cut one byte past it, so the
	// handler can refuse it without the server reading it all.
	post(strings.Repeat("x", 10*command.MaxPayloadBytes))
	if len(got) != command.MaxPayloadBytes+1 {
		t.Fatalf("payload of %d bytes", len(got))
	}
}
