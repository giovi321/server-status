package peer

import (
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

var (
	exNow  = time.Date(2026, 1, 10, 12, 0, 0, 0, time.UTC)
	exKeys = Keys{Current: []byte("exchange-test-key")}
)

func exView(observer string) View {
	return View{V: 1, Observer: observer, At: exNow, Controls: true,
		Targets: map[string]TargetStatus{"home": {State: StateUp}}}
}

type exFixture struct {
	l      *Listener
	srv    *httptest.Server
	mu     sync.Mutex
	got    []View
	called int
}

func (f *exFixture) snapshot() (called int, got []View) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.called, append([]View(nil), f.got...)
}

func newExFixture(t *testing.T) *exFixture {
	t.Helper()
	f := &exFixture{}
	f.l = &Listener{
		Keys:    exKeys,
		Self:    "observer-a",
		Allowed: []string{"observer-a", "observer-b"},
		Now:     func() time.Time { return exNow },
		Logf:    func(string, ...any) {},
		Accept: func(remote View, at time.Time) View {
			f.mu.Lock()
			defer f.mu.Unlock()
			f.called++
			f.got = append(f.got, remote)
			return exView("observer-a")
		},
	}
	f.srv = httptest.NewServer(f.l.Handler())
	t.Cleanup(f.srv.Close)
	return f
}

func signedPost(t *testing.T, url string, body []byte, k Keys) *http.Response {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set(HeaderTime, strconv.FormatInt(exNow.Unix(), 10))
	req.Header.Set(HeaderSignature, Sign(k.Current, exNow, body))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { resp.Body.Close() })
	return resp
}

func TestSwapRoundTrip(t *testing.T) {
	f := newExFixture(t)
	got, err := Swap(context.Background(), f.srv.Client(), f.srv.URL+SwapPath, exKeys, exView("observer-b"), exNow)
	if err != nil {
		t.Fatalf("Swap: %v", err)
	}
	if got.Observer != "observer-a" {
		t.Fatalf("reply view: %+v", got)
	}
	if _, seen := f.snapshot(); len(seen) != 1 || seen[0].Observer != "observer-b" {
		t.Fatalf("Accept saw: %+v", seen)
	}
}

func TestListenerRejectsBadSignature(t *testing.T) {
	f := newExFixture(t)
	body, _ := json.Marshal(exView("observer-b"))
	resp := signedPost(t, f.srv.URL+SwapPath, body, Keys{Current: []byte("other-key")})
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("wrong key: status %d", resp.StatusCode)
	}
	// Missing headers.
	r2, err := http.Post(f.srv.URL+SwapPath, "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	r2.Body.Close()
	if r2.StatusCode != http.StatusUnauthorized {
		t.Fatalf("unsigned: status %d", r2.StatusCode)
	}
	if n, _ := f.snapshot(); n != 0 {
		t.Fatalf("Accept called %d times", n)
	}
}

func TestListenerRejectsUnknownObserver(t *testing.T) {
	f := newExFixture(t)
	for _, name := range []string{"observer-z", "observer-a"} {
		body, _ := json.Marshal(exView(name))
		resp := signedPost(t, f.srv.URL+SwapPath, body, exKeys)
		if resp.StatusCode != http.StatusForbidden {
			t.Fatalf("%s: status %d", name, resp.StatusCode)
		}
	}
	if n, _ := f.snapshot(); n != 0 {
		t.Fatalf("Accept called %d times", n)
	}
}

func TestListenerRejectsUndecodableView(t *testing.T) {
	f := newExFixture(t)
	resp := signedPost(t, f.srv.URL+SwapPath, []byte("not json"), exKeys)
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status %d", resp.StatusCode)
	}
}

func TestListenerRejectsOversize(t *testing.T) {
	f := newExFixture(t)
	body := bytes.Repeat([]byte("x"), 65<<10)
	resp := signedPost(t, f.srv.URL+SwapPath, body, exKeys)
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("status %d", resp.StatusCode)
	}
	if n, _ := f.snapshot(); n != 0 {
		t.Fatalf("Accept called %d times", n)
	}
}

func TestSwapRejectsUnsignedReply(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(exView("observer-a"))
	}))
	defer srv.Close()
	if _, err := Swap(context.Background(), srv.Client(), srv.URL+SwapPath, exKeys, exView("observer-b"), exNow); err == nil {
		t.Fatal("want error for an unsigned reply")
	}
}

func TestSwapErrorsHideURLDetails(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	ln.Close()
	u := "http://user:pw-secret@" + addr + SwapPath + "?token=q-secret"
	_, err = Swap(context.Background(), http.DefaultClient, u, exKeys, exView("observer-b"), exNow)
	if err == nil {
		t.Fatal("want dial error")
	}
	for _, s := range []string{"pw-secret", "q-secret", "user:"} {
		if strings.Contains(err.Error(), s) {
			t.Fatalf("error leaks %q: %v", s, err)
		}
	}
}

func TestSwapRejectsNon200(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "nope", http.StatusForbidden)
	}))
	defer srv.Close()
	_, err := Swap(context.Background(), srv.Client(), srv.URL+SwapPath, exKeys, exView("observer-b"), exNow)
	if err == nil || !strings.Contains(err.Error(), "403") {
		t.Fatalf("error: %v", err)
	}
}

func TestSwapRejectsOversizeReply(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body := bytes.Repeat([]byte("x"), MaxViewBytes+10)
		w.Header().Set(HeaderTime, strconv.FormatInt(exNow.Unix(), 10))
		w.Header().Set(HeaderSignature, Sign(exKeys.Current, exNow, body))
		_, _ = w.Write(body)
	}))
	defer srv.Close()
	if _, err := Swap(context.Background(), srv.Client(), srv.URL+SwapPath, exKeys, exView("observer-b"), exNow); err == nil {
		t.Fatal("want error for an oversize reply")
	}
}

func TestListenerOnlyPostSwap(t *testing.T) {
	f := newExFixture(t)
	resp, err := http.Get(f.srv.URL + SwapPath)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("GET swap: status %d", resp.StatusCode)
	}
	resp, err = http.Post(f.srv.URL+"/command/restart", "application/json", strings.NewReader("{}"))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("POST restart: status %d", resp.StatusCode)
	}
}

func TestListenerStartBindsGivenAddress(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	ln.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	f := newExFixture(t)
	f.l.Addr = addr
	if err := f.l.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	second := *f.l
	if err := second.Start(ctx); err == nil {
		t.Fatal("second Start on the same address: want bind error")
	}
	got, err := Swap(ctx, http.DefaultClient, "http://"+addr+SwapPath, exKeys, exView("observer-b"), exNow)
	if err != nil || got.Observer != "observer-a" {
		t.Fatalf("Swap over Start: %+v %v", got, err)
	}
}
