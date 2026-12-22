package peer

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"time"
)

// SwapPath is the one path the listener serves.
const SwapPath = "/peer/v1/swap"

// AcceptFunc stores the remote view (received at receivedAt) and returns this
// observer's current view.
type AcceptFunc func(remote View, receivedAt time.Time) View

// Listener is the tunnel-only endpoint where peers push their view and get
// ours back. Request and reply are both signed.
type Listener struct {
	Addr    string // from peers.listen, already validated as ip:port
	Keys    Keys
	Self    string
	Allowed []string // configured observer names
	Accept  AcceptFunc
	Now     func() time.Time
	Logf    func(format string, args ...any)
}

func (l *Listener) logf(format string, args ...any) {
	if l.Logf != nil {
		l.Logf(format, args...)
	}
}

func (l *Listener) now() time.Time {
	if l.Now != nil {
		return l.Now()
	}
	return time.Now()
}

// Handler serves POST SwapPath and nothing else.
func (l *Listener) Handler() http.Handler {
	return http.HandlerFunc(l.serve)
}

func (l *Listener) serve(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != SwapPath || r.Method != http.MethodPost {
		http.NotFound(w, r)
		return
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, MaxViewBytes))
	if err != nil {
		var tooBig *http.MaxBytesError
		if errors.As(err, &tooBig) {
			http.Error(w, http.StatusText(http.StatusRequestEntityTooLarge), http.StatusRequestEntityTooLarge)
			return
		}
		http.Error(w, http.StatusText(http.StatusBadRequest), http.StatusBadRequest)
		return
	}
	now := l.now()
	// The signature is checked on the raw body before anything is decoded.
	// The reason (which may carry the measured skew) goes to the log only.
	if err := Verify(l.Keys, r.Header.Get(HeaderTime), r.Header.Get(HeaderSignature), body, now); err != nil {
		l.logf("peer exchange: rejected request: %v", err)
		http.Error(w, http.StatusText(http.StatusUnauthorized), http.StatusUnauthorized)
		return
	}
	remote, err := DecodeView(body)
	if err != nil {
		http.Error(w, http.StatusText(http.StatusBadRequest), http.StatusBadRequest)
		return
	}
	if remote.Observer == l.Self || !slices.Contains(l.Allowed, remote.Observer) {
		l.logf("peer exchange: rejected observer %q", remote.Observer)
		http.Error(w, http.StatusText(http.StatusForbidden), http.StatusForbidden)
		return
	}
	reply, err := json.Marshal(l.Accept(remote, now))
	if err != nil {
		http.Error(w, http.StatusText(http.StatusInternalServerError), http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set(HeaderTime, strconv.FormatInt(now.Unix(), 10))
	w.Header().Set(HeaderSignature, Sign(l.Keys.Current, now, reply))
	_, _ = w.Write(reply)
}

// Start binds Addr synchronously, so a bind failure is returned to the caller,
// serves in a background goroutine and shuts down when ctx ends.
func (l *Listener) Start(ctx context.Context) error {
	ln, err := net.Listen("tcp", l.Addr)
	if err != nil {
		return err
	}
	srv := &http.Server{
		Handler:           l.Handler(),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      10 * time.Second,
		IdleTimeout:       60 * time.Second,
	}
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			l.logf("peer exchange: serve: %v", err)
		}
	}()
	go func() {
		<-ctx.Done()
		sctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(sctx)
	}()
	return nil
}

// Swap posts own to a peer's listener and returns the peer's view. The reply
// must be signed with the same keys. now is the signing and verification time
// (time.Now in production). Errors never carry the URL.
func Swap(ctx context.Context, c *http.Client, target string, k Keys, own View, now time.Time) (View, error) {
	body, err := json.Marshal(own)
	if err != nil {
		return View{}, fmt.Errorf("encode view: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, target, bytes.NewReader(body))
	if err != nil {
		return View{}, fmt.Errorf("build request: %w", stripURL(err))
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(HeaderTime, strconv.FormatInt(now.Unix(), 10))
	req.Header.Set(HeaderSignature, Sign(k.Current, now, body))
	resp, err := c.Do(req)
	if err != nil {
		return View{}, fmt.Errorf("swap: %w", stripURL(err))
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return View{}, fmt.Errorf("swap: peer answered HTTP %d", resp.StatusCode)
	}
	reply, err := io.ReadAll(io.LimitReader(resp.Body, MaxViewBytes+1))
	if err != nil {
		return View{}, fmt.Errorf("swap: read reply: %w", stripURL(err))
	}
	if len(reply) > MaxViewBytes {
		return View{}, errors.New("swap: reply too large")
	}
	if err := Verify(k, resp.Header.Get(HeaderTime), resp.Header.Get(HeaderSignature), reply, now); err != nil {
		return View{}, fmt.Errorf("swap: reply not verified: %w", err)
	}
	v, err := DecodeView(reply)
	if err != nil {
		return View{}, fmt.Errorf("swap: %w", err)
	}
	return v, nil
}

// stripURL unwraps a *url.Error to its cause, which does not carry the URL.
func stripURL(err error) error {
	var ue *url.Error
	if errors.As(err, &ue) {
		return ue.Err
	}
	return err
}
