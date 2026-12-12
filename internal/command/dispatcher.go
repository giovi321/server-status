// Package command routes named control commands to handlers.
package command

import (
	"context"
	"fmt"
	"os/exec"
	"sort"
	"sync"
	"sync/atomic"
)

// Result is the uniform outcome of a command.
type Result struct {
	OK      bool   `json:"ok"`
	Message string `json:"message"`
}

// MaxPayloadBytes is the longest command payload a handler is given. The
// control surfaces read no more than this plus one byte; a handler that takes
// a payload refuses a longer one.
const MaxPayloadBytes = 4096

// Handler runs one command that takes no payload.
type Handler func(ctx context.Context) Result

// PayloadHandler runs one command and receives the raw payload sent with it,
// nil when there was none. The handler parses the payload and refuses what it
// does not understand.
type PayloadHandler func(ctx context.Context, payload []byte) Result

// Dispatcher maps command names to handlers.
type Dispatcher struct {
	mu       sync.RWMutex
	handlers map[string]PayloadHandler
}

// New builds an empty dispatcher.
func New() *Dispatcher { return &Dispatcher{handlers: map[string]PayloadHandler{}} }

// Register adds or replaces a command handler. The command ignores any
// payload sent with it.
func (d *Dispatcher) Register(name string, h Handler) {
	d.RegisterPayload(name, func(ctx context.Context, _ []byte) Result { return h(ctx) })
}

// RegisterPayload adds or replaces a command handler that takes a payload.
func (d *Dispatcher) RegisterPayload(name string, h PayloadHandler) {
	d.mu.Lock()
	d.handlers[name] = h
	d.mu.Unlock()
}

// Run executes a command by name with the payload that came with it.
func (d *Dispatcher) Run(ctx context.Context, name string, payload []byte) Result {
	d.mu.RLock()
	h := d.handlers[name]
	d.mu.RUnlock()
	if h == nil {
		return Result{OK: false, Message: "unknown command: " + name}
	}
	return h(ctx, payload)
}

// Names returns the registered command names, sorted.
func (d *Dispatcher) Names() []string {
	d.mu.RLock()
	defer d.mu.RUnlock()
	names := make([]string, 0, len(d.handlers))
	for n := range d.handlers {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// RestartHandler restarts a systemd service.
func RestartHandler(service string) Handler {
	return func(ctx context.Context) Result {
		out, err := exec.CommandContext(ctx, "systemctl", "restart", service).CombinedOutput()
		if err != nil {
			return Result{OK: false, Message: fmt.Sprintf("restart failed: %v: %s", err, out)}
		}
		return Result{OK: true, Message: "restarting"}
	}
}

// Exclusive wraps a handler so that only one run is active at a time. A run
// that starts while another is active is refused at once with busy as its
// message.
func Exclusive(busy string, h Handler) Handler {
	var running atomic.Bool
	return func(ctx context.Context) Result {
		if !running.CompareAndSwap(false, true) {
			return Result{OK: false, Message: busy}
		}
		defer running.Store(false)
		return h(ctx)
	}
}
