package smarttest

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/giovi321/server-status/internal/command"
)

// Command names registered when the self-tests are enabled.
const (
	CommandRun   = "smart-test-run"
	CommandAbort = "smart-test-abort"
)

func (p *Publisher) clock() time.Time {
	if p.Now != nil {
		return p.Now()
	}
	return time.Now()
}

// poke makes the tick loop step the runner now.
func (p *Publisher) poke() {
	select {
	case p.wake <- struct{}{}:
	default:
	}
}

// RunCommand is the handler of smart-test-run. The payload is optional:
// {"disks": ["sda"], "type": "short"}.
func (p *Publisher) RunCommand(_ context.Context, payload []byte) (res command.Result) {
	defer func() {
		if x := recover(); x != nil {
			res = command.Result{Message: fmt.Sprintf("run failed: %v", x)}
		}
	}()
	req, err := ParseRunRequest(payload)
	if err != nil {
		return command.Result{Message: "refused: " + err.Error()}
	}
	sum, err := p.Runner.StartManual(p.clock(), req)
	if err != nil {
		return command.Result{Message: "refused: " + err.Error()}
	}
	p.poke()
	return command.Result{OK: true, Message: fmt.Sprintf("started %s run %s on %d disks", sum.Type, sum.ID, sum.Disks)}
}

// AbortCommand is the handler of smart-test-abort. It takes no payload; an
// empty object is accepted.
func (p *Publisher) AbortCommand(_ context.Context, payload []byte) (res command.Result) {
	defer func() {
		if x := recover(); x != nil {
			res = command.Result{Message: fmt.Sprintf("abort failed: %v", x)}
		}
	}()
	var none struct{}
	if err := strictObject(payload, &none); err != nil {
		return command.Result{Message: "refused: " + err.Error()}
	}
	sum, err := p.Runner.Abort(p.clock())
	if errors.Is(err, ErrNoRun) {
		return command.Result{Message: "refused: " + err.Error()}
	}
	if err != nil {
		return command.Result{Message: "abort failed: " + err.Error()}
	}
	p.poke()
	msg := fmt.Sprintf("aborted %d tests, dropped %d queued disks", len(sum.Aborted), sum.Dropped)
	if len(sum.Ended) > 0 {
		msg += fmt.Sprintf("; %d had already ended and keep their result", len(sum.Ended))
	}
	if len(sum.Failed) > 0 {
		return command.Result{Message: msg + "; could not stop: " + strings.Join(sum.Failed, ", ")}
	}
	return command.Result{OK: true, Message: msg}
}

// Register adds the two commands to a dispatcher.
func (p *Publisher) Register(d *command.Dispatcher) {
	d.RegisterPayload(CommandRun, p.RunCommand)
	d.RegisterPayload(CommandAbort, p.AbortCommand)
}
