package command

import (
	"context"
	"testing"
)

func TestPayloadPassed(t *testing.T) {
	d := New()
	var got []byte
	d.RegisterPayload("echo", func(_ context.Context, p []byte) Result {
		got = p
		return Result{OK: true, Message: string(p)}
	})
	r := d.Run(context.Background(), "echo", []byte(`{"disks":["sda"]}`))
	if !r.OK || string(got) != `{"disks":["sda"]}` || r.Message != string(got) {
		t.Fatalf("payload handler: %+v, got %q", r, got)
	}
	if r := d.Run(context.Background(), "echo", nil); !r.OK || got != nil {
		t.Fatalf("nil payload: %+v, got %q", r, got)
	}
}

func TestPlainHandlerIgnoresPayload(t *testing.T) {
	d := New()
	calls := 0
	d.Register("refresh", func(context.Context) Result { calls++; return Result{OK: true} })
	if r := d.Run(context.Background(), "refresh", []byte("anything")); !r.OK || calls != 1 {
		t.Fatalf("plain handler: %+v, calls %d", r, calls)
	}
}

func TestPayloadCommandListedInNames(t *testing.T) {
	d := New()
	d.RegisterPayload("run", func(context.Context, []byte) Result { return Result{} })
	d.Register("refresh", func(context.Context) Result { return Result{} })
	if got := d.Names(); len(got) != 2 || got[0] != "refresh" || got[1] != "run" {
		t.Fatalf("names %v", got)
	}
}
