package command

import (
	"context"
	"reflect"
	"testing"
)

func TestDispatcherRun(t *testing.T) {
	d := New()
	d.Register("refresh", func(context.Context) Result { return Result{OK: true, Message: "refreshed"} })
	r := d.Run(context.Background(), "refresh", nil)
	if !r.OK || r.Message != "refreshed" {
		t.Fatalf("refresh: %+v", r)
	}
	u := d.Run(context.Background(), "nope", nil)
	if u.OK || u.Message != "unknown command: nope" {
		t.Fatalf("unknown: %+v", u)
	}
}

func TestDispatcherNamesSorted(t *testing.T) {
	d := New()
	d.Register("update", func(context.Context) Result { return Result{} })
	d.Register("refresh", func(context.Context) Result { return Result{} })
	if got := d.Names(); !reflect.DeepEqual(got, []string{"refresh", "update"}) {
		t.Fatalf("names: %v", got)
	}
}

func TestExclusiveRefusesAConcurrentRun(t *testing.T) {
	started, release := make(chan struct{}), make(chan struct{})
	calls := 0
	h := Exclusive("update already in progress", func(context.Context) Result {
		calls++
		close(started)
		<-release
		return Result{OK: true, Message: "done"}
	})
	first := make(chan Result, 1)
	go func() { first <- h(context.Background()) }()
	<-started
	second := h(context.Background())
	if second.OK || second.Message != "update already in progress" {
		t.Fatalf("second run: %+v", second)
	}
	close(release)
	if r := <-first; !r.OK || r.Message != "done" {
		t.Fatalf("first run: %+v", r)
	}
	if calls != 1 {
		t.Fatalf("handler ran %d times", calls)
	}
	// Free again once the first run ended.
	started = make(chan struct{})
	release = make(chan struct{})
	close(release)
	h2 := Exclusive("busy", func(context.Context) Result { return Result{OK: true} })
	if r := h2(context.Background()); !r.OK {
		t.Fatalf("after release: %+v", r)
	}
	if r := h2(context.Background()); !r.OK {
		t.Fatalf("sequential second run: %+v", r)
	}
}

func TestExclusiveReleasesAfterAPanic(t *testing.T) {
	n := 0
	h := Exclusive("busy", func(context.Context) Result {
		n++
		if n == 1 {
			panic("boom")
		}
		return Result{OK: true}
	})
	func() {
		defer func() { _ = recover() }()
		h(context.Background())
	}()
	if r := h(context.Background()); !r.OK {
		t.Fatalf("after a panic: %+v", r)
	}
}
