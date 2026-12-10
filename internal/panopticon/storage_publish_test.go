package panopticon

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"
)

func newStoragePublisher(src StorageSources, c *clock, published *[]string) *StoragePublisher {
	return &StoragePublisher{
		Sources: src, Now: c.now,
		Publish: func(b []byte) error { *published = append(*published, string(b)); return nil },
	}
}

func publishSources() *fakeSources {
	return &fakeSources{
		lsblk:     []byte(`{"blockdevices":[{"name":"sda","kname":"sda","maj:min":"8:0","type":"disk","size":1000}]}`),
		mountinfo: []byte("20 1 8:0 / /data rw - ext4 /dev/sda rw\n"),
	}
}

func TestStoragePublishOnChangeAndRepublish(t *testing.T) {
	src := publishSources()
	c := &clock{time.Date(2026, 12, 10, 10, 0, 0, 0, time.UTC)}
	var pub []string
	p := newStoragePublisher(src, c, &pub)
	ctx := context.Background()
	if ok, err := p.Cycle(ctx, false); !ok || err != nil {
		t.Fatalf("first cycle: %v %v", ok, err)
	}
	for i := 1; i < RepublishCycles; i++ {
		c.t = c.t.Add(time.Minute)
		if ok, _ := p.Cycle(ctx, false); ok {
			t.Fatalf("cycle %d published an unchanged layout", i)
		}
	}
	c.t = c.t.Add(time.Minute)
	if ok, _ := p.Cycle(ctx, false); !ok {
		t.Fatalf("cycle %d must republish", RepublishCycles)
	}
	src.mountinfo = []byte("20 1 8:0 / /other rw - ext4 /dev/sda rw\n")
	c.t = c.t.Add(time.Minute)
	if ok, _ := p.Cycle(ctx, false); !ok {
		t.Fatal("a changed mount must publish at once")
	}
	if len(pub) != 3 {
		t.Fatalf("published %d times, want 3", len(pub))
	}
}

func TestStorageForcePublishes(t *testing.T) {
	c := &clock{time.Date(2026, 12, 10, 10, 0, 0, 0, time.UTC)}
	var pub []string
	p := newStoragePublisher(publishSources(), c, &pub)
	ctx := context.Background()
	p.Cycle(ctx, false)
	if ok, _ := p.Cycle(ctx, false); ok {
		t.Fatal("unchanged cycle published")
	}
	if ok, err := p.Cycle(ctx, true); !ok || err != nil {
		t.Fatalf("forced cycle: %v %v", ok, err)
	}
	if len(pub) != 2 {
		t.Fatalf("published %d times, want 2", len(pub))
	}
}

func TestStoragePublishErrorRetries(t *testing.T) {
	c := &clock{time.Date(2026, 12, 10, 10, 0, 0, 0, time.UTC)}
	var pub []string
	var failed string
	fail := true
	p := &StoragePublisher{Sources: publishSources(), Now: c.now,
		Publish: func(b []byte) error {
			if fail {
				fail = false
				failed = string(b)
				return errors.New("not connected")
			}
			pub = append(pub, string(b))
			return nil
		}}
	ctx := context.Background()
	if ok, err := p.Cycle(ctx, false); ok || err == nil {
		t.Fatalf("failed publish: %v %v", ok, err)
	}
	if ok, err := p.Cycle(ctx, false); !ok || err != nil {
		t.Fatalf("retry: %v %v", ok, err)
	}
	if len(pub) != 1 {
		t.Fatalf("published %d times", len(pub))
	}
	if pub[0] != failed {
		t.Fatalf("retried body differs:\n%s\n%s", failed, pub[0])
	}
}

func TestStoragePublishUsesComponents(t *testing.T) {
	c := &clock{time.Date(2026, 12, 10, 10, 0, 0, 0, time.UTC)}
	var pub []string
	p := newStoragePublisher(publishSources(), c, &pub)
	p.Components = func() map[string]string { return map[string]string{"sda": "disk-ser0001"} }
	p.Cycle(context.Background(), false)
	if len(pub) != 1 || !strings.Contains(pub[0], `"component":"disk-ser0001"`) {
		t.Fatalf("component missing: %v", pub)
	}
}
