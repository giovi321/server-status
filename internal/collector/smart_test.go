package collector

import (
	"testing"

	"github.com/giovi321/server-status/internal/config"
)

func TestSmartComponents(t *testing.T) {
	s := NewSmart(config.Config{})
	got := s.Components()
	if got == nil || len(got) != 0 {
		t.Fatalf("fresh Components() = %#v, want empty non-nil map", got)
	}
	s.setComponents(map[string]string{"sda": "disk-ser0001"})
	if c := s.Components()["sda"]; c != "disk-ser0001" {
		t.Fatalf("Components()[sda] = %q", c)
	}
	s.Components()["sda"] = "changed"
	s.Components()["sdb"] = "x"
	again := s.Components()
	if again["sda"] != "disk-ser0001" || len(again) != 1 {
		t.Fatalf("returned map is shared: %#v", again)
	}
}
