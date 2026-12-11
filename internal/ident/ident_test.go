package ident

import (
	"testing"

	"github.com/giovi321/server-status/internal/config"
)

func TestSanitize(t *testing.T) {
	cases := map[string]string{
		"Host1":         "host1",
		"host.lan":      "host-lan",
		"weird__Name!!": "weird-name",
		"--edges--":     "edges",
	}
	for in, want := range cases {
		if got := Sanitize(in); got != want {
			t.Errorf("Sanitize(%q)=%q want %q", in, got, want)
		}
	}
}

func TestIdentifyDefaultsToHostname(t *testing.T) {
	dev := Identify(config.Config{}, "Host1")
	if dev.Node != "host1" {
		t.Fatalf("node %q", dev.Node)
	}
	if dev.Identifier != "server-status-host1" {
		t.Fatalf("identifier %q", dev.Identifier)
	}
	if dev.Name != "host1" {
		t.Fatalf("name %q", dev.Name)
	}
}

func TestIdentifyOverrides(t *testing.T) {
	dev := Identify(config.Config{Node: "vm-web", FriendlyName: "Web VM", Parent: "Host1"}, "ignored")
	if dev.Node != "vm-web" || dev.Name != "Web VM" {
		t.Fatalf("got %+v", dev)
	}
	if dev.Parent != "host1" {
		t.Fatalf("parent %q", dev.Parent)
	}
}

func TestIdentifySetsHierarchy(t *testing.T) {
	dev := Identify(config.Config{Hierarchy: "flat"}, "h")
	if dev.Hierarchy != "flat" {
		t.Fatalf("hierarchy: %q", dev.Hierarchy)
	}
}
