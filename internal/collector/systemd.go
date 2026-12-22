package collector

import (
	"context"
	"os"
	"os/exec"
	"path"
	"strings"

	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/model"
)

// parseFailedUnits extracts unit names from `systemctl --failed --plain --no-legend`.
func parseFailedUnits(out string) []string {
	var units []string
	for _, line := range strings.Split(out, "\n") {
		f := strings.Fields(line)
		if len(f) == 0 {
			continue
		}
		if strings.HasSuffix(f[0], ".service") || strings.HasSuffix(f[0], ".socket") ||
			strings.HasSuffix(f[0], ".timer") || strings.HasSuffix(f[0], ".mount") || strings.HasSuffix(f[0], ".target") {
			units = append(units, f[0])
		}
	}
	return units
}

func systemctlPath() string {
	for _, p := range []string{"/usr/bin/systemctl", "/bin/systemctl"} {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

// Systemd publishes the count and list of failed systemd units. Units that
// match an Exclude pattern stay in the list, marked excluded, but do not count.
type Systemd struct {
	Exclude []string
}

// NewSystemd builds the collector from the agent config.
func NewSystemd(cfg config.Config) Systemd {
	return Systemd{Exclude: cfg.Systemd.Exclude}
}

func (Systemd) Name() string { return "systemd" }

func (Systemd) Available() bool { return systemctlPath() != "" }

// splitExcluded returns the units that count and the units left out of the
// count by a pattern. Patterns were validated at config load.
func splitExcluded(units, patterns []string) (counted, excluded []string) {
	for _, u := range units {
		skip := false
		for _, p := range patterns {
			if ok, _ := path.Match(p, u); ok {
				skip = true
				break
			}
		}
		if skip {
			excluded = append(excluded, u)
		} else {
			counted = append(counted, u)
		}
	}
	return counted, excluded
}

func (s Systemd) Collect(ctx context.Context) ([]model.Metric, error) {
	p := systemctlPath()
	if p == "" {
		return nil, nil
	}
	out, _ := exec.CommandContext(ctx, p, "--failed", "--plain", "--no-legend", "--no-pager").Output()
	return s.metrics(parseFailedUnits(string(out))), nil
}

func (s Systemd) metrics(units []string) []model.Metric {
	counted, excluded := splitExcluded(units, s.Exclude)
	names := make([]string, 0, len(units))
	for _, u := range units {
		if len(excluded) > 0 && contains(excluded, u) {
			u += " (excluded)"
		}
		names = append(names, u)
	}
	list := "none"
	if len(names) > 0 {
		list = strings.Join(names, ", ")
	}
	attrs := listAttributes("units", units)
	if len(excluded) > 0 {
		attrs["excluded"] = excluded
	}
	return []model.Metric{
		{Key: "systemd_failed_units", Name: "Failed units", Value: len(counted), StateClass: "measurement", Kind: model.KindSensor, Category: "primary", Icon: "mdi:alert-circle"},
		// A long enough list passes Home Assistant's 255-character state limit,
		// which costs the whole update. The state is clipped on publish; the
		// unit names survive intact as attributes.
		{Key: "systemd_failed_list", Name: "Failed units list", Value: list, Kind: model.KindText, Category: "diagnostic",
			Attributes: attrs},
	}
}

func contains(l []string, s string) bool {
	for _, x := range l {
		if x == s {
			return true
		}
	}
	return false
}
