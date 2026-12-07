package panopticon

import (
	"context"
	"os"
	"os/exec"
	"strings"
	"time"
)

// BootTime returns the host's boot time from /proc/stat, or false off Linux.
func BootTime() (time.Time, bool) {
	data, err := os.ReadFile("/proc/stat")
	if err != nil {
		return time.Time{}, false
	}
	return ParseBootTime(string(data))
}

// SystemStopping reports whether systemd is taking the whole host down, so a
// shutdown event can tell a reboot from a stop of the agent alone.
func SystemStopping() bool {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	// is-system-running exits non-zero for every state but "running", so
	// the output is read whatever the exit code.
	out, _ := exec.CommandContext(ctx, "systemctl", "is-system-running").Output()
	return strings.TrimSpace(string(out)) == "stopping"
}
