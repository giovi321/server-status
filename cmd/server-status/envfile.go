package main

import (
	"bufio"
	"io"
	"os"
	"regexp"
	"strings"
)

// serviceEnvFile is the EnvironmentFile of the systemd unit. The agent gets
// its ${VAR} secrets from it; a subcommand run from a shell does not, so it
// reads the file itself.
const serviceEnvFile = "/etc/server-status/server-status.env"

// readsEnvFile reports whether a subcommand needs the service environment: it
// loads the config, which may reference ${VAR} secrets.
func readsEnvFile(cmd string) bool {
	switch cmd {
	case "smart-tests", "maintenance", "storage":
		return true
	}
	return false
}

var envKey = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

// parseEnvFile reads systemd EnvironmentFile syntax: KEY=VALUE lines, # and ;
// comments, values optionally in single or double quotes. Lines that are not
// KEY=VALUE are skipped.
func parseEnvFile(r io.Reader) map[string]string {
	out := map[string]string{}
	sc := bufio.NewScanner(r)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || line[0] == '#' || line[0] == ';' {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		k = strings.TrimSpace(k)
		if !ok || !envKey.MatchString(k) {
			continue
		}
		v = strings.TrimSpace(v)
		if n := len(v); n >= 2 && (v[0] == '"' || v[0] == '\'') && v[n-1] == v[0] {
			v = v[1 : n-1]
		}
		out[k] = v
	}
	return out
}

// loadEnvFile sets the variables of an environment file that are not already
// set. It never overrides a set variable, prints nothing, and does nothing
// when the file is absent or unreadable (a non-root user).
func loadEnvFile(path string) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	for k, v := range parseEnvFile(f) {
		if _, set := os.LookupEnv(k); !set {
			os.Setenv(k, v)
		}
	}
}
