package smarttest

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func fixture(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// execWith returns an ExecSmartctl whose binary prints out and exits with exit.
func execWith(out []byte, exit int) ExecSmartctl {
	return ExecSmartctl{Bin: "smartctl", Run: func(string, ...string) ([]byte, []byte, int, error) {
		return out, nil, exit, nil
	}}
}

func TestReportKeepsJSONOnNonFatalExitBits(t *testing.T) {
	cases := []struct {
		name    string
		file    string
		exit    int
		wantErr bool
	}{
		{"exit 0", "report-ata-full.json", 0, false},
		{"exit 4 command failed", "report-exit4.json", 4, false},
		{"exit 64 error log has errors", "report-exit64.json", 64, false},
		{"exit 8 and 16 health bits", "report-exit4.json", 24, false},
		{"exit 2 open failed", "report-exit4.json", 2, true},
		{"exit 1 parse error", "report-exit4.json", 1, true},
		{"exit 6 open failed and command failed", "report-exit4.json", 6, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			raw := fixture(t, c.file)
			rep, bits, err := execWith(raw, c.exit).Report("sda", "")
			if c.wantErr {
				var ce *CommandError
				if !errors.As(err, &ce) || ce.Exit != c.exit {
					t.Fatalf("err = %v, want CommandError with exit %d", err, c.exit)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if bits != c.exit {
				t.Errorf("bits = %d, want %d", bits, c.exit)
			}
			if !json.Valid(rep) || string(rep) != string(raw) {
				t.Errorf("report was not kept as printed")
			}
		})
	}
}

func TestReportInvalidJSONWithNonFatalBitsIsError(t *testing.T) {
	if _, _, err := execWith([]byte(`{"serial_number":`), 4).Report("sda", ""); err == nil {
		t.Fatal("invalid JSON was accepted")
	}
}

func TestStatusParsedOnNonFatalExitBits(t *testing.T) {
	raw := fixture(t, "smartctl-ata-passed.json")
	for _, exit := range []int{0, 4, 64, 4 | 8 | 64} {
		st, err := execWith(raw, exit).Status("sda", "")
		if err != nil {
			t.Fatalf("exit %d: %v", exit, err)
		}
		if st.PowerOnHours != 1010 || len(st.LogEntries) == 0 {
			t.Errorf("exit %d: status %+v", exit, st)
		}
	}
	if _, err := execWith(raw, 2).Status("sda", ""); err == nil {
		t.Error("exit 2 (open failed) was accepted")
	}
	if _, err := execWith([]byte("not json"), 4).Status("sda", ""); err == nil {
		t.Error("exit 4 with invalid JSON was accepted")
	}
}

func TestStartAndAbortAcceptNonFatalExitBits(t *testing.T) {
	for _, exit := range []int{4, 8, 16, 64, 128} {
		s := execWith([]byte("Test has begun"), exit)
		if err := s.Start("sda", "", "long"); err != nil {
			t.Errorf("start exit %d: %v", exit, err)
		}
		if err := s.Abort("sda", ""); err != nil {
			t.Errorf("abort exit %d: %v", exit, err)
		}
	}
	if err := execWith(nil, 2).Start("sda", "", "long"); err == nil {
		t.Error("start exit 2 accepted")
	}
}

func TestExitBitsInResult(t *testing.T) {
	h := newHarness(t, map[string]string{"sda": "S1"}, nil, nil)
	h.ctl.reportBits = 4
	h.r.Step(t0)
	h.ctl.end("S1", "passed", 1010, nil)
	fin := ofKind(h.r.Step(t0.Add(time.Hour)), "test_finished")
	if len(fin) != 1 || fin[0].Outcome != ResultPassed || fin[0].Result.ExitBits != 4 {
		t.Fatalf("finished = %+v", fin)
	}
	if h.r.LastError() != "" {
		t.Errorf("last_error = %q, want empty", h.r.LastError())
	}
}

func TestResultPayloadExitBits(t *testing.T) {
	r := Result{Run: "r1", Component: "disk-s1", Result: ResultPassed, ExitBits: 4 | 64}
	body, err := ResultPayload(r, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := decodeMap(t, body)["smartctl_exit_bits"]; got != float64(68) {
		t.Errorf("smartctl_exit_bits = %v, want 68", got)
	}
	body, _ = ResultPayload(Result{Run: "r1", Component: "disk-s1", Result: ResultPassed}, nil, nil)
	if strings.Contains(string(body), "smartctl_exit_bits") {
		t.Errorf("smartctl_exit_bits present for exit 0: %s", body)
	}
}
