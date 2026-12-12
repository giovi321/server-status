package smarttest

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"regexp"
	"strings"
	"time"
)

// ErrNotSupported is returned by Smartctl when the drive or the installed
// smartctl cannot run or report a self-test.
var ErrNotSupported = errors.New("self-test not supported")

// LogEntry is one finished self-test from the drive's own log.
//
// Type is "short" or "long". Status is "passed", "failed" or "aborted".
// Hours is the drive's lifetime hours when the test ended.
type LogEntry struct {
	Type   string `json:"type"`
	Status string `json:"status"`
	Hours  int64  `json:"hours"`
	LBA    *int64 `json:"lba"`
	Detail string `json:"detail"`
}

// Status is what one smartctl status read says about a drive.
//
// Remaining is the percent of the test still to run while one is in progress.
// Estimate and EstimateShort are the drive's own estimates for a long and a
// short test; zero means the drive gives none. LogEntries is newest first.
type Status struct {
	InProgress    bool
	Remaining     int
	LogEntries    []LogEntry
	Estimate      time.Duration
	EstimateShort time.Duration
	PowerOnHours  int64
	// ExitBits holds the health bits of smartctl's exit status for this read:
	// bit 3 (8, disk failing) and bit 4 (16, prefail attributes).
	ExitBits int
}

// Smartctl starts, reads and aborts self-tests on one drive. dev is the
// kernel name (sda); devType is the smartctl -d type, empty for the default.
type Smartctl interface {
	Start(dev, devType, kind string) error
	Status(dev, devType string) (Status, error)
	Abort(dev, devType string) error
	// Report returns the full `smartctl --json -x` output and the non-fatal
	// bits of smartctl's exit status (0 when none are set).
	Report(dev, devType string) (json.RawMessage, int, error)
}

// CommandError is a smartctl call that failed. It carries what an error
// event needs.
type CommandError struct {
	Command string
	Exit    int
	Stderr  string
}

func (e *CommandError) Error() string {
	return fmt.Sprintf("%s: exit %d: %s", e.Command, e.Exit, strings.TrimSpace(e.Stderr))
}

// ExecSmartctl runs the smartctl binary.
type ExecSmartctl struct {
	Bin string // path to smartctl; "smartctl" when empty
	// Run runs the binary and returns its stdout and stderr and exit code. A
	// non-nil error means the process could not run at all. Nil uses os/exec.
	Run func(bin string, args ...string) (stdout, stderr []byte, exit int, err error)
}

func (s ExecSmartctl) run(args ...string) ([]byte, []byte, int, error) {
	bin := s.Bin
	if bin == "" {
		bin = "smartctl"
	}
	if s.Run != nil {
		return s.Run(bin, args...)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, args...)
	var out, errb bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errb
	err := cmd.Run()
	var ee *exec.ExitError
	if errors.As(err, &ee) {
		return out.Bytes(), errb.Bytes(), ee.ExitCode(), nil
	}
	return out.Bytes(), errb.Bytes(), 0, err
}

var deviceName = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)

// ValidDeviceName reports whether dev is a plain kernel device name. A name
// is checked before it is put into a smartctl command line, so a value from
// outside cannot reach a path other than /dev/<name>.
func ValidDeviceName(dev string) bool { return deviceName.MatchString(dev) }

func devArgs(dev, devType string, args ...string) []string {
	if devType != "" {
		args = append(args, "-d", devType)
	}
	return append(args, "/dev/"+dev)
}

func checkDevice(dev string) error {
	if !ValidDeviceName(dev) {
		return fmt.Errorf("invalid device name %q", dev)
	}
	return nil
}

// fatalBits are the exit status bits that mean smartctl could not do its job:
// bit 0 (1) the command line did not parse, bit 1 (2) the device could not be
// opened. Bits 2 to 7 (4 to 128) say a SMART command failed (often an
// unsupported log page), the drive is failing, prefail attributes are below
// threshold, attributes were below threshold, the error log has errors, the
// self-test log has errors. They do not make the output unusable.
const fatalBits = 0x3

// healthBits are the exit status bits that report the drive's health.
const healthBits = 8 | 16

// failed reports a smartctl exit status with a fatal bit set.
func failed(exit int) bool { return exit&fatalBits != 0 }

// call runs smartctl and returns its stdout and the non-fatal exit bits.
func (s ExecSmartctl) call(args []string) ([]byte, int, error) {
	out, errb, exit, err := s.run(args...)
	cmd := "smartctl " + strings.Join(args, " ")
	if err != nil {
		return nil, 0, &CommandError{Command: cmd, Exit: -1, Stderr: err.Error()}
	}
	if failed(exit) {
		text := string(errb)
		if text == "" {
			text = string(out)
		}
		if notSupported(text) {
			return nil, 0, ErrNotSupported
		}
		return out, 0, &CommandError{Command: cmd, Exit: exit, Stderr: cut(text, 1000)}
	}
	return out, exit, nil
}

// notSupported matches the messages smartctl gives when the drive cannot run
// or report a self-test. A device that cannot be opened ("Invalid argument",
// "Operation not supported") is a real fault and does not match.
func notSupported(text string) bool {
	l := strings.ToLower(text)
	if strings.Contains(l, "does not support") || strings.Contains(l, "unknown test type") {
		return true
	}
	return (strings.Contains(l, "self-test") || strings.Contains(l, "selftest")) &&
		(strings.Contains(l, "not supported") || strings.Contains(l, "unsupported"))
}

func cut(s string, n int) string {
	if len(s) > n {
		return s[:n]
	}
	return s
}

// act runs a smartctl command that has no JSON output (-t, -X). With bit 2
// set (a SMART command failed) the command only counts as done when its output
// contains confirm: smartctl reports a refused test or a failed abort with the
// same bit that a harmless failed log page gets.
func (s ExecSmartctl) act(args []string, confirm string) error {
	out, errb, exit, err := s.run(args...)
	cmd := "smartctl " + strings.Join(args, " ")
	if err != nil {
		return &CommandError{Command: cmd, Exit: -1, Stderr: err.Error()}
	}
	text := string(errb)
	if text == "" {
		text = string(out)
	}
	if failed(exit) || (exit&0x4 != 0 && !strings.Contains(strings.ToLower(string(out)+"\n"+string(errb)), confirm)) {
		if notSupported(string(out) + "\n" + string(errb)) {
			return ErrNotSupported
		}
		return &CommandError{Command: cmd, Exit: exit, Stderr: cut(text, 1000)}
	}
	return nil
}

func (s ExecSmartctl) Start(dev, devType, kind string) error {
	if err := checkDevice(dev); err != nil {
		return err
	}
	return s.act(devArgs(dev, devType, "-t", kind), "has begun")
}

func (s ExecSmartctl) Abort(dev, devType string) error {
	if err := checkDevice(dev); err != nil {
		return err
	}
	return s.act(devArgs(dev, devType, "-X"), "aborted")
}

func (s ExecSmartctl) Status(dev, devType string) (Status, error) {
	if err := checkDevice(dev); err != nil {
		return Status{}, err
	}
	// -A is needed for power_on_time; without it the lifetime hours are absent.
	out, bits, err := s.call(devArgs(dev, devType, "--json", "-c", "-A", "-l", "selftest"))
	if err != nil {
		return Status{}, err
	}
	st, err := parseStatus(out)
	st.ExitBits = bits & healthBits
	return st, err
}

func (s ExecSmartctl) Report(dev, devType string) (json.RawMessage, int, error) {
	if err := checkDevice(dev); err != nil {
		return nil, 0, err
	}
	out, bits, err := s.call(devArgs(dev, devType, "--json", "-x"))
	if err != nil {
		return nil, 0, err
	}
	if !json.Valid(out) {
		return nil, 0, fmt.Errorf("smartctl report for %s is not JSON (exit status %d)", dev, bits)
	}
	return json.RawMessage(out), bits, nil
}

type codeString struct {
	Value  *int   `json:"value"`
	String string `json:"string"`
	Passed *bool  `json:"passed"`
}

type rawStatus struct {
	PowerOnTime *struct {
		Hours int64 `json:"hours"`
	} `json:"power_on_time"`
	NVMeHealth *struct {
		PowerOnHours *int64 `json:"power_on_hours"`
	} `json:"nvme_smart_health_information_log"`
	ATAData *struct {
		SelfTest *struct {
			Status         *codeString `json:"status"`
			PollingMinutes *struct {
				Short    int `json:"short"`
				Extended int `json:"extended"`
			} `json:"polling_minutes"`
		} `json:"self_test"`
	} `json:"ata_smart_data"`
	ATALog *struct {
		Standard *struct {
			Table []struct {
				Type          codeString `json:"type"`
				Status        codeString `json:"status"`
				LifetimeHours int64      `json:"lifetime_hours"`
				LBA           *int64     `json:"lba"`
			} `json:"table"`
		} `json:"standard"`
	} `json:"ata_smart_self_test_log"`
	NVMeLog *struct {
		Current *codeString `json:"current_self_test_operation"`
		Percent *int        `json:"current_self_test_completion_percent"`
		Table   []struct {
			Code         codeString `json:"self_test_code"`
			Result       codeString `json:"self_test_result"`
			PowerOnHours int64      `json:"power_on_hours"`
			LBA          *int64     `json:"lba"`
		} `json:"table"`
	} `json:"nvme_self_test_log"`
}

// parseStatus reads `smartctl --json -c -A -l selftest` output. It returns
// ErrNotSupported when the output has no self-test section.
func parseStatus(data []byte) (Status, error) {
	var r rawStatus
	if err := json.Unmarshal(data, &r); err != nil {
		return Status{}, fmt.Errorf("parse smartctl status: %w", err)
	}
	var st Status
	switch {
	case r.PowerOnTime != nil:
		st.PowerOnHours = r.PowerOnTime.Hours
	case r.NVMeHealth != nil && r.NVMeHealth.PowerOnHours != nil:
		st.PowerOnHours = *r.NVMeHealth.PowerOnHours
	}
	switch {
	case r.NVMeLog != nil:
		l := r.NVMeLog
		if l.Current != nil && l.Current.Value != nil && *l.Current.Value != 0 {
			st.InProgress = true
			if l.Percent != nil {
				st.Remaining = 100 - *l.Percent
			}
		}
		for _, e := range l.Table {
			st.LogEntries = append(st.LogEntries, LogEntry{
				Type: testKind(e.Code.String), Status: nvmeResult(e.Result),
				Hours: e.PowerOnHours, LBA: e.LBA, Detail: e.Result.String,
			})
		}
	case r.ATALog != nil && r.ATALog.Standard != nil:
		if r.ATAData != nil && r.ATAData.SelfTest != nil {
			t := r.ATAData.SelfTest
			if p := t.PollingMinutes; p != nil {
				st.Estimate = time.Duration(p.Extended) * time.Minute
				st.EstimateShort = time.Duration(p.Short) * time.Minute
			}
			if s := t.Status; s != nil && ((s.Value != nil && *s.Value>>4 == 0xF) ||
				strings.Contains(strings.ToLower(s.String), "in progress")) {
				st.InProgress = true
				if s.Value != nil {
					st.Remaining = (*s.Value & 0xF) * 10
				}
			}
		}
		for _, e := range r.ATALog.Standard.Table {
			st.LogEntries = append(st.LogEntries, LogEntry{
				Type: testKind(e.Type.String), Status: ataResult(e.Status),
				Hours: e.LifetimeHours, LBA: e.LBA, Detail: e.Status.String,
			})
		}
	default:
		return Status{}, ErrNotSupported
	}
	return st, nil
}

// testKind maps a smartctl test type to "short", "long" or the lower-cased
// text for anything else (conveyance, offline, vendor).
func testKind(s string) string {
	l := strings.ToLower(strings.TrimSpace(s))
	switch {
	case strings.Contains(l, "short"):
		return "short"
	case strings.Contains(l, "extended"), strings.Contains(l, "long"):
		return "long"
	}
	return l
}

func ataResult(c codeString) string {
	l := strings.ToLower(c.String)
	switch {
	case strings.Contains(l, "without error"):
		return "passed"
	case strings.Contains(l, "abort"), strings.Contains(l, "interrupt"):
		return "aborted"
	case strings.Contains(l, "progress"):
		return ""
	case l != "":
		return "failed"
	}
	if c.Passed != nil && *c.Passed {
		return "passed"
	}
	return "failed"
}

// nvmeResult maps the NVMe self-test result code: 0 completed, 1 to 4 and 8
// and 9 aborted, 5 to 7 failed.
func nvmeResult(c codeString) string {
	if c.Value != nil {
		switch v := *c.Value; {
		case v == 0:
			return "passed"
		case v >= 1 && v <= 4, v == 8, v == 9:
			return "aborted"
		case v >= 5 && v <= 7:
			return "failed"
		}
	}
	return ataResult(codeString{String: c.String})
}
