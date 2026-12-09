package collector

import "strings"

// Self-test status values published as disk_self_test_status.
const (
	SelfTestPassed     = "passed"
	SelfTestFailed     = "failed"
	SelfTestAborted    = "aborted"
	SelfTestInProgress = "in progress"
	SelfTestNone       = "none"
)

// SelfTestInfo is the latest SMART self-test result of one drive.
// Type is empty when it is not known (an ATA test in progress).
// Hours is the drive's power-on hours when the test finished.
type SelfTestInfo struct {
	Status string
	Type   string
	Hours  *int64
}

// smartCodeString is smartctl's {"value": n, "string": "...", "passed": bool}
// shape. Value and Passed are pointers so absent is distinct from zero.
type smartCodeString struct {
	Value  *int   `json:"value"`
	String string `json:"string"`
	Passed *bool  `json:"passed"`
}

// parseSelfTest returns the latest self-test result, or nil when the JSON has
// no self-test log (the drive does not support one or smartctl did not read it).
func parseSelfTest(r *smartRaw) *SelfTestInfo {
	switch {
	case r.NVMeSelfTestLog != nil:
		return parseNVMeSelfTest(r)
	case r.ATASelfTestLog != nil && r.ATASelfTestLog.Standard != nil:
		return parseATASelfTest(r)
	}
	return nil
}

func parseATASelfTest(r *smartRaw) *SelfTestInfo {
	// The log holds only finished tests. A running test shows in the
	// self-test execution status (ata_smart_data.self_test.status), whose high nibble 0xF means in progress.
	if r.ATAData != nil && r.ATAData.SelfTest != nil && r.ATAData.SelfTest.Status != nil {
		st := r.ATAData.SelfTest.Status
		if (st.Value != nil && *st.Value>>4 == 0xF) || strings.Contains(strings.ToLower(st.String), "in progress") {
			return &SelfTestInfo{Status: SelfTestInProgress}
		}
	}
	table := r.ATASelfTestLog.Standard.Table
	if len(table) == 0 {
		return &SelfTestInfo{Status: SelfTestNone}
	}
	e := table[0] // smartctl lists the newest entry first
	status := classifyATAStatus(e.Status)
	if status == "" {
		return nil
	}
	return &SelfTestInfo{Status: status, Type: classifyTestType(e.Type.String), Hours: e.LifetimeHours}
}

func classifyATAStatus(s smartCodeString) string {
	str := strings.ToLower(s.String)
	switch {
	case strings.Contains(str, "in progress"):
		return SelfTestInProgress
	case strings.Contains(str, "without error"):
		return SelfTestPassed
	case strings.Contains(str, "abort"), strings.Contains(str, "interrupt"):
		return SelfTestAborted
	case strings.Contains(str, "fail"), strings.Contains(str, "error"),
		strings.Contains(str, "damage"), strings.Contains(str, "fatal"):
		return SelfTestFailed
	}
	if str == "" && s.Value != nil {
		switch n := *s.Value >> 4; {
		case n == 0:
			return SelfTestPassed
		case n == 1 || n == 2:
			return SelfTestAborted
		case n >= 3 && n <= 8:
			return SelfTestFailed
		case n == 0xF:
			return SelfTestInProgress
		}
	}
	if s.Passed != nil {
		if *s.Passed {
			return SelfTestPassed
		}
		return SelfTestFailed
	}
	return ""
}

func parseNVMeSelfTest(r *smartRaw) *SelfTestInfo {
	log := r.NVMeSelfTestLog
	if c := log.Current; c != nil && c.Value != nil && *c.Value != 0 {
		return &SelfTestInfo{Status: SelfTestInProgress, Type: nvmeTestType(c)}
	}
	if len(log.Table) == 0 {
		return &SelfTestInfo{Status: SelfTestNone}
	}
	e := log.Table[0] // newest first
	status := classifyNVMeResult(e.Result)
	if status == "" {
		return nil
	}
	return &SelfTestInfo{Status: status, Type: nvmeTestType(&e.Code), Hours: e.PowerOnHours}
}

// classifyNVMeResult maps the NVMe self-test result code (0x0 completed,
// 0x1 to 0x4 and 0x8 and 0x9 aborted, 0x5 to 0x7 failed).
func classifyNVMeResult(s smartCodeString) string {
	if s.Value != nil {
		switch v := *s.Value; {
		case v == 0:
			return SelfTestPassed
		case v >= 1 && v <= 4, v == 8, v == 9:
			return SelfTestAborted
		case v >= 5 && v <= 7:
			return SelfTestFailed
		}
	}
	return classifyATAStatus(smartCodeString{String: s.String})
}

func nvmeTestType(c *smartCodeString) string {
	if t := classifyTestType(c.String); t != "none" && t != "vendor" {
		return t
	}
	if c.Value != nil {
		switch *c.Value {
		case 1:
			return "short"
		case 2:
			return "extended"
		case 0xe:
			return "vendor"
		}
	}
	return classifyTestType(c.String)
}

// classifyTestType maps a smartctl test type string to short, extended,
// conveyance, offline, vendor or none (empty input). Selective tests are
// offline scans of an LBA range, so they map to offline.
func classifyTestType(s string) string {
	l := strings.ToLower(strings.TrimSpace(s))
	switch {
	case l == "":
		return "none"
	case strings.Contains(l, "short"):
		return "short"
	case strings.Contains(l, "extended"), strings.Contains(l, "long"):
		return "extended"
	case strings.Contains(l, "conveyance"):
		return "conveyance"
	case strings.Contains(l, "offline"), strings.Contains(l, "selective"):
		return "offline"
	}
	return "vendor"
}
