package collector

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/giovi321/server-status/internal/config"
)

func loadSmartFixture(t *testing.T, name string) SmartInfo {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "smartctl", name))
	if err != nil {
		t.Fatal(err)
	}
	si, err := parseSmartctl(data)
	if err != nil {
		t.Fatal(err)
	}
	return si
}

func TestSelfTestParsingAndMetrics(t *testing.T) {
	i := func(v int64) *int64 { return &v }
	cases := []struct {
		fixture string
		want    *SelfTestInfo // nil: no self-test metrics at all
		hours   *int64
		age     *int64
	}{
		{"ata_extended_passed.json", &SelfTestInfo{Status: "passed", Type: "extended"}, i(21900), i(87)},
		{"ata_read_failure.json", &SelfTestInfo{Status: "failed", Type: "short"}, i(40050), i(50)},
		{"ata_aborted.json", &SelfTestInfo{Status: "aborted", Type: "conveyance"}, i(890), i(10)},
		{"ata_empty_log.json", &SelfTestInfo{Status: "none"}, nil, nil},
		{"ata_in_progress.json", &SelfTestInfo{Status: "in progress"}, nil, nil},
		{"ata_no_log.json", nil, nil, nil},
		{"nvme_short_completed.json", &SelfTestInfo{Status: "passed", Type: "short"}, i(5100), i(23)},
		{"nvme_in_progress.json", &SelfTestInfo{Status: "in progress", Type: "extended"}, nil, nil},
		{"nvme_empty_log.json", &SelfTestInfo{Status: "none"}, nil, nil},
		{"nvme_aborted.json", &SelfTestInfo{Status: "aborted", Type: "extended"}, i(290), i(10)},
	}
	for _, c := range cases {
		t.Run(c.fixture, func(t *testing.T) {
			si := loadSmartFixture(t, c.fixture)
			if c.want == nil {
				if si.SelfTest != nil {
					t.Fatalf("want no self-test, got %+v", si.SelfTest)
				}
			} else {
				if si.SelfTest == nil || si.SelfTest.Status != c.want.Status || si.SelfTest.Type != c.want.Type {
					t.Fatalf("self-test: got %+v want %+v", si.SelfTest, c.want)
				}
				if (c.hours == nil) != (si.SelfTest.Hours == nil) || (c.hours != nil && *c.hours != *si.SelfTest.Hours) {
					t.Fatalf("hours: got %v want %v", si.SelfTest.Hours, c.hours)
				}
			}

			byKey := map[string]any{}
			for _, m := range smartMetrics(config.Config{}, "sda", si) {
				byKey[m.Key] = m.Value
			}
			if c.want == nil {
				for k := range byKey {
					if len(k) > 14 && k[:14] == "disk_self_test" {
						t.Fatalf("unexpected %s", k)
					}
				}
				return
			}
			if byKey["disk_self_test_status"] != c.want.Status {
				t.Fatalf("status metric: %v", byKey["disk_self_test_status"])
			}
			wantType := c.want.Type
			if wantType == "" && c.want.Status == "none" {
				wantType = "none"
			}
			if wantType == "" {
				if _, ok := byKey["disk_self_test_type"]; ok {
					t.Fatalf("type must be absent, got %v", byKey["disk_self_test_type"])
				}
			} else if byKey["disk_self_test_type"] != wantType {
				t.Fatalf("type metric: %v want %v", byKey["disk_self_test_type"], wantType)
			}
			for key, want := range map[string]*int64{"disk_self_test_power_on_hours": c.hours, "disk_self_test_age_hours": c.age} {
				got, ok := byKey[key]
				if want == nil {
					if ok {
						t.Fatalf("%s must be absent, got %v", key, got)
					}
					continue
				}
				if !ok || got != *want {
					t.Fatalf("%s: got %v want %d", key, got, *want)
				}
			}
		})
	}
}

func TestClassifyATAStatusStrings(t *testing.T) {
	v := func(n int) *int { return &n }
	cases := []struct {
		in   smartCodeString
		want string
	}{
		{smartCodeString{String: "Completed without error"}, SelfTestPassed},
		{smartCodeString{String: "Aborted by host"}, SelfTestAborted},
		{smartCodeString{String: "Interrupted (host reset)"}, SelfTestAborted},
		{smartCodeString{String: "Fatal or unknown error"}, SelfTestFailed},
		{smartCodeString{String: "Completed: unknown failure"}, SelfTestFailed},
		{smartCodeString{String: "Completed: electrical failure"}, SelfTestFailed},
		{smartCodeString{String: "Completed: servo/seek failure"}, SelfTestFailed},
		{smartCodeString{String: "Completed: read failure"}, SelfTestFailed},
		{smartCodeString{String: "Completed: handling damage??"}, SelfTestFailed},
		{smartCodeString{String: "Self-test routine in progress"}, SelfTestInProgress},
		{smartCodeString{Value: v(0)}, SelfTestPassed},
		{smartCodeString{Value: v(0x10)}, SelfTestAborted},
		{smartCodeString{Value: v(0x20)}, SelfTestAborted},
		{smartCodeString{Value: v(0x70)}, SelfTestFailed},
		{smartCodeString{Value: v(0xF9)}, SelfTestInProgress},
		{smartCodeString{}, ""},
	}
	for _, c := range cases {
		if got := classifyATAStatus(c.in); got != c.want {
			t.Errorf("%+v: got %q want %q", c.in, got, c.want)
		}
	}
}

func TestClassifyTestType(t *testing.T) {
	cases := map[string]string{
		"Short offline": "short", "Extended offline": "extended", "Conveyance offline": "conveyance",
		"Selective offline": "offline", "Offline": "offline", "Short captive": "short",
		"Vendor defined": "vendor", "": "none",
	}
	for in, want := range cases {
		if got := classifyTestType(in); got != want {
			t.Errorf("%q: got %q want %q", in, got, want)
		}
	}
}

func TestSelfTestMetricShape(t *testing.T) {
	si := loadSmartFixture(t, "ata_extended_passed.json")
	want := map[string][2]string{
		"disk_self_test_status":         {"text", "primary"},
		"disk_self_test_type":           {"text", "diagnostic"},
		"disk_self_test_power_on_hours": {"sensor", "diagnostic"},
		"disk_self_test_age_hours":      {"sensor", "primary"},
	}
	seen := 0
	for _, m := range smartMetrics(config.Config{}, "sda", si) {
		w, ok := want[m.Key]
		if !ok {
			continue
		}
		seen++
		if string(m.Kind) != w[0] || m.Category != w[1] {
			t.Errorf("%s: kind %s category %s", m.Key, m.Kind, m.Category)
		}
		if m.Component != "disk-test0000001" {
			t.Errorf("%s: component %s", m.Key, m.Component)
		}
	}
	if seen != 4 {
		t.Fatalf("saw %d of 4 metrics", seen)
	}
}
