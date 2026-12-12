package smarttest

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/giovi321/server-status/internal/panopticon"
)

// MaxResultBytes caps a result payload.
const MaxResultBytes = 64 << 10

// resultSections are the top-level sections of `smartctl --json -x` that go
// into a result payload. ata_smart_data is cut to its self_test part and
// smartctl to its exit_status.
var resultSections = []string{
	"device", "model_name", "serial_number", "firmware_version", "user_capacity", "rotation_rate",
	"smart_status", "temperature", "power_on_time", "power_cycle_count", "ata_smart_attributes",
	"ata_smart_data", "ata_smart_self_test_log", "ata_smart_error_log",
	"nvme_smart_health_information_log", "nvme_self_test_log", "nvme_error_information_log", "smartctl",
}

// errorLogs are the sections the cap cuts first; their tables keep the 8
// newest entries even below the cap.
var errorLogs = []string{"ata_smart_error_log", "nvme_error_information_log"}

// selfTestLogs are cut to their 10 newest entries when the payload is still
// over the cap.
var selfTestLogs = []string{"ata_smart_self_test_log", "nvme_self_test_log"}

const (
	errorLogKeep    = 8
	selfTestLogKeep = 10
)

// ArrayMember is one member of an array in a result payload.
type ArrayMember struct {
	Device string `json:"device"`
	Serial string `json:"serial"`
	Role   string `json:"role"`
}

// ArrayState is one redundancy group of a disk at the time of its result.
type ArrayState struct {
	Name       string        `json:"name"`
	Level      string        `json:"level"`
	State      string        `json:"state"`
	SyncAction string        `json:"sync_action,omitempty"`
	Members    []ArrayMember `json:"members"`
}

type resultDoc struct {
	V             int      `json:"v"`
	Run           string   `json:"run"`
	Component     string   `json:"component"`
	Device        string   `json:"device"`
	Serial        string   `json:"serial"`
	Model         string   `json:"model"`
	Groups        []string `json:"groups"`
	Type          string   `json:"type"`
	Started       string   `json:"started"`
	Ended         string   `json:"ended"`
	Result        string   `json:"result"`
	Detail        string   `json:"detail"`
	LBAFirstError *int64   `json:"lba_first_error"`
	PowerOnHours  int64    `json:"power_on_hours"`
	Retries       int      `json:"retries"`
	// SmartctlExitBits is smartctl's exit status of the report, bits 2 to 7
	// only; omitted when 0. Bit 3 (8, disk failing) and bit 4 (16, prefail
	// attributes) are health signals for the reader.
	SmartctlExitBits int                        `json:"smartctl_exit_bits,omitempty"`
	Smartctl         map[string]json.RawMessage `json:"smartctl"`
	Arrays           []ArrayState               `json:"arrays"`
	// ReportLost is set when the smartctl report of the result was lost (the
	// agent restarted and the stored payload was gone); smartctl is then
	// empty and arrays are rebuilt from the live topology.
	ReportLost bool   `json:"report_lost,omitempty"`
	At         string `json:"at"`
}

func stamp(t time.Time) string {
	if t.IsZero() {
		return ""
	}
	return t.UTC().Format(time.RFC3339)
}

// ResultPayload renders the retained result of one disk. report is the full
// `smartctl --json -x` output read right after the test (nil when there is
// none). The payload is capped at MaxResultBytes: the error logs are cut
// first, then the self-test log to its 10 newest entries. A report that is
// still too large after both is reduced to the identity sections. The
// payload's at is the end of the test here; the Publisher stamps the publish
// time when it sends the result.
func ResultPayload(r Result, report json.RawMessage, arrays []ArrayState) ([]byte, error) {
	return resultPayload(r, report, arrays, false)
}

// resultPayloadLost renders a result whose smartctl report is gone: the
// report is empty and report_lost is true, so a reader can tell it from a
// drive that reported nothing.
func resultPayloadLost(r Result, arrays []ArrayState) ([]byte, error) {
	return resultPayload(r, nil, arrays, true)
}

func resultPayload(r Result, report json.RawMessage, arrays []ArrayState, lost bool) ([]byte, error) {
	sections, err := reportSections(report)
	if err != nil {
		return nil, err
	}
	doc := resultDoc{V: panopticon.V, Run: r.Run, Component: r.Component, Device: r.Device, Serial: r.Serial,
		Model: r.Model, Groups: append([]string{}, r.Groups...), Type: r.Type, Started: stamp(r.Started),
		Ended: stamp(r.Ended), Result: r.Result, Detail: r.Detail, LBAFirstError: r.LBAFirstError,
		PowerOnHours: r.PowerOnHours, Retries: r.Retries, SmartctlExitBits: r.ExitBits, Smartctl: map[string]json.RawMessage{},
		Arrays: arrays, ReportLost: lost, At: stamp(r.Ended)}
	if doc.Arrays == nil {
		doc.Arrays = []ArrayState{}
	}
	render := func() ([]byte, error) {
		doc.Smartctl = map[string]json.RawMessage{}
		for k, v := range sections {
			b, err := json.Marshal(v)
			if err != nil {
				return nil, err
			}
			doc.Smartctl[k] = b
		}
		return json.Marshal(doc)
	}
	body, err := render()
	if err != nil || len(body) <= MaxResultBytes {
		return body, err
	}
	for _, k := range errorLogs { // 1. the error logs lose their entries, keeping their counts
		if v, ok := sections[k]; ok {
			sections[k] = dropTables(v)
		}
	}
	if body, err = render(); err != nil || len(body) <= MaxResultBytes {
		return body, err
	}
	for _, k := range selfTestLogs { // 2. the self-test log keeps its 10 newest entries
		if v, ok := sections[k]; ok {
			sections[k] = trimTables(v, selfTestLogKeep)
		}
	}
	if body, err = render(); err != nil || len(body) <= MaxResultBytes {
		return body, err
	}
	keep := map[string]bool{"device": true, "model_name": true, "serial_number": true, "firmware_version": true,
		"smart_status": true, "power_on_time": true, "smartctl": true}
	for k := range sections { // 3. last resort: identity and status only
		if !keep[k] {
			delete(sections, k)
		}
	}
	body, err = render()
	if err == nil && len(body) > MaxResultBytes {
		return nil, fmt.Errorf("result payload for %s is %d bytes after cutting, cap is %d", r.Component, len(body), MaxResultBytes)
	}
	return body, err
}

// reportSections parses a smartctl report and keeps the published sections.
func reportSections(report json.RawMessage) (map[string]any, error) {
	out := map[string]any{}
	if len(bytes.TrimSpace(report)) == 0 {
		return out, nil
	}
	dec := json.NewDecoder(bytes.NewReader(report))
	dec.UseNumber()
	var all map[string]any
	if err := dec.Decode(&all); err != nil {
		return nil, fmt.Errorf("smartctl report: %w", err)
	}
	for _, k := range resultSections {
		v, ok := all[k]
		if !ok {
			continue
		}
		switch k {
		case "ata_smart_data":
			m, _ := v.(map[string]any)
			st, ok := m["self_test"]
			if !ok {
				continue
			}
			v = map[string]any{"self_test": st}
		case "smartctl":
			m, _ := v.(map[string]any)
			st, ok := m["exit_status"]
			if !ok {
				continue
			}
			v = map[string]any{"exit_status": st}
		}
		out[k] = v
	}
	for _, k := range errorLogs {
		if v, ok := out[k]; ok {
			out[k] = trimTables(v, errorLogKeep)
		}
	}
	return out, nil
}

// trimTables keeps the first n entries of every "table" list below v. smartctl
// lists the newest entry first.
func trimTables(v any, n int) any {
	switch x := v.(type) {
	case map[string]any:
		for k, e := range x {
			if l, ok := e.([]any); ok && k == "table" {
				if len(l) > n {
					x[k] = l[:n]
				}
				continue
			}
			x[k] = trimTables(e, n)
		}
	}
	return v
}

// dropTables removes every "table" list below v.
func dropTables(v any) any {
	if x, ok := v.(map[string]any); ok {
		for k, e := range x {
			if _, isList := e.([]any); isList && k == "table" {
				delete(x, k)
				continue
			}
			x[k] = dropTables(e)
		}
	}
	return v
}

// ArraysFor describes the redundancy groups of a disk, from the storage
// topology. groups are the ids in Result.Groups; ids the topology does not
// hold are left out. syncAction returns the sync action of an md array (nil
// reads /sys/block/<name>/md/sync_action).
func ArraysFor(p panopticon.StoragePayload, groups []string, syncAction func(name string) string) []ArrayState {
	out := []ArrayState{}
	if syncAction == nil {
		syncAction = sysSyncAction
	}
	byID := make(map[string]panopticon.StorageDevice, len(p.Devices))
	for _, d := range p.Devices {
		byID[d.ID] = d
	}
	// disk walks up from a device to the disk below it.
	var disk func(id string, seen map[string]bool) (panopticon.StorageDevice, bool)
	disk = func(id string, seen map[string]bool) (panopticon.StorageDevice, bool) {
		d, ok := byID[id]
		if !ok || seen[id] {
			return panopticon.StorageDevice{}, false
		}
		seen[id] = true
		if d.Type == "disk" {
			return d, true
		}
		for _, par := range d.Parents {
			if dd, ok := disk(par, seen); ok {
				return dd, true
			}
		}
		return panopticon.StorageDevice{}, false
	}
	member := func(id, role string) ArrayMember {
		m := ArrayMember{Device: id, Role: role}
		if d, ok := disk(id, map[string]bool{}); ok {
			m.Device, m.Serial = d.ID, d.Serial
		}
		return m
	}
	for _, g := range groups {
		d, ok := byID[g]
		if !ok {
			continue
		}
		a := ArrayState{Name: g, Members: []ArrayMember{}}
		switch {
		case d.MD != nil:
			a.Level, a.State, a.SyncAction = d.MD.Level, d.MD.State, syncAction(g)
			for _, m := range d.MD.Members {
				a.Members = append(a.Members, member(m.ID, m.Role))
			}
		case d.Type == "vdev":
			a.Level = d.Vdev
			if d.ZFS != nil {
				a.State = d.ZFS.State
			}
			for _, z := range p.ZFSDevices {
				if z.Vdev == g && z.ID != "" {
					a.Members = append(a.Members, member(z.ID, strings.ToLower(z.State)))
				}
			}
		default:
			continue
		}
		out = append(out, a)
	}
	return out
}

// sysSyncAction reads the sync action of an md array.
func sysSyncAction(name string) string {
	if !ValidDeviceName(name) {
		return ""
	}
	b, err := os.ReadFile(filepath.Join("/sys/block", name, "md", "sync_action"))
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

// ---- events and state ----

type eventDoc struct {
	V         int            `json:"v"`
	Event     string         `json:"event"`
	At        string         `json:"at"`
	Run       string         `json:"run,omitempty"`
	Component string         `json:"component,omitempty"`
	Device    string         `json:"device,omitempty"`
	Type      string         `json:"type,omitempty"`
	Estimate  *int           `json:"estimate,omitempty"` // seconds
	Reason    string         `json:"reason,omitempty"`
	Detail    string         `json:"detail,omitempty"`
	Result    string         `json:"result,omitempty"`
	Disks     []string       `json:"disks,omitempty"`
	Counts    map[string]int `json:"counts,omitempty"`
	Stage     string         `json:"stage,omitempty"`
	Command   string         `json:"command,omitempty"`
	Exit      *int           `json:"exit,omitempty"`
	Stderr    string         `json:"stderr,omitempty"`
}

func eventPayload(e Event) ([]byte, error) {
	d := eventDoc{V: panopticon.V, Event: e.Kind, At: stamp(e.At), Run: e.Run, Component: e.Component,
		Device: e.Device, Type: e.Type, Reason: e.Reason, Detail: e.Detail, Result: e.Outcome, Disks: e.Disks,
		Counts: e.Counts, Stage: e.Stage, Command: e.Command, Stderr: e.Stderr}
	if e.Estimate > 0 {
		s := int(e.Estimate / time.Second)
		d.Estimate = &s
	}
	if e.Command != "" {
		x := e.Exit
		d.Exit = &x
	}
	return json.Marshal(d)
}

type stateDisk struct {
	Component string `json:"component"`
	State     string `json:"state"`
	Progress  *int   `json:"progress,omitempty"`
	Reason    string `json:"reason,omitempty"`
	Result    string `json:"result,omitempty"`
}

type stateRun struct {
	ID    string      `json:"id"`
	State string      `json:"state"`
	Disks []stateDisk `json:"disks"`
}

type stateDoc struct {
	V         int       `json:"v"`
	Enabled   bool      `json:"enabled"`
	NextRun   *string   `json:"next_run"`
	Run       *stateRun `json:"run"`
	LastError *string   `json:"last_error"`
	At        string    `json:"at"`
}
