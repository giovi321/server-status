package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/giovi321/server-status/internal/collector"
	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/sink"
	"github.com/giovi321/server-status/internal/smarttest"
)

const smartTestsUsage = "usage: server-status smart-tests plan | status | run [--disk sda]... [--short] | abort"

// runSmartTestsCLI is the smart-tests subcommand. plan and status read only;
// run and abort send a command to the running agent.
func runSmartTestsCLI(cfg config.Config, node string, args []string) error {
	if len(args) == 0 {
		return errors.New(smartTestsUsage)
	}
	switch args[0] {
	case "plan":
		if len(args) > 1 {
			return errors.New("plan takes no arguments")
		}
		sm := collector.NewSmart(cfg)
		if !sm.Available() {
			return errors.New("smartctl not found")
		}
		// One collect, so a disk's component matches what the agent publishes.
		ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
		_, _ = sm.Collect(ctx)
		cancel()
		if len(sm.Components()) == 0 {
			fmt.Fprintln(os.Stderr, "smart-tests: smartctl returned no disks (usually not run as root)")
		}
		return writeSmartPlan(os.Stdout, cfg.SmartTests, smarttest.Plan(smartSource{sm}, cfg.SmartTests, time.Now(), time.Local), time.Local)
	case "status":
		if len(args) > 1 {
			return errors.New("status takes no arguments")
		}
		return writeSmartStatus(os.Stdout, cfg.StateDir)
	case "run":
		payload, err := smartRunPayload(args[1:])
		if err != nil {
			return err
		}
		return sendSmartCommand(cfg, node, smarttest.CommandRun, payload)
	case "abort":
		if len(args) > 1 {
			return errors.New("abort takes no arguments")
		}
		return sendSmartCommand(cfg, node, smarttest.CommandAbort, nil)
	}
	return fmt.Errorf("unknown smart-tests command %q\n%s", args[0], smartTestsUsage)
}

// diskList collects repeated --disk flags.
type diskList []string

func (d *diskList) String() string     { return strings.Join(*d, ",") }
func (d *diskList) Set(v string) error { *d = append(*d, v); return nil }

// smartRunPayload builds the payload of smart-test-run from the arguments of
// the run subcommand. Every disk name is checked before anything is sent.
func smartRunPayload(args []string) ([]byte, error) {
	fs := flag.NewFlagSet("smart-tests run", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	var disks diskList
	fs.Var(&disks, "disk", "kernel name of a disk to test (repeatable)")
	short := fs.Bool("short", false, "run a short test instead of the configured type")
	if err := fs.Parse(args); err != nil {
		return nil, fmt.Errorf("%v\n%s", err, smartTestsUsage)
	}
	if fs.NArg() > 0 {
		return nil, fmt.Errorf("unexpected argument %q\n%s", fs.Arg(0), smartTestsUsage)
	}
	req := smarttest.RunRequest{Disks: disks}
	if *short {
		req.Type = "short"
	}
	if err := req.Validate(); err != nil {
		return nil, err
	}
	return json.Marshal(req)
}

// smartCommandTopic is the topic the agent listens on for a command.
func smartCommandTopic(base, node, name string) string {
	return base + "/" + node + "/cmd/" + name
}

// sendSmartCommand publishes a command to every MQTT sink over a connection
// of its own, as the maintenance subcommand does. It does not wait for the
// agent's answer, which goes to <command topic>/result.
func sendSmartCommand(cfg config.Config, node, name string, payload []byte) error {
	if !cfg.SmartTests.Enabled {
		return errors.New("smart_tests is not enabled in the config, so the agent has no such command")
	}
	sent := 0
	for _, sc := range cfg.Sinks {
		if sc.Type != "mqtt" {
			continue
		}
		topic := smartCommandTopic(sc.BaseTopic, node, name)
		if err := sink.PublishOnce(sc, "server-status-"+node+"-cli", topic, payload, false); err != nil {
			return fmt.Errorf("%s:%d: %w", sc.Host, sc.Port, err)
		}
		fmt.Printf("sent %s to %s:%d; the answer is on %s/result\n", name, sc.Host, sc.Port, topic)
		sent++
	}
	if sent == 0 {
		return errors.New("no mqtt sink configured")
	}
	return nil
}

// writeSmartStatus prints the state file as indented JSON. A missing file is
// not an error; one that cannot be read or parsed is, and is left as it is.
func writeSmartStatus(w io.Writer, dir string) error {
	path := filepath.Join(dir, smarttest.StateFile)
	st, ok, err := smarttest.LoadState(dir)
	if err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if !ok {
		fmt.Fprintf(w, "no state file at %s: no run has been recorded\n", path)
		return nil
	}
	out, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	fmt.Fprintln(w, string(out))
	return nil
}

// writeSmartPlan prints what a run would do.
func writeSmartPlan(w io.Writer, cfg config.SmartTestsConfig, rep smarttest.PlanReport, loc *time.Location) error {
	if !rep.Enabled {
		fmt.Fprintln(w, "smart_tests is not enabled: nothing runs on schedule")
	}
	fmt.Fprintf(w, "type: %s\n", rep.Type)
	fmt.Fprintf(w, "schedule: %s, day %s, window %s\n", cfg.Schedule.Every, cfg.Schedule.Day, cfg.Schedule.Window)
	if rep.NextRun.IsZero() {
		fmt.Fprintln(w, "next run: none")
	} else {
		fmt.Fprintf(w, "next run: %s\n", rep.NextRun.In(loc).Format("2006-01-02 15:04 MST"))
	}
	if rep.Problem != "" {
		fmt.Fprintf(w, "a run would not start: %s\n", rep.Problem)
		return nil
	}
	fmt.Fprintln(w, "\ndisks, in the order a run tries them (a disk waits while a group member is under test):")
	for _, d := range rep.Disks {
		groups := "none"
		if len(d.Groups) > 0 {
			groups = strings.Join(d.Groups, ", ")
		}
		fmt.Fprintf(w, "  %d. %s  %s  %s  serial %s  groups: %s\n", d.Order, d.Device, d.Component, d.Model, d.Serial, groups)
	}
	if len(rep.Disks) == 0 {
		fmt.Fprintln(w, "  none")
	}
	if len(rep.Skipped) > 0 {
		fmt.Fprintln(w, "\nskipped:")
		for _, s := range rep.Skipped {
			fmt.Fprintf(w, "  %s  serial %s  %s\n", s.Device, s.Serial, s.Reason)
		}
	}
	if len(rep.Unmatched) > 0 {
		fmt.Fprintf(w, "\narrays in the config that were not found: %s\n", strings.Join(rep.Unmatched, ", "))
	}
	return nil
}
