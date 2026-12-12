package smarttest

import (
	"fmt"
	"time"
)

// watch reads every disk under test, and every disk that waits behind a test
// started by hand, once per poll interval. A disk that is not in the current
// topology is never read or aborted by its stored kernel name, which may now
// belong to another drive.
func (r *Runner) watch(now time.Time, run *Run, fresh []Disk) []Event {
	var evs []Event
	for i := range run.Disks {
		d := &run.Disks[i]
		if d.State != StateTesting && !(d.State == StateWaiting && d.Foreign) {
			continue
		}
		cur := find(fresh, d)
		if cur == nil {
			if d.State == StateTesting {
				d.Reason = ReasonNotPresent
				if !now.Before(d.Deadline) {
					evs = append(evs, r.conclude(now, run, d, ResultTimeout,
						"disk not present; the test could not be read before the time limit", nil, 0, false)...)
				}
			}
			continue
		}
		if d.State == StateTesting {
			d.Reason = ""
		}
		if !d.LastPoll.IsZero() && now.Sub(d.LastPoll) < r.cfg.PollInterval {
			continue
		}
		d.LastPoll = now
		refresh(d, cur)
		st, err := r.ctl.Status(d.Device, r.devType(d.Device))
		if err != nil {
			evs = append(evs, r.statusError(now, run, d, err)...)
			continue
		}
		r.recovered("status", d.Component)
		d.HealthBits |= st.ExitBits
		if d.State == StateWaiting { // foreign test: only clear the flag
			if !st.InProgress {
				d.Foreign = false
			}
			continue
		}
		evs = append(evs, r.watchTest(now, run, d, st)...)
	}
	return evs
}

// statusError handles a failed status read on a disk that is running or
// waiting behind a test. The drive may still be testing, so the disk stays as
// it is and keeps its groups: freeing them could start the mirror partner next
// to it. Only the deadline of a disk under test ends it.
func (r *Runner) statusError(now time.Time, run *Run, d *RunDisk, err error) []Event {
	evs := []Event{r.fail(now, "status", d.Component, err)}
	if d.State != StateTesting || now.Before(d.Deadline) {
		return evs
	}
	detail := "status unreadable until the time limit: " + err.Error()
	if aerr := r.ctl.Abort(d.Device, r.devType(d.Device)); aerr != nil {
		evs = append(evs, r.fail(now, "abort", d.Component, aerr))
		detail += "; abort failed: " + aerr.Error()
	}
	return append(evs, r.conclude(now, run, d, ResultError, detail, nil, 0, false)...)
}

func (r *Runner) watchTest(now time.Time, run *Run, d *RunDisk, st Status) []Event {
	if st.InProgress {
		d.Progress = max(0, min(100, 100-st.Remaining))
		if now.Before(d.Deadline) {
			return nil
		}
		var evs []Event
		detail := fmt.Sprintf("still running after %s", d.Deadline.Sub(d.Started).Round(time.Minute))
		if err := r.ctl.Abort(d.Device, r.devType(d.Device)); err != nil {
			evs = append(evs, r.fail(now, "abort", d.Component, err))
			run.HadError = true
			detail += "; abort failed: " + err.Error()
		}
		return append(evs, r.complete(now, run, d, ResultTimeout, detail, nil, st.PowerOnHours)...)
	}
	e := finishedEntry(st, run.Type, d.StartEntry)
	if e == nil {
		return r.interrupted(now, run, d, "the drive no longer reports the test and logged no result", st.PowerOnHours)
	}
	switch e.Status {
	case "passed":
		return r.complete(now, run, d, ResultPassed, e.Detail, nil, st.PowerOnHours)
	case "failed":
		return r.complete(now, run, d, ResultFailed, e.Detail, e.LBA, st.PowerOnHours)
	}
	return r.interrupted(now, run, d, e.Detail, st.PowerOnHours)
}

// finishedEntry is the first log entry of the right type that is newer than
// the entry seen at start. Entries are newest first (smartctl lists the ATA
// and NVMe logs that way), and the walk ends at the start entry, so the 16-bit
// ATA lifetime hours of a drive past 65535 hours are never compared with its
// power-on hours. With no start entry the log was empty and every entry is new.
// When the newest entry is the start entry, nothing was logged since and the
// test left no result, even if the old entry has the same type and hours.
func finishedEntry(st Status, kind string, start *LogEntry) *LogEntry {
	for i := range st.LogEntries {
		e := &st.LogEntries[i]
		if start != nil && sameEntry(e, start) {
			return nil
		}
		if e.Type == kind && e.Status != "" {
			return e
		}
	}
	return nil
}

func sameEntry(a, b *LogEntry) bool {
	if a == nil || b == nil {
		return a == b
	}
	if a.Type != b.Type || a.Status != b.Status || a.Hours != b.Hours || a.Detail != b.Detail {
		return false
	}
	if (a.LBA == nil) != (b.LBA == nil) {
		return false
	}
	return a.LBA == nil || *a.LBA == *b.LBA
}

// interrupted retries a test once after an hour, then gives up as aborted.
func (r *Runner) interrupted(now time.Time, run *Run, d *RunDisk, detail string, hours int64) []Event {
	if d.Retries >= 1 {
		return r.complete(now, run, d, ResultAborted, detail, nil, hours)
	}
	d.Retries++
	d.State, d.Foreign = StateWaiting, false
	d.RetryAt = now.Add(retryAfter)
	d.Reason = ReasonRetry
	return []Event{{Kind: "test_deferred", At: now, Run: run.ID, Component: d.Component, Device: d.Device,
		Reason: ReasonRetry, Detail: detail}}
}

// expire gives every waiting disk a result once the run limit has passed.
func (r *Runner) expire(now time.Time, run *Run) []Event {
	if now.Sub(run.Started) < r.cfg.RunLimit {
		return nil
	}
	var evs []Event
	for i := range run.Disks {
		d := &run.Disks[i]
		if d.State != StateWaiting {
			continue
		}
		detail := skipDetail(d.Reason)
		if d.Retries > 0 {
			detail = "interrupted; the retry did not start (" + detail + ")"
		}
		evs = append(evs, r.complete(now, run, d, ResultSkipped, detail, nil, 0)...)
	}
	return evs
}
