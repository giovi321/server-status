package smarttest

import (
	"strconv"
	"strings"
	"time"

	"github.com/giovi321/server-status/internal/config"
)

var weekdays = map[string]time.Weekday{
	"sun": time.Sunday, "mon": time.Monday, "tue": time.Tuesday, "wed": time.Wednesday,
	"thu": time.Thursday, "fri": time.Friday, "sat": time.Saturday,
}

// parsedSchedule is a SmartSchedule reduced to numbers.
type parsedSchedule struct {
	weekly         bool
	weekday        time.Weekday
	monthDay       int
	startH, startM int
	endH, endM     int
}

// crossesMidnight reports whether the window ends on the day after it starts.
func (p parsedSchedule) crossesMidnight() bool {
	return p.endH*60+p.endM <= p.startH*60+p.startM
}

// matches reports whether a window starts on the given calendar day.
func (p parsedSchedule) matches(y int, m time.Month, d int, loc *time.Location) bool {
	if p.weekly {
		return time.Date(y, m, d, 12, 0, 0, 0, loc).Weekday() == p.weekday
	}
	// The config allows 1 to 28; a larger day runs on the last day of a short month.
	last := time.Date(y, m+1, 0, 12, 0, 0, 0, loc).Day()
	want := p.monthDay
	if want > last {
		want = last
	}
	return d == want
}

func parseSchedule(cfg config.SmartSchedule) (parsedSchedule, bool) {
	var p parsedSchedule
	switch cfg.Every {
	case "weekly":
		wd, ok := weekdays[cfg.Day]
		if !ok {
			return p, false
		}
		p.weekly, p.weekday = true, wd
	case "monthly":
		n, err := strconv.Atoi(cfg.Day)
		if err != nil || n < 1 || n > 31 {
			return p, false
		}
		p.monthDay = n
	default:
		return p, false
	}
	start, end, ok := strings.Cut(cfg.Window, "-")
	if !ok {
		return p, false
	}
	var ok1, ok2 bool
	p.startH, p.startM, ok1 = parseClock(start)
	p.endH, p.endM, ok2 = parseClock(end)
	return p, ok1 && ok2
}

func parseClock(s string) (h, m int, ok bool) {
	hs, ms, found := strings.Cut(s, ":")
	if !found {
		return 0, 0, false
	}
	h, err1 := strconv.Atoi(hs)
	m, err2 := strconv.Atoi(ms)
	return h, m, err1 == nil && err2 == nil && h >= 0 && h < 24 && m >= 0 && m < 60
}

// wallTime returns the instant of the given local wall time. A time that does
// not exist (spring forward) lands the same distance after the gap, so 02:30
// becomes 03:30. A time that occurs twice (autumn) uses the first occurrence.
func wallTime(y int, mo time.Month, d, h, m int, loc *time.Location) time.Time {
	t := time.Date(y, mo, d, h, m, 0, 0, loc)
	if earlier := t.Add(-time.Hour); earlier.Hour() == h && earlier.Minute() == m && earlier.Day() == t.Day() {
		return earlier
	}
	return t
}

// window returns the start and end of the window that starts on the given day.
func (p parsedSchedule) window(day time.Time) (time.Time, time.Time) {
	loc := day.Location()
	y, mo, d := day.Date()
	start := wallTime(y, mo, d, p.startH, p.startM, loc)
	ey, emo, ed := y, mo, d
	if p.crossesMidnight() {
		ey, emo, ed = day.AddDate(0, 0, 1).Date()
	}
	return start, wallTime(ey, emo, ed, p.endH, p.endM, loc)
}

// NextRun returns the start of the window on the next matching day, strictly
// after the given time, in loc. It returns the zero time for a schedule that
// does not parse (the config load rejects those).
func NextRun(cfg config.SmartSchedule, after time.Time, loc *time.Location) time.Time {
	p, ok := parseSchedule(cfg)
	if !ok {
		return time.Time{}
	}
	local := after.In(loc)
	y, mo, d := local.Date()
	day := time.Date(y, mo, d, 12, 0, 0, 0, loc).AddDate(0, 0, -1)
	// A monthly schedule recurs within 31 days; leave room for the start day itself.
	for i := 0; i < 40; i++ {
		cy, cm, cd := day.Date()
		if p.matches(cy, cm, cd, loc) {
			if start, _ := p.window(day); start.After(after) {
				return start
			}
		}
		day = day.AddDate(0, 0, 1)
	}
	return time.Time{}
}

// InWindow reports whether t lies in a run window, read in t's own zone. A
// window that crosses midnight belongs to the day it starts on.
func InWindow(cfg config.SmartSchedule, t time.Time) bool {
	p, ok := parseSchedule(cfg)
	if !ok {
		return false
	}
	y, mo, d := t.Date()
	today := time.Date(y, mo, d, 12, 0, 0, 0, t.Location())
	for _, day := range []time.Time{today.AddDate(0, 0, -1), today} {
		cy, cm, cd := day.Date()
		if !p.matches(cy, cm, cd, t.Location()) {
			continue
		}
		if start, end := p.window(day); !t.Before(start) && t.Before(end) {
			return true
		}
	}
	return false
}
