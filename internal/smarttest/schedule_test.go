package smarttest

import (
	"testing"
	"time"

	_ "time/tzdata"

	"github.com/giovi321/server-status/internal/config"
)

func zurich(t *testing.T) *time.Location {
	t.Helper()
	loc, err := time.LoadLocation("Europe/Zurich")
	if err != nil {
		t.Fatal(err)
	}
	return loc
}

func at(loc *time.Location, y int, m time.Month, d, h, min int) time.Time {
	return time.Date(y, m, d, h, min, 0, 0, loc)
}

func monthly(day, window string) config.SmartSchedule {
	return config.SmartSchedule{Every: "monthly", Day: day, Window: window}
}

func weekly(day, window string) config.SmartSchedule {
	return config.SmartSchedule{Every: "weekly", Day: day, Window: window}
}

func TestNextRunMonthlyFromAfterTheDay(t *testing.T) {
	loc := zurich(t)
	got := NextRun(monthly("15", "01:00-05:00"), at(loc, 2026, time.March, 16, 9, 0), loc)
	want := at(loc, 2026, time.April, 15, 1, 0)
	if !got.Equal(want) {
		t.Fatalf("got %v want %v", got, want)
	}
}

func TestNextRunMonthlyBeforeAndInsideWindow(t *testing.T) {
	loc := zurich(t)
	s := monthly("15", "01:00-05:00")
	if got, want := NextRun(s, at(loc, 2026, time.March, 15, 0, 30), loc), at(loc, 2026, time.March, 15, 1, 0); !got.Equal(want) {
		t.Fatalf("before window: got %v want %v", got, want)
	}
	// Inside the window the start has passed: the next run is next month.
	if got, want := NextRun(s, at(loc, 2026, time.March, 15, 2, 0), loc), at(loc, 2026, time.April, 15, 1, 0); !got.Equal(want) {
		t.Fatalf("inside window: got %v want %v", got, want)
	}
}

func TestNextRunMonthlyYearRollover(t *testing.T) {
	loc := zurich(t)
	got := NextRun(monthly("1", "01:00-05:00"), at(loc, 2026, time.December, 2, 0, 0), loc)
	if want := at(loc, 2027, time.January, 1, 1, 0); !got.Equal(want) {
		t.Fatalf("got %v want %v", got, want)
	}
}

func TestNextRunWeeklySunday(t *testing.T) {
	loc := zurich(t)
	// 2026-03-21 is a Saturday; next Sunday is the 22nd.
	got := NextRun(weekly("sun", "01:00-05:00"), at(loc, 2026, time.March, 21, 12, 0), loc)
	if want := at(loc, 2026, time.March, 22, 1, 0); !got.Equal(want) {
		t.Fatalf("got %v want %v", got, want)
	}
}

func TestNextRunWeeklyAcrossDST(t *testing.T) {
	loc := zurich(t)
	s := weekly("sun", "01:00-05:00")
	// Spring forward 2026-03-29, autumn 2026-10-25: the wall time stays 01:00.
	for _, c := range []struct {
		after time.Time
		want  time.Time
	}{
		{at(loc, 2026, time.March, 23, 0, 0), at(loc, 2026, time.March, 29, 1, 0)},
		{at(loc, 2026, time.March, 29, 12, 0), at(loc, 2026, time.April, 5, 1, 0)},
		{at(loc, 2026, time.October, 19, 0, 0), at(loc, 2026, time.October, 25, 1, 0)},
		{at(loc, 2026, time.October, 25, 12, 0), at(loc, 2026, time.November, 1, 1, 0)},
	} {
		got := NextRun(s, c.after, loc)
		if !got.Equal(c.want) || got.Hour() != 1 || got.Minute() != 0 {
			t.Fatalf("after %v: got %v want %v", c.after, got, c.want)
		}
	}
}

// Edge case: a start time inside the spring-forward gap runs at the same
// instant the skipped wall time would have had, which is one hour later on
// the clock (02:30 becomes 03:30).
func TestNextRunStartInSpringForwardGap(t *testing.T) {
	loc := zurich(t)
	got := NextRun(weekly("sun", "02:30-05:00"), at(loc, 2026, time.March, 23, 0, 0), loc)
	want := time.Date(2026, time.March, 29, 1, 30, 0, 0, time.UTC) // 03:30 CEST
	if !got.Equal(want) {
		t.Fatalf("got %v want %v", got, want)
	}
}

// Edge case: a start time in the repeated autumn hour uses the first
// occurrence (still summer time).
func TestNextRunStartInRepeatedHour(t *testing.T) {
	loc := zurich(t)
	got := NextRun(weekly("sun", "02:30-05:00"), at(loc, 2026, time.October, 19, 0, 0), loc)
	want := time.Date(2026, time.October, 25, 0, 30, 0, 0, time.UTC) // 02:30 CEST
	if !got.Equal(want) {
		t.Fatalf("got %v want %v", got, want)
	}
}

// Edge case: a day past the end of the month (the config allows 1 to 28,
// so only reachable by a caller that skips validation) runs on the last day.
func TestNextRunMonthlyDayBeyondMonthLength(t *testing.T) {
	loc := zurich(t)
	got := NextRun(monthly("31", "01:00-05:00"), at(loc, 2026, time.April, 1, 0, 0), loc)
	if want := at(loc, 2026, time.April, 30, 1, 0); !got.Equal(want) {
		t.Fatalf("got %v want %v", got, want)
	}
}

func TestNextRunUsesGivenZone(t *testing.T) {
	loc := zurich(t)
	after := time.Date(2026, time.March, 16, 0, 0, 0, 0, time.UTC)
	got := NextRun(monthly("15", "01:00-05:00"), after, loc)
	if want := at(loc, 2026, time.April, 15, 1, 0); got.Location() != loc || !got.Equal(want) {
		t.Fatalf("got %v want %v", got, want)
	}
}

func TestNextRunWindowCrossingMidnightReturnsStart(t *testing.T) {
	loc := zurich(t)
	got := NextRun(weekly("sat", "22:00-02:00"), at(loc, 2026, time.March, 21, 23, 0), loc)
	if want := at(loc, 2026, time.March, 28, 22, 0); !got.Equal(want) {
		t.Fatalf("got %v want %v", got, want)
	}
}

func TestInWindowSameDay(t *testing.T) {
	loc := zurich(t)
	s := monthly("15", "01:00-05:00")
	for _, c := range []struct {
		t    time.Time
		want bool
	}{
		{at(loc, 2026, time.March, 15, 0, 59), false},
		{at(loc, 2026, time.March, 15, 1, 0), true},
		{at(loc, 2026, time.March, 15, 4, 59), true},
		{at(loc, 2026, time.March, 15, 5, 0), false},
		{at(loc, 2026, time.March, 16, 2, 0), false},
		{at(loc, 2026, time.March, 14, 2, 0), false},
	} {
		if got := InWindow(s, c.t); got != c.want {
			t.Errorf("%v: got %v want %v", c.t, got, c.want)
		}
	}
}

func TestInWindowCrossingMidnight(t *testing.T) {
	loc := zurich(t)
	s := weekly("sat", "22:00-02:00") // 2026-03-21 is a Saturday
	for _, c := range []struct {
		t    time.Time
		want bool
	}{
		{at(loc, 2026, time.March, 21, 21, 59), false},
		{at(loc, 2026, time.March, 21, 22, 0), true},
		{at(loc, 2026, time.March, 21, 23, 59), true},
		{at(loc, 2026, time.March, 22, 0, 0), true}, // Sunday, window started Saturday
		{at(loc, 2026, time.March, 22, 1, 59), true},
		{at(loc, 2026, time.March, 22, 2, 0), false},
		{at(loc, 2026, time.March, 22, 22, 30), false}, // Sunday evening: not the day
		{at(loc, 2026, time.March, 21, 1, 0), false},   // Saturday early: belongs to Friday's window
	} {
		if got := InWindow(s, c.t); got != c.want {
			t.Errorf("%v: got %v want %v", c.t, got, c.want)
		}
	}
}

func TestInWindowCrossingMidnightMonthEnd(t *testing.T) {
	loc := zurich(t)
	s := monthly("28", "22:00-02:00")
	if !InWindow(s, at(loc, 2026, time.March, 29, 1, 0)) {
		t.Fatal("01:00 on the 29th belongs to the window that started on the 28th")
	}
	if InWindow(s, at(loc, 2026, time.March, 28, 1, 0)) {
		t.Fatal("01:00 on the 28th belongs to the window that started on the 27th")
	}
}

func TestInWindowUsesTimeZoneOfArgument(t *testing.T) {
	loc := zurich(t)
	s := weekly("sun", "01:00-05:00")
	// 00:30 UTC on 2026-03-22 is 01:30 in Zurich (CET).
	if !InWindow(s, time.Date(2026, time.March, 22, 0, 30, 0, 0, time.UTC).In(loc)) {
		t.Fatal("expected inside the window")
	}
	if InWindow(s, time.Date(2026, time.March, 22, 0, 30, 0, 0, time.UTC)) {
		t.Fatal("00:30 UTC is outside a window read in UTC")
	}
}

func TestInWindowDSTDayKeepsWallTime(t *testing.T) {
	loc := zurich(t)
	s := weekly("sun", "01:00-05:00")
	// Spring forward 2026-03-29: 03:00 CEST is inside, 05:00 is not.
	if !InWindow(s, at(loc, 2026, time.March, 29, 3, 30)) {
		t.Fatal("03:30 should be inside")
	}
	if InWindow(s, at(loc, 2026, time.March, 29, 5, 0)) {
		t.Fatal("05:00 should be outside")
	}
}
