package collector

import (
	"reflect"
	"testing"
)

const failedFixture = `  nginx.service       loaded failed failed A high performance web server
  backup.service      loaded failed failed Nightly backup
`

func TestParseFailedUnits(t *testing.T) {
	got := parseFailedUnits(failedFixture)
	want := []string{"nginx.service", "backup.service"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v want %v", got, want)
	}
	if len(parseFailedUnits("")) != 0 {
		t.Fatal("empty should yield no units")
	}
}

var failedSet = []string{"backup-job@x.service", "nginx.service"}

func countOf(t *testing.T, s Systemd, units []string) int {
	t.Helper()
	return s.metrics(units)[0].Value.(int)
}

func TestSystemdExcludeDefaultEmptyCountsAll(t *testing.T) {
	if got := countOf(t, Systemd{}, failedSet); got != 2 {
		t.Fatalf("count %d want 2", got)
	}
}

func TestSystemdExcludePatternSkipsMatches(t *testing.T) {
	s := Systemd{Exclude: []string{"backup-job@*.service"}}
	m := s.metrics(failedSet)
	if m[0].Value.(int) != 1 {
		t.Fatalf("count %v want 1", m[0].Value)
	}
	if got := m[1].Value.(string); got != "backup-job@x.service (excluded), nginx.service" {
		t.Fatalf("list %q", got)
	}
}

func TestSystemdExcludeNonMatchingStillCounts(t *testing.T) {
	s := Systemd{Exclude: []string{"backup-job@*.service"}}
	if got := countOf(t, s, []string{"nginx.service", "backup.service"}); got != 2 {
		t.Fatalf("count %d want 2", got)
	}
}
