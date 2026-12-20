package collector

import (
	"os"
	"strings"
	"testing"
	"time"
)

func loadKernelFixture(t *testing.T, name string) []kernelEntry {
	t.Helper()
	f, err := os.Open("testdata/kernel/" + name)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	got, err := parseJournalJSON(f)
	if err != nil {
		t.Fatal(err)
	}
	return got
}

func TestParseJournalJSONFields(t *testing.T) {
	got := loadKernelFixture(t, "boot-sde.json")
	if len(got) != 27 {
		t.Fatalf("entries: %d", len(got))
	}
	first := got[0]
	if !strings.HasPrefix(first.Message, "Linux version") {
		t.Fatalf("first message %q", first.Message)
	}
	if first.BootID != "a1b2c3d4e5f60718293a4b5c6d7e8f90" {
		t.Fatalf("boot id %q", first.BootID)
	}
	if !strings.HasPrefix(first.Cursor, "s=abc;i=1;") {
		t.Fatalf("cursor %q", first.Cursor)
	}
	// 123 microseconds past the second.
	if first.At.Nanosecond() != 123000 || first.At.Unix() != 1766217610 {
		t.Fatalf("at %v", first.At)
	}
	if d := got[len(got)-1].At.Sub(first.At); d < 2*time.Hour {
		t.Fatalf("fixture spans %v, want hours", d)
	}
}

func TestParseJournalJSONByteArrayMessage(t *testing.T) {
	got := loadKernelFixture(t, "boot-sde.json")
	if !strings.HasPrefix(got[3].Message, "ata5: SATA link up 6.0 Gbps") {
		t.Fatalf("byte array message decoded as %q", got[3].Message)
	}
}

func TestParseJournalJSONSkipsBadLine(t *testing.T) {
	in := `{"__CURSOR":"c1","__REALTIME_TIMESTAMP":"1000000","_BOOT_ID":"b","MESSAGE":"one"}
{not json
{"__CURSOR":"c2","__REALTIME_TIMESTAMP":"notanumber","_BOOT_ID":"b","MESSAGE":"bad time"}
{"__CURSOR":"c3","__REALTIME_TIMESTAMP":"3000000","_BOOT_ID":"b","MESSAGE":"three"}
`
	got, err := parseJournalJSON(strings.NewReader(in))
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].Message != "one" || got[1].Message != "three" {
		t.Fatalf("got %+v", got)
	}
}

func TestStreamJournalJSONIgnoresTruncatedLastLine(t *testing.T) {
	in := `{"__CURSOR":"c1","__REALTIME_TIMESTAMP":"1000000","_BOOT_ID":"b","MESSAGE":"one"}
{"__CURSOR":"c2","__REALTIME_TIMESTAMP":"2000000","_BOOT_ID":"b","MESS`
	var got []kernelEntry
	if err := streamJournalJSON(strings.NewReader(in), func(e kernelEntry) { got = append(got, e) }); err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Cursor != "c1" {
		t.Fatalf("got %+v", got)
	}
}
