package collector

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

// kernelEntry is one kernel log line with the journal fields the kernel
// collector needs.
type kernelEntry struct {
	Message string
	At      time.Time
	BootID  string
	Cursor  string
}

// errCursorLost is returned when journalctl cannot continue after the stored
// cursor, for instance after the journal was rotated or vacuumed.
var errCursorLost = errors.New("journal cursor lost")

// journalSource reads kernel log lines of the current boot. With a non-empty
// afterCursor it returns only the lines after that cursor. A failed read
// returns an error and no entries, so the caller keeps what it had.
type journalSource interface {
	Read(ctx context.Context, afterCursor string) ([]kernelEntry, error)
}

func journalctlPath() string {
	for _, p := range []string{"/usr/bin/journalctl", "/bin/journalctl"} {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

// execJournal runs journalctl.
type execJournal struct{ bin string }

func (j execJournal) Read(ctx context.Context, afterCursor string) ([]kernelEntry, error) {
	args := []string{"-k", "-b", "0", "-o", "json", "--no-pager", "--output-fields=MESSAGE,_BOOT_ID"}
	if afterCursor != "" {
		args = append(args, "--after-cursor="+afterCursor)
	}
	var stdout, stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, j.bin, args...)
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		if afterCursor != "" && strings.Contains(strings.ToLower(stderr.String()), "cursor") {
			return nil, errCursorLost
		}
		return nil, fmt.Errorf("journalctl: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return parseJournalJSON(&stdout)
}

// journalRecord is one line of journalctl -o json. MESSAGE is a string, or an
// array of bytes when it is not valid UTF-8.
type journalRecord struct {
	Message  json.RawMessage `json:"MESSAGE"`
	Realtime string          `json:"__REALTIME_TIMESTAMP"`
	BootID   string          `json:"_BOOT_ID"`
	Cursor   string          `json:"__CURSOR"`
}

// parseJournalJSON decodes journalctl -o json output, one object per line. A
// line that does not decode is skipped.
func parseJournalJSON(r io.Reader) ([]kernelEntry, error) {
	var out []kernelEntry
	br := bufio.NewReaderSize(r, 64*1024)
	for {
		line, err := br.ReadBytes('\n')
		if len(bytes.TrimSpace(line)) > 0 {
			if e, ok := decodeJournalLine(line); ok {
				out = append(out, e)
			}
		}
		if err == io.EOF {
			return out, nil
		}
		if err != nil {
			return nil, err
		}
	}
}

func decodeJournalLine(line []byte) (kernelEntry, bool) {
	var rec journalRecord
	if json.Unmarshal(line, &rec) != nil || rec.Cursor == "" {
		return kernelEntry{}, false
	}
	us, err := strconv.ParseInt(rec.Realtime, 10, 64)
	if err != nil {
		return kernelEntry{}, false
	}
	var msg string
	if json.Unmarshal(rec.Message, &msg) != nil {
		var raw []byte
		if json.Unmarshal(rec.Message, &raw) != nil {
			var nums []int
			if json.Unmarshal(rec.Message, &nums) != nil {
				return kernelEntry{}, false
			}
			raw = make([]byte, len(nums))
			for i, n := range nums {
				raw[i] = byte(n)
			}
		}
		msg = string(raw)
	}
	return kernelEntry{Message: msg, At: time.UnixMicro(us), BootID: rec.BootID, Cursor: rec.Cursor}, true
}
