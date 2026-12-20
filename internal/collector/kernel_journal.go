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

// journalSource reads kernel log lines of the current boot and hands each one
// to visit as it is read, so memory does not grow with the log. With a
// non-empty afterCursor it returns only the lines after that cursor. When the
// read fails or is cut off (context done) partway, the lines already passed to
// visit stand: the caller continues from the last cursor it saw.
type journalSource interface {
	Read(ctx context.Context, afterCursor string, visit func(kernelEntry)) error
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

func (j execJournal) Read(ctx context.Context, afterCursor string, visit func(kernelEntry)) error {
	args := []string{"-k", "-b", "0", "-o", "json", "--no-pager", "--output-fields=MESSAGE,_BOOT_ID"}
	if afterCursor != "" {
		args = append(args, "--after-cursor="+afterCursor)
	}
	var stderr cappedBuffer
	cmd := exec.CommandContext(ctx, j.bin, args...)
	cmd.Stderr = &stderr
	out, err := cmd.StdoutPipe()
	if err != nil {
		return fmt.Errorf("journalctl: %w", err)
	}
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("journalctl: %w", err)
	}
	streamErr := streamJournalJSON(out, visit)
	waitErr := cmd.Wait()
	if err := ctx.Err(); err != nil {
		return err
	}
	if waitErr != nil {
		if afterCursor != "" && strings.Contains(strings.ToLower(stderr.String()), "cursor") {
			return errCursorLost
		}
		return fmt.Errorf("journalctl: %w", waitErr)
	}
	return streamErr
}

// cappedBuffer keeps the first 4 KiB written to it.
type cappedBuffer struct{ b bytes.Buffer }

func (c *cappedBuffer) Write(p []byte) (int, error) {
	if room := 4096 - c.b.Len(); room > 0 {
		if len(p) > room {
			c.b.Write(p[:room])
		} else {
			c.b.Write(p)
		}
	}
	return len(p), nil
}

func (c *cappedBuffer) String() string { return c.b.String() }

// journalRecord is one line of journalctl -o json. MESSAGE is a string, or an
// array of bytes when it is not valid UTF-8.
type journalRecord struct {
	Message  json.RawMessage `json:"MESSAGE"`
	Realtime string          `json:"__REALTIME_TIMESTAMP"`
	BootID   string          `json:"_BOOT_ID"`
	Cursor   string          `json:"__CURSOR"`
}

// parseJournalJSON decodes journalctl -o json output, one object per line,
// into a slice. A line that does not decode is skipped.
func parseJournalJSON(r io.Reader) ([]kernelEntry, error) {
	var out []kernelEntry
	err := streamJournalJSON(r, func(e kernelEntry) { out = append(out, e) })
	if err != nil {
		return nil, err
	}
	return out, nil
}

// streamJournalJSON decodes journalctl -o json output line by line and calls
// visit for each entry, holding one line at a time. A line that does not
// decode is skipped, which includes a last line cut off before its newline.
func streamJournalJSON(r io.Reader, visit func(kernelEntry)) error {
	br := bufio.NewReaderSize(r, 64*1024)
	for {
		line, err := br.ReadBytes('\n')
		if err == nil && len(bytes.TrimSpace(line)) > 0 {
			if e, ok := decodeJournalLine(line); ok {
				visit(e)
			}
		} else if err == io.EOF && len(bytes.TrimSpace(line)) > 0 {
			// A last line without a newline is complete only if it decodes.
			if e, ok := decodeJournalLine(line); ok {
				visit(e)
			}
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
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
