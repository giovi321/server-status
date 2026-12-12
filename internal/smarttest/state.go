package smarttest

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// StateFile is the name of the runner state file inside the state directory.
const StateFile = "smart-tests.json"

// StateVersion is the format version written to the file. A file with a
// higher version is refused rather than misread.
const StateVersion = 1

// RunState is the file content: the runner state (queue, per-disk state,
// start hours, last scheduled start, last error) and the results not yet
// published.
type RunState struct {
	Version int `json:"version"`
	State
	Unpublished []Result `json:"unpublished,omitempty"`
}

// errCorrupt marks a file that exists but cannot be used.
var errCorrupt = errors.New("state file unusable")

// SaveState writes the state file atomically: a temporary file in the same
// directory, flushed, then renamed over the old one. The directory is created
// when missing.
func SaveState(dir string, s RunState) error {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	s.Version = StateVersion
	data, err := json.Marshal(s)
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, StateFile+".tmp*")
	if err != nil {
		return err
	}
	name := tmp.Name()
	fail := func(err error) error {
		tmp.Close()
		os.Remove(name)
		return err
	}
	if err := tmp.Chmod(0o600); err != nil {
		return fail(err)
	}
	if _, err := tmp.Write(data); err != nil {
		return fail(err)
	}
	if err := tmp.Sync(); err != nil {
		return fail(err)
	}
	if err := tmp.Close(); err != nil {
		os.Remove(name)
		return err
	}
	if err := os.Rename(name, filepath.Join(dir, StateFile)); err != nil {
		os.Remove(name)
		return err
	}
	if d, err := os.Open(dir); err == nil { // make the rename durable; best effort
		d.Sync()
		d.Close()
	}
	return nil
}

// LoadState reads the state file. It returns false and no error when there is
// no file. A file that cannot be parsed, or that has a newer version, is an
// error.
func LoadState(dir string) (RunState, bool, error) {
	data, err := os.ReadFile(filepath.Join(dir, StateFile))
	if errors.Is(err, os.ErrNotExist) {
		return RunState{}, false, nil
	}
	if err != nil {
		return RunState{}, false, err
	}
	var s RunState
	if err := json.Unmarshal(data, &s); err != nil {
		return RunState{}, false, fmt.Errorf("%w: %v", errCorrupt, err)
	}
	if s.Version > StateVersion {
		return RunState{}, false, fmt.Errorf("%w: version %d is newer than %d", errCorrupt, s.Version, StateVersion)
	}
	return s, true, nil
}

// FileStore keeps the runner state in a file in Dir. Without a file the
// runner starts empty and treats any test it finds running as foreign. It is
// safe for concurrent use.
type FileStore struct {
	Dir string
	// Now gives the time for the name of a file set aside; time.Now when nil.
	Now func() time.Time
	// rename moves a file aside; os.Rename when nil. Tests replace it.
	rename func(oldpath, newpath string) error

	mu          sync.Mutex
	unpublished []Result
	// blocked is set when the file exists but could neither be read nor set
	// aside. Save then refuses to write, so the file is never replaced
	// unread. A successful Load clears it.
	blocked bool
}

// Unpublished returns a copy of the results not yet published. They are
// loaded with the state and written with every save.
func (f *FileStore) Unpublished() []Result {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]Result(nil), f.unpublished...)
}

// SetUnpublished replaces the results not yet published. The next Save writes
// them.
func (f *FileStore) SetUnpublished(rs []Result) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.unpublished = append([]Result(nil), rs...)
}

// Load returns the saved state, empty when there is no file. A file that
// exists but cannot be used (damaged, from a newer version, or unreadable for
// any other reason) is moved aside to <file>.corrupt-<time> and reported as an
// error; the runner then starts fresh and the copy keeps what it held. When it
// cannot be moved aside either, Save refuses to write until a Load succeeds.
func (f *FileStore) Load() (State, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	s, ok, err := LoadState(f.Dir)
	if err != nil {
		if aerr := f.setAside(); aerr != nil {
			f.blocked = true
			err = fmt.Errorf("%w (and could not set it aside: %v; the file is left as it is)", err, aerr)
		}
		return State{}, err
	}
	f.blocked = false
	if !ok {
		return State{}, nil
	}
	f.unpublished = s.Unpublished
	return s.State, nil
}

// setAside renames the state file to a name no earlier copy has.
func (f *FileStore) setAside() error {
	now := time.Now
	if f.Now != nil {
		now = f.Now
	}
	rename := os.Rename
	if f.rename != nil {
		rename = f.rename
	}
	path := filepath.Join(f.Dir, StateFile)
	base := path + ".corrupt-" + now().UTC().Format("20060102T150405Z")
	name := base
	for n := 2; ; n++ {
		if _, err := os.Lstat(name); errors.Is(err, os.ErrNotExist) {
			break
		}
		if n > 1000 {
			return fmt.Errorf("no free name for %s", base)
		}
		name = fmt.Sprintf("%s-%d", base, n)
	}
	return rename(path, name)
}

// Save writes the state and the unpublished results. It refuses while an
// unread state file could not be set aside.
func (f *FileStore) Save(s State) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.blocked {
		return errors.New("state file could not be read or set aside; not overwriting it")
	}
	return SaveState(f.Dir, RunState{State: s, Unpublished: f.unpublished})
}
