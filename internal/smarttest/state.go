package smarttest

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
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
// runner starts empty and treats any test it finds running as foreign.
type FileStore struct {
	Dir string
	// Unpublished holds results not yet published; it is loaded with the
	// state and written with every save.
	Unpublished []Result
}

// Load returns the saved state, empty when there is no file. A file that
// cannot be used is moved aside to <file>.corrupt and reported as an error;
// the runner then starts fresh.
func (f *FileStore) Load() (State, error) {
	s, ok, err := LoadState(f.Dir)
	if err != nil {
		if errors.Is(err, errCorrupt) {
			path := filepath.Join(f.Dir, StateFile)
			if rerr := os.Rename(path, path+".corrupt"); rerr != nil {
				err = fmt.Errorf("%w (and could not set it aside: %v)", err, rerr)
			}
		}
		return State{}, err
	}
	if !ok {
		return State{}, nil
	}
	f.Unpublished = s.Unpublished
	return s.State, nil
}

// Save writes the state and the unpublished results.
func (f *FileStore) Save(s State) error {
	return SaveState(f.Dir, RunState{State: s, Unpublished: f.Unpublished})
}
