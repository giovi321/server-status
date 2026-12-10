package panopticon

import (
	"os"
	"path/filepath"
	"testing"
)

func TestExecStorageHasZFS(t *testing.T) {
	if (ExecStorage{ZpoolBin: "/x"}).HasZFS() || (ExecStorage{ZfsBin: "/x"}).HasZFS() {
		t.Fatal("one binary is not ZFS")
	}
	if !(ExecStorage{ZpoolBin: "/x", ZfsBin: "/y"}).HasZFS() {
		t.Fatal("both binaries mean ZFS")
	}
}

func TestExecStorageResolve(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "sda")
	if err := os.WriteFile(target, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "by-id")
	if err := os.Symlink(target, link); err != nil {
		t.Skip("symlinks unavailable")
	}
	e := ExecStorage{}
	if got := e.Resolve(link); got != "sda" {
		t.Fatalf("Resolve = %q", got)
	}
	if got := e.Resolve(filepath.Join(dir, "missing")); got != "" {
		t.Fatalf("missing path = %q", got)
	}
}

func TestExecStorageMdstatAbsent(t *testing.T) {
	old := mdstatPath
	mdstatPath = filepath.Join(t.TempDir(), "missing")
	defer func() { mdstatPath = old }()
	b, err := (ExecStorage{}).Mdstat()
	if err != nil || b != nil {
		t.Fatalf("Mdstat on an absent file = %q, %v; want nil, nil", b, err)
	}
}
