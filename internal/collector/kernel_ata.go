package collector

import (
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/giovi321/server-status/internal/ha"
)

// The patterns of deploy scripts common/ata-errors-summary.sh.
var (
	ataExceptionRe = regexp.MustCompile(`^(ata[0-9]+)(?:\.[0-9]+)?: exception`)
	ataResetRe     = regexp.MustCompile(`^(ata[0-9]+): hard resetting link`)
	ataDisableRe   = regexp.MustCompile(`^(ata[0-9]+)(?:\.[0-9]+)?: disable device`)
)

// ATA line kinds.
const (
	ataExc  = "exc"
	ataRst  = "rst"
	ataDead = "dead"
)

// classifyATA says whether a kernel log line is an ATA exception, link reset
// or device disable, and for which port. The port is the ataN part only, so
// "ata35.00" and "ata35" land together.
func classifyATA(msg string) (kind, port string, ok bool) {
	for _, p := range []struct {
		re   *regexp.Regexp
		kind string
	}{{ataExceptionRe, ataExc}, {ataResetRe, ataRst}, {ataDisableRe, ataDead}} {
		if m := p.re.FindStringSubmatch(msg); m != nil {
			return p.kind, m[1], true
		}
	}
	return "", "", false
}

// ataMapper finds the block device and serial behind an ATA port.
type ataMapper struct {
	sysRoot    string                       // /sys
	devRoot    string                       // /dev
	readlink   func(string) (string, error) // os.Readlink
	smartComps func() map[string]string     // kernel name -> SMART component
}

func newATAMapper(smart *Smart) ataMapper {
	m := ataMapper{sysRoot: "/sys", devRoot: "/dev", readlink: os.Readlink}
	if smart != nil {
		m.smartComps = smart.Components
	}
	return m
}

// ports lists the ATA ports the kernel exposes, in name order.
func (m ataMapper) ports() []string {
	matches, _ := filepath.Glob(filepath.Join(m.sysRoot, "class", "ata_port", "ata*"))
	out := make([]string, 0, len(matches))
	for _, p := range matches {
		out = append(out, filepath.Base(p))
	}
	sort.Strings(out)
	return out
}

// lookup returns the kernel name of the disk on a port, and its serial from
// the /dev/disk/by-id link of that disk. Either is empty when unknown.
func (m ataMapper) lookup(port string) (blk, serial string) {
	pat := filepath.Join(m.sysRoot, "class", "ata_port", port, "device", "host*", "target*", "*", "block", "*")
	matches, _ := filepath.Glob(pat)
	if len(matches) == 0 {
		return "", ""
	}
	sort.Strings(matches)
	blk = filepath.Base(matches[0])
	return blk, m.serialOf(blk)
}

func (m ataMapper) serialOf(blk string) string {
	dir := filepath.Join(m.devRoot, "disk", "by-id")
	ents, err := os.ReadDir(dir)
	if err != nil {
		return ""
	}
	var names []string
	for _, e := range ents {
		n := e.Name()
		if strings.HasPrefix(n, "ata-") && !strings.Contains(n, "-part") {
			names = append(names, n)
		}
	}
	sort.Strings(names)
	for _, n := range names {
		target, err := m.readlink(filepath.Join(dir, n))
		if err != nil || path.Base(filepath.ToSlash(target)) != blk {
			continue
		}
		if i := strings.LastIndex(n, "_"); i >= 0 && i+1 < len(n) {
			return n[i+1:]
		}
	}
	return ""
}

// ataDisk is what a port maps to.
type ataDisk struct {
	Component string
	Blk       string // kernel name, empty for a port never mapped
	Serial    string
}

// ataResolver remembers, per port, the last disk seen there in this boot, so a
// "disable device" line for a disk that has left the bus still lands on that
// disk. A later successful lookup replaces the entry.
type ataResolver struct {
	m     ataMapper
	known map[string]ataDisk
}

func newATAResolver(m ataMapper) *ataResolver {
	return &ataResolver{m: m, known: map[string]ataDisk{}}
}

func (r *ataResolver) reset() { r.known = map[string]ataDisk{} }

func (r *ataResolver) resolve(port string) ataDisk {
	blk, serial := r.m.lookup(port)
	if blk != "" {
		comp := ""
		if r.m.smartComps != nil {
			comp = r.m.smartComps()[blk]
		}
		if comp == "" && serial != "" {
			comp = "disk-" + ha.InstanceSlug(serial)
		}
		if comp == "" {
			comp = "disk-" + ha.InstanceSlug(blk)
		}
		d := ataDisk{Component: comp, Blk: blk, Serial: serial}
		r.known[port] = d
		return d
	}
	if d, ok := r.known[port]; ok {
		return d
	}
	return ataDisk{Component: "ata-" + port}
}
