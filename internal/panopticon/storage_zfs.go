package panopticon

import (
	"math"
	"strconv"
	"strings"
)

// ZPool is one pool reported by `zpool status -P`.
type ZPool struct {
	Name, State string
	Vdevs       []ZVdev // top-level, in printed order
}

// ZVdev is one node of a pool's config tree.
type ZVdev struct {
	Name               string // "mirror-0", "raidz1-0", "logs", or a device path for a plain-disk vdev
	Kind               string // "mirror", "raidz1", "raidz2", "raidz3", "draid", "disk", "special", "logs", "cache", "spares", "dedup"
	State              string
	Read, Write, Cksum int64
	Path               string // set when the vdev is a single device
	Children           []ZVdev
}

// ZDataset is one filesystem or volume reported by `zfs list`.
type ZDataset struct {
	Name, Type, Mountpoint string // Type is "filesystem" or "volume"
	VolSize                int64
}

type zvNode struct {
	indent int
	v      ZVdev
	kids   []*zvNode
}

func (n *zvNode) build() ZVdev {
	v := n.v
	for _, k := range n.kids {
		v.Children = append(v.Children, k.build())
	}
	if len(v.Children) > 0 {
		// An interior node is never a single device.
		v.Path = ""
		if v.Kind == "disk" {
			v.Kind = "vdev"
		}
	}
	return v
}

// parseZpoolCount reads an error count: a plain integer, "-", or a decimal
// with a K, M, G or T suffix (powers of 1000, rounded).
func parseZpoolCount(s string) (int64, bool) {
	if s == "-" {
		return 0, true
	}
	mult := 1.0
	if s != "" {
		switch s[len(s)-1] {
		case 'K':
			mult = 1e3
		case 'M':
			mult = 1e6
		case 'G':
			mult = 1e9
		case 'T':
			mult = 1e12
		}
		if mult != 1 {
			s = s[:len(s)-1]
		}
	}
	f, err := strconv.ParseFloat(s, 64)
	if err != nil || f < 0 || math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, false
	}
	return int64(math.Round(f * mult)), true
}

func zvdevKind(name string) string {
	switch name {
	case "special", "logs", "cache", "spares", "dedup":
		return name
	}
	for _, p := range []string{"mirror", "raidz1", "raidz2", "raidz3", "spare", "replacing", "indirect"} {
		if strings.HasPrefix(name, p+"-") {
			return p
		}
	}
	if strings.HasPrefix(name, "draid") {
		return "draid"
	}
	return "disk"
}

// ParseZpoolStatus parses the text of `zpool status -P`. The config block is
// read by indentation relative to the pool line.
func ParseZpoolStatus(out []byte) []ZPool {
	var pools []ZPool
	var cur *ZPool
	var root *zvNode
	var stack []*zvNode
	inConfig := false
	sawHeader := false

	finish := func() {
		if cur == nil {
			return
		}
		if root != nil {
			for _, k := range root.kids {
				cur.Vdevs = append(cur.Vdevs, k.build())
			}
			if cur.State == "" {
				cur.State = root.v.State
			}
		}
		pools = append(pools, *cur)
		cur, root, stack = nil, nil, nil
		inConfig, sawHeader = false, false
	}

	for _, raw := range strings.Split(string(out), "\n") {
		line := strings.TrimRight(raw, " \r")
		trim := strings.TrimSpace(line)
		if strings.HasPrefix(trim, "pool:") && !strings.HasPrefix(line, "\t") {
			finish()
			cur = &ZPool{Name: strings.TrimSpace(strings.TrimPrefix(trim, "pool:"))}
			continue
		}
		if cur == nil {
			continue
		}
		if !inConfig {
			switch {
			case strings.HasPrefix(line, " state:"):
				cur.State = strings.TrimSpace(strings.TrimPrefix(line, " state:"))
			case trim == "config:":
				inConfig = true
			}
			continue
		}
		if trim == "" {
			continue
		}
		if !strings.HasPrefix(line, "\t") {
			inConfig = false // errors: or anything after the block
			continue
		}
		body := line[1:]
		indent := len(body) - len(strings.TrimLeft(body, " "))
		f := strings.Fields(body)
		if !sawHeader {
			sawHeader = true
			if f[0] == "NAME" {
				continue
			}
		}
		n := &zvNode{indent: indent, v: ZVdev{Name: f[0], Kind: zvdevKind(f[0])}}
		if len(f) > 1 {
			n.v.State = f[1]
		}
		rest := f[min(2, len(f)):]
		if len(rest) >= 3 {
			r, ok1 := parseZpoolCount(rest[0])
			w, ok2 := parseZpoolCount(rest[1])
			c, ok3 := parseZpoolCount(rest[2])
			if ok1 && ok2 && ok3 {
				n.v.Read, n.v.Write, n.v.Cksum = r, w, c
			}
		}
		if i := strings.Index(body, " was "); i >= 0 {
			if w := strings.Fields(body[i+5:]); len(w) > 0 {
				n.v.Path = w[0]
			}
		} else if n.v.Kind == "disk" {
			n.v.Path = f[0]
		}
		if root == nil {
			root = n // the pool line
			stack = []*zvNode{n}
			continue
		}
		for len(stack) > 1 && stack[len(stack)-1].indent >= indent {
			stack = stack[:len(stack)-1]
		}
		parent := stack[len(stack)-1]
		if parent.v.Kind == "spares" && len(n.kids) == 0 {
			// Everything under spares is one device, even a dRAID spare.
			n.v.Kind, n.v.Path = "disk", f[0]
		}
		parent.kids = append(parent.kids, n)
		stack = append(stack, n)
	}
	finish()
	return pools
}

// ParseZfsList parses `zfs list -H -p -t filesystem,volume -o name,type,mountpoint,volsize`.
func ParseZfsList(out []byte) []ZDataset {
	var res []ZDataset
	for _, line := range strings.Split(string(out), "\n") {
		f := strings.Split(strings.TrimRight(line, "\r"), "\t")
		if len(f) < 4 || f[0] == "" {
			continue
		}
		d := ZDataset{Name: f[0], Type: f[1]}
		if f[2] != "-" {
			d.Mountpoint = f[2]
		}
		if f[3] != "-" {
			// An unparsable volsize becomes 0 on purpose.
			d.VolSize, _ = strconv.ParseInt(f[3], 10, 64)
		}
		res = append(res, d)
	}
	return res
}

// ParseZpoolSizes parses `zpool list -H -p -o name,size` into bytes per pool.
func ParseZpoolSizes(out []byte) map[string]int64 {
	res := map[string]int64{}
	for _, line := range strings.Split(string(out), "\n") {
		f := strings.Split(strings.TrimRight(line, "\r"), "\t")
		if len(f) < 2 || f[0] == "" {
			continue
		}
		if n, err := strconv.ParseInt(f[1], 10, 64); err == nil {
			res[f[0]] = n
		}
	}
	return res
}
