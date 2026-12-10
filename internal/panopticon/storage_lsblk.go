package panopticon

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

// BlockDevice is one block device reported by lsblk, once per kernel name.
type BlockDevice struct {
	Name, KName, MajMin, Type, FSType, UUID, Label, PartLabel, Serial, WWN, Model, Tran string
	Size                                                                                int64
	Rota                                                                                *bool
	RO                                                                                  bool
	// Parents are the kernel names this device is built from, in first-seen
	// order and without duplicates.
	Parents []string
}

// lsblkScalar holds a JSON string, number, boolean or null. Older util-linux
// prints every value as a string, newer releases print numbers and booleans.
type lsblkScalar struct {
	set bool
	s   string
}

func (v *lsblkScalar) UnmarshalJSON(b []byte) error {
	b = bytes.TrimSpace(b)
	if len(b) == 0 || string(b) == "null" {
		return nil
	}
	v.set = true
	if b[0] == '"' {
		return json.Unmarshal(b, &v.s)
	}
	switch string(b) {
	case "true", "false":
		v.s = string(b)
		return nil
	}
	var n json.Number
	if err := json.Unmarshal(b, &n); err != nil {
		return fmt.Errorf("lsblk: unsupported value %s", b)
	}
	v.s = n.String()
	return nil
}

func (v lsblkScalar) str() string { return strings.TrimSpace(v.s) }

func (v lsblkScalar) int64() int64 {
	n, err := strconv.ParseInt(v.str(), 10, 64)
	if err != nil {
		return 0
	}
	return n
}

func (v lsblkScalar) boolean() (bool, bool) {
	if !v.set {
		return false, false
	}
	switch strings.ToLower(v.str()) {
	case "1", "true":
		return true, true
	case "0", "false":
		return false, true
	}
	return false, false
}

type lsblkEntry struct {
	Name      lsblkScalar  `json:"name"`
	KName     lsblkScalar  `json:"kname"`
	PKName    lsblkScalar  `json:"pkname"`
	MajMin    lsblkScalar  `json:"maj:min"`
	Type      lsblkScalar  `json:"type"`
	Size      lsblkScalar  `json:"size"`
	FSType    lsblkScalar  `json:"fstype"`
	UUID      lsblkScalar  `json:"uuid"`
	Label     lsblkScalar  `json:"label"`
	PartLabel lsblkScalar  `json:"partlabel"`
	Serial    lsblkScalar  `json:"serial"`
	WWN       lsblkScalar  `json:"wwn"`
	Model     lsblkScalar  `json:"model"`
	Rota      lsblkScalar  `json:"rota"`
	Tran      lsblkScalar  `json:"tran"`
	RO        lsblkScalar  `json:"ro"`
	Children  []lsblkEntry `json:"children"`
}

// ParseLsblk parses `lsblk -J` output into one BlockDevice per kernel name, in
// first-seen order. A device that lsblk repeats under each of its parents is
// merged and lists every parent.
func ParseLsblk(out []byte) ([]BlockDevice, error) {
	var doc struct {
		BlockDevices []lsblkEntry `json:"blockdevices"`
	}
	if err := json.Unmarshal(out, &doc); err != nil {
		return nil, fmt.Errorf("lsblk: %w", err)
	}
	var devs []BlockDevice
	index := map[string]int{}
	var walk func(e lsblkEntry, parent string)
	walk = func(e lsblkEntry, parent string) {
		kname := e.KName.str()
		if kname == "" {
			kname = e.Name.str()
		}
		if kname == "" {
			return
		}
		i, seen := index[kname]
		if !seen {
			d := BlockDevice{
				Name: e.Name.str(), KName: kname, MajMin: e.MajMin.str(), Type: e.Type.str(),
				FSType: e.FSType.str(), UUID: e.UUID.str(), Label: e.Label.str(), PartLabel: e.PartLabel.str(),
				Serial: e.Serial.str(), WWN: e.WWN.str(), Model: e.Model.str(), Tran: e.Tran.str(),
				Size: e.Size.int64(),
			}
			if v, ok := e.Rota.boolean(); ok {
				d.Rota = &v
			}
			d.RO, _ = e.RO.boolean()
			if d.Name == "" {
				d.Name = kname
			}
			index[kname] = len(devs)
			devs = append(devs, d)
			i = index[kname]
		}
		if parent == "" {
			parent = e.PKName.str()
		}
		if parent != "" {
			addParent(&devs[i], parent)
		}
		for _, c := range e.Children {
			walk(c, kname)
		}
	}
	for _, e := range doc.BlockDevices {
		walk(e, "")
	}
	return devs, nil
}

func addParent(d *BlockDevice, parent string) {
	for _, p := range d.Parents {
		if p == parent {
			return
		}
	}
	d.Parents = append(d.Parents, parent)
}
