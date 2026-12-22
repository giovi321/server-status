package peer

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestViewRoundTrip(t *testing.T) {
	at := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	v := View{
		V:        ViewVersion,
		Observer: "observer-a",
		At:       at,
		Controls: true,
		Targets: map[string]TargetStatus{
			"home":       {State: StateDown, Since: at.Add(-time.Minute), Failing: 3},
			"panopticon": {State: StateUnknown},
		},
		Sent: []SentRecord{{Event: "ev1", Target: "home", Severity: SeverityPage, Kind: "problem", At: at}},
	}
	body, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	got, err := DecodeView(body)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, v) {
		t.Fatalf("got %+v want %+v", got, v)
	}
}

func TestDecodeViewRejects(t *testing.T) {
	cases := map[string][]byte{
		"future version": []byte(`{"v":2,"observer":"observer-a","targets":{}}`),
		"version zero":   []byte(`{"v":0,"observer":"observer-a","targets":{}}`),
		"no observer":    []byte(`{"v":1,"observer":"","targets":{}}`),
		"too big":        []byte(`{"v":1,"observer":"observer-a","pad":"` + strings.Repeat("x", 65<<10) + `"}`),
		"not json":       []byte(`nope`),
	}
	for name, body := range cases {
		if _, err := DecodeView(body); err == nil {
			t.Errorf("%s: want error", name)
		}
	}
}
