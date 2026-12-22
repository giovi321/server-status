package peer

import (
	"strconv"
	"strings"
	"testing"
	"time"
)

var (
	signNow  = time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	signBody = []byte(`{"v":1,"observer":"observer-a"}`)
)

func tsHeader(ts time.Time) string { return strconv.FormatInt(ts.Unix(), 10) }

func TestSignVerify(t *testing.T) {
	k := []byte("example-key-1")
	sig := Sign(k, signNow, signBody)
	if !strings.HasPrefix(sig, "v1=") {
		t.Fatalf("sig %q", sig)
	}
	if err := Verify(Keys{Current: k}, tsHeader(signNow), sig, signBody, signNow); err != nil {
		t.Fatal(err)
	}
}

func TestVerifyPreviousKey(t *testing.T) {
	oldK, newK := []byte("old-key"), []byte("new-key")
	sig := Sign(oldK, signNow, signBody)
	if err := Verify(Keys{Current: newK, Previous: oldK}, tsHeader(signNow), sig, signBody, signNow); err != nil {
		t.Fatal(err)
	}
	if err := Verify(Keys{Current: newK}, tsHeader(signNow), sig, signBody, signNow); err == nil {
		t.Fatal("old key without Previous must fail")
	}
}

func TestVerifyRejectsTampered(t *testing.T) {
	k := []byte("example-key-1")
	sig := Sign(k, signNow, signBody)
	bad := append([]byte(nil), signBody...)
	bad[3] ^= 1
	if err := Verify(Keys{Current: k}, tsHeader(signNow), sig, bad, signNow); err == nil {
		t.Fatal("want error")
	}
}

func TestVerifyRejectsOutsideWindow(t *testing.T) {
	k := []byte("example-key-1")
	check := func(ts time.Time) error {
		return Verify(Keys{Current: k}, tsHeader(ts), Sign(k, ts, signBody), signBody, signNow)
	}
	if err := check(signNow.Add(-121 * time.Second)); err == nil || !strings.Contains(err.Error(), "skew 2m1s") {
		t.Fatalf("past: %v", err)
	}
	if err := check(signNow.Add(-119 * time.Second)); err != nil {
		t.Fatalf("119s: %v", err)
	}
	if err := check(signNow.Add(121 * time.Second)); err == nil || !strings.Contains(err.Error(), "skew 2m1s") {
		t.Fatalf("future: %v", err)
	}
	if err := check(time.Unix(1e14, 0)); err == nil {
		t.Fatal("far future timestamp accepted")
	}
}

func TestVerifyConstantTime(t *testing.T) {
	k := []byte("example-key-1")
	good := Sign(k, signNow, signBody)
	for name, sig := range map[string]string{
		"short":     good[:len(good)-2],
		"long":      good + "00",
		"no prefix": strings.TrimPrefix(good, "v1="),
		"bad hex":   "v1=zz",
		"empty":     "",
	} {
		if err := Verify(Keys{Current: k}, tsHeader(signNow), sig, signBody, signNow); err == nil {
			t.Errorf("%s: want error", name)
		}
	}
	for _, ts := range []string{"", "abc", "1.5"} {
		if err := Verify(Keys{Current: k}, ts, good, signBody, signNow); err == nil {
			t.Errorf("ts %q: want error", ts)
		}
	}
	if err := Verify(Keys{}, tsHeader(signNow), good, signBody, signNow); err == nil {
		t.Error("no keys: want error")
	}
}
