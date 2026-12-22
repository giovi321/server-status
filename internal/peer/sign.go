package peer

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"
)

// Keys holds the shared signing key and, during rotation, the previous one.
type Keys struct{ Current, Previous []byte }

const (
	HeaderTime      = "X-Peer-Time"
	HeaderSignature = "X-Peer-Signature"
	// SignWindow is the largest accepted clock difference between signer and verifier.
	SignWindow = 120 * time.Second

	sigPrefix = "v1="
)

func mac(key []byte, tsStr string, body []byte) []byte {
	h := hmac.New(sha256.New, key)
	h.Write([]byte(tsStr))
	h.Write([]byte("\n"))
	h.Write(body)
	return h.Sum(nil)
}

// Sign returns the signature header value for body at ts:
// "v1=" + hex(HMAC-SHA256(key, unix-seconds + "\n" + body)).
func Sign(key []byte, ts time.Time, body []byte) string {
	return sigPrefix + hex.EncodeToString(mac(key, strconv.FormatInt(ts.Unix(), 10), body))
}

// Verify checks the time and signature headers against body. It tries the
// current key, then the previous one when set. Errors never include key material.
func Verify(k Keys, tsHeader, sigHeader string, body []byte, now time.Time) error {
	if tsHeader == "" {
		return errors.New("missing " + HeaderTime + " header")
	}
	if sigHeader == "" {
		return errors.New("missing " + HeaderSignature + " header")
	}
	secs, err := strconv.ParseInt(tsHeader, 10, 64)
	if err != nil {
		return errors.New("malformed " + HeaderTime + " header")
	}
	skew := now.Sub(time.Unix(secs, 0))
	if skew > SignWindow || skew < -SignWindow {
		return fmt.Errorf("timestamp outside window: skew %s", absDuration(skew))
	}
	if !strings.HasPrefix(sigHeader, sigPrefix) {
		return errors.New("unsupported signature version")
	}
	got, err := hex.DecodeString(strings.TrimPrefix(sigHeader, sigPrefix))
	if err != nil {
		return errors.New("malformed signature")
	}
	for _, key := range [][]byte{k.Current, k.Previous} {
		if len(key) == 0 {
			continue
		}
		if hmac.Equal(got, mac(key, tsHeader, body)) {
			return nil
		}
	}
	return errors.New("signature mismatch")
}

// absDuration returns |d| without overflowing on the minimum duration.
func absDuration(d time.Duration) time.Duration {
	if d < 0 {
		if d == time.Duration(-1<<63) {
			return time.Duration(1<<63 - 1)
		}
		return -d
	}
	return d
}
