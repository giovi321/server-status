package peer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"
	"unicode"

	"github.com/giovi321/server-status/internal/config"
)

// telegramTimeout bounds one send.
const telegramTimeout = 15 * time.Second

// maxTelegramReply bounds how much of an API reply is read.
const maxTelegramReply = 64 << 10

// maxDescriptionRunes bounds the API description kept in an error.
const maxDescriptionRunes = 200

// Telegram sends messages straight to the Bot API, without any relay.
type Telegram struct {
	APIURL, Token, ChatID string
	Client                *http.Client // 15s timeout; built by NewTelegram with the outside resolver
}

// NewTelegram returns a sender for c. Its client resolves names through r (nil
// means the system resolver), uses no proxy and verifies TLS by default.
func NewTelegram(c config.TelegramConfig, r *net.Resolver) *Telegram {
	d := &net.Dialer{Resolver: r, Timeout: telegramTimeout}
	return &Telegram{
		APIURL: strings.TrimSuffix(c.APIURL, "/"),
		Token:  c.Token,
		ChatID: c.ChatID,
		Client: &http.Client{
			Timeout: telegramTimeout,
			Transport: &http.Transport{
				Proxy:               nil,
				DialContext:         d.DialContext,
				IdleConnTimeout:     90 * time.Second,
				TLSHandshakeTimeout: 10 * time.Second,
			},
			// A redirect is an error, not something to follow: the reply of
			// the first response is reported as "HTTP 30x".
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
	}
}

// String redacts the token and chat id, so a logged sender leaks neither.
func (t *Telegram) String() string {
	return "telegram{api_url=" + t.APIURL + " token=<redacted> chat_id=<redacted>}"
}

// GoString is String for %#v.
func (t *Telegram) GoString() string { return t.String() }

// cleanDescription keeps the first maxDescriptionRunes runes of s with control
// characters replaced by spaces.
func cleanDescription(s string) string {
	out := make([]rune, 0, len(s))
	for _, r := range s {
		if len(out) >= maxDescriptionRunes {
			break
		}
		if unicode.IsControl(r) {
			r = ' '
		}
		out = append(out, r)
	}
	return string(out)
}

// Send posts text to the chat. It succeeds only on HTTP 200 with "ok": true.
// Errors never contain the URL, the token or the chat id.
func (t *Telegram) Send(ctx context.Context, text string) error {
	form := url.Values{
		"chat_id":                  {t.ChatID},
		"text":                     {text},
		"disable_web_page_preview": {"true"},
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		t.APIURL+"/bot"+t.Token+"/sendMessage", strings.NewReader(form.Encode()))
	if err != nil {
		return errors.New("telegram: build request failed")
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	resp, err := t.Client.Do(req)
	if err != nil {
		var ue *url.Error
		if errors.As(err, &ue) {
			err = ue.Err
		}
		return fmt.Errorf("telegram: %w", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, maxTelegramReply))
	// Drain a bounded rest so the connection can be reused.
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, maxTelegramReply))
	var reply struct {
		OK          bool   `json:"ok"`
		Description string `json:"description"`
	}
	_ = json.Unmarshal(body, &reply)
	if resp.StatusCode != http.StatusOK || !reply.OK {
		msg := fmt.Sprintf("telegram: HTTP %d", resp.StatusCode)
		if reply.Description != "" {
			msg += ": " + cleanDescription(reply.Description)
		}
		return errors.New(msg)
	}
	return nil
}
