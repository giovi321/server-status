package sink

import (
	"context"
	"sync"
	"testing"
	"time"

	mqtt "github.com/eclipse/paho.mqtt.golang"

	"github.com/giovi321/server-status/internal/command"
	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/model"
)

type fakeMessage struct {
	mqtt.Message
	topic    string
	payload  []byte
	retained bool
}

func (f fakeMessage) Topic() string   { return f.topic }
func (f fakeMessage) Payload() []byte { return f.payload }
func (f fakeMessage) Retained() bool  { return f.retained }

type published struct{ topic, body string }

type fakeClient struct {
	mqtt.Client
	mu  sync.Mutex
	out chan published
}

func (f *fakeClient) Publish(topic string, _ byte, _ bool, payload any) mqtt.Token {
	f.out <- published{topic, string(payload.([]byte))}
	return nil
}

func newCommandSink(d *command.Dispatcher) (*MQTT, *fakeClient) {
	m := NewMQTT(config.SinkConfig{BaseTopic: "serverstatus"}, model.Device{Node: "host1"}, d)
	fc := &fakeClient{out: make(chan published, 4)}
	m.client = fc
	return m, fc
}

func recv(t *testing.T, fc *fakeClient) published {
	t.Helper()
	select {
	case p := <-fc.out:
		return p
	case <-time.After(5 * time.Second):
		t.Fatal("no result published")
		return published{}
	}
}

func TestCommandPayloadReachesTheHandler(t *testing.T) {
	d := command.New()
	d.RegisterPayload("smart-test-run", func(_ context.Context, p []byte) command.Result {
		return command.Result{OK: true, Message: string(p)}
	})
	m, fc := newCommandSink(d)
	buf := []byte(`{"type":"short"}`)
	m.onCommand(nil, fakeMessage{topic: "serverstatus/host1/cmd/smart-test-run", payload: buf})
	copy(buf, "XXXXXXXXXXXXXXXX") // the client reuses its buffer after the callback returns
	got := recv(t, fc)
	if got.topic != "serverstatus/host1/cmd/smart-test-run/result" ||
		got.body != `{"ok":true,"message":"{\"type\":\"short\"}"}` {
		t.Fatalf("published %+v", got)
	}
}

func TestSlowCommandDoesNotBlockTheCallback(t *testing.T) {
	d := command.New()
	release := make(chan struct{})
	d.Register("slow", func(context.Context) command.Result {
		<-release
		return command.Result{OK: true, Message: "slow done"}
	})
	d.Register("fast", func(context.Context) command.Result { return command.Result{OK: true, Message: "fast done"} })
	m, fc := newCommandSink(d)
	returned := make(chan struct{})
	go func() {
		m.onCommand(nil, fakeMessage{topic: "serverstatus/host1/cmd/slow"})
		m.onCommand(nil, fakeMessage{topic: "serverstatus/host1/cmd/fast"})
		close(returned)
	}()
	select {
	case <-returned:
	case <-time.After(5 * time.Second):
		close(release)
		t.Fatal("the callback blocked behind a slow command")
	}
	if got := recv(t, fc); got.topic != "serverstatus/host1/cmd/fast/result" {
		t.Fatalf("first result %+v, want the fast command's", got)
	}
	close(release)
	if got := recv(t, fc); got.topic != "serverstatus/host1/cmd/slow/result" {
		t.Fatalf("second result %+v", got)
	}
}

func TestRetainedAndPanickingCommands(t *testing.T) {
	d := command.New()
	d.Register("boom", func(context.Context) command.Result { panic("handler failed") })
	m, fc := newCommandSink(d)
	m.onCommand(nil, fakeMessage{topic: "serverstatus/host1/cmd/boom", retained: true})
	select {
	case p := <-fc.out:
		t.Fatalf("a retained command ran: %+v", p)
	case <-time.After(100 * time.Millisecond):
	}
	m.onCommand(nil, fakeMessage{topic: "serverstatus/host1/cmd/boom"})
	if got := recv(t, fc); got.body != `{"ok":false,"message":"boom failed: handler failed"}` {
		t.Fatalf("published %+v", got)
	}
}
