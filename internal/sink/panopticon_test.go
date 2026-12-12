package sink

import (
	"net"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	mqtt "github.com/eclipse/paho.mqtt.golang"
	mochi "github.com/mochi-mqtt/server/v2"
	"github.com/mochi-mqtt/server/v2/hooks/auth"
	"github.com/mochi-mqtt/server/v2/listeners"

	"github.com/giovi321/server-status/internal/command"
	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/model"
	"github.com/giovi321/server-status/internal/panopticon"
)

type seen struct {
	topic    string
	body     string
	retained bool
}

// broker starts an in-process MQTT broker and returns its port.
func broker(t *testing.T) int {
	t.Helper()
	_, port := brokerServer(t)
	return port
}

// brokerServer is broker with the server, to look at its subscriptions.
func brokerServer(t *testing.T) (*mochi.Server, int) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	addr := ln.Addr().String()
	ln.Close()
	b := mochi.New(nil)
	if err := b.AddHook(new(auth.AllowHook), nil); err != nil {
		t.Fatal(err)
	}
	if err := b.AddListener(listeners.NewTCP(listeners.Config{ID: "t", Address: addr})); err != nil {
		t.Fatal(err)
	}
	go b.Serve()
	t.Cleanup(func() { b.Close() })
	return b, port
}

// watch subscribes to everything under the base topic and records it in order.
func watch(t *testing.T, port int, id string) (func() []seen, func()) {
	t.Helper()
	var mu sync.Mutex
	var got []seen
	opts := mqtt.NewClientOptions().AddBroker("tcp://127.0.0.1:" + strconv.Itoa(port)).SetClientID(id)
	c := mqtt.NewClient(opts)
	if tok := c.Connect(); !tok.WaitTimeout(5*time.Second) || tok.Error() != nil {
		t.Fatalf("watcher connect: %v", tok.Error())
	}
	tok := c.Subscribe("server-status/#", 1, func(_ mqtt.Client, m mqtt.Message) {
		mu.Lock()
		got = append(got, seen{m.Topic(), string(m.Payload()), m.Retained()})
		mu.Unlock()
	})
	if !tok.WaitTimeout(5*time.Second) || tok.Error() != nil {
		t.Fatalf("watcher subscribe: %v", tok.Error())
	}
	return func() []seen {
			mu.Lock()
			defer mu.Unlock()
			return append([]seen(nil), got...)
		}, func() {
			c.Disconnect(100)
		}
}

func waitFor(t *testing.T, what string, ok func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if ok() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func index(msgs []seen, pred func(seen) bool) int {
	for i, m := range msgs {
		if pred(m) {
			return i
		}
	}
	return -1
}

// With the integration on, the sink publishes the manifest retained on
// connect, and a shutdown event goes out before the offline that Close sends,
// so Panopticon reads that offline as planned.
func TestPanopticonManifestAndShutdownOrder(t *testing.T) {
	port := broker(t)
	got, stop := watch(t, port, "watcher")
	defer stop()

	sc := config.SinkConfig{Host: "127.0.0.1", Port: port, BaseTopic: "server-status", DiscoveryPrefix: "homeassistant"}
	dev := model.Device{Node: "web-vm", Name: "web-vm", Identifier: "server-status-web-vm"}
	m := NewMQTT(sc, dev, command.New())
	info := panopticon.Info{Node: "web-vm", Kind: "vm", Version: "v1.5.0", Interval: time.Minute, Started: time.Now()}
	m.SetPanopticonManifest(func() ([]byte, error) { return info.Manifest(time.Now()) })
	if err := m.Connect(); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "manifest", func() bool {
		return index(got(), func(s seen) bool { return s.topic == "server-status/web-vm/panopticon/manifest" }) >= 0
	})

	body, _ := panopticon.ShutdownEvent(time.Now(), true)
	if err := m.PublishPanopticonEvent(body); err != nil {
		t.Fatal(err)
	}
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "offline", func() bool {
		return index(got(), func(s seen) bool { return s.topic == "server-status/web-vm/availability" && s.body == "offline" }) >= 0
	})
	msgs := got()
	ev := index(msgs, func(s seen) bool { return s.topic == "server-status/web-vm/panopticon/event" })
	off := index(msgs, func(s seen) bool { return s.topic == "server-status/web-vm/availability" && s.body == "offline" })
	if ev < 0 || ev > off {
		t.Fatalf("shutdown event at %d, offline at %d: %+v", ev, off, msgs)
	}
	if msgs[ev].retained || !strings.Contains(msgs[ev].body, `"event":"shutdown"`) {
		t.Fatalf("event %+v", msgs[ev])
	}

	// A late subscriber still finds the manifest: it is retained.
	late, stopLate := watch(t, port, "late")
	defer stopLate()
	waitFor(t, "retained manifest", func() bool {
		i := index(late(), func(s seen) bool { return s.topic == "server-status/web-vm/panopticon/manifest" })
		return i >= 0 && late()[i].retained && strings.Contains(late()[i].body, `"kind":"vm"`)
	})
}

// Without the integration nothing Panopticon-specific is published.
func TestPanopticonOffPublishesNothing(t *testing.T) {
	port := broker(t)
	got, stop := watch(t, port, "watcher")
	defer stop()
	sc := config.SinkConfig{Host: "127.0.0.1", Port: port, BaseTopic: "server-status", DiscoveryPrefix: "homeassistant"}
	m := NewMQTT(sc, model.Device{Node: "plain", Identifier: "server-status-plain"}, command.New())
	if err := m.Connect(); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "online", func() bool {
		return index(got(), func(s seen) bool { return s.topic == "server-status/plain/availability" }) >= 0
	})
	_ = m.Close()
	waitFor(t, "offline", func() bool {
		return index(got(), func(s seen) bool { return s.body == "offline" }) >= 0
	})
	if i := index(got(), func(s seen) bool { return strings.Contains(s.topic, "/panopticon/") }); i >= 0 {
		t.Fatalf("published %+v with the integration off", got()[i])
	}
}

// The maintenance CLI publishes retained on its own connection and leaves
// the running agent's availability alone: no last will, its own client id.
func TestPublishOnceLeavesAgentAlone(t *testing.T) {
	port := broker(t)
	sc := config.SinkConfig{Host: "127.0.0.1", Port: port, BaseTopic: "server-status", DiscoveryPrefix: "homeassistant"}
	agent := NewMQTT(sc, model.Device{Node: "web-vm", Identifier: "server-status-web-vm"}, command.New())
	if err := agent.Connect(); err != nil {
		t.Fatal(err)
	}
	defer agent.Close()
	got, stop := watch(t, port, "watcher")
	defer stop()

	body := []byte(`{"v":1,"on":true,"at":"2026-12-07T10:00:00Z","until":"2026-12-07T11:00:00Z"}`)
	if err := PublishOnce(sc, "server-status-web-vm-cli", panopticon.MaintenanceTopic("server-status", "web-vm"), body, true); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "maintenance", func() bool {
		return index(got(), func(s seen) bool { return s.topic == "server-status/web-vm/panopticon/maintenance" }) >= 0
	})
	time.Sleep(200 * time.Millisecond)
	if i := index(got(), func(s seen) bool { return s.body == "offline" }); i >= 0 {
		t.Fatalf("CLI publish marked the agent offline: %+v", got())
	}
	if !agent.client.IsConnected() {
		t.Fatal("CLI publish displaced the agent's connection")
	}
}

// The containers topic is retained, and --purge clears it with the manifest.
func TestPanopticonContainersRetained(t *testing.T) {
	port := broker(t)
	sc := config.SinkConfig{Host: "127.0.0.1", Port: port, BaseTopic: "server-status", DiscoveryPrefix: "homeassistant"}
	m := NewMQTT(sc, model.Device{Node: "web-vm", Identifier: "server-status-web-vm"}, command.New())
	if err := m.Connect(); err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if err := m.PublishPanopticonContainers([]byte(`{"v":1,"complete":true,"containers":[]}`)); err != nil {
		t.Fatal(err)
	}
	late, stop := watch(t, port, "late")
	defer stop()
	waitFor(t, "retained containers", func() bool {
		i := index(late(), func(s seen) bool { return s.topic == "server-status/web-vm/panopticon/containers" })
		return i >= 0 && late()[i].retained
	})

	m.SetPanopticonPurge()
	if err := m.Purge(model.Snapshot{Device: model.Device{Node: "web-vm", Identifier: "server-status-web-vm"}}); err != nil {
		t.Fatal(err)
	}
	// A retained sentinel marks the end of the replay: once it arrives, the
	// subscriber has been served every retained message the broker holds.
	if err := PublishOnce(sc, "server-status-web-vm-sentinel", "server-status/web-vm/sentinel", []byte("x"), true); err != nil {
		t.Fatal(err)
	}
	after, stopAfter := watch(t, port, "after")
	defer stopAfter()
	waitFor(t, "retained replay", func() bool {
		return index(after(), func(s seen) bool { return s.topic == "server-status/web-vm/sentinel" }) >= 0
	})
	if i := index(after(), func(s seen) bool { return s.topic == "server-status/web-vm/panopticon/containers" && s.body != "" }); i >= 0 {
		t.Fatalf("containers topic survived the purge: %+v", after()[i])
	}
}

// The storage topic is retained: a late subscriber still receives it.
func TestPanopticonStorageRetained(t *testing.T) {
	port := broker(t)
	sc := config.SinkConfig{Host: "127.0.0.1", Port: port, BaseTopic: "server-status", DiscoveryPrefix: "homeassistant"}
	m := NewMQTT(sc, model.Device{Node: "web-vm", Identifier: "server-status-web-vm"}, command.New())
	if err := m.Connect(); err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if err := m.PublishPanopticonStorage([]byte(`{"v":1,"complete":true,"devices":[],"zfs_devices":[],"mounts":[]}`)); err != nil {
		t.Fatal(err)
	}
	late, stop := watch(t, port, "late")
	defer stop()
	waitFor(t, "retained storage", func() bool {
		i := index(late(), func(s seen) bool { return s.topic == "server-status/web-vm/panopticon/storage" })
		return i >= 0 && late()[i].retained
	})
}

// The config topic is retained, both from the on-connect publish and from a
// direct call.
func TestPanopticonConfigRetained(t *testing.T) {
	port := broker(t)
	sc := config.SinkConfig{Host: "127.0.0.1", Port: port, BaseTopic: "server-status", DiscoveryPrefix: "homeassistant"}
	m := NewMQTT(sc, model.Device{Node: "web-vm", Identifier: "server-status-web-vm"}, command.New())
	m.SetPanopticonConfig(func() ([]byte, error) { return []byte(`{"v":1}`), nil })
	if err := m.Connect(); err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	isConfig := func(s seen) bool {
		return s.topic == "server-status/web-vm/panopticon/config" && s.body == `{"v":1}` && s.retained
	}
	late, stop := watch(t, port, "late")
	defer stop()
	waitFor(t, "retained config after connect", func() bool { return index(late(), isConfig) >= 0 })

	if err := m.PublishPanopticonConfig([]byte(`{"v":1,"direct":true}`)); err != nil {
		t.Fatal(err)
	}
	late2, stop2 := watch(t, port, "late2")
	defer stop2()
	waitFor(t, "retained config from direct publish", func() bool {
		return index(late2(), func(s seen) bool {
			return s.topic == "server-status/web-vm/panopticon/config" && s.body == `{"v":1,"direct":true}` && s.retained
		}) >= 0
	})
}

func TestPurgeClearsConfig(t *testing.T) {
	port := broker(t)
	sc := config.SinkConfig{Host: "127.0.0.1", Port: port, BaseTopic: "server-status", DiscoveryPrefix: "homeassistant"}
	m := NewMQTT(sc, model.Device{Node: "web-vm", Identifier: "server-status-web-vm"}, command.New())
	if err := m.Connect(); err != nil {
		t.Fatal(err)
	}
	if err := m.PublishPanopticonConfig([]byte(`{"v":1}`)); err != nil {
		t.Fatal(err)
	}
	m.SetPanopticonPurge()
	if err := m.Purge(model.Snapshot{Device: model.Device{Node: "web-vm", Identifier: "server-status-web-vm"}}); err != nil {
		t.Fatal(err)
	}
	if err := PublishOnce(sc, "server-status-web-vm-sentinel", "server-status/web-vm/sentinel", []byte("x"), true); err != nil {
		t.Fatal(err)
	}
	w, stop := watch(t, port, "w")
	defer stop()
	defer m.Close()
	waitFor(t, "retained replay", func() bool {
		return index(w(), func(s seen) bool { return s.topic == "server-status/web-vm/sentinel" }) >= 0
	})
	if i := index(w(), func(s seen) bool { return s.topic == "server-status/web-vm/panopticon/config" && s.body != "" }); i >= 0 {
		t.Fatalf("config topic survived the purge: %+v", w()[i])
	}
}

func TestPurgeClearsStorage(t *testing.T) {
	for _, on := range []bool{true, false} {
		port := broker(t)
		sc := config.SinkConfig{Host: "127.0.0.1", Port: port, BaseTopic: "server-status", DiscoveryPrefix: "homeassistant"}
		m := NewMQTT(sc, model.Device{Node: "web-vm", Identifier: "server-status-web-vm"}, command.New())
		if err := m.Connect(); err != nil {
			t.Fatal(err)
		}
		if err := m.PublishPanopticonStorage([]byte(`{"v":1}`)); err != nil {
			t.Fatal(err)
		}
		if on {
			m.SetPanopticonPurge()
		}
		if err := m.Purge(model.Snapshot{Device: model.Device{Node: "web-vm", Identifier: "server-status-web-vm"}}); err != nil {
			t.Fatal(err)
		}
		if err := PublishOnce(sc, "server-status-web-vm-sentinel", "server-status/web-vm/sentinel", []byte("x"), true); err != nil {
			t.Fatal(err)
		}
		w, stop := watch(t, port, "w")
		waitFor(t, "retained replay", func() bool {
			return index(w(), func(s seen) bool { return s.topic == "server-status/web-vm/sentinel" }) >= 0
		})
		if !on {
			waitFor(t, "retained storage", func() bool {
				return index(w(), func(s seen) bool { return s.topic == "server-status/web-vm/panopticon/storage" && s.body != "" }) >= 0
			})
		}
		kept := index(w(), func(s seen) bool { return s.topic == "server-status/web-vm/panopticon/storage" && s.body != "" }) >= 0
		stop()
		_ = m.Close()
		if kept == on {
			t.Fatalf("purge with the integration on=%v: retained storage kept=%v", on, kept)
		}
	}
}

// The SMART topics: results and state are retained, events are live, and a
// sink that is not connected reports the failure instead of dropping it.
func TestPanopticonSmartTopics(t *testing.T) {
	port := broker(t)
	sc := config.SinkConfig{Host: "127.0.0.1", Port: port, BaseTopic: "server-status", DiscoveryPrefix: "homeassistant"}
	m := NewMQTT(sc, model.Device{Node: "host1", Identifier: "server-status-host1"}, command.New())
	if err := m.PublishPanopticonSmartState([]byte(`{}`)); err == nil {
		t.Fatal("publish on an unconnected sink must fail")
	}
	if err := m.Connect(); err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if err := m.PublishPanopticonSmartResult("disk-abc123", []byte(`{"v":1,"result":"passed"}`)); err != nil {
		t.Fatal(err)
	}
	if err := m.PublishPanopticonSmartState([]byte(`{"v":1,"enabled":true}`)); err != nil {
		t.Fatal(err)
	}
	got, stop := watch(t, port, "watcher")
	defer stop()
	waitFor(t, "retained smart topics", func() bool {
		r := index(got(), func(s seen) bool { return s.topic == "server-status/host1/panopticon/smart/result/disk-abc123" })
		st := index(got(), func(s seen) bool { return s.topic == "server-status/host1/panopticon/smart/state" })
		return r >= 0 && got()[r].retained && st >= 0 && got()[st].retained
	})
	if err := m.PublishPanopticonSmartEvent([]byte(`{"v":1,"event":"run_started"}`)); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "event", func() bool {
		return index(got(), func(s seen) bool { return s.topic == "server-status/host1/panopticon/smart/event" }) >= 0
	})
	ev := index(got(), func(s seen) bool { return s.topic == "server-status/host1/panopticon/smart/event" })
	if got()[ev].retained {
		t.Fatal("event is retained")
	}
}

// On every connect the sink tells the SMART publisher and reads the retained
// maintenance request; without the hooks it does neither.
func TestPanopticonSmartHooksOnConnect(t *testing.T) {
	srv, port := brokerServer(t)
	sc := config.SinkConfig{Host: "127.0.0.1", Port: port, BaseTopic: "server-status", DiscoveryPrefix: "homeassistant"}
	body := []byte(`{"v":1,"on":true,"until":"2026-12-07T11:00:00Z"}`)
	if err := PublishOnce(sc, "server-status-host1-cli", panopticon.MaintenanceTopic("server-status", "host1"), body, true); err != nil {
		t.Fatal(err)
	}

	var mu sync.Mutex
	var payloads [][]byte
	connects := 0
	m := NewMQTT(sc, model.Device{Node: "host1", Identifier: "server-status-host1"}, command.New())
	m.SetPanopticonSmart(func() { mu.Lock(); connects++; mu.Unlock() })
	m.SetPanopticonMaintenance(func(p []byte) { mu.Lock(); payloads = append(payloads, append([]byte(nil), p...)); mu.Unlock() })
	if err := m.Connect(); err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	waitFor(t, "maintenance payload and connect hook", func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(payloads) == 1 && connects >= 1
	})
	mu.Lock()
	if string(payloads[0]) != string(body) {
		t.Fatalf("payload %s", payloads[0])
	}
	mu.Unlock()

	// The node with the hook is subscribed to its maintenance topic.
	maintTopic := panopticon.MaintenanceTopic("server-status", "host1")
	if n := len(srv.Topics.Subscribers(maintTopic).Subscriptions); n != 1 {
		t.Fatalf("%d subscriptions on %s with the hook set, want 1", n, maintTopic)
	}

	// A node without the hooks connects, runs the hooks it has, and never
	// subscribes to its maintenance topic.
	m2 := NewMQTT(sc, model.Device{Node: "host2", Identifier: "server-status-host2"}, command.New())
	var manifestCalls int
	m2.SetPanopticonManifest(func() ([]byte, error) {
		mu.Lock()
		manifestCalls++
		mu.Unlock()
		return []byte(`{}`), nil
	})
	if err := m2.Connect(); err != nil {
		t.Fatal(err)
	}
	defer m2.Close()
	waitFor(t, "manifest hook of the second node", func() bool {
		mu.Lock()
		defer mu.Unlock()
		return manifestCalls == 1
	})
	// The handler subscribes to cmd/+ after the maintenance topic would have
	// been subscribed, so once that shows the handler is past it.
	waitFor(t, "cmd subscription of the second node", func() bool {
		return len(srv.Topics.Subscribers("server-status/host2/cmd/x").Subscriptions) > 0
	})
	if n := len(srv.Topics.Subscribers(panopticon.MaintenanceTopic("server-status", "host2")).Subscriptions); n != 0 {
		t.Fatalf("%d subscriptions on the maintenance topic of a node without the hook", n)
	}
	mu.Lock()
	if connects != 1 {
		t.Fatalf("connect hook ran %d times, want 1 (the second node has none)", connects)
	}
	mu.Unlock()
}

// Purge clears the retained result topic of every disk component the SMART
// collector knows, next to the state topic.
func TestPurgeClearsSmartResults(t *testing.T) {
	port := broker(t)
	sc := config.SinkConfig{Host: "127.0.0.1", Port: port, BaseTopic: "server-status", DiscoveryPrefix: "homeassistant"}
	m := NewMQTT(sc, model.Device{Node: "host1", Identifier: "server-status-host1"}, command.New())
	if err := m.Connect(); err != nil {
		t.Fatal(err)
	}
	for _, c := range []string{"disk-abc123", "disk-def456"} {
		if err := m.PublishPanopticonSmartResult(c, []byte(`{"v":1}`)); err != nil {
			t.Fatal(err)
		}
	}
	if err := m.PublishPanopticonSmartState([]byte(`{"v":1}`)); err != nil {
		t.Fatal(err)
	}
	m.SetPanopticonPurge()
	m.SetPanopticonSmartPurge(func() []string { return []string{"disk-abc123", "disk-def456"} })
	if err := m.Purge(model.Snapshot{Device: model.Device{Node: "host1", Identifier: "server-status-host1"}}); err != nil {
		t.Fatal(err)
	}
	if err := PublishOnce(sc, "server-status-host1-sentinel", "server-status/host1/sentinel", []byte("x"), true); err != nil {
		t.Fatal(err)
	}
	w, stop := watch(t, port, "w")
	defer stop()
	defer m.Close()
	waitFor(t, "retained replay", func() bool {
		return index(w(), func(s seen) bool { return s.topic == "server-status/host1/sentinel" }) >= 0
	})
	for _, topic := range []string{
		panopticon.SmartResultTopic("server-status", "host1", "disk-abc123"),
		panopticon.SmartResultTopic("server-status", "host1", "disk-def456"),
		panopticon.SmartStateTopic("server-status", "host1"),
	} {
		if i := index(w(), func(s seen) bool { return s.topic == topic && s.body != "" }); i >= 0 {
			t.Fatalf("%s survived the purge: %+v", topic, w()[i])
		}
	}
}
