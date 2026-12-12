package sink

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"

	mqtt "github.com/eclipse/paho.mqtt.golang"

	"github.com/giovi321/server-status/internal/command"
	"github.com/giovi321/server-status/internal/config"
	"github.com/giovi321/server-status/internal/ha"
	"github.com/giovi321/server-status/internal/model"
	"github.com/giovi321/server-status/internal/panopticon"
)

// MQTT publishes snapshots to an MQTT broker with Home Assistant discovery.
type MQTT struct {
	sc         config.SinkConfig
	dev        model.Device
	client     mqtt.Client
	availTopic string
	disp       *command.Dispatcher
	mu         sync.Mutex
	// discovered tracks which metric keys have had discovery published this connection.
	discovered map[string]bool
	// manifest, when set, renders the retained Panopticon manifest published
	// on every (re)connect. Nil keeps the Panopticon topics untouched.
	manifest func() ([]byte, error)
	// panoConfig, when set, renders the retained config topic published on
	// every (re)connect.
	panoConfig func() ([]byte, error)
	// panoPurge marks the integration on, for Purge.
	panoPurge bool
	// smartConnect, when set, is called on every (re)connect so the SMART
	// publisher sends its state and kept results again.
	smartConnect func()
	// maintenance, when set, receives the retained maintenance request of
	// this node, on every (re)connect and on every change.
	maintenance func(payload []byte)
	// smartComponents, when set, names the disk components whose retained
	// SMART result topics Purge clears.
	smartComponents func() []string
}

// SetPanopticonPurge makes Purge also clear the retained Panopticon topics.
func (m *MQTT) SetPanopticonPurge() { m.panoPurge = true }

// SetPanopticonManifest switches on the Panopticon manifest. Call it before
// Connect.
func (m *MQTT) SetPanopticonManifest(fn func() ([]byte, error)) { m.manifest = fn }

// SetPanopticonConfig switches on the config topic. Call it before Connect.
func (m *MQTT) SetPanopticonConfig(fn func() ([]byte, error)) { m.panoConfig = fn }

// SetPanopticonSmart switches on the SMART topics: fn is called on every
// (re)connect, from the client's own goroutine, and must not block. Call it
// before Connect.
func (m *MQTT) SetPanopticonSmart(fn func()) { m.smartConnect = fn }

// SetPanopticonSmartPurge makes Purge clear the retained SMART result topic of
// each component fn returns, next to the state topic (only with
// SetPanopticonPurge).
func (m *MQTT) SetPanopticonSmartPurge(fn func() []string) { m.smartComponents = fn }

// SetPanopticonMaintenance subscribes to the node's retained maintenance
// request; fn gets the payload, empty when the request was cleared. Call it
// before Connect. Without it the topic is never read.
func (m *MQTT) SetPanopticonMaintenance(fn func(payload []byte)) { m.maintenance = fn }

func (m *MQTT) publishSmart(what, topic string, retained bool, body []byte) error {
	if m.client == nil || !m.client.IsConnected() {
		return fmt.Errorf("mqtt sink not connected; skipping panopticon smart %s for %s", what, m.dev.Node)
	}
	tok := m.client.Publish(topic, byte(m.sc.QoS), retained, body)
	if !tok.WaitTimeout(2 * time.Second) {
		return fmt.Errorf("panopticon smart %s for %s: publish timed out", what, m.dev.Node)
	}
	return tok.Error()
}

// PublishPanopticonSmartResult publishes the retained result of one disk.
func (m *MQTT) PublishPanopticonSmartResult(component string, body []byte) error {
	return m.publishSmart("result", panopticon.SmartResultTopic(m.sc.BaseTopic, m.dev.Node, component), true, body)
}

// PublishPanopticonSmartEvent publishes a live self-test event.
func (m *MQTT) PublishPanopticonSmartEvent(body []byte) error {
	return m.publishSmart("event", panopticon.SmartEventTopic(m.sc.BaseTopic, m.dev.Node), false, body)
}

// PublishPanopticonSmartState publishes the retained runner state.
func (m *MQTT) PublishPanopticonSmartState(body []byte) error {
	return m.publishSmart("state", panopticon.SmartStateTopic(m.sc.BaseTopic, m.dev.Node), true, body)
}

// PublishPanopticonConfig publishes the retained config and waits briefly for
// it to leave, so a failure is reported to the caller.
func (m *MQTT) PublishPanopticonConfig(body []byte) error {
	if m.client == nil || !m.client.IsConnected() {
		return fmt.Errorf("mqtt sink not connected; skipping panopticon config for %s", m.dev.Node)
	}
	tok := m.client.Publish(panopticon.ConfigTopic(m.sc.BaseTopic, m.dev.Node), byte(m.sc.QoS), true, body)
	if !tok.WaitTimeout(2 * time.Second) {
		return fmt.Errorf("panopticon config for %s: publish timed out", m.dev.Node)
	}
	return tok.Error()
}

// PublishPanopticonContainers publishes the retained container inventory and
// waits briefly for it to leave, so a failure is reported to the caller.
func (m *MQTT) PublishPanopticonContainers(body []byte) error {
	if m.client == nil || !m.client.IsConnected() {
		return fmt.Errorf("mqtt sink not connected; skipping panopticon containers for %s", m.dev.Node)
	}
	tok := m.client.Publish(panopticon.ContainersTopic(m.sc.BaseTopic, m.dev.Node), byte(m.sc.QoS), true, body)
	if !tok.WaitTimeout(2 * time.Second) {
		return fmt.Errorf("panopticon containers for %s: publish timed out", m.dev.Node)
	}
	return tok.Error()
}

// PublishPanopticonStorage publishes the retained storage topology and waits
// briefly for it to leave, so a failure is reported to the caller.
func (m *MQTT) PublishPanopticonStorage(body []byte) error {
	if m.client == nil || !m.client.IsConnected() {
		return fmt.Errorf("mqtt sink not connected; skipping panopticon storage for %s", m.dev.Node)
	}
	tok := m.client.Publish(panopticon.StorageTopic(m.sc.BaseTopic, m.dev.Node), byte(m.sc.QoS), true, body)
	if !tok.WaitTimeout(2 * time.Second) {
		return fmt.Errorf("panopticon storage for %s: publish timed out", m.dev.Node)
	}
	return tok.Error()
}

// PublishPanopticonEvent publishes a lifecycle event (non-retained) and waits
// briefly for it to leave, so a shutdown event goes out before offline.
func (m *MQTT) PublishPanopticonEvent(body []byte) error {
	if m.client == nil || !m.client.IsConnected() {
		return fmt.Errorf("mqtt sink not connected; skipping panopticon event for %s", m.dev.Node)
	}
	tok := m.client.Publish(panopticon.EventTopic(m.sc.BaseTopic, m.dev.Node), byte(m.sc.QoS), false, body)
	if !tok.WaitTimeout(2 * time.Second) {
		return fmt.Errorf("panopticon event for %s: publish timed out", m.dev.Node)
	}
	return tok.Error()
}

// discoveryDedupKey identifies a distinct discovered entity. It MUST include
// Instance: multi-instance metrics (filesystems, network, temperatures) share a
// Key, and omitting Instance would publish discovery for only the first instance.
func discoveryDedupKey(m model.Metric) string {
	return m.Key + "|" + m.Component + "|" + m.Instance
}

// NewMQTT builds an unconnected MQTT sink. disp is optional (nil disables
// command subscription and button/update discovery).
func NewMQTT(sc config.SinkConfig, dev model.Device, disp *command.Dispatcher) *MQTT {
	return &MQTT{
		sc:         sc,
		dev:        dev,
		disp:       disp,
		availTopic: ha.AvailabilityTopic(sc.BaseTopic, dev.Node),
		discovered: map[string]bool{},
	}
}

// Connect establishes the broker connection, sets the LWT, and publishes availability online.
func (m *MQTT) Connect() error {
	opts := mqtt.NewClientOptions().
		AddBroker(fmt.Sprintf("tcp://%s:%d", m.sc.Host, m.sc.Port)).
		SetClientID("server-status-"+m.dev.Node).
		SetKeepAlive(30*time.Second).
		SetAutoReconnect(true).
		SetMaxReconnectInterval(60*time.Second).
		SetWill(m.availTopic, "offline", byte(m.sc.QoS), true)
	if m.sc.Username != "" {
		opts.SetUsername(m.sc.Username).SetPassword(m.sc.Password)
	}
	// On every (re)connect, republish availability and force discovery to be re-sent.
	opts.SetOnConnectHandler(func(c mqtt.Client) {
		m.mu.Lock()
		m.discovered = map[string]bool{}
		m.mu.Unlock()
		c.Publish(m.availTopic, byte(m.sc.QoS), true, "online")
		if m.manifest != nil {
			if body, err := m.manifest(); err == nil {
				c.Publish(panopticon.ManifestTopic(m.sc.BaseTopic, m.dev.Node), byte(m.sc.QoS), true, body)
			}
		}
		if m.panoConfig != nil {
			if body, err := m.panoConfig(); err == nil {
				c.Publish(panopticon.ConfigTopic(m.sc.BaseTopic, m.dev.Node), byte(m.sc.QoS), true, body)
			}
		}
		if m.maintenance != nil {
			c.Subscribe(panopticon.MaintenanceTopic(m.sc.BaseTopic, m.dev.Node), byte(m.sc.QoS), func(_ mqtt.Client, msg mqtt.Message) {
				m.maintenance(msg.Payload())
			})
		}
		if m.smartConnect != nil {
			m.smartConnect()
		}
		if m.disp != nil {
			c.Subscribe(m.sc.BaseTopic+"/"+m.dev.Node+"/cmd/+", byte(m.sc.QoS), m.onCommand)
		}
	})

	m.client = mqtt.NewClient(opts)
	tok := m.client.Connect()
	if !tok.WaitTimeout(10 * time.Second) {
		return fmt.Errorf("mqtt connect timeout to %s:%d", m.sc.Host, m.sc.Port)
	}
	return tok.Error()
}

// onCommand handles a message on the command topic. The handler and the
// publish of its result run off the client's callback goroutine: a command can
// take many seconds, and a callback that blocks stalls every inbound message,
// including acknowledgements and pings, until the broker drops the connection.
func (m *MQTT) onCommand(_ mqtt.Client, msg mqtt.Message) {
	if msg.Retained() {
		return
	}
	parts := strings.Split(msg.Topic(), "/")
	name := parts[len(parts)-1]
	payload := append([]byte(nil), msg.Payload()...) // the client reuses its buffer
	go func() {
		res := m.runCommand(name, payload)
		body, _ := json.Marshal(res)
		m.client.Publish(m.sc.BaseTopic+"/"+m.dev.Node+"/cmd/"+name+"/result", byte(m.sc.QoS), false, body)
	}()
}

// runCommand runs a command; a panic in a handler becomes a failed result
// instead of ending the agent.
func (m *MQTT) runCommand(name string, payload []byte) (res command.Result) {
	defer func() {
		if x := recover(); x != nil {
			res = command.Result{Message: fmt.Sprintf("%s failed: %v", name, x)}
		}
	}()
	return m.disp.Run(context.Background(), name, payload)
}

// Publish sends discovery (once per connection per metric) then the current state for each metric.
func (m *MQTT) Publish(snap model.Snapshot) error {
	if m.client == nil || !m.client.IsConnected() {
		return fmt.Errorf("mqtt sink not connected; skipping publish for %s", snap.Device.Node)
	}
	if m.disp != nil {
		if err := m.publishControlDiscoveryOnce(snap.Device); err != nil {
			return err
		}
	}
	for _, metric := range snap.Metrics {
		key := discoveryDedupKey(metric)
		m.mu.Lock()
		already := m.discovered[key]
		m.mu.Unlock()
		if !already {
			topic, payload, err := ha.Discovery(snap.Device, metric, m.sc)
			if err != nil {
				return err
			}
			m.client.Publish(topic, byte(m.sc.QoS), true, payload)
			m.mu.Lock()
			m.discovered[key] = true
			m.mu.Unlock()
		}
		stateTopic := ha.StateTopic(m.sc.BaseTopic, snap.Device.Node, metric.Component, metric.Key, metric.Instance)
		m.client.Publish(stateTopic, byte(m.sc.QoS), m.sc.Retain, ha.StateValue(metric))
		if len(metric.Attributes) > 0 {
			body, err := json.Marshal(metric.Attributes)
			if err != nil {
				return err
			}
			attrTopic := ha.AttributesTopic(m.sc.BaseTopic, snap.Device.Node, metric.Component, metric.Key, metric.Instance)
			m.client.Publish(attrTopic, byte(m.sc.QoS), m.sc.Retain, body)
		}
	}
	return nil
}

// PublishAgentUpdate publishes the state of the Home Assistant update entity.
//
// It is retained, unlike metric state, because the entity has exactly one
// meaningful value at a time and it changes at most once per release check.
// Without retention Home Assistant would show the entity as unknown from every
// restart until the next check, which is up to the configured interval away.
func (m *MQTT) PublishAgentUpdate(installed, latest, releaseURL string) error {
	if m.client == nil || !m.client.IsConnected() {
		return fmt.Errorf("mqtt sink not connected; skipping agent update state for %s", m.dev.Node)
	}
	body, err := ha.AgentUpdateState(installed, latest, releaseURL)
	if err != nil {
		return err
	}
	m.client.Publish(ha.AgentUpdateTopic(m.sc.BaseTopic, m.dev.Node), byte(m.sc.QoS), true, body)
	return nil
}

// publishControlDiscoveryOnce publishes the command button and update entity
// discovery, once per connection, guarded by the same discovered map used for
// metric discovery (synthetic keys so they never collide with metric keys).
func (m *MQTT) publishControlDiscoveryOnce(dev model.Device) error {
	type entry struct {
		key   string
		build func() (string, []byte, error)
	}
	entries := []entry{
		{key: "cmd|refresh", build: func() (string, []byte, error) { return ha.ButtonDiscovery(dev, m.sc, "refresh", "Refresh") }},
		{key: "cmd|restart", build: func() (string, []byte, error) { return ha.ButtonDiscovery(dev, m.sc, "restart", "Restart") }},
		{key: "cmd|update", build: func() (string, []byte, error) { return ha.UpdateDiscovery(dev, m.sc) }},
	}
	for _, e := range entries {
		m.mu.Lock()
		already := m.discovered[e.key]
		m.mu.Unlock()
		if already {
			continue
		}
		topic, payload, err := e.build()
		if err != nil {
			return err
		}
		m.client.Publish(topic, byte(m.sc.QoS), true, payload)
		m.mu.Lock()
		m.discovered[e.key] = true
		m.mu.Unlock()
	}
	return nil
}

// Purge clears all retained discovery for this host so Home Assistant removes the
// device and every entity — including entities from earlier cycles that are absent
// from the current snapshot (e.g. an unplugged disk or a stopped container). It
// sweeps every retained discovery config topic under this node and clears them,
// also clears the current snapshot's entities and control entities explicitly (in
// case retained delivery is slow), clears the availability topic, then disconnects
// gracefully so the LWT does not republish an offline availability.
func (m *MQTT) Purge(snap model.Snapshot) error {
	if m.client == nil || !m.client.IsConnected() {
		return fmt.Errorf("mqtt sink not connected; cannot purge %s", snap.Device.Node)
	}
	clear := func(topic string) {
		m.client.Publish(topic, byte(m.sc.QoS), true, "").WaitTimeout(2 * time.Second)
	}

	// 1) Sweep: collect every retained discovery config topic for this node. The
	//    node segment is always dev.Node, so this wildcard matches host and
	//    sub-device entities alike, including ones no longer in the snapshot.
	wildcard := m.sc.DiscoveryPrefix + "/+/" + m.dev.Node + "/+/config"
	var mu sync.Mutex
	swept := map[string]bool{}
	tok := m.client.Subscribe(wildcard, byte(m.sc.QoS), func(_ mqtt.Client, msg mqtt.Message) {
		if len(msg.Payload()) == 0 {
			return // already cleared
		}
		mu.Lock()
		swept[msg.Topic()] = true
		mu.Unlock()
	})
	tok.WaitTimeout(2 * time.Second)
	time.Sleep(2 * time.Second) // let the broker deliver retained configs
	m.client.Unsubscribe(wildcard).WaitTimeout(2 * time.Second)
	mu.Lock()
	topics := make([]string, 0, len(swept))
	for t := range swept {
		topics = append(topics, t)
	}
	mu.Unlock()
	for _, t := range topics {
		clear(t)
	}

	// 2) Belt-and-suspenders: clear the current snapshot's entities + control
	//    entities explicitly, in case retained delivery did not surface them.
	for _, metric := range snap.Metrics {
		if topic, _, err := ha.Discovery(snap.Device, metric, m.sc); err == nil {
			clear(topic)
		}
	}
	if m.disp != nil {
		if t, _, err := ha.ButtonDiscovery(snap.Device, m.sc, "refresh", "Refresh"); err == nil {
			clear(t)
		}
		if t, _, err := ha.ButtonDiscovery(snap.Device, m.sc, "restart", "Restart"); err == nil {
			clear(t)
		}
		if t, _, err := ha.UpdateDiscovery(snap.Device, m.sc); err == nil {
			clear(t)
		}
	}

	// 3) The update entity's state is retained too, so clear it or it outlives
	//    the device it described.
	clear(ha.AgentUpdateTopic(m.sc.BaseTopic, m.dev.Node))
	// The Panopticon manifest and maintenance request are retained as well.
	// Cleared only when the integration is on, so a host that never used it
	// sees no new topics.
	if m.panoPurge {
		clear(panopticon.ManifestTopic(m.sc.BaseTopic, m.dev.Node))
		clear(panopticon.MaintenanceTopic(m.sc.BaseTopic, m.dev.Node))
		clear(panopticon.ContainersTopic(m.sc.BaseTopic, m.dev.Node))
		clear(panopticon.StorageTopic(m.sc.BaseTopic, m.dev.Node))
		clear(panopticon.ConfigTopic(m.sc.BaseTopic, m.dev.Node))
		clear(panopticon.SmartStateTopic(m.sc.BaseTopic, m.dev.Node))
		if m.smartComponents != nil {
			for _, c := range m.smartComponents() {
				clear(panopticon.SmartResultTopic(m.sc.BaseTopic, m.dev.Node, c))
			}
		}
	}

	// 4) Availability last, then graceful disconnect (no LWT republish).
	clear(m.availTopic)
	m.client.Disconnect(250)
	return nil
}

// Close publishes offline and disconnects.
func (m *MQTT) Close() error {
	if m.client == nil {
		return nil
	}
	if m.client.IsConnected() {
		tok := m.client.Publish(m.availTopic, byte(m.sc.QoS), true, "offline")
		tok.WaitTimeout(2 * time.Second)
	}
	m.client.Disconnect(250)
	return nil
}
