package sink

import (
	"fmt"
	"time"

	mqtt "github.com/eclipse/paho.mqtt.golang"

	"github.com/giovi321/server-status/internal/config"
)

// PublishOnce connects to one MQTT broker, publishes a single message and
// disconnects. It sets no last will and uses its own client id, so a CLI
// call never displaces or marks offline the agent running on the same host.
func PublishOnce(sc config.SinkConfig, clientID, topic string, payload []byte, retained bool) error {
	opts := mqtt.NewClientOptions().
		AddBroker(fmt.Sprintf("tcp://%s:%d", sc.Host, sc.Port)).
		SetClientID(clientID).
		SetAutoReconnect(false)
	if sc.Username != "" {
		opts.SetUsername(sc.Username).SetPassword(sc.Password)
	}
	c := mqtt.NewClient(opts)
	tok := c.Connect()
	if !tok.WaitTimeout(10 * time.Second) {
		return fmt.Errorf("mqtt connect timeout to %s:%d", sc.Host, sc.Port)
	}
	if err := tok.Error(); err != nil {
		return err
	}
	defer c.Disconnect(250)
	// QoS 1 at least: the caller exits right after, and a request that never
	// reached the broker must be reported, not lost.
	qos := byte(sc.QoS)
	if qos < 1 {
		qos = 1
	}
	pt := c.Publish(topic, qos, retained, payload)
	if !pt.WaitTimeout(10 * time.Second) {
		return fmt.Errorf("publish to %s timed out", topic)
	}
	return pt.Error()
}
