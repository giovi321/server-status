package peer

import (
	"context"

	"github.com/giovi321/server-status/internal/model"
)

// PeerCollector publishes the engine's latest peer metrics. It satisfies
// collector.Collector without importing it.
type PeerCollector struct{ e *Engine }

// Name is the metric family.
func (c *PeerCollector) Name() string { return "peer" }

// Available is always true: the engine exists only when the mesh is enabled.
func (c *PeerCollector) Available() bool { return true }

// Collect returns the metrics of the engine's last tick at once.
func (c *PeerCollector) Collect(context.Context) ([]model.Metric, error) {
	if c.e == nil {
		return nil, errNoEngine
	}
	return c.e.Metrics(), nil
}
