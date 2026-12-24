package upstream

import (
	"math/rand/v2"
	"net/http"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

func newSessionCluster(t *testing.T, slack string, n int) (*cluster, []*endpoint) {
	t.Helper()
	t.Setenv(keepSessionEnv, slack)
	endpoints := loadAwareEndpoints(n)
	c := &cluster{balancer: newBalancer("m-"+t.Name(), LBLoadAware, rand.New(rand.NewPCG(1, 2)))}
	c.hosts.Store(newHostSet(endpoints))
	return c, endpoints
}

func queues(depths ...int64) fakeTelemetry {
	telemetry := fakeTelemetry{}
	for i, depth := range depths {
		name := string(rune('a' + i))
		telemetry[telemetryID(name)] = observation(name, depth)
	}
	return telemetry
}

func TestSessionStaysWithinTheSlack(t *testing.T) {
	c, _ := newSessionCluster(t, "4", 2)
	pick := func(session string, telemetry fakeTelemetry) string {
		return c.pickForSession(session, nil, telemetry).spec.Name
	}
	if got := pick("s", queues(0, 1)); got != "a" {
		t.Fatalf("first pick = %s, want the lighter a", got)
	}
	if got := pick("s", queues(5, 1)); got != "a" {
		t.Fatalf("a is 4 above b: picked %s, want the session to stay on a", got)
	}
	if got := pick("other", queues(5, 1)); got != "b" {
		t.Fatalf("a new session went to %s, want the lighter b", got)
	}
	if got := pick("s", queues(6, 1)); got != "b" {
		t.Fatalf("a is 5 above b: picked %s, want the session to move", got)
	}
	if got := pick("s", queues(1, 5)); got != "b" {
		t.Fatalf("after the move: picked %s, want the session to stay on b", got)
	}
	for outcome, want := range map[string]float64{
		loadAwareSessionKept: 2, loadAwareSessionMoved: 1, loadAwareTelemetry: 2,
	} {
		counter := metrics.UpstreamLoadAwarePicksTotal.WithLabelValues("m-"+t.Name(), outcome)
		if got := testutil.ToFloat64(counter); got != want {
			t.Errorf("picks counted as %s = %v, want %v", outcome, got, want)
		}
	}
}

func TestSessionLeavesAnEndpointItCannotUse(t *testing.T) {
	c, endpoints := newSessionCluster(t, "1000000", 3)
	c.pickForSession("s", nil, queues(0, 9, 9))
	if got := c.pickForSession("s", nil, queues(50, 9, 10)); got != endpoints[0] {
		t.Fatalf("picked %s, want a very large slack to keep a", got.spec.Name)
	}
	if got := c.pickForSession("s", endpoints[:1], queues(0, 9, 10)); got != endpoints[1] {
		t.Fatalf("a retry picked %s, want b: the call has tried a", got.spec.Name)
	}
	if got := c.pickForSession("s", nil, queues(0, 9, 9)); got != endpoints[1] {
		t.Fatalf("after the retry: picked %s, want the session to stay on b", got.spec.Name)
	}
	c.hosts.Store(newHostSet(endpoints[2:]))
	if got := c.pickForSession("s", nil, queues(0, 0, 9)); got != endpoints[2] {
		t.Fatalf("picked %s, want c: b is out of the host set", got.spec.Name)
	}
}

func TestSessionKeeperIsOffWithoutTheVariable(t *testing.T) {
	c, _ := newSessionCluster(t, "", 2)
	if c.balancer.(*loadAware).sessions != nil {
		t.Fatal("the session keeper is on without its variable")
	}
	c.pickForSession("s", nil, queues(0, 1))
	if got := c.pickForSession("s", nil, queues(2, 1)).spec.Name; got != "b" {
		t.Fatalf("picked %s, want plain load_aware to take the lighter b", got)
	}
}

func TestSessionOfReadsAnyHeaderCase(t *testing.T) {
	for _, name := range []string{"x-session-id", "X-Session-Id", "X-Session-ID"} {
		if got := sessionOf(http.Header{name: {"s-1"}}); got != "s-1" {
			t.Errorf("sessionOf(%s) = %q, want s-1", name, got)
		}
	}
	if got := sessionOf(http.Header{"X-Request-Id": {"r-1"}}); got != "" {
		t.Errorf("sessionOf without the header = %q, want none", got)
	}
}
