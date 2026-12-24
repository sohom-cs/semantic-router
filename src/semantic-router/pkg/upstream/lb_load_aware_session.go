package upstream

import (
	"fmt"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

// Experiment for #6871, not meant for main: load_aware keeps a session on the
// replica of its last request, where its prefix is cached.
//
// SR_LOAD_AWARE_KEEP_SESSION=N turns it on. A session stays while its replica
// scores at most N above the lightest one, and moves to that one otherwise. A
// very large N keeps it for as long as the replica is healthy. When the
// variable is unset, load_aware picks as it does without this file.
const keepSessionEnv = "SR_LOAD_AWARE_KEEP_SESSION"

// Pick outcomes next to those of load_aware. A pick for a new session, or one
// whose replica is the lightest anyway, still counts as loadAwareTelemetry.
const (
	// loadAwareSessionKept is a pick that load alone would have sent elsewhere.
	loadAwareSessionKept = "session_kept"
	// loadAwareSessionMoved is a session that left its replica.
	loadAwareSessionMoved = "session_moved"
)

const (
	maxKeptSessions = 100_000
	keptSessionTTL  = time.Hour
)

type keptSession struct {
	host *endpoint
	used time.Time
}

// sessionKeeper remembers which endpoint served each session last.
type sessionKeeper struct {
	slack int64

	mu   sync.Mutex
	last map[string]keptSession
}

// newSessionKeeper returns nil when the experiment is off. It panics on a value
// it cannot read, so that a mistyped arm does not run as plain load_aware.
func newSessionKeeper(value string) *sessionKeeper {
	if value == "" {
		return nil
	}
	slack, err := strconv.ParseInt(value, 10, 64)
	if err != nil || slack < 0 {
		panic(fmt.Sprintf("%s=%q: want a number of requests, 0 or more", keepSessionEnv, value))
	}
	return &sessionKeeper{slack: slack, last: map[string]keptSession{}}
}

func (k *sessionKeeper) get(session string) *endpoint {
	k.mu.Lock()
	defer k.mu.Unlock()
	return k.last[session].host
}

func (k *sessionKeeper) set(session string, host *endpoint) {
	k.mu.Lock()
	defer k.mu.Unlock()
	now := time.Now()
	if len(k.last) >= maxKeptSessions {
		for id, kept := range k.last {
			if now.Sub(kept.used) > keptSessionTTL {
				delete(k.last, id)
			}
		}
		if len(k.last) >= maxKeptSessions {
			clear(k.last)
		}
	}
	k.last[session] = keptSession{host: host, used: now}
}

// sessionOf reads the client's x-session-id header, whatever its case.
func sessionOf(header http.Header) string {
	for name, values := range header {
		if len(values) > 0 && strings.EqualFold(name, headers.XSessionID) {
			return values[0]
		}
	}
	return ""
}

// pickForSession is pickAvoiding for a request of a session.
func (c *cluster) pickForSession(session string, tried []*endpoint, telemetry TelemetryReader) *endpoint {
	balancer, ok := c.balancer.(*loadAware)
	if !ok || balancer.sessions == nil || session == "" {
		return c.pickAvoiding(tried, telemetry)
	}
	return balancer.pickKeeping(session, c.hosts.Load(), telemetry, tried)
}

// pickKeeping picks by load, but leaves the session on its last endpoint while
// that one scores at most slack above the pick. A retry does not go back to an
// endpoint the call has tried.
func (b *loadAware) pickKeeping(session string, set *hostSet, telemetry TelemetryReader, tried []*endpoint) *endpoint {
	last := b.sessions.get(session)
	if len(set.hosts) <= 1 || last == nil {
		return b.keep(session, b.pickAvoiding(set, telemetry, tried))
	}
	lightest, outcome := b.pickByTelemetryAvoiding(set, telemetry, tried)
	if lightest == nil {
		// No load to compare: pickAvoiding counts the reason and falls back.
		return b.keep(session, b.pickAvoiding(set, telemetry, tried))
	}
	ep := lightest
	if last != lightest {
		outcome = loadAwareSessionMoved
		if slices.Contains(set.hosts, last) && !slices.Contains(tried, last) && b.within(last, lightest, telemetry) {
			ep, outcome = last, loadAwareSessionKept
		}
	}
	metrics.RecordUpstreamLoadAwarePick(b.cluster, outcome)
	return b.keep(session, ep)
}

// within reports whether last may keep a session that lightest would get.
func (b *loadAware) within(last, lightest *endpoint, telemetry TelemetryReader) bool {
	own, eligible, reason := b.score(last, telemetry)
	if !eligible || reason != "" {
		return false
	}
	least, _, reason := b.score(lightest, telemetry)
	return reason == "" && own-least <= b.sessions.slack
}

func (b *loadAware) keep(session string, ep *endpoint) *endpoint {
	if ep != nil {
		b.sessions.set(session, ep)
	}
	return ep
}
