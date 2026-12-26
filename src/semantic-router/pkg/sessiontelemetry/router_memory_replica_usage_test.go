package sessiontelemetry

import (
	"testing"
	"time"
)

// anotherRouterRecordsATurn writes the session's next turn to the shared store
// the way a second Router does, with the usage that Router has seen.
func anotherRouterRecordsATurn(t *testing.T, store *casSessionStateStore, sessionID, model string, prompt int64, at time.Time) {
	t.Helper()
	next := store.snapshot(t, sessionID)
	next.TurnCount++
	next.CurrentModel = model
	next.CumulativePromptTokens += prompt
	next.LastSeen = at
	if err := store.Merge(next, routerMemoryTTL); err != nil {
		t.Fatalf("other Router's turn: %v", err)
	}
}

// A turn's usage arrives when its answer ends, often after another Router has
// recorded the session's next turn. It must still count: in the shared store,
// and in the memory this Router reads back.
func TestUsageCountsAfterAnotherRoutersLaterTurn(t *testing.T) {
	const sessionID = "overlapping-turns"
	ResetRouterSessionMemoryForTesting()
	store := newCASSessionStateStore()
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	start := time.Now().Add(-time.Minute)
	RecordSessionDecision(SessionDecisionParams{SessionID: sessionID, SelectedModel: "model-a", Timestamp: start})
	anotherRouterRecordsATurn(t, store, sessionID, "model-b", 300, start.Add(10*time.Second))

	RecordSessionUsage(SessionUsageParams{
		SessionID: sessionID, Model: "model-a",
		PromptTokens: 1000, CachedPromptTokens: 800, CompletionTokens: 200, Cost: 0.5,
		CacheReported: true, Timestamp: start.Add(20 * time.Second),
	})

	local, ok := GetRouterSessionSnapshot(sessionID, start.Add(21*time.Second))
	if !ok {
		t.Fatal("session is missing")
	}
	for name, got := range map[string]RouterSessionSnapshot{"shared store": store.snapshot(t, sessionID), "this Router": local} {
		if got.CumulativePromptTokens != 1300 || got.CumulativeCompletionTokens != 200 || got.CumulativeCost != 0.5 {
			t.Errorf("%s: prompt %d, completion %d, cost %v; want both turns counted: 1300, 200, 0.5",
				name, got.CumulativePromptTokens, got.CumulativeCompletionTokens, got.CumulativeCost)
		}
		if got.LastCacheReceipt == nil || got.LastCacheReceipt.Usage.CachedInputTokens != 800 {
			t.Errorf("%s: cache receipt %+v, want the one of the answer that just ended", name, got.LastCacheReceipt)
		}
		if got.CurrentModel != "model-b" || got.TurnCount != 2 {
			t.Errorf("%s: model %q at turn %d, want the later turn's model-b at 2", name, got.CurrentModel, got.TurnCount)
		}
	}
}

// The outcome of a turn that ends late feeds the progress gate of every Router,
// and the later turn keeps the session's model.
func TestTurnOutcomeCountsAfterAnotherRoutersLaterTurn(t *testing.T) {
	const sessionID = "overlapping-outcomes"
	ResetRouterSessionMemoryForTesting()
	store := newCASSessionStateStore()
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	start := time.Now().Add(-time.Minute)
	RecordSessionDecision(SessionDecisionParams{SessionID: sessionID, SelectedModel: "model-a", Timestamp: start})
	anotherRouterRecordsATurn(t, store, sessionID, "model-b", 300, start.Add(10*time.Second))

	RecordTurnOutcome(sessionID, TurnOutcome{RequestID: "late", Model: "model-a", Category: TurnRegression}, start.Add(20*time.Second))

	got := store.snapshot(t, sessionID)
	if len(got.RecentOutcomes) != 1 || got.RecentOutcomes[0].RequestID != "late" {
		t.Errorf("outcomes %+v, want the late turn's", got.RecentOutcomes)
	}
	if got.CurrentModel != "model-b" || got.TurnCount != 2 {
		t.Errorf("model %q at turn %d, want the later turn's model-b at 2", got.CurrentModel, got.TurnCount)
	}
}

// A Router that has no entry for the session yet adds an answer's usage to the
// totals the others recorded.
func TestUsageOnAColdRouterAddsToTheSharedTotals(t *testing.T) {
	const sessionID = "cold-router"
	ResetRouterSessionMemoryForTesting()
	store := newCASSessionStateStore()
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	now := time.Now()
	seed := RouterSessionSnapshot{SessionID: sessionID, CurrentModel: "model-a", TurnCount: 3, CumulativePromptTokens: 5000, LastSeen: now.Add(-time.Minute)}
	if err := store.Save(seed, routerMemoryTTL); err != nil {
		t.Fatalf("seed: %v", err)
	}

	RecordSessionUsage(SessionUsageParams{SessionID: sessionID, Model: "model-a", PromptTokens: 1000, Timestamp: now})

	if got := store.snapshot(t, sessionID); got.CumulativePromptTokens != 6000 || got.TurnCount != 3 {
		t.Fatalf("prompt %d at turn %d, want 6000 at 3", got.CumulativePromptTokens, got.TurnCount)
	}
}
