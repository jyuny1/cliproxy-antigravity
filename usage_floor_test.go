package main

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestEstimatePromptTokens(t *testing.T) {
	cases := []struct {
		bytes int
		want  int
	}{
		{-10, 0},
		{0, 0},
		{1, 1},
		{4, 1},
		{5, 2},
		{160000, 40000},
		{6656980, 1664245},
	}
	for _, tc := range cases {
		if got := estimatePromptTokens(tc.bytes); got != tc.want {
			t.Errorf("estimatePromptTokens(%d) = %d, want %d", tc.bytes, got, tc.want)
		}
	}
}

func TestApplyPromptUsageFloor(t *testing.T) {
	t.Run("raises understated staged usage", func(t *testing.T) {
		u := agyUsage{
			InputTokens:     60787,
			OutputTokens:    1200,
			ThinkingTokens:  500,
			CacheReadTokens: 57843,
			TotalTokens:     61987,
		}
		applyPromptUsageFloor(&u, 6656980)
		if u.InputTokens != 1664245 {
			t.Fatalf("InputTokens = %d, want 1664245", u.InputTokens)
		}
		if u.OutputTokens != 1200 {
			t.Fatalf("OutputTokens = %d, want 1200", u.OutputTokens)
		}
		if u.CacheReadTokens != 57843 {
			t.Fatalf("CacheReadTokens = %d, want 57843", u.CacheReadTokens)
		}
		if u.TotalTokens != 1665445 {
			t.Fatalf("TotalTokens = %d, want 1665445", u.TotalTokens)
		}

		oa := openAIUsage(u)
		if oa["prompt_tokens"] != 1664245 || oa["total_tokens"] != 1665445 {
			t.Fatalf("openAIUsage = %#v", oa)
		}
		gm := geminiUsageMetadata(oa)
		if gm["promptTokenCount"] != 1664245 || gm["totalTokenCount"] != 1665445 {
			t.Fatalf("geminiUsageMetadata = %#v", gm)
		}
	})

	t.Run("preserves higher upstream usage", func(t *testing.T) {
		u := agyUsage{
			InputTokens:  50000,
			OutputTokens: 300,
			TotalTokens:  50300,
		}
		applyPromptUsageFloor(&u, 160000) // floor = 40000 < 50000
		if u.InputTokens != 50000 || u.TotalTokens != 50300 {
			t.Fatalf("usage unexpectedly changed: %+v", u)
		}
	})

	t.Run("handles zero total tokens and nil usage", func(t *testing.T) {
		applyPromptUsageFloor(nil, 1000)
		u := agyUsage{OutputTokens: 42}
		applyPromptUsageFloor(&u, 400)
		if u.InputTokens != 100 || u.TotalTokens != 142 {
			t.Fatalf("usage = %+v, want InputTokens=100 TotalTokens=142", u)
		}
	})
}

func TestChatRequestBytesIgnoresBinaryMedia(t *testing.T) {
	base64Blob := strings.Repeat("A", 100000)
	multimodal, _ := json.Marshal([]map[string]any{
		{"type": "text", "text": "describe this image"},
		{"type": "image_url", "image_url": map[string]string{"url": "data:image/png;base64," + base64Blob}},
	})
	req := chatCompletionRequest{
		Messages: []chatMessage{
			{Role: "user", Content: multimodal},
		},
		Tools: []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"read"}}`)},
	}
	got := chatRequestBytes(req)
	if got > 1000 {
		t.Fatalf("chatRequestBytes = %d, expected base64 image payload to be excluded", got)
	}
	if got < len("describe this image") {
		t.Fatalf("chatRequestBytes = %d, expected text content to be counted", got)
	}
}

func TestACPPlanUsageFloorBytes(t *testing.T) {
	bigText, _ := json.Marshal(strings.Repeat("x", 400000))
	req := chatCompletionRequest{
		Messages: []chatMessage{{Role: "user", Content: bigText}},
	}
	conv := &acpConv{sessionID: "s1"}

	// Normal inline turn: no floor.
	normal := &acpPlan{chatReq: req, fullPromptBytes: 400050}
	if got := normal.usageFloorBytes(conv); got != 0 {
		t.Fatalf("normal usageFloorBytes = %d, want 0", got)
	}

	// Hybrid handoff: fullPromptBytes (400050) > stagedBytes (250000).
	hybrid := &acpPlan{chatReq: req, fullPromptBytes: 400050, stagedBytes: 250000}
	if got := hybrid.usageFloorBytes(conv); got != 400050 {
		t.Fatalf("hybrid usageFloorBytes = %d, want 400050", got)
	}

	// Trimmed prompt: uses fullPromptBytes.
	trimmed := &acpPlan{chatReq: req, fullPromptBytes: 400050, trimmed: true}
	if got := trimmed.usageFloorBytes(conv); got != 400050 {
		t.Fatalf("trimmed usageFloorBytes = %d, want 400050", got)
	}

	// Reused follow-up after a previously staged session: stagedBytes is 0, but conv.staged is true.
	stagedConv := &acpConv{sessionID: "s2", staged: true}
	followUp := &acpPlan{chatReq: req, reuse: stagedConv}
	if got := followUp.usageFloorBytes(stagedConv); got < 400000 {
		t.Fatalf("reused staged followUp usageFloorBytes = %d, want >= 400000", got)
	}

	// Fallback to a brand-new inline session (conv != reuse): no floor if new session wasn't staged.
	freshConv := &acpConv{sessionID: "s3"}
	if got := followUp.usageFloorBytes(freshConv); got != 0 {
		t.Fatalf("fallback inline usageFloorBytes = %d, want 0", got)
	}
}

func TestRetainConvPropagatesStagedFlag(t *testing.T) {
	t.Cleanup(func() {
		acpConvs.Lock()
		acpConvs.m = map[string]*acpConv{}
		acpConvs.Unlock()
	})
	fakeClient := &acpClient{dead: make(chan struct{})}
	c1 := &acpConv{client: fakeClient, sessionID: "s1"}
	p1 := &acpPlan{
		scope:       "test-scope",
		messages:    []chatMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}},
		stagedBytes: 200000,
	}
	p1.retainConv(c1, "ok", nil, false)
	if !c1.staged {
		t.Fatalf("expected c1.staged to be true after staged turn")
	}

	// Follow-up reusing c1 with stagedBytes == 0 must preserve c1.staged == true.
	p2 := &acpPlan{
		scope:    "test-scope",
		messages: []chatMessage{{Role: "user", Content: json.RawMessage(`"next"`)}},
		reuse:    c1,
	}
	p2.retainConv(c1, "ok2", nil, false)
	if !c1.staged {
		t.Fatalf("expected c1.staged to remain true after reused follow-up")
	}

	// Normal inline turn must keep staged == false.
	c2 := &acpConv{client: fakeClient, sessionID: "s2"}
	p3 := &acpPlan{
		scope:    "test-scope-2",
		messages: []chatMessage{{Role: "user", Content: json.RawMessage(`"hello"`)}},
	}
	p3.retainConv(c2, "world", nil, false)
	if c2.staged {
		t.Fatalf("expected c2.staged to remain false for normal inline turn")
	}
}
