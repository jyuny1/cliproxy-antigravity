package main

import "testing"

func TestEmptyCompletionEligibility(t *testing.T) {
	for _, tt := range []struct {
		reason, kind string
		want         bool
	}{
		{"end_turn", "agent_thought_chunk", true}, {"end_turn", "tool_call", false}, {"end_turn", "tool_call_update", false}, {"end_turn", "session/request_permission", false}, {"max_tokens", "", false}, {"", "", false}, {"refusal", "", false}, {"cancelled", "", false},
	} {
		c := acpCompletion{stop: tt.reason}
		c.observe(acpUpdate{Kind: tt.kind, Text: "private"})
		if c.canContinue() != tt.want {
			t.Errorf("%+v", tt)
		}
		if tt.want && c.thoughtBytes != 7 {
			t.Fatal("missing thought count")
		}
	}
}

func TestEmptyCompletionDeniedPermissionEligibility(t *testing.T) {
	c := acpCompletion{stop: "end_turn", thoughtBytes: 1136, calls: 1, updates: 1, permissions: 1}
	if !c.canContinueAfterDeniedPermission(false) {
		t.Fatal("expected continuation when permission was denied and skipPermissions=false")
	}
	if c.canContinueAfterDeniedPermission(true) {
		t.Fatal("must not continue when skipPermissions=true")
	}
	if (acpCompletion{stop: "end_turn", calls: 2, permissions: 1}).canContinueAfterDeniedPermission(false) {
		t.Fatal("must not continue when unguarded tool calls exceeded permissions")
	}
	if (acpCompletion{stop: "end_turn", calls: 1, permissions: 0}).canContinueAfterDeniedPermission(false) {
		t.Fatal("must not continue when no permission was requested")
	}
	if (acpCompletion{stop: "max_tokens", calls: 1, permissions: 1}).canContinueAfterDeniedPermission(false) {
		t.Fatal("must not continue on non-end_turn stop reason")
	}
	if got := emptyRepairPrompt(agyOptions{HasTools: true}, true); got == "" || got == emptyRepairPrompt(agyOptions{HasTools: true}, false) {
		t.Fatalf("expected dedicated denied-permission prompt, got %q", got)
	}
}
