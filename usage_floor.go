package main

import (
	"bytes"
	"encoding/json"
)

const bytesPerTokenEstimate = 4

// estimatePromptTokens converts a prompt byte length into a conservative token
// estimate (ceil(bytes / 4)). It is used only as a lower bound when oversized
// prompts are staged or trimmed so clients can still track real context size
// and trigger compaction.
func estimatePromptTokens(promptBytes int) int {
	if promptBytes <= 0 {
		return 0
	}
	return (promptBytes + bytesPerTokenEstimate - 1) / bytesPerTokenEstimate
}

// applyPromptUsageFloor raises usage.InputTokens (and TotalTokens accordingly)
// to at least estimatePromptTokens(promptBytes). When upstream already reports
// a higher input token count, usage is left unchanged.
func applyPromptUsageFloor(usage *agyUsage, promptBytes int) {
	if usage == nil {
		return
	}
	floor := estimatePromptTokens(promptBytes)
	if floor <= usage.InputTokens {
		return
	}
	delta := floor - usage.InputTokens
	usage.InputTokens = floor
	if usage.TotalTokens > 0 {
		usage.TotalTokens += delta
	} else {
		usage.TotalTokens = usage.InputTokens + usage.OutputTokens
	}
}

// chatRequestBytes returns an approximate UTF-8 byte size of the text and tool
// definitions in a client request, excluding binary/base64 media blocks.
func chatRequestBytes(req chatCompletionRequest) int {
	total := 0
	for _, msg := range req.Messages {
		total += len(msg.Role) + len(msg.Name) + len(msg.ToolCallID)
		total += chatMessageContentBytes(msg.Content)
		total += len(bytes.TrimSpace(msg.ToolCalls))
	}
	for _, tool := range req.Tools {
		total += len(bytes.TrimSpace(tool))
	}
	return total
}

func chatMessageContentBytes(raw json.RawMessage) int {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return 0
	}
	if raw[0] == '"' {
		var s string
		if json.Unmarshal(raw, &s) == nil {
			return len(s)
		}
		return len(raw)
	}
	if raw[0] == '[' {
		var parts []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}
		if json.Unmarshal(raw, &parts) == nil {
			total := 0
			for _, part := range parts {
				total += len(part.Text)
			}
			return total
		}
	}
	return len(raw)
}
