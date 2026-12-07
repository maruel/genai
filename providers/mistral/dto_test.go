// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for Mistral provider DTOs.

package mistral_test

import (
	"bytes"
	"encoding/json/v2"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/providers/mistral"
)

func TestChatRequest(t *testing.T) {
	t.Parallel()

	t.Run("Init", func(t *testing.T) {
		t.Parallel()

		a, b := mistral.ToolCall{ID: "A", Type: "function"}, mistral.ToolCall{ID: "B", Type: "function"}
		a.Function.Name, a.Function.Arguments = "status", `{"task":3}`
		b.Function.Name, b.Function.Arguments = "status", `{"task":7}`
		ca := genai.Reply{ToolCall: genai.ToolCall{ID: "A", Name: "status", Arguments: `{"task":3}`}}
		cb := genai.Reply{ToolCall: genai.ToolCall{ID: "B", Name: "status", Arguments: `{"task":7}`}}
		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			t.Run("content_before_calls", func(t *testing.T) {
				t.Parallel()

				msgs := genai.Messages{
					genai.NewTextMessage("user"),
					{Replies: []genai.Reply{{Text: "before"}, ca, cb}},
					{ToolCallResults: []genai.ToolCallResult{{ID: "B", Name: "status", Result: "waiting"}, {ID: "A", Name: "status", Result: "running"}}},
				}
				var req mistral.ChatRequest
				if err := req.Init(msgs, "test"); err != nil {
					t.Fatal(err)
				}
				want := []mistral.Message{
					{Role: "user", Content: []mistral.Content{{Type: mistral.ContentText, Text: "user"}}},
					{Role: "assistant", Content: []mistral.Content{{Type: mistral.ContentText, Text: "before"}}, ToolCalls: []mistral.ToolCall{a, b}},
					{Role: "tool", ToolCallID: "B", Name: "status", Content: []mistral.Content{{Type: mistral.ContentText, Text: "waiting"}}},
					{Role: "tool", ToolCallID: "A", Name: "status", Content: []mistral.Content{{Type: mistral.ContentText, Text: "running"}}},
				}
				if diff := cmp.Diff(want, req.Messages); diff != "" {
					t.Fatal(diff)
				}
			})
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("content_after_calls", func(t *testing.T) {
				t.Parallel()

				for _, tc := range []struct {
					name    string
					replies []genai.Reply
				}{
					{"content_after_calls", []genai.Reply{{Text: "before"}, ca, cb, {Text: "after"}}},
				} {
					t.Run(tc.name, func(t *testing.T) {
						t.Parallel()

						msgs := genai.Messages{genai.NewTextMessage("user"), {Replies: tc.replies}}
						before, err := json.Marshal(msgs)
						if err != nil {
							t.Fatal(err)
						}
						var req mistral.ChatRequest
						if err := req.Init(msgs, "test"); err == nil || !strings.Contains(err.Error(), "mistral cannot represent content after a tool call") {
							t.Fatalf("error=%v", err)
						}
						after, err := json.Marshal(msgs)
						if err != nil {
							t.Fatal(err)
						}
						if !bytes.Equal(before, after) {
							t.Fatal("mutated input on rejection")
						}
					})
				}
			})
		})
	})
}

func TestUsageDurationS(t *testing.T) {
	t.Parallel()

	const input = `{"prompt_audio_seconds":2.5}`
	var got mistral.Usage
	if err := json.Unmarshal([]byte(input), &got); err != nil {
		t.Fatal(err)
	}
	if got.PromptAudio != base.DurationS(2.5) {
		t.Errorf("PromptAudio = %v, want 2.5", got.PromptAudio)
	}
	if got.PromptAudio.AsDuration() != 2*time.Second+500*time.Millisecond {
		t.Errorf("PromptAudio.AsDuration() = %v", got.PromptAudio.AsDuration())
	}
}

//nolint:paralleltest // Tests that toggle the process-wide internal.BeLenient run sequentially.
func TestMessageResponse(t *testing.T) {
	t.Run("MarshalJSON", testMessageContentRoundTrip[mistral.MessageResponse])
	t.Run("UnmarshalJSONFrom", testContentDecodePolicy[mistral.MessageResponse])
}

//nolint:paralleltest // Tests that toggle the process-wide internal.BeLenient run sequentially.
func TestMessageDelta(t *testing.T) {
	t.Run("MarshalJSON", testMessageContentRoundTrip[mistral.MessageDelta])
	t.Run("UnmarshalJSONFrom", testContentDecodePolicy[mistral.MessageDelta])
}

func testContentDecodePolicy[T any](t *testing.T) {
	old := internal.BeLenient
	t.Cleanup(func() { internal.BeLenient = old })
	const body = `{"content":[{"type":"text","text":"hi","unknown":true}]}`
	t.Run("valid", func(t *testing.T) {
		internal.BeLenient = false
		var out T
		if err := json.Unmarshal([]byte(body), &out, json.RejectUnknownMembers(false)); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("error", func(t *testing.T) {
		internal.BeLenient = true
		var out T
		if err := json.Unmarshal([]byte(body), &out, json.RejectUnknownMembers(true)); !internal.IsUnknownJSONField(err) {
			t.Fatalf("want unknown field error, got %v", err)
		}
	})
}

func testMessageContentRoundTrip[T any](t *testing.T) {
	t.Run("valid", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			wire string
		}{
			{"chunks", `{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"Checking the result."}],"closed":false},{"type":"text","text":"42"}]}`},
			{"string", `{"role":"assistant","content":"42"}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var msg T
				if err := json.Unmarshal([]byte(tc.wire), &msg); err != nil {
					t.Fatal(err)
				}
				b, err := json.Marshal(msg)
				if err != nil {
					t.Fatal(err)
				}
				var want, got map[string]any
				if err := json.Unmarshal([]byte(tc.wire), &want); err != nil {
					t.Fatal(err)
				}
				if err := json.Unmarshal(b, &got); err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(want["content"], got["content"]); diff != "" {
					t.Fatal(diff)
				}
			})
		}
	})
}

func TestContent(t *testing.T) {
	t.Parallel()

	t.Run("signed_thinking", func(t *testing.T) {
		t.Parallel()

		src := mistral.Content{Type: mistral.ContentThinking, Thinking: []mistral.ThinkingContent{{Type: mistral.ContentText, Text: "verify"}}, Signature: "signed", Closed: new(true)}
		var reply genai.Reply
		if err := src.ToReply(&reply); err != nil {
			t.Fatal(err)
		}
		res := genai.Result{Replies: []genai.Reply{reply}}
		var dst mistral.Content
		if err := dst.FromReply(&res.Replies[0]); err != nil {
			t.Fatal(err)
		}
		if diff := cmp.Diff(src, dst); diff != "" {
			t.Fatal(diff)
		}
	})
}

func TestProcessStream(t *testing.T) {
	t.Parallel()

	chunks := make([]mistral.ChatStreamChunkResponse, 0, 5)
	for _, body := range []string{
		`{"choices":[{"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"first "}],"closed":false}]}}]}`,
		`{"choices":[{"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"block"}],"signature":"one","closed":true}]}}]}`,
		`{"choices":[{"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"second "}],"closed":false}]}}]}`,
		`{"choices":[{"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"block"}],"signature":"two","closed":true}]}}]}`,
		`{"choices":[{"delta":{"content":"answer"}}]}`,
	} {
		var c mistral.ChatStreamChunkResponse
		if err := json.Unmarshal([]byte(body), &c); err != nil {
			t.Fatal(err)
		}
		chunks = append(chunks, c)
	}
	seq, finish := mistral.ProcessStream(slices.Values(chunks))
	var msg genai.Message
	for f := range seq {
		if err := msg.Accumulate(&f); err != nil {
			t.Fatal(err)
		}
	}
	if _, _, err := finish(); err != nil {
		t.Fatal(err)
	}
	var got mistral.Message
	if err := got.From(&msg); err != nil {
		t.Fatal(err)
	}
	want := []mistral.Content{
		{Type: mistral.ContentThinking, Thinking: []mistral.ThinkingContent{{Type: mistral.ContentText, Text: "first block"}}, Signature: "one", Closed: new(true)},
		{Type: mistral.ContentThinking, Thinking: []mistral.ThinkingContent{{Type: mistral.ContentText, Text: "second block"}}, Signature: "two", Closed: new(true)},
		{Type: mistral.ContentText, Text: "answer"},
	}
	if diff := cmp.Diff(want, got.Content); diff != "" {
		t.Fatal(diff)
	}
}
