// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for client_internal.go

package openairesponses

import (
	"bytes"
	"encoding/json/v2"
	"iter"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/internaltest"
)

func TestProcessStream(t *testing.T) {
	t.Parallel()

	t.Run("metadata", func(t *testing.T) {
		t.Parallel()

		chunks := iter.Seq[ResponseStreamChunkResponse](func(yield func(ResponseStreamChunkResponse) bool) {
			for _, p := range []ResponseStreamChunkResponse{
				{Type: "response.metadata"},
				{Type: ResponseOutputTextDelta, Delta: "hello"},
				{Type: ResponseCompleted},
			} {
				if !yield(p) {
					return
				}
			}
		})
		fragments, finish := ProcessStream(chunks)
		var text strings.Builder
		for f := range fragments {
			text.WriteString(f.Text)
		}
		if _, _, err := finish(); err != nil {
			t.Fatal(err)
		}
		if text.String() != "hello" {
			t.Fatalf("text = %q", text.String())
		}
	})
}

func TestResponse(t *testing.T) {
	t.Parallel()

	t.Run("accessPrograms", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name string
			raw  string
			want CyberAccessProgram
		}{
			{name: "red", raw: `{"cyber":"daybreak_red"}`, want: CyberAccessProgramDaybreakRed},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				var got Response
				if err := internal.UnmarshalJSON([]byte(`{"access_programs":`+tc.raw+`}`), &got); err != nil {
					t.Fatal(err)
				}
				if tc.want == "" {
					if got.AccessPrograms != nil {
						t.Fatalf("access programs = %+v, want nil", got.AccessPrograms)
					}
				} else if got.AccessPrograms == nil || got.AccessPrograms.Cyber != tc.want {
					t.Fatalf("access programs = %+v, want %q", got.AccessPrograms, tc.want)
				}
			})
		}
	})
	t.Run("Init", func(t *testing.T) {
		t.Parallel()

		msgs := genai.Messages{genai.NewTextMessage("hello")}
		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			store := false
			var r Response
			opt := &GenOptionText{
				ServiceTier:          ServiceTierFast,
				Truncation:           TruncationAuto,
				PromptCacheKey:       "cache-key",
				PromptCacheRetention: "24h",
				SafetyIdentifier:     "user-1",
				Metadata:             map[string]string{"env": "test"},
				MaxToolCalls:         3,
				Verbosity:            VerbosityLow,
				Store:                &store,
				Include:              []string{IncludeReasoningEncryptedContent},
			}
			if err := r.Init(msgs, "gpt-5", opt); err != nil {
				t.Fatal(err)
			}
			if r.ServiceTier != ServiceTierFast || r.Truncation != string(TruncationAuto) || r.PromptCacheKey != "cache-key" || r.PromptCacheRetention != "24h" || r.SafetyIdentifier != "user-1" || r.MaxToolCalls != 3 || r.Text.Verbosity != VerbosityLow || r.Store || len(r.Include) != 1 || r.Include[0] != IncludeReasoningEncryptedContent {
				t.Fatalf("unexpected request fields: %+v", r)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for _, tc := range []struct {
				name string
				opt  *GenOptionText
			}{
				{"truncation", &GenOptionText{Truncation: "invalid"}},
				{"verbosity", &GenOptionText{Verbosity: "invalid"}},
				{"max_tool_calls", &GenOptionText{MaxToolCalls: -1}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					var r Response
					if err := r.Init(msgs, "gpt-5", tc.opt); err == nil {
						t.Fatal("expected validation error")
					}
				})
			}
		})
	})
}

func TestResponseChronology(t *testing.T) {
	t.Parallel()

	msgs := genai.Messages{
		genai.NewTextMessage("first"),
		genai.NewTextMessage("correction"),
		{Replies: []genai.Reply{
			{Reasoning: "output-only summary"},
			{Text: "before"},
			{ToolCall: genai.ToolCall{ID: "A", Name: "status", Arguments: `{"task":3}`}},
			{Text: "between"},
			{ToolCall: genai.ToolCall{ID: "B", Name: "status", Arguments: `{"task":7}`}},
			{Text: "after"},
		}},
		genai.NewTextMessage("intervening"),
		{ToolCallResults: []genai.ToolCallResult{{ID: "B", Name: "status", Result: "waiting"}}},
		{ToolCallResults: []genai.ToolCallResult{{ID: "A", Name: "status", Result: "running"}}},
	}
	t.Run("full_history", func(t *testing.T) {
		t.Parallel()

		before, err := json.Marshal(msgs)
		if err != nil {
			t.Fatal(err)
		}
		var req Response
		if err := req.Init(msgs, "test"); err != nil {
			t.Fatal(err)
		}
		if len(req.Input) != 10 {
			t.Fatalf("input count=%d want=10", len(req.Input))
		}
		for _, tc := range []struct {
			idx        int
			text, role string
		}{
			{0, "first", "user"}, {1, "correction", "user"}, {2, "before", "assistant"},
			{4, "between", "assistant"}, {6, "after", "assistant"}, {7, "intervening", "user"},
		} {
			m := &req.Input[tc.idx]
			wantType := ContentInputText
			if tc.role == "assistant" {
				wantType = ContentOutputText
			}
			if len(m.Content) != 1 || m.Content[0].Type != wantType {
				t.Fatalf("input[%d] content = %+v", tc.idx, m.Content)
			}
			if m.Role != tc.role || len(m.Content) != 1 || m.Content[0].Text != tc.text {
				t.Fatalf("input[%d]=%+v", tc.idx, m)
			}
		}
		if req.Input[3].CallID != "A" || req.Input[3].Name != "status" || req.Input[3].Arguments != `{"task":3}` || req.Input[5].CallID != "B" || req.Input[5].Arguments != `{"task":7}` {
			t.Fatalf("calls reordered or changed: %+v", req.Input)
		}
		if req.Input[8].CallID != "B" || req.Input[8].Output != "waiting" || req.Input[9].CallID != "A" || req.Input[9].Output != "running" {
			t.Fatalf("results changed: %+v", req.Input)
		}
		c := &Client{impl: base.Provider[*ErrorResponse, *Response, *Response, ResponseStreamChunkResponse]{ProviderBase: base.ProviderBase[*ErrorResponse]{Model: "test"}}}
		internaltest.CleanupCloser(t, c)
		w := &WebSocketConn{client: c}
		ws, err := w.buildRequest(msgs)
		if err != nil {
			t.Fatal(err)
		}
		if ws.PreviousResponseID != "" {
			t.Fatalf("invented previous response ID: %q", ws.PreviousResponseID)
		}
		if diff := cmp.Diff(req.Input, ws.Input); diff != "" {
			t.Fatal(diff)
		}
		after, err := json.Marshal(msgs)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(before, after) {
			t.Fatal("mutated input")
		}
	})
	t.Run("bookkeeping_only", func(t *testing.T) {
		t.Parallel()

		in := genai.Messages{{Replies: []genai.Reply{{Text: "text", Opaque: map[string]any{opaqueResponseID: "resp", opaqueSentMsgs: float64(0)}}, emitMeta("resp", 0)}}}
		got := deltaMessages(in, 0)
		if len(got) != 1 || len(got[0].Replies) != 1 || got[0].Replies[0].Opaque != nil {
			t.Fatalf("got=%+v", got)
		}
		if len(in[0].Replies[0].Opaque) != 2 || len(in[0].Replies) != 2 {
			t.Fatal("mutated bookkeeping")
		}
	})
	t.Run("unsupported_metadata", func(t *testing.T) {
		t.Parallel()

		for _, reply := range []genai.Reply{
			{Text: "text"}, {Reasoning: "summary"},
			{ToolCall: genai.ToolCall{ID: "A", Name: "status", Arguments: `{}`}}, {},
		} {
			reply.Opaque = map[string]any{opaqueResponseID: "resp", opaqueSentMsgs: float64(0), "signature": []byte("preserve")}
			in := genai.Messages{{Replies: []genai.Reply{reply}}}
			got := deltaMessages(in, 0)
			if len(got) != 1 || len(got[0].Replies[0].Opaque) != 1 || len(in[0].Replies[0].Opaque) != 3 {
				t.Fatal("lost metadata or mutated input")
			}
			var req Response
			if err := req.Init(got, "test"); err == nil {
				t.Fatal("silently accepted unsupported metadata")
			}
		}
	})
}

func TestResponseStructuralValidationBeforeDelta(t *testing.T) {
	t.Parallel()

	msgs := genai.Messages{
		{Requests: []genai.Request{{Text: "invalid union"}}, Replies: []genai.Reply{{Text: "assistant"}}},
		{Replies: []genai.Reply{emitMeta("resp_previous", 1)}},
		genai.NewTextMessage("new valid delta"),
	}
	c := &Client{}
	internaltest.CleanupCloser(t, c)
	if _, err := c.GenSync(t.Context(), msgs); err == nil || !strings.Contains(err.Error(), "exactly one") {
		t.Fatalf("GenSync error=%v", err)
	}
	fragments, finish := c.GenStream(t.Context(), msgs)
	for range fragments {
	}
	if _, err := finish(); err == nil || !strings.Contains(err.Error(), "exactly one") {
		t.Fatalf("GenStream error=%v", err)
	}
	w := &WebSocketConn{client: c}
	if _, err := w.buildRequest(msgs); err == nil || !strings.Contains(err.Error(), "exactly one") {
		t.Fatalf("WebSocket error=%v", err)
	}
}
