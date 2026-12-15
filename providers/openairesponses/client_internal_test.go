// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for client_internal.go

package openairesponses

import (
	"bytes"
	"encoding/base64"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/providers/openaibase"
	"github.com/maruel/httpjson"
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
	t.Run("error_headers", func(t *testing.T) {
		t.Parallel()
		var pkt ResponseStreamChunkResponse
		frame := `{"type":"error","status":429,"error":{"code":"rate_limit_exceeded","message":"slow down","headers":{"retry-after":"30"}}}`
		if err := json.Unmarshal([]byte(frame), &pkt); err != nil {
			t.Fatal(err)
		}
		fragments, finish := ProcessStream(slices.Values([]ResponseStreamChunkResponse{pkt}))
		for f := range fragments {
			t.Errorf("unexpected fragment %v", f)
		}
		_, _, err := finish()
		herr, ok := errors.AsType[*httpjson.Error](err)
		if !ok || herr.StatusCode != http.StatusTooManyRequests || herr.Header.Get("Retry-After") != "30" {
			t.Fatalf("error = %#v, want HTTP 429 with Retry-After", err)
		}
	})
	t.Run("parallel_tool_calls", func(t *testing.T) {
		t.Parallel()
		pkts := []ResponseStreamChunkResponse{
			{Type: ResponseOutputItemAdded, OutputIndex: 0, Item: Message{Type: MessageFunctionCall, ID: "fc_1", CallID: "call_1", Name: "weather"}},
			{Type: ResponseOutputItemAdded, OutputIndex: 1, Item: Message{Type: MessageFunctionCall, ID: "fc_2", CallID: "call_2", Name: "time"}},
			{Type: ResponseOutputItemAdded, OutputIndex: 2, Item: Message{Type: MessageFunctionCall, CallID: "call_3", Name: "fallback_idx"}},
			{Type: ResponseFunctionCallArgumentsDelta, OutputIndex: 1, ItemID: "fc_2", Delta: `{"tz":"UTC"}`},
			{Type: ResponseFunctionCallArgumentsDelta, OutputIndex: 0, ItemID: "fc_1", Delta: `{"city":`},
			{Type: ResponseFunctionCallArgumentsDelta, OutputIndex: 2, Delta: `{"n":1}`},
			{Type: ResponseFunctionCallArgumentsDelta, OutputIndex: 0, ItemID: "fc_1", Delta: `"Paris"}`},
			{Type: ResponseFunctionCallArgumentsDone, OutputIndex: 1, ItemID: "fc_2", Arguments: `{"tz":"UTC"}`},
			{Type: ResponseFunctionCallArgumentsDone, OutputIndex: 2},
			{Type: ResponseFunctionCallArgumentsDone, OutputIndex: 0, ItemID: "fc_1", Arguments: `{"city":"Paris"}`},
			{Type: ResponseCompleted, Response: Response{Output: []Message{
				{Type: MessageFunctionCall, Status: "completed"},
				{Type: MessageFunctionCall, Status: "completed"},
				{Type: MessageFunctionCall, Status: "completed"},
			}}},
		}
		fragments, finish := ProcessStream(slices.Values(pkts))
		var got []genai.ToolCall
		for f := range fragments {
			if !f.ToolCall.IsZero() {
				got = append(got, f.ToolCall)
			}
		}
		u, _, err := finish()
		if err != nil {
			t.Fatal(err)
		}
		if u.FinishReason != genai.FinishedToolCalls {
			t.Fatalf("finish reason = %q, want %q", u.FinishReason, genai.FinishedToolCalls)
		}
		want := []genai.ToolCall{
			{ID: "call_2", Name: "time", Arguments: `{"tz":"UTC"}`},
			{ID: "call_3", Name: "fallback_idx", Arguments: `{"n":1}`},
			{ID: "call_1", Name: "weather", Arguments: `{"city":"Paris"}`},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Fatal(diff)
		}
	})
	t.Run("reasoning_encrypted_content", func(t *testing.T) {
		t.Parallel()
		pkts := []ResponseStreamChunkResponse{
			{Type: ResponseOutputItemAdded, OutputIndex: 0, Item: Message{Type: MessageReasoning, ID: "rs_1"}},
			{Type: ResponseReasoningSummaryTextDelta, OutputIndex: 0, ItemID: "rs_1", Delta: "step "},
			{Type: ResponseReasoningSummaryTextDelta, OutputIndex: 0, ItemID: "rs_1", Delta: "one"},
			{Type: ResponseOutputItemDone, OutputIndex: 0, Item: Message{
				Type:             MessageReasoning,
				ID:               "rs_1",
				EncryptedContent: "enc_payload_1",
				Summary:          []ReasoningSummary{{Type: string(ContentSummaryText), Text: "step one"}},
			}},
			{Type: ResponseOutputItemDone, OutputIndex: 1, Item: Message{
				Type:             MessageReasoning,
				ID:               "rs_2",
				EncryptedContent: "enc_payload_2",
			}},
			{Type: ResponseOutputTextDelta, OutputIndex: 2, Delta: "answer"},
			{Type: ResponseCompleted},
		}
		fragments, finish := ProcessStream(slices.Values(pkts))
		var msg genai.Message
		for f := range fragments {
			if f.IsZero() {
				continue
			}
			if err := msg.Accumulate(&f); err != nil {
				t.Fatal(err)
			}
		}
		if _, _, err := finish(); err != nil {
			t.Fatal(err)
		}
		var req Response
		if err := req.Init(genai.Messages{msg}, "gpt-6-luna"); err != nil {
			t.Fatal(err)
		}
		want := []Message{
			{
				Type:             MessageReasoning,
				ID:               "rs_1",
				EncryptedContent: "enc_payload_1",
				Summary:          []ReasoningSummary{{Type: string(ContentSummaryText), Text: "step one"}},
			},
			{
				Type:             MessageReasoning,
				ID:               "rs_2",
				EncryptedContent: "enc_payload_2",
			},
			{
				Type:    MessageMessage,
				Role:    "assistant",
				Content: []Content{{Type: ContentOutputText, Text: "answer"}},
			},
		}
		if diff := cmp.Diff(want, req.Input); diff != "" {
			t.Fatal(diff)
		}
	})
	t.Run("file_search_and_image_generation", func(t *testing.T) {
		t.Parallel()
		pngBytes := []byte("\x89PNG\r\n\x1a\nfake-png")
		b64 := base64.StdEncoding.EncodeToString(pngBytes)
		pkts := []ResponseStreamChunkResponse{
			{Type: ResponseOutputItemAdded, OutputIndex: 0, Item: Message{Type: MessageFileSearchCall, ID: "fs_1"}},
			{Type: ResponseFileSearchCallInProgress, OutputIndex: 0, ItemID: "fs_1"},
			{Type: ResponseFileSearchCallSearching, OutputIndex: 0, ItemID: "fs_1"},
			{Type: ResponseFileSearchCallCompleted, OutputIndex: 0, ItemID: "fs_1"},
			{Type: ResponseOutputItemDone, OutputIndex: 0, Item: Message{
				Type:    MessageFileSearchCall,
				ID:      "fs_1",
				Status:  "completed",
				Queries: []string{"go json v2"},
				Results: []FileSearchResult{{FileID: "file_1", Filename: "notes.txt", Text: "strict decoding"}},
			}},
			{Type: ResponseOutputItemAdded, OutputIndex: 1, Item: Message{Type: MessageImageGenerationCall, ID: "ig_1"}},
			{Type: ResponseImageGenerationCallInProgress, OutputIndex: 1, ItemID: "ig_1"},
			{Type: ResponseImageGenerationCallGenerating, OutputIndex: 1, ItemID: "ig_1"},
			{Type: ResponseImageGenerationCallPartialImage, OutputIndex: 1, ItemID: "ig_1", PartialImageB64: b64, PartialImageIndex: 0},
			{Type: ResponseImageGenerationCallCompleted, OutputIndex: 1, ItemID: "ig_1"},
			{Type: ResponseOutputItemDone, OutputIndex: 1, Item: Message{
				Type:         MessageImageGenerationCall,
				ID:           "ig_1",
				Status:       "completed",
				OutputFormat: "png",
				Result:       b64,
			}},
			{Type: ResponseCompleted},
		}
		fragments, finish := ProcessStream(slices.Values(pkts))
		var got []genai.Reply
		for f := range fragments {
			if !f.IsZero() {
				got = append(got, f)
			}
		}
		if _, _, err := finish(); err != nil {
			t.Fatal(err)
		}
		if len(got) != 3 {
			t.Fatalf("got %d fragments, want 3: %+v", len(got), got)
		}
		if len(got[0].Citation.Sources) != 1 || got[0].Citation.Sources[0].Type != genai.CitationWebQuery || got[0].Citation.Sources[0].Snippet != "go json v2" {
			t.Fatalf("fragment[0] = %+v", got[0])
		}
		if got[1].Citation.CitedText != "strict decoding" || len(got[1].Citation.Sources) != 1 || got[1].Citation.Sources[0].ID != "file_1" || got[1].Citation.Sources[0].Title != "notes.txt" {
			t.Fatalf("fragment[1] = %+v", got[1])
		}
		if got[2].Doc.Filename != "image.png" || got[2].Doc.Src == nil {
			t.Fatalf("fragment[2] = %+v", got[2])
		}
		data, err := io.ReadAll(got[2].Doc.Src)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(data, pngBytes) {
			t.Fatalf("image bytes = %q, want %q", data, pngBytes)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		t.Run("invalid_image_base64", func(t *testing.T) {
			t.Parallel()
			pkts := []ResponseStreamChunkResponse{
				{Type: ResponseOutputItemDone, OutputIndex: 0, Item: Message{
					Type:   MessageImageGenerationCall,
					Status: "completed",
					Result: "%%%not-base64%%%",
				}},
			}
			fragments, finish := ProcessStream(slices.Values(pkts))
			for range fragments {
			}
			if _, _, err := finish(); err == nil {
				t.Fatal("expected error for invalid base64")
			}
		})
		t.Run("unknown_tool_call_done", func(t *testing.T) {
			t.Parallel()
			pkts := []ResponseStreamChunkResponse{
				{Type: ResponseFunctionCallArgumentsDone, OutputIndex: 0, ItemID: "fc_missing", Arguments: `{}`},
			}
			fragments, finish := ProcessStream(slices.Values(pkts))
			for range fragments {
			}
			if _, _, err := finish(); err == nil {
				t.Fatal("expected error for unknown tool call item")
			}
		})
		t.Run("unclosed_tool_call", func(t *testing.T) {
			t.Parallel()
			pkts := []ResponseStreamChunkResponse{
				{Type: ResponseOutputItemAdded, OutputIndex: 0, Item: Message{Type: MessageFunctionCall, ID: "fc_1", CallID: "call_1", Name: "weather"}},
			}
			fragments, finish := ProcessStream(slices.Values(pkts))
			for range fragments {
			}
			if _, _, err := finish(); err == nil {
				t.Fatal("expected error for unclosed pending tool call")
			}
		})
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
	t.Run("stateless_replay", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			resp := Response{
				Output: []Message{
					{
						Type:             MessageReasoning,
						ID:               "rs_1",
						EncryptedContent: "enc_1",
						Summary:          []ReasoningSummary{{Type: string(ContentSummaryText), Text: "planned tool call"}},
					},
					{
						Type:    MessageMessage,
						Role:    "assistant",
						Phase:   "commentary",
						Content: []Content{{Type: ContentOutputText, Text: "Checking status."}},
					},
					{
						Type:      MessageFunctionCall,
						CallID:    "call_1",
						Name:      "status",
						Arguments: ToolArguments{Text: `{"id":1}`},
					},
					{
						Type:             MessageReasoning,
						ID:               "rs_2",
						EncryptedContent: "enc_2",
					},
					{
						Type:    MessageMessage,
						Role:    "assistant",
						Phase:   "final_answer",
						Content: []Content{{Type: ContentOutputText, Text: "All good."}},
					},
				},
			}
			res, err := resp.ToResult()
			if err != nil {
				t.Fatal(err)
			}
			if err := res.Validate(); err != nil {
				t.Fatal(err)
			}
			var next Response
			store := false
			if err := next.Init(genai.Messages{
				genai.NewTextMessage("check"),
				res.Message,
				genai.NewTextMessage("follow-up"),
			}, "gpt-6-luna", &GenOptionText{Store: &store}); err != nil {
				t.Fatal(err)
			}
			want := []Message{
				{Type: MessageMessage, Role: "user", Content: []Content{{Type: ContentInputText, Text: "check"}}},
				{
					Type:             MessageReasoning,
					ID:               "rs_1",
					EncryptedContent: "enc_1",
					Summary:          []ReasoningSummary{{Type: string(ContentSummaryText), Text: "planned tool call"}},
				},
				{Type: MessageMessage, Role: "assistant", Phase: "commentary", Content: []Content{{Type: ContentOutputText, Text: "Checking status."}}},
				{Type: MessageFunctionCall, CallID: "call_1", Name: "status", Arguments: ToolArguments{Text: `{"id":1}`}},
				{Type: MessageReasoning, ID: "rs_2", EncryptedContent: "enc_2"},
				{Type: MessageMessage, Role: "assistant", Phase: "final_answer", Content: []Content{{Type: ContentOutputText, Text: "All good."}}},
				{Type: MessageMessage, Role: "user", Content: []Content{{Type: ContentInputText, Text: "follow-up"}}},
			}
			if diff := cmp.Diff(want, next.Input); diff != "" {
				t.Fatal(diff)
			}
		})
		t.Run("phase_split", func(t *testing.T) {
			t.Parallel()
			var req Response
			err := req.Init(genai.Messages{{Replies: []genai.Reply{
				{Text: "first", Opaque: map[string]any{opaquePhase: "commentary"}},
				{Text: "second", Opaque: map[string]any{opaquePhase: "final_answer"}},
			}}}, "gpt-6-luna")
			if err != nil {
				t.Fatal(err)
			}
			want := []Message{
				{Type: MessageMessage, Role: "assistant", Phase: "commentary", Content: []Content{{Type: ContentOutputText, Text: "first"}}},
				{Type: MessageMessage, Role: "assistant", Phase: "final_answer", Content: []Content{{Type: ContentOutputText, Text: "second"}}},
			}
			if diff := cmp.Diff(want, req.Input); diff != "" {
				t.Fatal(diff)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name  string
				reply genai.Reply
			}{
				{"empty_encrypted_content", genai.Reply{Reasoning: "s", Opaque: map[string]any{opaqueEncryptedContent: ""}}},
				{"non_string_encrypted_content", genai.Reply{Reasoning: "s", Opaque: map[string]any{opaqueEncryptedContent: 123}}},
				{"non_string_reasoning_id", genai.Reply{Reasoning: "s", Opaque: map[string]any{opaqueEncryptedContent: "enc", opaqueReasoningID: 123}}},
				{"reasoning_id_without_content", genai.Reply{Reasoning: "s", Opaque: map[string]any{opaqueReasoningID: "rs_1"}}},
				{"empty_phase", genai.Reply{Text: "hi", Opaque: map[string]any{opaquePhase: ""}}},
				{"non_string_phase", genai.Reply{Text: "hi", Opaque: map[string]any{opaquePhase: 123}}},
				{"phase_with_extra_key", genai.Reply{Text: "hi", Opaque: map[string]any{opaquePhase: "final_answer", "extra": "bad"}}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					var req Response
					if err := req.Init(genai.Messages{{Replies: []genai.Reply{tc.reply}}}, "gpt-6-luna"); err == nil {
						t.Fatal("expected error for invalid opaque metadata")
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
		if req.Input[3].CallID != "A" || req.Input[3].Name != "status" || req.Input[3].Arguments.Text != `{"task":3}` || req.Input[5].CallID != "B" || req.Input[5].Arguments.Text != `{"task":7}` {
			t.Fatalf("calls reordered or changed: %+v", req.Input)
		}
		if req.Input[8].CallID != "B" || req.Input[8].Output.Text != "waiting" || req.Input[9].CallID != "A" || req.Input[9].Output.Text != "running" {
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

func TestClient(t *testing.T) {
	t.Parallel()
	newTestClient := func(t *testing.T, h http.HandlerFunc) *Client {
		srv := httptest.NewServer(h)
		t.Cleanup(srv.Close)
		c, err := New(t.Context(),
			genai.ProviderOptionAPIKey("test-key"),
			genai.ProviderOptionRemote(srv.URL),
			genai.ProviderOptionModel("gpt-5"),
			genai.ProviderOptionModalities{genai.ModalityText},
		)
		if err != nil {
			t.Fatal(err)
		}
		internaltest.CleanupCloser(t, c)
		return c
	}
	codexClient := &Client{auth: AuthCodex}
	internaltest.CleanupCloser(t, codexClient)

	t.Run("CompactRaw", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			var gotMethod, gotPath string
			var gotReq CompactRequest
			c := newTestClient(t, func(w http.ResponseWriter, r *http.Request) {
				gotMethod = r.Method
				gotPath = r.URL.Path
				if err := json.UnmarshalRead(r.Body, &gotReq); err != nil {
					http.Error(w, err.Error(), http.StatusBadRequest)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{
					"id":"resp_cmp_1",
					"object":"response.compaction",
					"created_at":1700000000,
					"output":[
						{"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]},
						{"type":"compaction","id":"cmp_1","encrypted_content":"enc_data","created_by":"openai"}
					],
					"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15},
					"image":{"context_compression":"enabled"},
					"safety_identifier":"user-1",
					"service_tier":"default"
				}`))
			})
			req := &CompactRequest{
				Model:                "gpt-5",
				PreviousResponseID:   "resp_0",
				PromptCacheRetention: PromptCacheRetention24h,
				Image:                &ImageOptions{ContextCompression: ImageContextCompressionEnabled},
				ServiceTier:          ServiceTierDefault,
			}
			out, err := c.CompactRaw(t.Context(), req)
			if err != nil {
				t.Fatal(err)
			}
			if gotMethod != http.MethodPost || gotPath != "/responses/compact" {
				t.Fatalf("got %s %s", gotMethod, gotPath)
			}
			if diff := cmp.Diff(*req, gotReq); diff != "" {
				t.Fatal(diff)
			}
			if out.ID != "resp_cmp_1" || out.Object != "response.compaction" || len(out.Output) != 2 || out.Output[1].Type != MessageCompaction || out.Output[1].CreatedBy != "openai" || out.Usage.TotalTokens != 15 {
				t.Fatalf("unexpected output: %+v", out)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			if _, err := codexClient.CompactRaw(t.Context(), &CompactRequest{Model: "gpt-5"}); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex error = %v, want ErrNotSupported", err)
			}
			c := newTestClient(t, http.NotFound)
			if _, err := c.CompactRaw(t.Context(), nil); err == nil {
				t.Fatal("expected error for nil request")
			}
		})
	})

	t.Run("InputTokensCountRaw", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			var gotMethod, gotPath string
			var gotReq InputTokensRequest
			c := newTestClient(t, func(w http.ResponseWriter, r *http.Request) {
				gotMethod = r.Method
				gotPath = r.URL.Path
				if err := json.UnmarshalRead(r.Body, &gotReq); err != nil {
					http.Error(w, err.Error(), http.StatusBadRequest)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"object":"response.input_tokens","input_tokens":42}`))
			})
			parallel := false
			req := &InputTokensRequest{
				Model:             "gpt-5",
				Instructions:      "be brief",
				ParallelToolCalls: &parallel,
				Personality:       PersonalityPragmatic,
				Truncation:        TruncationAuto,
				Text:              &TextConfig{Verbosity: VerbosityLow},
				Input:             []Message{{Type: MessageMessage, Role: "user", Content: []Content{{Type: ContentInputText, Text: "hello"}}}},
			}
			out, err := c.InputTokensCountRaw(t.Context(), req)
			if err != nil {
				t.Fatal(err)
			}
			if gotMethod != http.MethodPost || gotPath != "/responses/input_tokens" {
				t.Fatalf("got %s %s", gotMethod, gotPath)
			}
			if diff := cmp.Diff(*req, gotReq); diff != "" {
				t.Fatal(diff)
			}
			if out.InputTokens != 42 || out.Object != "response.input_tokens" {
				t.Fatalf("unexpected response: %+v", out)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			if _, err := codexClient.InputTokensCountRaw(t.Context(), &InputTokensRequest{Model: "gpt-5"}); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex error = %v, want ErrNotSupported", err)
			}
			c := newTestClient(t, http.NotFound)
			if _, err := c.InputTokensCountRaw(t.Context(), nil); err == nil {
				t.Fatal("expected error for nil request")
			}
		})
	})

	t.Run("InputItemsListRaw", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			var gotMethod, gotEscapedPath, gotRawQuery string
			c := newTestClient(t, func(w http.ResponseWriter, r *http.Request) {
				gotMethod = r.Method
				gotEscapedPath = r.URL.EscapedPath()
				gotRawQuery = r.URL.RawQuery
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{
					"object":"list",
					"first_id":"msg_1",
					"last_id":"msg_1",
					"has_more":false,
					"data":[{"type":"message","id":"msg_1","role":"user","content":[{"type":"input_text","text":"hi"}]}]
				}`))
			})
			out, err := c.InputItemsListRaw(t.Context(), "resp/1", &InputItemsListOptions{
				After:   "msg_0",
				Include: []string{IncludeFileSearchCallResults, IncludeReasoningEncryptedContent},
				Limit:   10,
				Order:   ListOrderAsc,
			})
			if err != nil {
				t.Fatal(err)
			}
			if gotMethod != http.MethodGet || gotEscapedPath != "/responses/resp%2F1/input_items" {
				t.Fatalf("got %s %s", gotMethod, gotEscapedPath)
			}
			wantQuery := "after=msg_0&include%5B%5D=file_search_call.results&include%5B%5D=reasoning.encrypted_content&limit=10&order=asc"
			if gotRawQuery != wantQuery {
				t.Fatalf("query = %q, want %q", gotRawQuery, wantQuery)
			}
			if out.Object != "list" || out.FirstID != "msg_1" || out.LastID != "msg_1" || out.HasMore || len(out.Data) != 1 {
				t.Fatalf("unexpected response: %+v", out)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			if _, err := codexClient.InputItemsListRaw(t.Context(), "resp_1", nil); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex error = %v, want ErrNotSupported", err)
			}
			c := newTestClient(t, http.NotFound)
			if _, err := c.InputItemsListRaw(t.Context(), "", nil); err == nil {
				t.Fatal("expected error for empty id")
			}
			if _, err := c.InputItemsListRaw(t.Context(), "resp_1", &InputItemsListOptions{Order: "sideways"}); err == nil {
				t.Fatal("expected error for invalid order")
			}
			if _, err := c.InputItemsListRaw(t.Context(), "resp_1", &InputItemsListOptions{Limit: -1}); err == nil {
				t.Fatal("expected error for negative limit")
			}
		})
	})

	t.Run("DeleteRaw", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name   string
				status int
				body   string
			}{
				{"ok_json", http.StatusOK, `{"id":"resp/1","object":"response","deleted":true}`},
				{"no_content", http.StatusNoContent, ""},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					var gotMethod, gotEscapedPath string
					c := newTestClient(t, func(w http.ResponseWriter, r *http.Request) {
						gotMethod = r.Method
						gotEscapedPath = r.URL.EscapedPath()
						w.Header().Set("Content-Type", "application/json")
						w.WriteHeader(tc.status)
						if tc.body != "" {
							_, _ = w.Write([]byte(tc.body))
						}
					})
					if err := c.DeleteRaw(t.Context(), "resp/1"); err != nil {
						t.Fatal(err)
					}
					if gotMethod != http.MethodDelete || gotEscapedPath != "/responses/resp%2F1" {
						t.Fatalf("got %s %s", gotMethod, gotEscapedPath)
					}
				})
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			if err := codexClient.DeleteRaw(t.Context(), "resp_1"); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex error = %v, want ErrNotSupported", err)
			}
			c := newTestClient(t, http.NotFound)
			if err := c.DeleteRaw(t.Context(), ""); err == nil {
				t.Fatal("expected error for empty id")
			}
		})
	})

	t.Run("CancelRaw", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			var gotMethod, gotEscapedPath string
			c := newTestClient(t, func(w http.ResponseWriter, r *http.Request) {
				gotMethod = r.Method
				gotEscapedPath = r.URL.EscapedPath()
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"id":"resp_1","object":"response","status":"cancelled"}`))
			})
			out, err := c.CancelRaw(t.Context(), "resp/1")
			if err != nil {
				t.Fatal(err)
			}
			if gotMethod != http.MethodPost || gotEscapedPath != "/responses/resp%2F1/cancel" {
				t.Fatalf("got %s %s", gotMethod, gotEscapedPath)
			}
			if out.ID != "resp_1" || out.Status != "cancelled" {
				t.Fatalf("unexpected response: %+v", out)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			if _, err := codexClient.CancelRaw(t.Context(), "resp_1"); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex error = %v, want ErrNotSupported", err)
			}
			c := newTestClient(t, http.NotFound)
			if _, err := c.CancelRaw(t.Context(), ""); err == nil {
				t.Fatal("expected error for empty id")
			}
		})
	})

	t.Run("PokeStreamRaw", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			var gotMethod, gotEscapedPath, gotRawQuery, gotAccept string
			c := newTestClient(t, func(w http.ResponseWriter, r *http.Request) {
				gotMethod = r.Method
				gotEscapedPath = r.URL.EscapedPath()
				gotRawQuery = r.URL.RawQuery
				gotAccept = r.Header.Get("Accept")
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = fmt.Fprint(w,
					"event: response.output_text.delta\n"+
						"data: {\"type\":\"response.output_text.delta\",\"sequence_number\":1,\"delta\":\"hello\"}\n\n"+
						"event: response.completed\n"+
						"data: {\"type\":\"response.completed\",\"sequence_number\":2,\"response\":{\"id\":\"resp_1\",\"status\":\"completed\"}}\n\n",
				)
			})
			obfuscate := false
			after := int64(0)
			chunks, finish := c.PokeStreamRaw(t.Context(), "resp/1", &PokeStreamOptions{
				Include:            []string{IncludeReasoningEncryptedContent},
				IncludeObfuscation: &obfuscate,
				StartingAfter:      &after,
			})
			var got []ResponseStreamChunkResponse
			for pkt := range chunks {
				got = append(got, pkt)
			}
			if err := finish(); err != nil {
				t.Fatal(err)
			}
			if gotMethod != http.MethodGet || gotEscapedPath != "/responses/resp%2F1" || gotAccept != "text/event-stream" {
				t.Fatalf("got %s %s accept=%q", gotMethod, gotEscapedPath, gotAccept)
			}
			wantQuery := "include%5B%5D=reasoning.encrypted_content&include_obfuscation=false&starting_after=0&stream=true"
			if gotRawQuery != wantQuery {
				t.Fatalf("query = %q, want %q", gotRawQuery, wantQuery)
			}
			if len(got) != 2 || got[0].Type != ResponseOutputTextDelta || got[0].Delta != "hello" || got[1].Type != ResponseCompleted || got[1].Response.ID != "resp_1" {
				t.Fatalf("unexpected chunks: %+v", got)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			chunks, finish := codexClient.PokeStreamRaw(t.Context(), "resp_1", nil)
			for range chunks {
			}
			if err := finish(); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex error = %v, want ErrNotSupported", err)
			}
			c := newTestClient(t, func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte(`{"error":{"message":"not found","type":"invalid_request_error"}}`))
			})
			chunks, finish = c.PokeStreamRaw(t.Context(), "", nil)
			for range chunks {
			}
			if err := finish(); err == nil {
				t.Fatal("expected error for empty id")
			}
			chunks, finish = c.PokeStreamRaw(t.Context(), "resp_missing", nil)
			for range chunks {
			}
			if err := finish(); err == nil || !strings.Contains(err.Error(), "not found") {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	})

	t.Run("RealtimeClientSecretCreate", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			c := newTestClient(t, func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodPost || r.URL.Path != "/realtime/client_secrets" {
					t.Errorf("unexpected %s %s", r.Method, r.URL.Path)
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"value":"ek_resp_1","expires_at":1700000600,"session":{"id":"sess_1","object":"realtime.session","type":"realtime","output_modalities":["audio"],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":null,"transcription":null},"output":{"format":{"type":"audio/pcm","rate":24000}}},"tools":[]}}`))
			})
			got, err := c.RealtimeClientSecretCreate(t.Context(), nil)
			if err != nil {
				t.Fatal(err)
			}
			if got.Value != "ek_resp_1" || got.Session.ID != "sess_1" {
				t.Fatalf("got = %+v", got)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			if _, err := codexClient.RealtimeClientSecretCreate(t.Context(), nil); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex error = %v, want ErrNotSupported", err)
			}
		})
	})

	t.Run("Conversations", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			var gotCalls []string
			var gotCreateReq ConversationCreateRequest
			var gotUpdateReq ConversationUpdateRequest
			var gotItemsReq ConversationItemsCreateRequest
			c := newTestClient(t, func(w http.ResponseWriter, r *http.Request) {
				entry := r.Method + " " + r.URL.EscapedPath()
				if r.URL.RawQuery != "" {
					entry += "?" + r.URL.RawQuery
				}
				gotCalls = append(gotCalls, entry)
				w.Header().Set("Content-Type", "application/json")
				switch {
				case r.Method == http.MethodPost && r.URL.Path == "/conversations":
					if err := json.UnmarshalRead(r.Body, &gotCreateReq); err != nil {
						http.Error(w, err.Error(), http.StatusBadRequest)
						return
					}
					_, _ = w.Write([]byte(`{"id":"conv/1","object":"conversation","created_at":1700000000,"metadata":{"topic":"go"}}`))
				case r.Method == http.MethodGet && r.URL.EscapedPath() == "/conversations/conv%2F1":
					_, _ = w.Write([]byte(`{"id":"conv/1","object":"conversation","created_at":1700000000,"metadata":{"topic":"go"}}`))
				case r.Method == http.MethodPost && r.URL.EscapedPath() == "/conversations/conv%2F1":
					if err := json.UnmarshalRead(r.Body, &gotUpdateReq); err != nil {
						http.Error(w, err.Error(), http.StatusBadRequest)
						return
					}
					_, _ = w.Write([]byte(`{"id":"conv/1","object":"conversation","created_at":1700000000,"metadata":{"topic":"updated"}}`))
				case r.Method == http.MethodPost && r.URL.EscapedPath() == "/conversations/conv%2F1/items":
					if err := json.UnmarshalRead(r.Body, &gotItemsReq); err != nil {
						http.Error(w, err.Error(), http.StatusBadRequest)
						return
					}
					_, _ = w.Write([]byte(`{"object":"list","first_id":"item/1","last_id":"item/1","has_more":false,"data":[{"type":"message","id":"item/1","role":"user","content":[{"type":"input_text","text":"hello"}]}]}`))
				case r.Method == http.MethodGet && r.URL.EscapedPath() == "/conversations/conv%2F1/items/item%2F1":
					_, _ = w.Write([]byte(`{"type":"message","id":"item/1","role":"user","content":[{"type":"input_text","text":"hello"}]}`))
				case r.Method == http.MethodGet && r.URL.EscapedPath() == "/conversations/conv%2F1/items":
					_, _ = w.Write([]byte(`{"object":"list","first_id":"item/1","last_id":"item/1","has_more":false,"data":[{"type":"message","id":"item/1","role":"user","content":[{"type":"input_text","text":"hello"}]}]}`))
				case r.Method == http.MethodDelete && r.URL.EscapedPath() == "/conversations/conv%2F1/items/item%2F1":
					_, _ = w.Write([]byte(`{"id":"conv/1","object":"conversation","created_at":1700000000,"metadata":{"topic":"updated"}}`))
				case r.Method == http.MethodDelete && r.URL.EscapedPath() == "/conversations/conv%2F1":
					_, _ = w.Write([]byte(`{"id":"conv/1","object":"conversation.deleted","deleted":true}`))
				default:
					http.NotFound(w, r)
				}
			})

			created, err := c.ConversationCreateRaw(t.Context(), &ConversationCreateRequest{
				Metadata:         map[string]string{"topic": "go"},
				SafetyIdentifier: "user-1",
				Items:            []Message{{Type: MessageMessage, Role: "user", Content: []Content{{Type: ContentInputText, Text: "hi"}}}},
			})
			if err != nil {
				t.Fatal(err)
			}
			if created.ID != "conv/1" || created.Object != "conversation" || created.Metadata["topic"] != "go" || gotCreateReq.SafetyIdentifier != "user-1" || len(gotCreateReq.Items) != 1 {
				t.Fatalf("created=%+v req=%+v", created, gotCreateReq)
			}

			// Nil create request sends an empty JSON object.
			if _, err := c.ConversationCreateRaw(t.Context(), nil); err != nil {
				t.Fatal(err)
			}

			fetched, err := c.ConversationGetRaw(t.Context(), "conv/1")
			if err != nil {
				t.Fatal(err)
			}
			if fetched.ID != "conv/1" || fetched.CreatedAt != 1700000000 {
				t.Fatalf("fetched=%+v", fetched)
			}

			updated, err := c.ConversationUpdateRaw(t.Context(), "conv/1", &ConversationUpdateRequest{Metadata: map[string]string{"topic": "updated"}})
			if err != nil {
				t.Fatal(err)
			}
			if updated.Metadata["topic"] != "updated" || gotUpdateReq.Metadata["topic"] != "updated" {
				t.Fatalf("updated=%+v req=%+v", updated, gotUpdateReq)
			}

			added, err := c.ConversationItemsCreateRaw(t.Context(), "conv/1", &ConversationItemsCreateRequest{
				Items:   []Message{{Type: MessageMessage, Role: "user", Content: []Content{{Type: ContentInputText, Text: "hello"}}}},
				Include: []string{IncludeReasoningEncryptedContent},
			})
			if err != nil {
				t.Fatal(err)
			}
			if len(added.Data) != 1 || added.FirstID != "item/1" || len(gotItemsReq.Items) != 1 {
				t.Fatalf("added=%+v req=%+v", added, gotItemsReq)
			}

			item, err := c.ConversationItemGetRaw(t.Context(), "conv/1", "item/1", IncludeFileSearchCallResults)
			if err != nil {
				t.Fatal(err)
			}
			if item.ID != "item/1" || item.Type != MessageMessage {
				t.Fatalf("item=%+v", item)
			}

			listed, err := c.ConversationItemsListRaw(t.Context(), "conv/1", &ConversationItemsListOptions{
				After:   "item_0",
				Include: []string{IncludeReasoningEncryptedContent},
				Limit:   20,
				Order:   ListOrderAsc,
			})
			if err != nil {
				t.Fatal(err)
			}
			if len(listed.Data) != 1 || listed.LastID != "item/1" {
				t.Fatalf("listed=%+v", listed)
			}

			afterItemDel, err := c.ConversationItemDeleteRaw(t.Context(), "conv/1", "item/1")
			if err != nil {
				t.Fatal(err)
			}
			if afterItemDel.ID != "conv/1" {
				t.Fatalf("afterItemDel=%+v", afterItemDel)
			}

			deleted, err := c.ConversationDeleteRaw(t.Context(), "conv/1")
			if err != nil {
				t.Fatal(err)
			}
			if !deleted.Deleted || deleted.Object != "conversation.deleted" {
				t.Fatalf("deleted=%+v", deleted)
			}

			wantCalls := []string{
				"POST /conversations",
				"POST /conversations",
				"GET /conversations/conv%2F1",
				"POST /conversations/conv%2F1",
				"POST /conversations/conv%2F1/items?include%5B%5D=reasoning.encrypted_content",
				"GET /conversations/conv%2F1/items/item%2F1?include%5B%5D=file_search_call.results",
				"GET /conversations/conv%2F1/items?after=item_0&include%5B%5D=reasoning.encrypted_content&limit=20&order=asc",
				"DELETE /conversations/conv%2F1/items/item%2F1",
				"DELETE /conversations/conv%2F1",
			}
			if diff := cmp.Diff(wantCalls, gotCalls); diff != "" {
				t.Fatal(diff)
			}
		})

		t.Run("error", func(t *testing.T) {
			t.Parallel()
			if _, err := codexClient.ConversationCreateRaw(t.Context(), nil); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex create = %v", err)
			}
			if _, err := codexClient.ConversationGetRaw(t.Context(), "c1"); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex get = %v", err)
			}
			if _, err := codexClient.ConversationUpdateRaw(t.Context(), "c1", &ConversationUpdateRequest{}); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex update = %v", err)
			}
			if _, err := codexClient.ConversationDeleteRaw(t.Context(), "c1"); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex delete = %v", err)
			}
			if _, err := codexClient.ConversationItemsCreateRaw(t.Context(), "c1", &ConversationItemsCreateRequest{Items: []Message{{}}}); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex items create = %v", err)
			}
			if _, err := codexClient.ConversationItemGetRaw(t.Context(), "c1", "i1"); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex item get = %v", err)
			}
			if _, err := codexClient.ConversationItemsListRaw(t.Context(), "c1", nil); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex items list = %v", err)
			}
			if _, err := codexClient.ConversationItemDeleteRaw(t.Context(), "c1", "i1"); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Fatalf("codex item delete = %v", err)
			}

			c := newTestClient(t, http.NotFound)
			if _, err := c.ConversationGetRaw(t.Context(), ""); err == nil {
				t.Fatal("expected error for empty id")
			}
			if _, err := c.ConversationUpdateRaw(t.Context(), "", &ConversationUpdateRequest{}); err == nil {
				t.Fatal("expected error for empty id")
			}
			if _, err := c.ConversationUpdateRaw(t.Context(), "c1", nil); err == nil {
				t.Fatal("expected error for nil update request")
			}
			if _, err := c.ConversationDeleteRaw(t.Context(), ""); err == nil {
				t.Fatal("expected error for empty id")
			}
			if _, err := c.ConversationItemsCreateRaw(t.Context(), "", &ConversationItemsCreateRequest{Items: []Message{{}}}); err == nil {
				t.Fatal("expected error for empty conversation id")
			}
			if _, err := c.ConversationItemsCreateRaw(t.Context(), "c1", nil); err == nil {
				t.Fatal("expected error for nil items request")
			}
			if _, err := c.ConversationItemsCreateRaw(t.Context(), "c1", &ConversationItemsCreateRequest{}); err == nil {
				t.Fatal("expected error for empty items")
			}
			if _, err := c.ConversationItemGetRaw(t.Context(), "", "i1"); err == nil {
				t.Fatal("expected error for empty conversation id")
			}
			if _, err := c.ConversationItemGetRaw(t.Context(), "c1", ""); err == nil {
				t.Fatal("expected error for empty item id")
			}
			if _, err := c.ConversationItemsListRaw(t.Context(), "", nil); err == nil {
				t.Fatal("expected error for empty conversation id")
			}
			if _, err := c.ConversationItemsListRaw(t.Context(), "c1", &ConversationItemsListOptions{Limit: 101}); err == nil {
				t.Fatal("expected error for limit > 100")
			}
			if _, err := c.ConversationItemsListRaw(t.Context(), "c1", &ConversationItemsListOptions{Order: "sideways"}); err == nil {
				t.Fatal("expected error for invalid order")
			}
			if _, err := c.ConversationItemDeleteRaw(t.Context(), "", "i1"); err == nil {
				t.Fatal("expected error for empty conversation id")
			}
			if _, err := c.ConversationItemDeleteRaw(t.Context(), "c1", ""); err == nil {
				t.Fatal("expected error for empty item id")
			}
		})
	})
}

func assertStrictRoundTrip[T any](t *testing.T, in string, want T) {
	strict := json.RejectUnknownMembers(true)
	var got T
	if err := internal.DecodeJSON([]byte(in), &got, strict); err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Fatal(diff)
	}
	if in == "null" {
		if z, ok := any(&got).(interface{ IsZero() bool }); ok && !z.IsZero() {
			t.Fatal("expected IsZero after null")
		}
		return
	}
	b, err := json.Marshal(&got, internal.JSONMarshalOptions)
	if err != nil {
		t.Fatal(err)
	}
	var rt T
	if err := internal.DecodeJSON(b, &rt, strict); err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff(want, rt); diff != "" {
		t.Fatal(diff)
	}
}

func TestToolChoice(t *testing.T) {
	t.Parallel()
	strict := json.RejectUnknownMembers(true)
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			in   string
			want ToolChoice
		}{
			{"mode_auto", `"auto"`, ToolChoice{Mode: ToolChoiceAuto}},
			{"mode_none", `"none"`, ToolChoice{Mode: ToolChoiceNone}},
			{"mode_required", `"required"`, ToolChoice{Mode: ToolChoiceRequired}},
			{"null", `null`, ToolChoice{}},
			{"function", `{"type":"function","name":"get_weather"}`, ToolChoice{Type: ToolChoiceTypeFunction, Name: "get_weather"}},
			{"mcp", `{"type":"mcp","server_label":"deepwiki","name":"ask"}`, ToolChoice{Type: ToolChoiceTypeMCP, ServerLabel: "deepwiki", Name: "ask"}},
			{"custom", `{"type":"custom","name":"sql_query"}`, ToolChoice{Type: ToolChoiceTypeCustom, Name: "sql_query"}},
			{"shell", `{"type":"shell"}`, ToolChoice{Type: ToolChoiceTypeShell}},
			{"apply_patch", `{"type":"apply_patch"}`, ToolChoice{Type: ToolChoiceTypeApplyPatch}},
			{"programmatic", `{"type":"programmatic_tool_calling"}`, ToolChoice{Type: ToolChoiceTypeProgrammaticToolCalling}},
			{"hosted_file_search", `{"type":"file_search"}`, ToolChoice{Type: ToolChoiceTypeFileSearch}},
			{
				"allowed_tools",
				`{"type":"allowed_tools","mode":"required","tools":[{"name":"get_weather","type":"function"}]}`,
				ToolChoice{
					Type:  ToolChoiceTypeAllowedTools,
					Mode:  ToolChoiceRequired,
					Tools: []map[string]any{{"name": "get_weather", "type": "function"}},
				},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				assertStrictRoundTrip(t, tc.in, tc.want)
			})
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			in   string
		}{
			{"number", `123`},
			{"unknown_field", `{"type":"function","name":"f","bogus":true}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var got ToolChoice
				if err := internal.DecodeJSON([]byte(tc.in), &got, strict); err == nil {
					t.Fatal("expected decode error")
				}
			})
		}
	})
}

func TestInstructions(t *testing.T) {
	t.Parallel()
	strict := json.RejectUnknownMembers(true)
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			in   string
			want Instructions
		}{
			{"string", `"be concise"`, Instructions{Text: "be concise"}},
			{
				"items",
				`[{"type":"message","role":"developer","content":[{"type":"input_text","text":"follow rules"}]}]`,
				Instructions{Items: []Message{{
					Type:    MessageMessage,
					Role:    "developer",
					Content: []Content{{Type: ContentInputText, Text: "follow rules"}},
				}}},
			},
			{"null", `null`, Instructions{}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				assertStrictRoundTrip(t, tc.in, tc.want)
			})
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			in   string
		}{
			{"object", `{"text":"bad"}`},
			{"unknown_item_field", `[{"type":"message","bogus":1}]`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var got Instructions
				if err := internal.DecodeJSON([]byte(tc.in), &got, strict); err == nil {
					t.Fatal("expected decode error")
				}
			})
		}
	})
}

func TestConversation(t *testing.T) {
	t.Parallel()
	strict := json.RejectUnknownMembers(true)
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			in   string
			want Conversation
		}{
			{"string", `"conv_123"`, Conversation{ID: "conv_123"}},
			{"object", `{"id":"conv_456"}`, Conversation{ID: "conv_456", Object: true}},
			{"null", `null`, Conversation{}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var got Conversation
				if err := internal.DecodeJSON([]byte(tc.in), &got, strict); err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(tc.want, got); diff != "" {
					t.Fatal(diff)
				}
				if tc.in == "null" {
					if !got.IsZero() {
						t.Fatal("expected IsZero after null")
					}
					return
				}
				b, err := json.Marshal(&got, internal.JSONMarshalOptions)
				if err != nil {
					t.Fatal(err)
				}
				if string(b) != tc.in {
					t.Fatalf("marshal = %s, want %s", b, tc.in)
				}
			})
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			in   string
		}{
			{"number", `42`},
			{"unknown_field", `{"id":"conv_1","extra":true}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var got Conversation
				if err := internal.DecodeJSON([]byte(tc.in), &got, strict); err == nil {
					t.Fatal("expected decode error")
				}
			})
		}
	})
}

func TestTool(t *testing.T) {
	t.Parallel()
	strict := json.RejectUnknownMembers(true)
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			in   string
			want Tool
		}{
			{
				"web_search_filters",
				`{"type":"web_search","filters":{"allowed_domains":["go.dev","example.com"]},"search_context_size":"medium"}`,
				Tool{
					Type:              ToolTypeWebSearch,
					Filters:           ToolFilters{AllowedDomains: []string{"go.dev", "example.com"}},
					SearchContextSize: "medium",
				},
			},
			{
				"file_search_compound_filters",
				`{"type":"file_search","vector_store_ids":["vs_1"],"max_num_results":5,"filters":{"type":"and","filters":[{"type":"eq","key":"author","value":"alice"}]},"ranking_options":{"ranker":"auto","score_threshold":0.5,"hybrid_search":{"embedding_weight":0.7,"text_weight":0.3}}}`,
				Tool{
					Type:                     ToolTypeFileSearch,
					FileSearchVectorStoreIDs: []string{"vs_1"},
					MaxNumResults:            5,
					Filters: ToolFilters{
						Type:    "and",
						Filters: []ToolFilters{{Type: "eq", Key: "author", Value: "alice"}},
					},
					RankingOptions: &FileSearchRankingOptions{
						Ranker:         FileSearchRankerAuto,
						ScoreThreshold: 0.5,
						HybridSearch:   &FileSearchHybridSearch{EmbeddingWeight: 0.7, TextWeight: 0.3},
					},
				},
			},
			{
				"computer_use_preview_string_env",
				`{"type":"computer_use_preview","display_width":1024,"display_height":768,"environment":"linux"}`,
				Tool{
					Type:          ToolTypeComputerUsePreview,
					DisplayWidth:  1024,
					DisplayHeight: 768,
					Environment:   ToolEnvironment{Name: "linux"},
				},
			},
			{
				"shell_object_env",
				`{"type":"shell","environment":{"type":"container_auto","file_ids":["file_1"],"memory_limit":"4g"}}`,
				Tool{
					Type: ToolTypeShell,
					Environment: ToolEnvironment{
						Type:        "container_auto",
						FileIDs:     []string{"file_1"},
						MemoryLimit: "4g",
					},
				},
			},
			{
				"code_interpreter_string_container",
				`{"type":"code_interpreter","container":"cntr_1"}`,
				Tool{
					Type:      ToolTypeCodeInterpreter,
					Container: CodeInterpreterContainer{ID: "cntr_1"},
				},
			},
			{
				"code_interpreter_auto_container",
				`{"type":"code_interpreter","container":{"type":"auto","file_ids":["file_1"],"memory_limit":"1g"}}`,
				Tool{
					Type: ToolTypeCodeInterpreter,
					Container: CodeInterpreterContainer{
						Type:        "auto",
						FileIDs:     []string{"file_1"},
						MemoryLimit: "1g",
					},
				},
			},
			{
				"mcp",
				`{"type":"mcp","server_label":"docs","server_url":"https://mcp.example.com","allowed_tools":["search"],"require_approval":"never"}`,
				Tool{
					Type:            ToolTypeMCP,
					ServerLabel:     "docs",
					ServerURL:       "https://mcp.example.com",
					AllowedTools:    &openaibase.McpAllowedTools{Names: []string{"search"}},
					RequireApproval: &openaibase.McpRequireApproval{Setting: openaibase.ApprovalNever},
				},
			},
			{
				"image_generation",
				`{"type":"image_generation","action":"generate","background":"transparent","output_format":"png","quality":"high","size":"1024x1024","input_image_mask":{"file_id":"file_mask"},"svg":{"model":"gpt-5"}}`,
				Tool{
					Type:           ToolTypeImageGeneration,
					Action:         "generate",
					Background:     BackgroundTransparent,
					OutputFormat:   "png",
					Quality:        "high",
					Size:           "1024x1024",
					InputImageMask: &ImageGenerationInputMask{FileID: "file_mask"},
					Svg:            &ImageGenerationSVG{Model: "gpt-5"},
				},
			},
			{
				"custom_grammar",
				`{"type":"custom","name":"sql","description":"SQL query","format":{"type":"grammar","syntax":"lark","definition":"start: \"SELECT\""}}`,
				Tool{
					Type:        ToolTypeCustom,
					Name:        "sql",
					Description: "SQL query",
					Format:      &CustomToolFormat{Type: "grammar", Syntax: "lark", Definition: `start: "SELECT"`},
				},
			},
			{
				"namespace_and_tool_search",
				`{"type":"namespace","name":"math","description":"Math tools","tools":[{"type":"tool_search","execution":"server"}]}`,
				Tool{
					Type:        ToolTypeNamespace,
					Name:        "math",
					Description: "Math tools",
					Tools:       []Tool{{Type: ToolTypeToolSearch, Execution: ToolSearchExecutionServer}},
				},
			},
			{"apply_patch", `{"type":"apply_patch"}`, Tool{Type: ToolTypeApplyPatch}},
			{"programmatic", `{"type":"programmatic_tool_calling"}`, Tool{Type: ToolTypeProgrammaticToolCalling}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var got Tool
				if err := internal.DecodeJSON([]byte(tc.in), &got, strict); err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(tc.want, got); diff != "" {
					t.Fatal(diff)
				}
				b, err := json.Marshal(&got, internal.JSONMarshalOptions)
				if err != nil {
					t.Fatal(err)
				}
				var rt Tool
				if err := internal.DecodeJSON(b, &rt, strict); err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(tc.want, rt); diff != "" {
					t.Fatal(diff)
				}
			})
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			in   string
		}{
			{"unknown_filter_field", `{"type":"file_search","filters":{"bogus":1}}`},
			{"bad_environment_type", `{"type":"shell","environment":123}`},
			{"unknown_environment_field", `{"type":"shell","environment":{"type":"local","bogus":true}}`},
			{"bad_container_type", `{"type":"code_interpreter","container":true}`},
			{"unknown_container_field", `{"type":"code_interpreter","container":{"type":"auto","bogus":1}}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var got Tool
				if err := internal.DecodeJSON([]byte(tc.in), &got, strict); err == nil {
					t.Fatal("expected decode error")
				}
			})
		}
	})
}

func TestMessage(t *testing.T) {
	t.Parallel()
	strict := json.RejectUnknownMembers(true)
	t.Run("roundtrip", func(t *testing.T) {
		t.Parallel()
		exitZero := int64(0)
		for _, tc := range []struct {
			name string
			in   string
			want Message
		}{
			{
				"function_call_output_array",
				`{"type":"function_call_output","call_id":"call_1","output":[{"type":"input_text","text":"chart ready"},{"type":"input_image","image_url":"https://example.com/a.png"}]}`,
				Message{
					Type:   MessageFunctionCallOutput,
					CallID: "call_1",
					Output: ToolOutput{Content: []Content{
						{Type: ContentInputText, Text: "chart ready"},
						{Type: ContentInputImage, ImageURL: "https://example.com/a.png"},
					}},
				},
			},
			{
				"file_search_call",
				`{"type":"file_search_call","id":"fs_1","status":"completed","queries":["auth"],"results":[{"file_id":"f_1","filename":"doc.md","score":0.9,"text":"hello","attributes":{"verified":true}}]}`,
				Message{
					Type:    MessageFileSearchCall,
					ID:      "fs_1",
					Status:  "completed",
					Queries: []string{"auth"},
					Results: []FileSearchResult{{
						FileID:     "f_1",
						Filename:   "doc.md",
						Score:      0.9,
						Text:       "hello",
						Attributes: map[string]any{"verified": true},
					}},
				},
			},
			{
				"image_generation_call",
				`{"type":"image_generation_call","id":"ig_1","status":"completed","action":"generate","background":"auto","output_format":"webp","quality":"high","size":"1024x1024","revised_prompt":"a cat","result":"AQID","error":{"code":"moderation","message":"warn"}}`,
				Message{
					Type:          MessageImageGenerationCall,
					ID:            "ig_1",
					Status:        "completed",
					Action:        MessageAction{Name: "generate"},
					Background:    BackgroundAuto,
					OutputFormat:  "webp",
					Quality:       "high",
					Size:          "1024x1024",
					RevisedPrompt: "a cat",
					Result:        "AQID",
					Error:         MessageError{Code: "moderation", Message: "warn"},
				},
			},
			{
				"code_interpreter_call",
				`{"type":"code_interpreter_call","id":"ci_1","status":"completed","container_id":"cntr_1","code":"print(1)","outputs":[{"type":"logs","logs":"1\n"},{"type":"image","url":"https://example.com/plot.png"}]}`,
				Message{
					Type:        MessageCodeInterpreterCall,
					ID:          "ci_1",
					Status:      "completed",
					ContainerID: "cntr_1",
					Code:        "print(1)",
					Outputs: []CodeInterpreterOutput{
						{Type: "logs", Logs: "1\n"},
						{Type: "image", URL: "https://example.com/plot.png"},
					},
				},
			},
			{
				"mcp_call_and_list",
				`{"type":"mcp_call","id":"mcp_1","server_label":"docs","name":"search","arguments":"{\"q\":\"go\"}","output":"ok","status":"completed","error":{"type":"mcp_protocol_error","code":500,"message":"boom"}}`,
				Message{
					Type:        MessageMcpCall,
					ID:          "mcp_1",
					ServerLabel: "docs",
					Name:        "search",
					Arguments:   ToolArguments{Text: `{"q":"go"}`},
					Output:      ToolOutput{Text: "ok"},
					Status:      "completed",
					Error:       MessageError{Type: "mcp_protocol_error", Code: "500", Message: "boom"},
				},
			},
			{
				"mcp_list_tools",
				`{"type":"mcp_list_tools","id":"ml_1","server_label":"docs","error":"timeout","tools":[{"name":"search","input_schema":{"type":"object"},"description":"Search docs"}]}`,
				Message{
					Type:        MessageMcpListTools,
					ID:          "ml_1",
					ServerLabel: "docs",
					Error:       MessageError{Text: "timeout"},
					Tools: MessageTools{MCPTools: []MCPListTool{{
						Name:        "search",
						InputSchema: genai.JSONSchema(`{"type":"object"}`),
						Description: "Search docs",
					}}},
				},
			},
			{
				"shell_call",
				`{"type":"shell_call","id":"sh_1","call_id":"call_sh","status":"completed","action":{"commands":["ls -la"],"timeout_ms":5000},"environment":{"type":"local"},"caller":{"type":"direct"}}`,
				Message{
					Type:        MessageShellCall,
					ID:          "sh_1",
					CallID:      "call_sh",
					Status:      "completed",
					Action:      MessageAction{Commands: []string{"ls -la"}, TimeoutMs: 5000},
					Environment: &ToolEnvironment{Type: "local"},
					Caller:      &ToolCaller{Type: "direct"},
				},
			},
			{
				"shell_call_output",
				`{"type":"shell_call_output","id":"sho_1","call_id":"call_sh","status":"completed","max_output_length":4096,"output":[{"stdout":"ok\n","stderr":"","outcome":{"type":"exit","exit_code":0}}]}`,
				Message{
					Type:            MessageShellCallOutput,
					ID:              "sho_1",
					CallID:          "call_sh",
					Status:          "completed",
					MaxOutputLength: 4096,
					Output: ToolOutput{Shell: []ShellCallOutputChunk{{
						Stdout:  "ok\n",
						Outcome: ShellCallOutcome{Type: "exit", ExitCode: &exitZero},
					}}},
				},
			},
			{
				"computer_call_output_screenshot",
				`{"type":"computer_call_output","call_id":"call_c","output":{"type":"computer_screenshot","file_id":"file_ss"}}`,
				Message{
					Type:   MessageComputerCallOutput,
					CallID: "call_c",
					Output: ToolOutput{Screenshot: &ComputerScreenshot{Type: "computer_screenshot", FileID: "file_ss"}},
				},
			},
			{
				"apply_patch_and_custom",
				`{"type":"apply_patch_call","id":"ap_1","call_id":"call_ap","status":"completed","operation":{"type":"update_file","path":"main.go","diff":"@@ -1 +1 @@"}}`,
				Message{
					Type:      MessageApplyPatchCall,
					ID:        "ap_1",
					CallID:    "call_ap",
					Status:    "completed",
					Operation: &ApplyPatchOperation{Type: "update_file", Path: "main.go", Diff: "@@ -1 +1 @@"},
				},
			},
			{
				"custom_tool_call",
				`{"type":"custom_tool_call","id":"ct_1","call_id":"call_ct","name":"sql","input":"SELECT 1"}`,
				Message{
					Type:   MessageCustomToolCall,
					ID:     "ct_1",
					CallID: "call_ct",
					Name:   "sql",
					Input:  "SELECT 1",
				},
			},
			{
				"tool_search_call_object_args",
				`{"type":"tool_search_call","id":"ts_1","call_id":"call_ts","execution":"server","status":"completed","arguments":{"query":"weather"}}`,
				Message{
					Type:      MessageToolSearchCall,
					ID:        "ts_1",
					CallID:    "call_ts",
					Execution: ToolSearchExecutionServer,
					Status:    "completed",
					Arguments: ToolArguments{Value: map[string]any{"query": "weather"}},
				},
			},
			{
				"tool_search_output",
				`{"type":"tool_search_output","id":"tso_1","call_id":"call_ts","execution":"server","status":"completed","tools":[{"type":"function","name":"weather"}]}`,
				Message{
					Type:      MessageToolSearchOutput,
					ID:        "tso_1",
					CallID:    "call_ts",
					Execution: ToolSearchExecutionServer,
					Status:    "completed",
					Tools:     MessageTools{Tools: []Tool{{Type: ToolTypeFunction, Name: "weather"}}},
				},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var got Message
				if err := internal.DecodeJSON([]byte(tc.in), &got, strict); err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(tc.want, got); diff != "" {
					t.Fatal(diff)
				}
				b, err := json.Marshal(&got, internal.JSONMarshalOptions)
				if err != nil {
					t.Fatal(err)
				}
				var rt Message
				if err := internal.DecodeJSON(b, &rt, strict); err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(tc.want, rt); diff != "" {
					t.Fatal(diff)
				}
			})
		}
	})
	t.Run("To", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			jpegBytes := []byte("\xff\xd8\xff\xe0fake-jpg")
			b64 := base64.StdEncoding.EncodeToString(jpegBytes)
			resp := Response{
				Output: []Message{
					{
						Type:    MessageFileSearchCall,
						Status:  "completed",
						Queries: []string{"pricing"},
						Results: []FileSearchResult{{FileID: "f_1", Filename: "prices.pdf", Text: "$10"}},
					},
					{
						Type:    MessageFileSearchCall,
						Status:  "in_progress",
						Queries: []string{"ignored"},
					},
					{
						Type:         MessageImageGenerationCall,
						Status:       "completed",
						OutputFormat: "jpeg",
						Result:       b64,
					},
					{
						Type:   MessageImageGenerationCall,
						Status: "generating",
						Result: b64,
					},
				},
			}
			res, err := resp.ToResult()
			if err != nil {
				t.Fatal(err)
			}
			if len(res.Replies) != 3 {
				t.Fatalf("replies = %d, want 3: %+v", len(res.Replies), res.Replies)
			}
			if res.Replies[0].Citation.Sources[0].Snippet != "pricing" {
				t.Fatalf("reply[0] = %+v", res.Replies[0])
			}
			if res.Replies[1].Citation.CitedText != "$10" || res.Replies[1].Citation.Sources[0].ID != "f_1" {
				t.Fatalf("reply[1] = %+v", res.Replies[1])
			}
			if res.Replies[2].Doc.Filename != "image.jpg" {
				t.Fatalf("reply[2] = %+v", res.Replies[2])
			}
			gotBytes, err := io.ReadAll(res.Replies[2].Doc.Src)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(gotBytes, jpegBytes) {
				t.Fatalf("image bytes = %q, want %q", gotBytes, jpegBytes)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			var out genai.Message
			m := Message{Type: MessageImageGenerationCall, Status: "completed", Result: "%%%invalid%%%"}
			if err := m.To(&out); err == nil {
				t.Fatal("expected base64 decode error")
			}
			m2 := Message{Type: MessageShellCall, ID: "sh_1"}
			if err := m2.To(&out); err == nil {
				t.Fatal("expected unsupported output type error")
			}
		})
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			in   string
		}{
			{"bad_output_type", `{"type":"function_call_output","output":123}`},
			{"unknown_output_field", `{"type":"computer_call_output","output":{"type":"computer_screenshot","bogus":1}}`},
			{"bad_action_type", `{"type":"web_search_call","action":123}`},
			{"unknown_action_field", `{"type":"web_search_call","action":{"type":"search","bogus":1}}`},
			{"bad_error_type", `{"type":"mcp_call","error":123}`},
			{"unknown_error_field", `{"type":"mcp_call","error":{"message":"x","bogus":1}}`},
			{"unknown_mcp_tool_field", `{"type":"mcp_list_tools","tools":[{"input_schema":{},"bogus":1}]}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var got Message
				if err := internal.DecodeJSON([]byte(tc.in), &got, strict); err == nil {
					t.Fatal("expected decode error")
				}
			})
		}
	})
}

func TestResponseModeration(t *testing.T) {
	t.Parallel()
	strict := json.RejectUnknownMembers(true)
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			in   string
			want ResponseModeration
		}{
			{
				"request_config",
				`{"model":"omni-moderation-latest","policy":{"input":{"mode":"block"},"output":{"mode":"score"}}}`,
				ResponseModeration{
					Model: "omni-moderation-latest",
					Policy: &ModerationPolicy{
						Input:  &ModerationPolicyRule{Mode: ModerationPolicyModeBlock},
						Output: &ModerationPolicyRule{Mode: ModerationPolicyModeScore},
					},
				},
			},
			{
				"response_result_and_error",
				`{"input":{"type":"moderation_result","model":"omni-moderation-latest","flagged":false,"categories":{"harassment":false},"category_scores":{"harassment":0.01},"category_applied_input_types":{"harassment":["text"]}},"output":{"type":"error","code":"moderation_unavailable","message":"service error"}}`,
				ResponseModeration{
					Input: &ModerationResult{
						Type:                      ModerationResultTypeModerationResult,
						Model:                     "omni-moderation-latest",
						Flagged:                   false,
						Categories:                map[string]bool{"harassment": false},
						CategoryScores:            map[string]float64{"harassment": 0.01},
						CategoryAppliedInputTypes: map[string][]string{"harassment": {"text"}},
					},
					Output: &ModerationResult{
						Type:    ModerationResultTypeError,
						Code:    "moderation_unavailable",
						Message: "service error",
					},
				},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var got ResponseModeration
				if err := internal.DecodeJSON([]byte(tc.in), &got, strict); err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(tc.want, got); diff != "" {
					t.Fatal(diff)
				}
				b, err := json.Marshal(&got, internal.JSONMarshalOptions)
				if err != nil {
					t.Fatal(err)
				}
				var rt ResponseModeration
				if err := internal.DecodeJSON(b, &rt, strict); err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(tc.want, rt); diff != "" {
					t.Fatal(diff)
				}
			})
		}
		t.Run("null", func(t *testing.T) {
			t.Parallel()
			var r Response
			if err := internal.DecodeJSON([]byte(`{"model":"gpt-5","moderation":null}`), &r, strict); err != nil {
				t.Fatal(err)
			}
			if r.Moderation != nil {
				t.Fatalf("Moderation = %+v, want nil", r.Moderation)
			}
		})
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			in   string
		}{
			{"non_object", `123`},
			{"mixed_request_and_response", `{"model":"omni-moderation-latest","input":{"type":"error","code":"e","message":"m"}}`},
			{"unknown_request_field", `{"model":"omni-moderation-latest","bogus":1}`},
			{"unknown_response_field", `{"input":{"type":"error","code":"e","message":"m"},"bogus":1}`},
			{"bad_result_non_object", `{"input":123}`},
			{"unknown_result_type", `{"input":{"type":"future_type"}}`},
			{"unknown_moderation_result_field", `{"input":{"type":"moderation_result","model":"m","flagged":false,"code":"nope"}}`},
			{"unknown_error_result_field", `{"output":{"type":"error","code":"e","message":"m","flagged":true}}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var got ResponseModeration
				if err := internal.DecodeJSON([]byte(tc.in), &got, strict); err == nil {
					t.Fatal("expected decode error")
				}
			})
		}
		t.Run("marshal_mixed", func(t *testing.T) {
			t.Parallel()
			m := ResponseModeration{
				Model: "omni-moderation-latest",
				Input: &ModerationResult{Type: ModerationResultTypeError, Code: "e", Message: "m"},
			}
			if _, err := json.Marshal(&m, internal.JSONMarshalOptions); err == nil {
				t.Fatal("expected marshal error")
			}
		})
		t.Run("marshal_bad_result_type", func(t *testing.T) {
			t.Parallel()
			r := ModerationResult{Type: "unknown"}
			if _, err := json.Marshal(&r, internal.JSONMarshalOptions); err == nil {
				t.Fatal("expected marshal error")
			}
		})
	})
}

func TestPromptCacheDiagnostics(t *testing.T) {
	t.Parallel()
	strict := json.RejectUnknownMembers(true)
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			in   string
			want PromptCacheDiagnostics
		}{
			{
				"cache_miss",
				`{"type":"cache_miss","cache_missed_tokens":128,"reason":"tools_changed","comparison_reusable_tokens":512}`,
				PromptCacheDiagnostics{
					Type:                     PromptCacheDiagnosticsCacheMiss,
					CacheMissedTokens:        128,
					Reason:                   PromptCacheMissToolsChanged,
					ComparisonReusableTokens: 512,
				},
			},
			{
				"cache_hit",
				`{"type":"cache_hit"}`,
				PromptCacheDiagnostics{Type: PromptCacheDiagnosticsCacheHit},
			},
			{
				"comparison_response_not_found",
				`{"type":"comparison_response_not_found"}`,
				PromptCacheDiagnostics{Type: PromptCacheDiagnosticsComparisonResponseNotFound},
			},
			{
				"unavailable",
				`{"type":"unavailable"}`,
				PromptCacheDiagnostics{Type: PromptCacheDiagnosticsUnavailable},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var got PromptCacheDiagnostics
				if err := internal.DecodeJSON([]byte(tc.in), &got, strict); err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(tc.want, got); diff != "" {
					t.Fatal(diff)
				}
				b, err := json.Marshal(&got, internal.JSONMarshalOptions)
				if err != nil {
					t.Fatal(err)
				}
				var rt PromptCacheDiagnostics
				if err := internal.DecodeJSON(b, &rt, strict); err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(tc.want, rt); diff != "" {
					t.Fatal(diff)
				}
			})
		}
		t.Run("null", func(t *testing.T) {
			t.Parallel()
			var r Response
			if err := internal.DecodeJSON([]byte(`{"model":"gpt-5","prompt_cache_diagnostics":null}`), &r, strict); err != nil {
				t.Fatal(err)
			}
			if r.PromptCacheDiagnostics != nil {
				t.Fatalf("PromptCacheDiagnostics = %+v, want nil", r.PromptCacheDiagnostics)
			}
		})
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			in   string
		}{
			{"non_object", `123`},
			{"unknown_type", `{"type":"future_variant"}`},
			{"unknown_cache_miss_field", `{"type":"cache_miss","cache_missed_tokens":1,"reason":"input_changed","bogus":true}`},
			{"extra_field_on_cache_hit", `{"type":"cache_hit","cache_missed_tokens":1}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var got PromptCacheDiagnostics
				if err := internal.DecodeJSON([]byte(tc.in), &got, strict); err == nil {
					t.Fatal("expected decode error")
				}
			})
		}
		t.Run("marshal_bad_type", func(t *testing.T) {
			t.Parallel()
			d := PromptCacheDiagnostics{Type: "unknown"}
			if _, err := json.Marshal(&d, internal.JSONMarshalOptions); err == nil {
				t.Fatal("expected marshal error")
			}
		})
	})
}
