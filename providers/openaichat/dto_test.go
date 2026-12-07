// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for OpenAI Chat provider DTOs.

package openaichat

import (
	"encoding/json/v2"
	"reflect"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal"
)

func TestChatRequest(t *testing.T) {
	t.Parallel()

	t.Run("Init", func(t *testing.T) {
		t.Parallel()

		t.Run("web search", func(t *testing.T) {
			t.Parallel()

			msgs := genai.Messages{genai.NewTextMessage("search")}
			t.Run("legacy model", func(t *testing.T) {
				t.Parallel()

				var r ChatRequest
				if err := r.Init(msgs, "gpt-4o-search-preview", &genai.GenOptionWeb{Search: true}); err != nil {
					t.Fatal(err)
				}
				if r.WebSearchOptions == nil || r.WebSearchOptions.SearchContextSize != "high" {
					t.Fatalf("WebSearchOptions = %#v, want high context", r.WebSearchOptions)
				}
			})
		})
		t.Run("tools", func(t *testing.T) {
			t.Parallel()

			t.Run("valid", func(t *testing.T) {
				t.Parallel()

				t.Run("snapshot disables reasoning by default", func(t *testing.T) {
					t.Parallel()

					opts := &genai.GenOptionTools{
						Tools: []genai.ToolDef{
							{
								Name:                "square_root",
								Description:         "Calculates and returns the square root of a number",
								InputSchemaOverride: genai.JSONSchema(`{"type":"object","properties":{"number":{"type":"number"}},"required":["number"]}`),
							},
						},
						Force: genai.ToolCallRequired,
					}
					var r ChatRequest
					if err := r.Init(genai.Messages{genai.NewTextMessage("calculate")}, "gpt-6-luna-2026-10-01", opts); err != nil {
						t.Fatal(err)
					}
					if r.ReasoningEffort != ReasoningEffortNone {
						t.Fatalf("ReasoningEffort = %q, want none", r.ReasoningEffort)
					}
				})
			})
		})
		t.Run("options", func(t *testing.T) {
			t.Parallel()

			msgs := genai.Messages{genai.NewTextMessage("hello")}
			t.Run("valid", func(t *testing.T) {
				t.Parallel()

				var r ChatRequest
				storeFalse := false
				opt := &GenOptionText{
					ServiceTier:          ServiceTierPriority,
					PromptCacheKey:       "cache-key",
					PromptCacheRetention: "24h",
					SafetyIdentifier:     "user-1",
					Store:                &storeFalse,
					Verbosity:            VerbosityLow,
				}
				if err := r.Init(msgs, "gpt-5", opt); err != nil {
					t.Fatal(err)
				}
				if r.ServiceTier != ServiceTierPriority || r.PromptCacheKey != "cache-key" || r.PromptCacheRetention != "24h" || r.SafetyIdentifier != "user-1" || r.Store || r.Verbosity != VerbosityLow {
					t.Fatalf("unexpected request fields: %+v", r)
				}
				raw, err := json.Marshal(&r, internal.JSONMarshalOptions)
				if err != nil {
					t.Fatal(err)
				}
				var decoded map[string]any
				if err := json.Unmarshal(raw, &decoded); err != nil {
					t.Fatal(err)
				}
				if got, ok := decoded["store"].(bool); !ok || got {
					t.Fatalf("store = %#v (ok=%v), want false", decoded["store"], ok)
				}
			})
			t.Run("store defaults true", func(t *testing.T) {
				t.Parallel()

				var r ChatRequest
				if err := r.Init(msgs, "gpt-5"); err != nil {
					t.Fatal(err)
				}
				if !r.Store {
					t.Fatal("Store = false, want true")
				}
				raw, err := json.Marshal(&r, internal.JSONMarshalOptions)
				if err != nil {
					t.Fatal(err)
				}
				var decoded map[string]any
				if err := json.Unmarshal(raw, &decoded); err != nil {
					t.Fatal(err)
				}
				if got, ok := decoded["store"].(bool); !ok || !got {
					t.Fatalf("store = %#v (ok=%v), want true", decoded["store"], ok)
				}
			})
			t.Run("audio voice ID", func(t *testing.T) {
				t.Parallel()

				var r ChatRequest
				if err := r.Init(msgs, "gpt-audio", &GenOptionAudio{VoiceID: "voice_1234", Format: "wav"}); err != nil {
					t.Fatal(err)
				}
				if r.Audio.Voice != (AudioVoice{ID: "voice_1234"}) || r.Audio.Format != "wav" {
					t.Fatalf("Audio = %+v", r.Audio)
				}
			})
			t.Run("error", func(t *testing.T) {
				t.Parallel()

				var r ChatRequest
				if err := r.Init(msgs, "gpt-5", &GenOptionText{Verbosity: "invalid"}); err == nil {
					t.Fatal("expected invalid verbosity error")
				}
				if err := r.Init(msgs, "gpt-audio", &GenOptionAudio{Voice: "alloy", VoiceID: "voice_1234"}); err == nil {
					t.Fatal("expected mutually exclusive Voice and VoiceID error")
				}
			})
		})
	})
}

func TestModerationOutcome(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		reqJSON := `{"model":"gpt-5","stream":false,"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"store":true,"moderation":{"model":"omni-moderation-latest","policy":{"input":{"mode":"block"},"output":{"mode":"score"}}}}`
		var req ChatRequest
		if err := json.Unmarshal([]byte(reqJSON), &req, json.RejectUnknownMembers(true)); err != nil {
			t.Fatalf("unmarshal ChatRequest: %v", err)
		}
		wantReqMod := &ChatModerationRequest{
			Model: "omni-moderation-latest",
			Policy: &ModerationPolicy{
				Input:  &ModerationPolicyRule{Mode: ModerationPolicyModeBlock},
				Output: &ModerationPolicyRule{Mode: ModerationPolicyModeScore},
			},
		}
		if !reflect.DeepEqual(req.Moderation, wantReqMod) {
			t.Fatalf("Moderation = %#v, want %#v", req.Moderation, wantReqMod)
		}
		reqMarshaled, err := json.Marshal(&req, internal.JSONMarshalOptions)
		if err != nil {
			t.Fatal(err)
		}
		var reqRoundTrip ChatRequest
		if err := json.Unmarshal(reqMarshaled, &reqRoundTrip, json.RejectUnknownMembers(true)); err != nil {
			t.Fatalf("round-trip ChatRequest: %v", err)
		}
		if !reflect.DeepEqual(reqRoundTrip.Moderation, wantReqMod) {
			t.Fatalf("round-trip Moderation = %#v, want %#v", reqRoundTrip.Moderation, wantReqMod)
		}

		modJSON := `{
			"input": {
				"type": "moderation_results",
				"model": "omni-moderation-latest",
				"results": [{
					"type": "moderation_result",
					"model": "omni-moderation-latest",
					"flagged": true,
					"categories": {"violence": true},
					"category_scores": {"violence": 0.91},
					"category_applied_input_types": {"violence": ["text"]}
				}]
			},
			"output": {
				"type": "error",
				"code": "moderation_timeout",
				"message": "timed out"
			}
		}`
		wantMod := &ChatModerationResponse{
			Input: &ModerationOutcome{
				Type:  ModerationResultTypeModerationResults,
				Model: "omni-moderation-latest",
				Results: []ModerationResult{{
					Type:                      ModerationResultTypeModerationResult,
					Model:                     "omni-moderation-latest",
					Flagged:                   true,
					Categories:                map[string]bool{"violence": true},
					CategoryScores:            map[string]float64{"violence": 0.91},
					CategoryAppliedInputTypes: map[string][]string{"violence": {"text"}},
				}},
			},
			Output: &ModerationOutcome{
				Type:    ModerationResultTypeError,
				Code:    "moderation_timeout",
				Message: "timed out",
			},
		}

		// ChatResponse moderation round-trip.
		var resp ChatResponse
		respRaw := `{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"gpt-5","choices":[],"moderation":` + modJSON + `}`
		if err := json.Unmarshal([]byte(respRaw), &resp, json.RejectUnknownMembers(true)); err != nil {
			t.Fatalf("unmarshal ChatResponse: %v", err)
		}
		if !reflect.DeepEqual(resp.Moderation, wantMod) {
			t.Fatalf("ChatResponse.Moderation = %#v, want %#v", resp.Moderation, wantMod)
		}
		b, err := json.Marshal(resp.Moderation, internal.JSONMarshalOptions)
		if err != nil {
			t.Fatal(err)
		}
		var roundTrip ChatModerationResponse
		if err := json.Unmarshal(b, &roundTrip, json.RejectUnknownMembers(true)); err != nil {
			t.Fatalf("round-trip ChatModerationResponse: %v", err)
		}
		if !reflect.DeepEqual(&roundTrip, wantMod) {
			t.Fatalf("round-trip = %#v, want %#v", &roundTrip, wantMod)
		}

		// ChatStreamChunkResponse moderation round-trip.
		var chunk ChatStreamChunkResponse
		chunkRaw := `{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-5","choices":[],"moderation":` + modJSON + `}`
		if err := json.Unmarshal([]byte(chunkRaw), &chunk, json.RejectUnknownMembers(true)); err != nil {
			t.Fatalf("unmarshal ChatStreamChunkResponse: %v", err)
		}
		if !reflect.DeepEqual(chunk.Moderation, wantMod) {
			t.Fatalf("ChatStreamChunkResponse.Moderation = %#v, want %#v", chunk.Moderation, wantMod)
		}

		// Null outcome.
		var empty ModerationOutcome
		if err := json.Unmarshal([]byte(`null`), &empty, json.RejectUnknownMembers(true)); err != nil {
			t.Fatal(err)
		}
		if empty.Type != "" {
			t.Fatalf("null ModerationOutcome = %#v", empty)
		}
	})

	t.Run("error", func(t *testing.T) {
		t.Parallel()

		cases := []struct {
			name string
			in   string
		}{
			{"non_object", `"bad"`},
			{"unknown_type", `{"type":"unknown"}`},
			{"unknown_field_results", `{"type":"moderation_results","model":"m","results":[],"extra":1}`},
			{"unknown_field_error", `{"type":"error","code":"c","message":"m","extra":1}`},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				var m ModerationOutcome
				if err := json.Unmarshal([]byte(tc.in), &m, json.RejectUnknownMembers(true)); err == nil {
					t.Fatalf("expected error for %s, got %#v", tc.in, m)
				}
			})
		}
		if _, err := (&ModerationOutcome{Type: "bogus"}).MarshalJSON(); err == nil {
			t.Fatal("expected marshal error for unsupported ModerationOutcome type")
		}
	})
}

func TestToolChoice(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		cases := []struct {
			name string
			raw  string
			want ToolChoice
		}{
			{"mode_none", `"none"`, ToolChoice{Mode: ToolChoiceNone}},
			{"mode_auto", `"auto"`, ToolChoice{Mode: ToolChoiceAuto}},
			{"mode_required", `"required"`, ToolChoice{Mode: ToolChoiceRequired}},
			{"null", `null`, ToolChoice{}},
			{
				"named_function",
				`{"type":"function","function":{"name":"get_weather"}}`,
				ToolChoice{Type: ToolChoiceTypeFunction, Function: &ToolChoiceNamed{Name: "get_weather"}},
			},
			{
				"named_custom",
				`{"type":"custom","custom":{"name":"sql_query"}}`,
				ToolChoice{Type: ToolChoiceTypeCustom, Custom: &ToolChoiceNamed{Name: "sql_query"}},
			},
			{
				"allowed_tools",
				`{"type":"allowed_tools","allowed_tools":{"mode":"required","tools":[{"type":"function","function":{"name":"get_weather"}}]}}`,
				ToolChoice{
					Type: ToolChoiceTypeAllowedTools,
					AllowedTools: &AllowedTools{
						Mode:  ToolChoiceRequired,
						Tools: []map[string]any{{"type": "function", "function": map[string]any{"name": "get_weather"}}},
					},
				},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				var got ToolChoice
				if err := json.Unmarshal([]byte(tc.raw), &got, json.RejectUnknownMembers(true)); err != nil {
					t.Fatalf("unmarshal %s: %v", tc.raw, err)
				}
				if !reflect.DeepEqual(got, tc.want) {
					t.Fatalf("got %#v, want %#v", got, tc.want)
				}
				if tc.raw == `null` {
					if !got.IsZero() {
						t.Fatal("expected IsZero for null ToolChoice")
					}
					return
				}
				b, err := json.Marshal(&got, internal.JSONMarshalOptions)
				if err != nil {
					t.Fatal(err)
				}
				var rt ToolChoice
				if err := json.Unmarshal(b, &rt, json.RejectUnknownMembers(true)); err != nil {
					t.Fatalf("round-trip %s: %v", b, err)
				}
				if !reflect.DeepEqual(rt, tc.want) {
					t.Fatalf("round-trip = %#v, want %#v", rt, tc.want)
				}
			})
		}
	})

	t.Run("error", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name string
			raw  string
		}{
			{"invalid_type", `123`},
			{"unknown_field", `{"type":"function","function":{"name":"f"},"extra":1}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				var got ToolChoice
				if err := json.Unmarshal([]byte(tc.raw), &got, json.RejectUnknownMembers(true)); err == nil {
					t.Fatalf("expected error for %s, got %#v", tc.raw, got)
				}
			})
		}
		both := ToolChoice{Mode: ToolChoiceAuto, Type: ToolChoiceTypeFunction, Function: &ToolChoiceNamed{Name: "f"}}
		if _, err := both.MarshalJSON(); err == nil {
			t.Fatal("expected error when both Mode and object fields are set")
		}
	})
}

func TestAudioVoice(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		cases := []struct {
			name string
			raw  string
			want AudioVoice
		}{
			{"name", `"alloy"`, AudioVoice{Name: "alloy"}},
			{"custom_id", `{"id":"voice_1234"}`, AudioVoice{ID: "voice_1234"}},
			{"null", `null`, AudioVoice{}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				var got AudioVoice
				if err := json.Unmarshal([]byte(tc.raw), &got, json.RejectUnknownMembers(true)); err != nil {
					t.Fatalf("unmarshal %s: %v", tc.raw, err)
				}
				if got != tc.want {
					t.Fatalf("got %#v, want %#v", got, tc.want)
				}
				if tc.raw == `null` {
					if !got.IsZero() {
						t.Fatal("expected IsZero for null AudioVoice")
					}
					return
				}
				b, err := json.Marshal(&got, internal.JSONMarshalOptions)
				if err != nil {
					t.Fatal(err)
				}
				if string(b) != tc.raw {
					t.Fatalf("marshal = %s, want %s", b, tc.raw)
				}
			})
		}
	})

	t.Run("error", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name string
			raw  string
		}{
			{"invalid_type", `42`},
			{"unknown_field", `{"id":"voice_1","extra":true}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				var got AudioVoice
				if err := json.Unmarshal([]byte(tc.raw), &got, json.RejectUnknownMembers(true)); err == nil {
					t.Fatalf("expected error for %s, got %#v", tc.raw, got)
				}
			})
		}
		if _, err := (&AudioVoice{Name: "alloy", ID: "voice_1"}).MarshalJSON(); err == nil {
			t.Fatal("expected error when both Name and ID are set")
		}
	})
}

func TestTool(t *testing.T) {
	t.Parallel()

	t.Run("custom", func(t *testing.T) {
		t.Parallel()

		cases := []struct {
			name string
			raw  string
			want Tool
		}{
			{
				"text",
				`{"type":"custom","custom":{"name":"code_exec","description":"Run Python","format":{"type":"text"}}}`,
				Tool{
					Type: ToolTypeCustom,
					Custom: &CustomTool{
						Name:        "code_exec",
						Description: "Run Python",
						Format:      &CustomToolFormat{Type: CustomToolFormatText},
					},
				},
			},
			{
				"lark_grammar",
				`{"type":"custom","custom":{"name":"sql_query","format":{"type":"grammar","grammar":{"definition":"start: \"SELECT\"","syntax":"lark"}}}}`,
				Tool{
					Type: ToolTypeCustom,
					Custom: &CustomTool{
						Name: "sql_query",
						Format: &CustomToolFormat{
							Type: CustomToolFormatGrammar,
							Grammar: &CustomToolGrammar{
								Definition: `start: "SELECT"`,
								Syntax:     CustomToolGrammarSyntaxLark,
							},
						},
					},
				},
			},
			{
				"regex_grammar",
				`{"type":"custom","custom":{"name":"regex_tool","format":{"type":"grammar","grammar":{"definition":"^[0-9]+$","syntax":"regex"}}}}`,
				Tool{
					Type: ToolTypeCustom,
					Custom: &CustomTool{
						Name: "regex_tool",
						Format: &CustomToolFormat{
							Type: CustomToolFormatGrammar,
							Grammar: &CustomToolGrammar{
								Definition: "^[0-9]+$",
								Syntax:     CustomToolGrammarSyntaxRegex,
							},
						},
					},
				},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				var got Tool
				if err := json.Unmarshal([]byte(tc.raw), &got, json.RejectUnknownMembers(true)); err != nil {
					t.Fatalf("unmarshal %s: %v", tc.raw, err)
				}
				if !reflect.DeepEqual(got, tc.want) {
					t.Fatalf("got %#v, want %#v", got, tc.want)
				}
				b, err := json.Marshal(&got, internal.JSONMarshalOptions)
				if err != nil {
					t.Fatal(err)
				}
				if string(b) != tc.raw {
					t.Fatalf("marshal = %s, want %s", b, tc.raw)
				}
			})
		}
	})
}

func TestToolCall(t *testing.T) {
	t.Parallel()

	t.Run("custom", func(t *testing.T) {
		t.Parallel()

		raw := `{"id":"call_1","type":"custom","custom":{"name":"sql_query","input":"SELECT 1"}}`
		var tc ToolCall
		if err := json.Unmarshal([]byte(raw), &tc, json.RejectUnknownMembers(true)); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		var out genai.ToolCall
		tc.To(&out)
		want := genai.ToolCall{ID: "call_1", Name: "sql_query", Arguments: "SELECT 1"}
		if !reflect.DeepEqual(out, want) {
			t.Fatalf("To() = %#v, want %#v", out, want)
		}
		b, err := json.Marshal(&tc, internal.JSONMarshalOptions)
		if err != nil {
			t.Fatal(err)
		}
		if string(b) != raw {
			t.Fatalf("marshal = %s, want %s", b, raw)
		}
	})
}
