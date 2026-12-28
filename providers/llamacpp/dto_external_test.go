// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for llama.cpp provider DTOs.

package llamacpp_test

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/providers/llamacpp"
)

type chatRequestToolChoiceWire struct {
	ToolChoice jsontext.Value `json:"tool_choice"`
}

func TestChatRequest(t *testing.T) {
	t.Parallel()

	t.Run("MarshalJSONTo", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			for _, choice := range []string{
				`"required"`,
				`{"type":"function","function":{"name":"lookup"}}`,
				`{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"function","function":{"name":"lookup"}}]}}`,
			} {
				var req llamacpp.ChatRequest
				if err := json.Unmarshal([]byte(`{"messages":[],"tool_choice":`+choice+`}`), &req, json.RejectUnknownMembers(true)); err != nil {
					t.Fatal(err)
				}
				encoded, err := json.Marshal(req)
				if err != nil {
					t.Fatal(err)
				}
				var wire chatRequestToolChoiceWire
				if err := json.Unmarshal(encoded, &wire); err != nil {
					t.Fatal(err)
				}
				if string(wire.ToolChoice) != choice {
					t.Fatalf("tool_choice = %s, want %s", wire.ToolChoice, choice)
				}
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			req := llamacpp.ChatRequest{ToolChoice: "auto", ToolChoiceObject: &llamacpp.ChatToolChoice{Type: llamacpp.ChatToolChoiceFunction}}
			if _, err := json.Marshal(req); err == nil {
				t.Fatal("accepted both tool_choice forms")
			}
		})
	})
	t.Run("UnmarshalJSONFrom", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			var req llamacpp.ChatRequest
			const invalid = `{"messages":[],"tool_choice":{"type":"function","function":{"typo":"lookup"}}}`
			if err := json.Unmarshal([]byte(invalid), &req, json.RejectUnknownMembers(true)); err == nil {
				t.Fatal("accepted an unknown tool_choice field")
			}
		})
	})
}

func TestTimingsDurationMS(t *testing.T) {
	t.Parallel()

	const input = `{"prompt_ms":12.5,"prompt_per_token_ms":1.25,"predicted_ms":34.75,"predicted_per_token_ms":2.5}`
	var got llamacpp.Timings
	if err := json.Unmarshal([]byte(input), &got); err != nil {
		t.Fatal(err)
	}
	if got.Prompt != base.DurationMS(12.5) {
		t.Errorf("Prompt = %v, want 12.5", got.Prompt)
	}
	if got.Prompt.AsDuration() != 12*time.Millisecond+500*time.Microsecond {
		t.Errorf("Prompt.AsDuration() = %v", got.Prompt.AsDuration())
	}
	if got.PredictedPerToken != base.DurationMS(2.5) {
		t.Errorf("PredictedPerTokenMS = %v, want 2.5", got.PredictedPerToken)
	}
}

func TestEmbeddingInput(t *testing.T) {
	t.Parallel()

	t.Run("MarshalJSON", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for _, in := range []llamacpp.EmbeddingInput{
				{},
				{Text: "text", Tokens: []int{1}},
				{Text: "text", Content: llamacpp.Contents{{Type: "text", Text: "text"}}},
				{Tokens: []int{-1}},
			} {
				if _, err := json.Marshal(in); err == nil {
					t.Fatalf("expected validation error for %+v", in)
				}
			}
		})
	})
}

func TestMessage(t *testing.T) {
	t.Parallel()

	t.Run("reasoning prefill", func(t *testing.T) {
		t.Parallel()

		var m llamacpp.Message
		if err := m.From(&genai.Message{Replies: []genai.Reply{{Reasoning: "\n"}}}); err != nil {
			t.Fatal(err)
		}
		got, err := json.Marshal(&m)
		if err != nil {
			t.Fatal(err)
		}
		if want := `{"role":"assistant","content":[],"reasoning_content":"\n"}`; string(got) != want {
			t.Fatalf("got %s, want %s", got, want)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		var got llamacpp.Message
		if err := got.From(&genai.Message{Replies: []genai.Reply{{Reasoning: "check", Opaque: map[string]any{"foreign": true}}}}); err == nil {
			t.Fatal("accepted foreign reasoning state")
		}
	})
}

func TestSystemOneRequest(t *testing.T) {
	t.Parallel()

	t.Run("From", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for _, in := range []genai.SystemOneRequest{
				{},
				{State: genai.Text("state"), Docs: []genai.Doc{{Filename: "state.json"}}},
				{State: genai.Text("state"), Docs: []genai.Doc{{URL: "https://example.com/image.png"}}},
				{State: genai.Text("state"), Docs: []genai.Doc{{Filename: "audio.wav", Src: strings.NewReader("audio")}}},
			} {
				in.Questions = genai.Questions{"q": {Type: genai.QuestionNoul, Instructions: genai.Text("yes?")}}
				if err := (&llamacpp.SystemOneRequest{}).From(&in); err == nil {
					t.Errorf("expected error for %+v", in)
				}
			}
		})
	})
	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name string
			q    genai.Question
		}{
			// MiniCPM OCR Jev rejects instructions, H2O Lightning accepts one level and Nemotron Decision 256.
			{"no instructions", genai.Question{Type: genai.QuestionNoul, Noul: &genai.NoulCriteria{True: genai.Text("yes")}}},
			{"one level", genai.Question{Type: genai.QuestionScore, Instructions: genai.Text("rate"), Score: []genai.DecisionContent{genai.Text("only")}}},
			{"more than 10 levels", genai.Question{Type: genai.QuestionScore, Instructions: genai.Text("rate"), Score: slices.Repeat([]genai.DecisionContent{genai.Text("level")}, 11)}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				r := &llamacpp.SystemOneRequest{State: genai.Text("state"), Questions: genai.Questions{"q": &tc.q}}
				if err := r.Validate(); err != nil {
					t.Fatal(err)
				}
			})
		}
	})
}
