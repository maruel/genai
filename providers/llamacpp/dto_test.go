// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for llama.cpp provider DTOs.

package llamacpp_test

import (
	"encoding/json/v2"
	"testing"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/providers/llamacpp"
)

func TestTimingsDurationMS(t *testing.T) {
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
	t.Run("MarshalJSON", func(t *testing.T) {
		t.Run("error", func(t *testing.T) {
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
	t.Run("reasoning prefill", func(t *testing.T) {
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
		var got llamacpp.Message
		if err := got.From(&genai.Message{Replies: []genai.Reply{{Reasoning: "check", Opaque: map[string]any{"foreign": true}}}}); err == nil {
			t.Fatal("accepted foreign reasoning state")
		}
	})
}
