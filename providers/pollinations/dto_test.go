// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the Pollinations wire types.

package pollinations_test

import (
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/providers/pollinations"
)

func TestChatRequest(t *testing.T) {
	t.Parallel()

	t.Run("Init", func(t *testing.T) {
		t.Parallel()

		t.Run("minimal", func(t *testing.T) {
			t.Parallel()

			var req pollinations.ChatRequest
			if err := req.Init(genai.Messages{genai.NewTextMessage("user")}, "test", genai.EffortMinimal); err != nil {
				t.Fatal(err)
			}
			if req.ReasoningEffort != "minimal" {
				t.Fatalf("reasoning_effort=%q, want minimal", req.ReasoningEffort)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("options", func(t *testing.T) {
				t.Parallel()

				var req pollinations.ChatRequest
				if err := req.Init(genai.Messages{genai.NewTextMessage("user")}, "test", &genai.GenOptionText{Temperature: -1}); err == nil {
					t.Fatal("accepted invalid option")
				}
			})
		})
	})
}

func TestTextModel(t *testing.T) {
	t.Parallel()

	t.Run("String includes metadata", func(t *testing.T) {
		t.Parallel()

		m := pollinations.TextModel{
			Name:            "test-model",
			Category:        "text",
			Description:     "Test description",
			InputModalities: []string{"text"},
			Provider:        "test-provider",
		}
		want := "test-model in:text; out:text; provider:test-provider; Test description"
		if got := m.String(); got != want {
			t.Fatalf("String() = %q, want %q", got, want)
		}
	})
}
