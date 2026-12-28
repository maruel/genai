// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for native Ollama embedding input shapes and validation.

package ollama_test

import (
	"encoding/json/v2"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/providers/ollama"
)

func TestEmbeddingRequest(t *testing.T) {
	t.Parallel()

	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for _, tc := range []embeddingRequestErrorCase{
				{"missing input", ollama.EmbeddingRequest{Model: "model"}},
				{"empty input", ollama.EmbeddingRequest{Model: "model", Input: []string{"hello", ""}}},
				{"negative dimensions", ollama.EmbeddingRequest{Model: "model", Input: []string{"hello"}, Dimensions: -1}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					if err := tc.in.Validate(); err == nil {
						t.Fatal("accepted invalid request")
					}
				})
			}
		})
	})
}

func TestErrorResponse(t *testing.T) {
	t.Parallel()

	t.Run("UnmarshalJSONFrom", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			var out ollama.ErrorResponse
			if err := json.Unmarshal([]byte(`[]`), &out); err == nil {
				t.Fatal("accepted an array error envelope")
			}
		})
	})
}

type embeddingRequestErrorCase struct {
	name string
	in   ollama.EmbeddingRequest
}

func TestChatRequest(t *testing.T) {
	t.Parallel()

	t.Run("Init", func(t *testing.T) {
		t.Parallel()

		var r ollama.ChatRequest
		if err := r.Init(genai.Messages{genai.NewTextMessage("hello")}, "qwen3:8b", genai.EffortHigh); err != nil {
			t.Fatal(err)
		}
		b, err := json.Marshal(r.Think)
		if err != nil {
			t.Fatal(err)
		}
		if string(b) != "true" {
			t.Fatalf("think=%s, want true", b)
		}
	})
}
