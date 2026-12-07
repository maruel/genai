// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for native Ollama embedding input shapes and validation.

package ollama_test

import (
	jsonv1 "encoding/json"
	"encoding/json/v2"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal"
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

// TestErrorResponse preserves decoder strictness for native and compatible errors.
//
//nolint:paralleltest // Tests that toggle the process-wide internal.BeLenient run sequentially.
func TestErrorResponse(t *testing.T) {
	t.Run("UnmarshalJSONFrom", func(t *testing.T) {
		t.Run("error", func(t *testing.T) {
			var out ollama.ErrorResponse
			if err := json.Unmarshal([]byte(`[]`), &out); err == nil {
				t.Fatal("accepted an array error envelope")
			}
		})

		old := internal.BeLenient
		t.Cleanup(func() { internal.BeLenient = old })
		const body = `{"error":{"message":"failed","type":"api_error","unknown":true}}`
		t.Run("lenient decoder overrides strict default", func(t *testing.T) {
			internal.BeLenient = false
			var out ollama.ErrorResponse
			if err := json.Unmarshal([]byte(body), &out, json.RejectUnknownMembers(false)); err != nil {
				t.Fatal(err)
			}
			if out.Error() != "failed" {
				t.Fatalf("error = %q, want failed", out.Error())
			}
			if err := jsonv1.Unmarshal([]byte(body), &out); err == nil {
				t.Fatal("legacy decode accepted the extra key with the strict provider default")
			}
		})
		t.Run("strict decoder overrides lenient default", func(t *testing.T) {
			internal.BeLenient = true
			var out ollama.ErrorResponse
			if err := json.Unmarshal([]byte(body), &out, json.RejectUnknownMembers(true)); !internal.IsUnknownJSONField(err) {
				t.Fatalf("want unknown field error, got %v", err)
			}
			if err := jsonv1.Unmarshal([]byte(body), &out); err != nil || out.Error() != "failed" {
				t.Fatalf("legacy decode: got %q, %v", out.Error(), err)
			}
		})
		t.Run("default policy", func(t *testing.T) {
			for _, lenient := range []bool{false, true} {
				internal.BeLenient = lenient
				for _, body := range []string{`{"error":"failed","unknown":true}`, `{"error":{"message":"failed","type":"api_error","param":null,"code":null,"unknown":true}}`} {
					var out ollama.ErrorResponse
					err := json.Unmarshal([]byte(body), &out)
					if (err == nil) != lenient {
						t.Fatalf("lenient %t: error %v", lenient, err)
					}
					if lenient && out.Error() != "failed" {
						t.Fatalf("error %+v", out)
					}
				}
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
