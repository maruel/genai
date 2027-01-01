// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for Gemini provider json schema.

package gemini

import (
	"bytes"
	"encoding/json/v2"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"github.com/maruel/genai"
)

func TestSchema(t *testing.T) {
	t.Parallel()

	t.Run("FromJSONSchema", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			data := []struct {
				name string
				in   string
				want Schema
			}{
				{
					name: "nullable via anyOf with null second",
					in:   `{"anyOf":[{"type":"string"},{"type":"null"}]}`,
					want: Schema{Type: TypeString, Nullable: true},
				},
				{
					name: "nullable via anyOf with null first",
					in:   `{"anyOf":[{"type":"null"},{"type":"integer"}]}`,
					want: Schema{Type: TypeInteger, Nullable: true},
				},
				{
					name: "nullable via type array null first",
					in:   `{"type":["null","integer"]}`,
					want: Schema{Type: TypeInteger, Nullable: true},
				},
				{
					name: "anyOf non-nullable union",
					in:   `{"anyOf":[{"type":"string"},{"type":"integer"}]}`,
					want: Schema{
						AnyOf: []*Schema{
							{Type: TypeString},
							{Type: TypeInteger},
						},
					},
				},
				{
					name: "integer enum large value",
					in:   `{"type":"integer","enum":[9007199254740993]}`,
					want: Schema{Type: TypeInteger, Enum: []string{"9007199254740993"}},
				},
				{
					name: "no type field",
					in:   `{"description":"schemaless"}`,
					want: Schema{Description: "schemaless"},
				},
			}
			for _, line := range data {
				t.Run(line.name, func(t *testing.T) {
					t.Parallel()

					s := Schema{}
					if err := s.FromJSONSchema(genai.JSONSchema(line.in)); err != nil {
						t.Fatal(err)
					}
					if diff := cmp.Diff(line.want, s); diff != "" {
						t.Errorf("Schema mismatch (-want +got):\n%s", diff)
					}
				})
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			data := []struct {
				name string
				in   string
				want string
			}{
				{
					name: "invalid json",
					in:   `not json`,
					want: "invalid JSON schema: jsontext: invalid character 'o' in literal null (expecting 'u') after offset 1",
				},
				{
					name: "unsupported type in property",
					in:   `{"type":"object","properties":{"a":{"type":"bad"}}}`,
					want: `property "a": unsupported JSON Schema type: "bad"`,
				},
				{
					name: "unsupported type in items",
					in:   `{"type":"array","items":{"type":"bad"}}`,
					want: `items: unsupported JSON Schema type: "bad"`,
				},
				{
					name: "unsupported type in anyOf",
					in:   `{"anyOf":[{"type":"string"},{"type":"bad"}]}`,
					want: `anyOf[1]: unsupported JSON Schema type: "bad"`,
				},
				{
					name: "boolean enum value",
					in:   `{"type":"string","enum":["A",true]}`,
					want: `enum[1]: unsupported value true, must be string or number`,
				},
			}
			for _, line := range data {
				t.Run(line.name, func(t *testing.T) {
					t.Parallel()

					s := Schema{}
					if err := s.FromJSONSchema(genai.JSONSchema(line.in)); err == nil {
						t.Fatal("expected error")
					} else if got := err.Error(); got != line.want {
						t.Errorf("got error %q, want %q", got, line.want)
					}
				})
			}
		})
	})
}

func TestChatRequest(t *testing.T) {
	t.Parallel()

	t.Run("Init", func(t *testing.T) {
		t.Parallel()

		t.Run("thinking", func(t *testing.T) {
			t.Parallel()

			for _, tc := range []struct {
				name, model string
				opts        []genai.GenOption
				want        ThinkingConfig
			}{
				{"minimal_flash_budget", "gemini-2.5-flash", []genai.GenOption{genai.EffortMinimal}, ThinkingConfig{ThinkingBudget: new(int64(128))}},
				{"minimal_lite_budget", "gemini-2.5-flash-lite", []genai.GenOption{genai.EffortMinimal}, ThinkingConfig{ThinkingBudget: new(int64(512))}},
				{"flash_budget", "gemini-2.5-flash", []genai.GenOption{genai.EffortOff}, ThinkingConfig{ThinkingBudget: new(int64(0))}},
				{"pro_budget", "gemini-2.5-pro", []genai.GenOption{genai.EffortMax}, ThinkingConfig{ThinkingBudget: new(int64(32768))}},
				{"pro_minimum", "gemini-3.8-pro", []genai.GenOption{genai.EffortOff}, ThinkingConfig{ThinkingLevel: ThinkingLevelLow}},
				{"live_minimal", "gemini-4-live", []genai.GenOption{genai.EffortOff}, ThinkingConfig{ThinkingLevel: ThinkingLevelMinimal}},
				{"summaries_before_level", "gemini-3.8-flash", []genai.GenOption{genai.IncludeReasoning, genai.EffortMedium}, ThinkingConfig{ThinkingLevel: ThinkingLevelMedium, IncludeThoughts: true}},
				{"level_before_summaries", "gemini-3.8-flash", []genai.GenOption{genai.EffortLow, genai.IncludeReasoning}, ThinkingConfig{ThinkingLevel: ThinkingLevelLow, IncludeThoughts: true}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					var r ChatRequest
					if err := r.Init(genai.Messages{genai.NewTextMessage("hello")}, tc.model, tc.opts...); err != nil {
						t.Fatal(err)
					}
					if diff := cmp.Diff(&tc.want, r.GenerationConfig.ThinkingConfig); diff != "" {
						t.Fatal(diff)
					}
				})
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("options", func(t *testing.T) {
				t.Parallel()

				var in ChatRequest
				if err := in.Init(genai.Messages{genai.NewTextMessage("hello")}, "gemini-3.8-flash", &genai.GenOptionText{Temperature: -1}); err == nil {
					t.Fatal("accepted invalid options")
				}
			})
		})
	})
}

func TestDuration(t *testing.T) {
	t.Parallel()

	t.Run("MarshalJSON", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			in   time.Duration
			want string
		}{
			{-1500 * time.Millisecond, `"-1.5s"`},
		} {
			d := Duration(tc.in)
			b, err := json.Marshal(&d)
			if err != nil {
				t.Fatal(err)
			}
			if string(b) != tc.want {
				t.Errorf("%s: got %s, want %s", tc.in, b, tc.want)
			}
			var got Duration
			if err := json.Unmarshal(b, &got); err != nil || got != d {
				t.Errorf("%s: round trip %v: %v", tc.in, time.Duration(got), err)
			}
		}
	})
}

func TestSignatureOnlyStreamReplay(t *testing.T) {
	t.Parallel()

	// A text chunk followed by an empty-text signature chunk is returned by
	// Gemini's stream API. The signature must stay a separate ordered part.
	raw := []string{
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"Task 7 is waiting."}]}}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"","thoughtSignature":"c2lnbmF0dXJl"}]}}]}`,
	}
	chunks := make([]ChatStreamChunkResponse, len(raw))
	for i, s := range raw {
		if err := json.Unmarshal([]byte(s), &chunks[i]); err != nil {
			t.Fatal(err)
		}
	}
	fragments, finish := ProcessStream(func(yield func(ChatStreamChunkResponse) bool) {
		for _, c := range chunks {
			if !yield(c) {
				return
			}
		}
	})
	m := genai.Message{}
	for f := range fragments {
		if err := m.Accumulate(&f); err != nil {
			t.Fatal(err)
		}
	}
	if _, _, err := finish(); err != nil {
		t.Fatal(err)
	}
	before, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Replies) != 2 || m.Replies[0].Text != "Task 7 is waiting." || len(m.Replies[0].Opaque) != 0 || m.Replies[1].Text != "" {
		t.Fatalf("assembled replies lost part boundaries: %#v", m)
	}
	if err := json.Unmarshal(before, &m); err != nil {
		t.Fatal(err)
	}
	req := ChatRequest{}
	if err := req.Init(genai.Messages{genai.NewTextMessage("Check task 7."), m}, "gemini-flash-lite-latest"); err != nil {
		t.Fatal(err)
	}
	want := []Part{{Text: "Task 7 is waiting."}, {ThoughtSignature: []byte("signature")}}
	if diff := cmp.Diff(want, req.Contents[1].Parts); diff != "" {
		t.Fatal(diff)
	}
	after, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(before, after) {
		t.Fatal("request mutated returned message")
	}
	syncMsg := genai.Message{}
	if err := chunks[1].Candidates[0].Content.To(&syncMsg); err != nil {
		t.Fatal(err)
	}
	syncJSON, err := json.Marshal(syncMsg.Replies)
	if err != nil {
		t.Fatal(err)
	}
	streamJSON, err := json.Marshal(m.Replies[1:])
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(syncJSON, streamJSON) {
		t.Fatalf("sync %s != stream %s", syncJSON, streamJSON)
	}
}

func TestContent(t *testing.T) {
	t.Parallel()

	t.Run("To", func(t *testing.T) {
		t.Parallel()

		t.Run("raw audio", func(t *testing.T) {
			t.Parallel()

			t.Run("valid", func(t *testing.T) {
				t.Parallel()

				// No recording has stereo audio, an uppercase type or an omitted channel count.
				for _, tc := range []struct {
					mimeType       string
					channels, rate byte
				}{
					{"audio/L16;codec=pcm;rate=100", 1, 100},
					{"audio/l16; rate=200; channels=2", 2, 200},
				} {
					c := Content{Parts: []Part{{InlineData: Blob{MimeType: tc.mimeType, Data: []byte{1, 0, 2, 0}}}}}
					var m genai.Message
					if err := c.To(&m); err != nil {
						t.Fatal(err)
					}
					_, b, err := m.Replies[0].Doc.Read(1 << 20)
					if err != nil {
						t.Fatal(err)
					}
					if b[22] != tc.channels || b[24] != tc.rate {
						t.Errorf("%s: got %d channels at %d Hz", tc.mimeType, b[22], b[24])
					}
				}
			})
			t.Run("error", func(t *testing.T) {
				t.Parallel()

				for _, tc := range []struct{ name, mimeType, want string }{
					{"parameter", "audio/l16; rate", `invalid mime type "audio/l16; rate": mime: invalid media parameter`},
					{"no rate", "audio/l16", `invalid sample rate in mime type "audio/l16": strconv.Atoi: parsing "": invalid syntax`},
					{"channels", "audio/l16; rate=100; channels=x", `invalid channel count in mime type "audio/l16; rate=100; channels=x": strconv.Atoi: parsing "x": invalid syntax`},
					{"half sample", "audio/l16; rate=100", `mime type "audio/l16; rate=100": WAV data must contain complete PCM16 samples`},
				} {
					t.Run(tc.name, func(t *testing.T) {
						t.Parallel()

						c := Content{Parts: []Part{{InlineData: Blob{MimeType: tc.mimeType, Data: []byte{1}}}}}
						if err := c.To(&genai.Message{}); err == nil || err.Error() != tc.want {
							t.Fatalf("got %v, want %s", err, tc.want)
						}
					})
				}
			})
		})
	})
}

func TestProcessStream(t *testing.T) {
	t.Parallel()

	t.Run("error", func(t *testing.T) {
		t.Parallel()

		replies, finish := ProcessStream(func(yield func(ChatStreamChunkResponse) bool) {
			half := Part{InlineData: Blob{MimeType: "audio/l16; rate=100", Data: []byte{1}}}
			yield(ChatStreamChunkResponse{Candidates: []ResponseCandidate{{Content: Content{Parts: []Part{half}}}}})
		})
		for r := range replies {
			t.Errorf("got %+v", r)
		}
		const want = `mime type "audio/l16; rate=100": WAV data must contain complete PCM16 samples`
		if _, _, err := finish(); err == nil || err.Error() != want {
			t.Fatalf("got %v, want %s", err, want)
		}
	})
	t.Run("raw audio between text", func(t *testing.T) {
		t.Parallel()

		audio := Part{InlineData: Blob{MimeType: "audio/l16; rate=100", Data: []byte{1, 0}}}
		replies, finish := ProcessStream(func(yield func(ChatStreamChunkResponse) bool) {
			for _, p := range []Part{{Text: "a"}, audio, audio, {Text: "b"}} {
				if !yield(ChatStreamChunkResponse{Candidates: []ResponseCandidate{{Content: Content{Parts: []Part{p}}}}}) {
					return
				}
			}
		})
		var got []string
		for r := range replies {
			if r.Doc.IsZero() {
				got = append(got, r.Text)
				continue
			}
			mimeType, b, err := r.Doc.Read(1 << 20)
			if err != nil {
				t.Fatal(err)
			}
			got = append(got, mimeType, string(b[40:]))
		}
		if _, _, err := finish(); err != nil {
			t.Fatal(err)
		}
		if diff := cmp.Diff([]string{"a", "audio/wav", "\x04\x00\x00\x00\x01\x00\x01\x00", "b"}, got); diff != "" {
			t.Fatal(diff)
		}
	})
}

func TestPart(t *testing.T) {
	t.Parallel()

	t.Run("FromReply", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			t.Run("thinking_signature", func(t *testing.T) {
				t.Parallel()

				var got Part
				if err := got.FromReply(&genai.Reply{Reasoning: "thinking", Opaque: map[string]any{"signature": []byte("signed")}}); err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(Part{Text: "thinking", Thought: true, ThoughtSignature: []byte("signed")}, got); diff != "" {
					t.Fatal(diff)
				}
			})
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("conflicting_signatures", func(t *testing.T) {
				t.Parallel()

				var p Part
				if err := p.FromReply(&genai.Reply{Opaque: map[string]any{"signature": []byte("signed")}, ToolCall: genai.ToolCall{ID: "call", Name: "status", Arguments: `{}`, Opaque: map[string]any{"signature": []byte("signed")}}}); err == nil {
					t.Fatal("accepted duplicate thought signatures")
				}
			})
			for _, tc := range []struct {
				name   string
				opaque map[string]any
			}{
				{"extra", map[string]any{"signature": []byte("signature"), "extra": true}},
				{"invalid_base64", map[string]any{"signature": "%%%"}},
				{"wrong_type", map[string]any{"signature": true}},
				{"empty", map[string]any{"signature": ""}},
				{"absent", nil},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					var p Part
					if err := p.FromReply(&genai.Reply{Opaque: tc.opaque}); err == nil {
						t.Fatal("accepted invalid metadata-only reply")
					}
				})
			}
		})
	})
}

func TestEmbedContentConfig(t *testing.T) {
	t.Parallel()

	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for _, tc := range []embeddingConfigCase{
				{"invalid task", EmbedContentConfig{TaskType: "bad"}},
				{"title without retrieval document", EmbedContentConfig{Title: "Cats"}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					if err := tc.in.Validate(); err == nil {
						t.Fatal("expected error")
					}
				})
			}
		})
	})
}

func TestEmbeddingRequest(t *testing.T) {
	t.Parallel()

	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			valid := EmbeddingRequest{Model: "models/gemini-embedding-2", Content: Content{Parts: []Part{{Text: "hello"}}}}
			for _, tc := range []embeddingRequestErrorCase{
				{"missing parts", func(r *EmbeddingRequest) { r.Content.Parts = nil }},
				{"invalid config", func(r *EmbeddingRequest) { r.EmbedContentConfig.OutputDimensionality = -1 }},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					r := valid
					tc.modify(&r)
					if err := r.Validate(); err == nil {
						t.Fatal("expected error")
					}
				})
			}
		})
	})
}

func TestBatchEmbeddingRequest(t *testing.T) {
	t.Parallel()

	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for _, tc := range []embeddingBatchErrorCase{
				{"invalid request", BatchEmbeddingRequest{Requests: []EmbeddingRequest{{}}}},
				{"mixed models", BatchEmbeddingRequest{Requests: []EmbeddingRequest{
					{Model: "models/gemini-embedding-2", Content: Content{Parts: []Part{{Text: "hello"}}}},
					{Model: "models/other-model", Content: Content{Parts: []Part{{Text: "world"}}}},
				}}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					if err := tc.in.Validate(); err == nil {
						t.Fatal("expected error")
					}
				})
			}
		})
	})
}

type embeddingRequestErrorCase struct {
	name   string
	modify func(*EmbeddingRequest)
}

type embeddingBatchErrorCase struct {
	name string
	in   BatchEmbeddingRequest
}

// embeddingConfigCase exercises native configuration validation.
type embeddingConfigCase struct {
	name string
	in   EmbedContentConfig
}
