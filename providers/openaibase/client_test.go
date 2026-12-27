// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the shared OpenAI-compatible client operations.

package openaibase

import (
	"bytes"
	"encoding/base64"
	"encoding/json/v2"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/internaltest"
)

func TestErrorResponse(t *testing.T) {
	t.Parallel()

	var got ErrorResponse
	if err := internal.UnmarshalJSON([]byte(`{"error":{"type":"resource_unavailable","code":"flex_unavailable","headers":{"retry-after":"300","x-retry-metadata":"NO_MORE_RETRY"},"message":"Try standard processing.","param":null}}`), &got); err != nil {
		t.Fatal(err)
	}
	if got.ErrorVal.Headers["retry-after"] != "300" || got.ErrorVal.Headers["x-retry-metadata"] != "NO_MORE_RETRY" {
		t.Fatalf("headers = %+v", got.ErrorVal.Headers)
	}
}

func TestClient(t *testing.T) {
	t.Parallel()

	t.Run("Embed", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			t.Run("reordered results", func(t *testing.T) {
				t.Parallel()

				body := `{"object":"list","data":[{"object":"embedding","index":1,"embedding":"AAAAAAAAgEA="},{"object":"embedding","index":0,"embedding":"AAAAQAAAQMA="}],"usage":{"prompt_tokens":7,"total_tokens":7}}`
				c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Model: "embedding-test", Client: http.Client{Transport: embeddingResponseTransport{body: body}}}, BaseURL: "http://localhost/v1"}
				out, err := c.Embed(t.Context(), &genai.EmbeddingRequest{Inputs: []genai.Request{{Text: "a"}, {Text: "b"}}})
				if err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(out.Embeddings, [][]float32{{2, -3}, {0, 4}}) || out.Usage.InputTokens != 7 || out.Usage.TotalTokens != 7 {
					t.Fatalf("response %+v", out)
				}
			})
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("nil request", func(t *testing.T) {
				t.Parallel()

				c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Model: "embedding-test", Client: http.Client{Transport: internaltest.NoTransport{T: t}}}, BaseURL: "http://localhost/v1"}
				if out, err := c.Embed(t.Context(), nil); out != nil || err == nil || !strings.Contains(err.Error(), "required") {
					t.Fatalf("response %+v, error %v", out, err)
				}
			})
			t.Run("response", func(t *testing.T) {
				t.Parallel()

				for _, tc := range []embeddingResponseCase{{"result count", `{"data":[]}`},
					{"duplicate index", `{"data":[{"index":0,"embedding":"AACAPwAAAEA="},{"index":0,"embedding":"AACAPwAAAEA="}]}`},
					{"invalid vector", `{"data":[{"index":0,"embedding":"AAAAAAAAAAA="},{"index":1,"embedding":"AACAPwAAAEA="}]}`},
					{"dimensions", `{"data":[{"index":0,"embedding":"AACAPwAAAEAAAEBA"},{"index":1,"embedding":"AACAPwAAAEAAAEBA"}]}`},
					{"decode", `{"data":[{"index":0,"embedding":"AACAPw=="},{"index":1,"embedding":"AA=="}]}`}} {
					t.Run(tc.name, func(t *testing.T) {
						t.Parallel()

						c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Model: "embedding-test", Client: http.Client{Transport: embeddingResponseTransport{body: tc.body}}}, BaseURL: "http://localhost/v1"}
						out, err := c.Embed(t.Context(), &genai.EmbeddingRequest{Inputs: []genai.Request{{Text: "a"}, {Text: "b"}}, Dimensions: 2})
						if _, ok := errors.AsType[*internal.BadError](err); !ok || out != nil {
							t.Fatalf("response %+v, error %v", out, err)
						}
					})
				}
			})
			t.Run("API", func(t *testing.T) {
				t.Parallel()

				const dims = `{"error":{"message":"Unsupported parameter: 'dimensions'.","type":"invalid_request_error","param":"dimensions","code":"unsupported_parameter"}}`
				for _, tc := range []embeddingAPIErrorCase{
					{"unsupported dimensions", dims, 2, true},
				} {
					t.Run(tc.name, func(t *testing.T) {
						t.Parallel()

						c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Model: "embedding-test", Client: http.Client{Transport: embeddingResponseTransport{body: tc.body, status: http.StatusBadRequest}}}, BaseURL: "http://localhost/v1"}
						out, err := c.Embed(t.Context(), &genai.EmbeddingRequest{Inputs: []genai.Request{{Text: "a"}}, Dimensions: tc.dimensions})
						e, unsupported := errors.AsType[*base.ErrNotSupported](err)
						if out != nil || err == nil || unsupported != tc.unsupported || unsupported && !slices.Contains(e.Options, "EmbeddingRequest.Dimensions") {
							t.Fatalf("response %+v, error %v", out, err)
						}
					})
				}
			})
		})
	})

	t.Run("EmbedRaw", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("input", func(t *testing.T) {
				t.Parallel()

				c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Model: "embedding-test", Client: http.Client{Transport: internaltest.NoTransport{T: t}}}, BaseURL: "http://localhost/v1"}
				var out EmbeddingResponse
				if err := c.EmbedRaw(t.Context(), nil, &out); err == nil {
					t.Fatal("expected nil request error")
				}
				in := EmbeddingRequest{Model: "embedding-test", Input: EmbeddingInput{Texts: []string{"hello"}}}
				if err := c.EmbedRaw(t.Context(), &in, nil); err == nil {
					t.Fatal("expected nil response error")
				}
				if err := c.EmbedRaw(t.Context(), &EmbeddingRequest{}, &out); err == nil {
					t.Fatal("expected invalid request error")
				}
			})
			for _, lenient := range []bool{false, true} {
				t.Run(strconv.FormatBool(lenient), func(t *testing.T) {
					t.Parallel()

					c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Model: "embedding-test", Lenient: lenient, Client: http.Client{Transport: embeddingResponseTransport{body: `{"data":[{"index":0,"embedding":"AACAPw=="},{"index":1,"embedding":"AA=="}]}`}}}, BaseURL: "http://localhost/v1"}
					var out EmbeddingResponse
					err := c.EmbedRaw(t.Context(), &EmbeddingRequest{Model: "embedding-test", Input: EmbeddingInput{Texts: []string{"a", "b"}}}, &out)
					if _, ok := errors.AsType[*internal.BadError](err); !ok || !reflect.ValueOf(out).IsZero() {
						t.Fatalf("response %+v, error %v", out, err)
					}
				})
			}
		})
	})

	t.Run("BatchCancel", func(t *testing.T) {
		t.Parallel()
		tr := &batchTransport{body: `{"id":"batch_1","object":"batch","status":"cancelling"}`}
		c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: http.Client{Transport: tr}}, BaseURL: "http://localhost/v1"}
		got, err := c.BatchCancel(t.Context(), "batch_1")
		if err != nil {
			t.Fatal(err)
		}
		if tr.method != http.MethodPost || tr.url != "http://localhost/v1/batches/batch_1/cancel" || got.ID != "batch_1" || got.Status != "cancelling" {
			t.Fatalf("method=%q url=%q got=%+v", tr.method, tr.url, got)
		}
	})

	t.Run("ListModels", func(t *testing.T) {
		t.Parallel()

		newClient := func(t *testing.T, path string, pages []internaltest.PageExchange) *Client {
			return &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: http.Client{Transport: internaltest.NewPageTransport(t, path, pages)}}, BaseURL: "http://localhost/v1"}
		}
		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			c := newClient(t, "/v1/models", []internaltest.PageExchange{
				{Query: "", Body: `{"object":"list","data":[{"id":"a"}],"last_id":"x/1+","has_more":true}`},
				{Query: "after=x%2F1%2B", Body: `{"object":"list","data":[{"id":"b"}],"has_more":false}`},
			})
			got, err := c.ListModels(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 2 || got[0].GetID() != "a" || got[1].GetID() != "b" {
				t.Fatalf("got %v", got)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			c := newClient(t, "/v1/models", []internaltest.PageExchange{
				{Query: "", Body: `{"object":"list","data":[{"id":"a"}],"has_more":true}`},
			})
			if got, err := c.ListModels(t.Context()); err == nil || !strings.Contains(err.Error(), "missing after cursor") || got != nil {
				t.Fatalf("got %v, err = %v", got, err)
			}
		})
	})

	t.Run("BatchList", func(t *testing.T) {
		t.Parallel()
		tr := &batchTransport{body: `{"object":"list","data":[{"id":"batch_2","object":"batch","status":"completed"}],"first_id":"batch_2","last_id":"batch_2","has_more":false}`}
		c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: http.Client{Transport: tr}}, BaseURL: "http://localhost/v1"}
		got, err := c.BatchList(t.Context(), "batch_1", 10)
		if err != nil {
			t.Fatal(err)
		}
		if tr.method != http.MethodGet || tr.url != "http://localhost/v1/batches?after=batch_1&limit=10" || len(got.Data) != 1 || got.Data[0].ID != "batch_2" || got.FirstID != "batch_2" || got.LastID != "batch_2" || got.HasMore {
			t.Fatalf("method=%q url=%q got=%+v", tr.method, tr.url, got)
		}
	})

	t.Run("RealtimeClientSecretCreate", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			const respBody = `{"value":"ek_test_123","expires_at":1700000600,"session":{"id":"sess_1","object":"realtime.session","type":"realtime","model":"gpt-realtime","instructions":"Be brief.","output_modalities":["audio"],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":{"type":"server_vad","create_response":true,"interrupt_response":true},"transcription":null},"output":{"format":{"type":"audio/pcm","rate":24000},"voice":"marin"}},"tools":[]}}`
			tr := &batchTransport{body: respBody}
			c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: http.Client{Transport: tr}}, BaseURL: "http://localhost/v1"}
			got, err := c.RealtimeClientSecretCreate(t.Context(), &RealtimeClientSecretRequest{
				ExpiresAfter: &RealtimeClientSecretExpiresAfter{Anchor: RealtimeClientSecretAnchorCreatedAt, Seconds: 600},
				Session: &RealtimeClientSecretSession{
					Type:             SessionRealtime,
					Model:            "gpt-realtime",
					Instructions:     "Be brief.",
					OutputModalities: Modalities{genai.ModalityAudio},
					Audio: SessionUpdateAudio{
						Output: SessionUpdateAudioOutput{Voice: &Voice{Name: "marin"}},
					},
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			if tr.method != http.MethodPost || tr.url != "http://localhost/v1/realtime/client_secrets" {
				t.Fatalf("method=%q url=%q", tr.method, tr.url)
			}
			if got.Value != "ek_test_123" || got.ExpiresAt != 1700000600 || got.Session.ID != "sess_1" || got.Session.Type != SessionRealtime || got.Session.Audio.Output.Voice.Name != "marin" {
				t.Fatalf("got = %+v", got)
			}
			// Nil request sends an empty JSON object.
			trNil := &batchTransport{body: respBody}
			cNil := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: http.Client{Transport: trNil}}, BaseURL: "http://localhost/v1"}
			if _, err := cNil.RealtimeClientSecretCreate(t.Context(), nil); err != nil {
				t.Fatal(err)
			}
			if strings.TrimSpace(trNil.reqBody) != "{}" {
				t.Fatalf("nil req body = %q, want {}", trNil.reqBody)
			}
			// Transcription session request.
			const txResp = `{"value":"ek_tx_1","expires_at":1700000600,"session":{"id":"sess_tx","object":"realtime.transcription_session","type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":null,"transcription":{"model":"gpt-transcribe"}}},"include":["item.input_audio_transcription.logprobs"]}}`
			trTx := &batchTransport{body: txResp}
			cTx := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: http.Client{Transport: trTx}}, BaseURL: "http://localhost/v1"}
			gotTx, err := cTx.RealtimeClientSecretCreate(t.Context(), &RealtimeClientSecretRequest{
				Session: &RealtimeClientSecretSession{
					Type: SessionTranscription,
					Audio: SessionUpdateAudio{
						Input: SessionUpdateAudioInput{
							Transcription: base.Nullable[Transcription]{Set: true, Value: &Transcription{Model: "gpt-transcribe"}},
							TurnDetection: base.Nullable[TurnDetection]{Set: true, Value: nil},
						},
					},
					Include: []IncludeKind{IncludeLogprobs},
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			if gotTx.Value != "ek_tx_1" || gotTx.Session.Type != SessionTranscription || gotTx.Session.Object != ObjectTranscriptionSession {
				t.Fatalf("gotTx = %+v", gotTx)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: http.Client{Transport: internaltest.NoTransport{T: t}}}, BaseURL: "http://localhost/v1"}
			for _, tc := range []struct {
				name string
				req  *RealtimeClientSecretRequest
			}{
				{"bad anchor", &RealtimeClientSecretRequest{ExpiresAfter: &RealtimeClientSecretExpiresAfter{Anchor: "other"}}},
				{"seconds low", &RealtimeClientSecretRequest{ExpiresAfter: &RealtimeClientSecretExpiresAfter{Seconds: 9}}},
				{"seconds high", &RealtimeClientSecretRequest{ExpiresAfter: &RealtimeClientSecretExpiresAfter{Seconds: 7201}}},
				{"bad session type", &RealtimeClientSecretRequest{Session: &RealtimeClientSecretSession{Type: "other"}}},
				{"transcription with model", &RealtimeClientSecretRequest{Session: &RealtimeClientSecretSession{Type: SessionTranscription, Model: "gpt-realtime"}}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					if _, err := c.RealtimeClientSecretCreate(t.Context(), tc.req); err == nil {
						t.Fatalf("expected error for %+v", tc.req)
					}
				})
			}
		})
	})

	t.Run("SelectBestTextModel", func(t *testing.T) {
		t.Parallel()

		models := []genai.Model{
			&Model{ID: "gpt-6-astra", Created: base.TimeS(600)},
			&Model{ID: "gpt-6.1-sol", Created: base.TimeS(800)},
			&Model{ID: "gpt-6.1-terra", Created: base.TimeS(700)},
			&Model{ID: "gpt-5.6", Created: base.TimeS(300)},
			&Model{ID: "gpt-5.6-sol", Created: base.TimeS(300)},
			&Model{ID: "gpt-5.6-terra", Created: base.TimeS(300)},
			&Model{ID: "gpt-5.6-luna", Created: base.TimeS(300)},
			&Model{ID: "gpt-5.4-mini", Created: base.TimeS(200)},
			&Model{ID: "gpt-5.4-nano", Created: base.TimeS(200)},
			&Model{ID: "gpt-5.6-sol-2026-07-09", Created: base.TimeS(400)},
			&Model{ID: "gpt-5.6-pro", Created: base.TimeS(400)},
			&Model{ID: "gpt-5.6-codex", Created: base.TimeS(400)},
			&Model{ID: "gpt-transcribe", Created: base.TimeS(500)},
			&Model{ID: "gpt-live-transcribe", Created: base.TimeS(500)},
			&Model{ID: "gpt-live-1", Created: base.TimeS(600)},
		}
		c := &Client{PreloadedModels: models}
		data := []struct {
			name string
			in   genai.ProviderOptionModel
			want string
		}{
			{name: "sota", in: genai.ModelSOTA, want: "gpt-6-astra"},
			{name: "cheap", in: genai.ModelCheap, want: "gpt-5.6-luna"},
			{name: "default", in: "", want: "gpt-6.1-terra"},
		}
		for _, tc := range data {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				got, err := c.SelectBestTextModel(t.Context(), string(tc.in))
				if err != nil {
					t.Fatal(err)
				}
				if got != tc.want {
					t.Fatalf("got %q, want %q", got, tc.want)
				}
			})
		}
	})
	t.Run("SelectBestImageModel", func(t *testing.T) {
		t.Parallel()

		models := []genai.Model{
			&Model{ID: "gpt-image-1-mini", Created: base.TimeS(200)},
			&Model{ID: "gpt-image-2", Created: base.TimeS(300)},
			&Model{ID: "gpt-image-2-2026-04-21", Created: base.TimeS(400)},
			&Model{ID: "gpt-image-2.5-sunburst", Created: base.TimeS(500)},
		}
		c := &Client{PreloadedModels: models}
		data := []struct {
			name string
			in   genai.ProviderOptionModel
			want string
		}{
			{name: "good", in: genai.ModelGood, want: "gpt-image-2.5-sunburst"},
			{name: "cheap", in: genai.ModelCheap, want: "gpt-image-1-mini"},
		}
		for _, tc := range data {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				got, err := c.SelectBestImageModel(t.Context(), string(tc.in))
				if err != nil {
					t.Fatal(err)
				}
				if got != tc.want {
					t.Fatalf("got %q, want %q", got, tc.want)
				}
			})
		}
	})

	t.Run("GenDoc", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			t.Run("generation options", func(t *testing.T) {
				t.Parallel()
				wantImg := []byte("generated-webp-bytes")
				var gotPath string
				var gotReq ImageRequest
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					gotPath = r.URL.Path
					body, err := io.ReadAll(r.Body)
					if err != nil {
						t.Errorf("read body: %v", err)
						return
					}
					if err := json.Unmarshal(body, &gotReq); err != nil {
						t.Errorf("unmarshal request: %v", err)
						return
					}
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, `{"created":1,"output_format":"webp","data":[{"b64_json":"`+base64.StdEncoding.EncodeToString(wantImg)+`"}],"usage":{"input_tokens":10,"output_tokens":20,"total_tokens":30}}`)
				}))
				t.Cleanup(srv.Close)

				c := &Client{
					Impl:    &base.ProviderBase[*ErrorResponse]{Model: "gpt-image-2.5-sunburst", Client: *srv.Client()},
					BaseURL: srv.URL + "/v1",
				}
				msg := genai.NewTextMessage("draw a cat")
				res, err := c.GenDoc(t.Context(), &msg, &GenOptionImage{
					Background:        BackgroundTransparent,
					Quality:           ImageQualityHigh,
					OutputFormat:      ImageOutputFormatWebP,
					OutputCompression: 85,
					Moderation:        ImageModerationLow,
					Complexity:        ImageComplexityHigh,
					SafetyIdentifier:  "user-hash-1",
				}, &genai.GenOptionImage{Width: 1024, Height: 1024})
				if err != nil {
					t.Fatal(err)
				}
				if gotPath != "/v1/images/generations" {
					t.Fatalf("path = %q, want /v1/images/generations", gotPath)
				}
				if gotReq.Background != BackgroundTransparent || gotReq.Quality != "high" || gotReq.OutputFormat != "webp" ||
					gotReq.OutputCompression != 85 || gotReq.Moderation != "low" || gotReq.Complexity != ImageComplexityHigh ||
					gotReq.SafetyIdentifier != "user-hash-1" || gotReq.Size != "1024x1024" {
					t.Fatalf("request = %+v", gotReq)
				}
				if len(res.Replies) != 1 || res.Replies[0].Doc.Filename != "content.webp" {
					t.Fatalf("replies = %+v", res.Replies)
				}
				gotImg, err := io.ReadAll(res.Replies[0].Doc.Src)
				if err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(gotImg, wantImg) || res.Usage.InputTokens != 10 || res.Usage.OutputTokens != 20 || res.Usage.TotalTokens != 30 {
					t.Fatalf("img=%q usage=%+v", gotImg, res.Usage)
				}
			})

			t.Run("edit single image", func(t *testing.T) {
				t.Parallel()
				inImg := []byte("input-png-bytes")
				outImg := []byte("edited-png-bytes")
				var gotPath string
				var gotFields map[string]string
				var gotFileField, gotFileName, gotFileCT string
				var gotFileBytes []byte
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					gotPath = r.URL.Path
					mr, err := r.MultipartReader()
					if err != nil {
						t.Errorf("multipart reader: %v", err)
						return
					}
					gotFields = map[string]string{}
					for {
						p, err := mr.NextPart()
						if errors.Is(err, io.EOF) {
							break
						}
						if err != nil {
							t.Errorf("next part: %v", err)
							return
						}
						data, err := io.ReadAll(p)
						if err != nil {
							t.Errorf("read part: %v", err)
							return
						}
						if p.FileName() != "" {
							gotFileField = p.FormName()
							gotFileName = p.FileName()
							gotFileCT = p.Header.Get("Content-Type")
							gotFileBytes = data
						} else {
							gotFields[p.FormName()] = string(data)
						}
					}
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, `{"created":1,"output_format":"png","data":[{"b64_json":"`+base64.StdEncoding.EncodeToString(outImg)+`"}],"usage":{"input_tokens":50,"output_tokens":100,"total_tokens":150}}`)
				}))
				t.Cleanup(srv.Close)

				c := &Client{
					Impl:    &base.ProviderBase[*ErrorResponse]{Model: "gpt-image-2.5-sunburst", Client: *srv.Client()},
					BaseURL: srv.URL + "/v1",
				}
				msg := genai.Message{
					Requests: []genai.Request{
						{Text: "add a hat"},
						{Doc: genai.Doc{Filename: "cat.png", Src: bytes.NewReader(inImg)}},
					},
				}
				res, err := c.GenDoc(t.Context(), &msg, &GenOptionImage{
					Background:        BackgroundOpaque,
					Quality:           ImageQualityMedium,
					OutputFormat:      ImageOutputFormatPNG,
					OutputCompression: 90,
					Complexity:        ImageComplexityLow,
					SafetyIdentifier:  "user-hash-2",
				})
				if err != nil {
					t.Fatal(err)
				}
				if gotPath != "/v1/images/edits" {
					t.Fatalf("path = %q, want /v1/images/edits", gotPath)
				}
				if gotFileField != "image" || gotFileName != "cat.png" || gotFileCT != "image/png" || !bytes.Equal(gotFileBytes, inImg) {
					t.Fatalf("file field=%q name=%q ct=%q bytes=%q", gotFileField, gotFileName, gotFileCT, gotFileBytes)
				}
				wantFields := map[string]string{
					"prompt":             "add a hat",
					"model":              "gpt-image-2.5-sunburst",
					"background":         "opaque",
					"quality":            "medium",
					"output_format":      "png",
					"output_compression": "90",
					"complexity":         "low",
					"safety_identifier":  "user-hash-2",
				}
				if !reflect.DeepEqual(gotFields, wantFields) {
					t.Fatalf("fields = %+v, want %+v", gotFields, wantFields)
				}
				if len(res.Replies) != 1 || res.Replies[0].Doc.Filename != "content.png" {
					t.Fatalf("replies = %+v", res.Replies)
				}
				gotImg, err := io.ReadAll(res.Replies[0].Doc.Src)
				if err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(gotImg, outImg) || res.Usage.TotalTokens != 150 {
					t.Fatalf("img=%q usage=%+v", gotImg, res.Usage)
				}
			})

			t.Run("edit multiple images", func(t *testing.T) {
				t.Parallel()
				var gotNames []string
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					mr, err := r.MultipartReader()
					if err != nil {
						t.Errorf("multipart reader: %v", err)
						return
					}
					for {
						p, err := mr.NextPart()
						if errors.Is(err, io.EOF) {
							break
						}
						if err != nil {
							t.Errorf("next part: %v", err)
							return
						}
						_, _ = io.Copy(io.Discard, p)
						if p.FileName() != "" {
							gotNames = append(gotNames, p.FormName()+":"+p.FileName())
						}
					}
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, `{"created":1,"output_format":"jpeg","data":[{"b64_json":"`+base64.StdEncoding.EncodeToString([]byte("merged"))+`"}]}`)
				}))
				t.Cleanup(srv.Close)

				c := &Client{
					Impl:    &base.ProviderBase[*ErrorResponse]{Model: "gpt-image-2.5-sunburst", Client: *srv.Client()},
					BaseURL: srv.URL + "/v1",
				}
				msg := genai.Message{
					Requests: []genai.Request{
						{Text: "combine these"},
						{Doc: genai.Doc{Filename: "a.png", Src: bytes.NewReader([]byte("a"))}},
						{Doc: genai.Doc{Filename: "b.webp", Src: bytes.NewReader([]byte("b"))}},
					},
				}
				res, err := c.GenDoc(t.Context(), &msg)
				if err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(gotNames, []string{"image[]:a.png", "image[]:b.webp"}) {
					t.Fatalf("parts = %+v", gotNames)
				}
				if len(res.Replies) != 1 || res.Replies[0].Doc.Filename != "content.jpg" {
					t.Fatalf("replies = %+v", res.Replies)
				}
			})
		})

		t.Run("error", func(t *testing.T) {
			t.Parallel()
			c := &Client{
				Impl:    &base.ProviderBase[*ErrorResponse]{Model: "gpt-image-2.5-sunburst", Client: http.Client{Transport: internaltest.NoTransport{T: t}}},
				BaseURL: "http://localhost/v1",
			}
			t.Run("url doc", func(t *testing.T) {
				t.Parallel()
				msg := genai.Message{Requests: []genai.Request{{Text: "edit"}, {Doc: genai.Doc{URL: "https://example.com/a.png"}}}}
				if _, err := c.GenDoc(t.Context(), &msg); err == nil || !strings.Contains(err.Error(), "Doc.Src") {
					t.Fatalf("err = %v", err)
				}
			})
			t.Run("non-image doc", func(t *testing.T) {
				t.Parallel()
				msg := genai.Message{Requests: []genai.Request{{Text: "edit"}, {Doc: genai.Doc{Filename: "note.txt", Src: bytes.NewReader([]byte("hi"))}}}}
				if _, err := c.GenDoc(t.Context(), &msg); err == nil || !strings.Contains(err.Error(), "MIME type") {
					t.Fatalf("err = %v", err)
				}
			})
			t.Run("too many images", func(t *testing.T) {
				t.Parallel()
				reqs := make([]genai.Request, 0, 18)
				reqs = append(reqs, genai.Request{Text: "edit"})
				for i := range 17 {
					reqs = append(reqs, genai.Request{Doc: genai.Doc{Filename: strconv.Itoa(i) + ".png", Src: bytes.NewReader([]byte("x"))}})
				}
				msg := genai.Message{Requests: reqs}
				if _, err := c.GenDoc(t.Context(), &msg); err == nil || !strings.Contains(err.Error(), "at most 16") {
					t.Fatalf("err = %v", err)
				}
			})
		})
	})

	t.Run("GenDocStream", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			t.Run("generation SSE", func(t *testing.T) {
				t.Parallel()
				p0 := []byte("partial-0")
				p1 := []byte("partial-1")
				final := []byte("final-image")
				var gotReq ImageRequest
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					body, err := io.ReadAll(r.Body)
					if err != nil {
						t.Errorf("read body: %v", err)
						return
					}
					if err := json.Unmarshal(body, &gotReq); err != nil {
						t.Errorf("unmarshal request: %v", err)
						return
					}
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, "event: image_generation.partial_image\n")
					_, _ = io.WriteString(w, `data: {"type":"image_generation.partial_image","b64_json":"`+base64.StdEncoding.EncodeToString(p0)+`","created_at":1,"size":"1024x1024","quality":"high","background":"opaque","output_format":"webp","partial_image_index":0}`+"\n\n")
					_, _ = io.WriteString(w, "event: image_generation.partial_image\n")
					_, _ = io.WriteString(w, `data: {"type":"image_generation.partial_image","b64_json":"`+base64.StdEncoding.EncodeToString(p1)+`","created_at":2,"size":"1024x1024","quality":"high","background":"opaque","output_format":"webp","partial_image_index":1}`+"\n\n")
					_, _ = io.WriteString(w, "event: image_generation.completed\n")
					_, _ = io.WriteString(w, `data: {"type":"image_generation.completed","b64_json":"`+base64.StdEncoding.EncodeToString(final)+`","created_at":3,"size":"1024x1024","quality":"high","background":"opaque","output_format":"webp","usage":{"input_tokens":12,"output_tokens":34,"total_tokens":46,"input_tokens_details":{"text_tokens":12,"image_tokens":0}}}`+"\n\n")
				}))
				t.Cleanup(srv.Close)

				c := &Client{
					Impl:    &base.ProviderBase[*ErrorResponse]{Model: "gpt-image-2.5-sunburst", Client: *srv.Client()},
					BaseURL: srv.URL + "/v1",
				}
				msg := genai.NewTextMessage("draw a lighthouse")
				chunks, finish := c.GenDocStream(t.Context(), &msg, &GenOptionImage{PartialImages: 2, OutputFormat: ImageOutputFormatWebP})
				var gotNames []string
				var gotPayloads [][]byte
				for r := range chunks {
					gotNames = append(gotNames, r.Doc.Filename)
					b, err := io.ReadAll(r.Doc.Src)
					if err != nil {
						t.Fatal(err)
					}
					gotPayloads = append(gotPayloads, b)
				}
				res, err := finish()
				if err != nil {
					t.Fatal(err)
				}
				if !gotReq.Stream || gotReq.PartialImages != 2 {
					t.Fatalf("request = %+v", gotReq)
				}
				if !reflect.DeepEqual(gotNames, []string{"partial_0.webp", "partial_1.webp", "content.webp"}) {
					t.Fatalf("yielded names = %+v", gotNames)
				}
				if !reflect.DeepEqual(gotPayloads, [][]byte{p0, p1, final}) {
					t.Fatalf("yielded payloads = %q", gotPayloads)
				}
				if len(res.Replies) != 1 || res.Replies[0].Doc.Filename != "content.webp" {
					t.Fatalf("final replies = %+v", res.Replies)
				}
				if res.Usage.InputTokens != 12 || res.Usage.OutputTokens != 34 || res.Usage.TotalTokens != 46 {
					t.Fatalf("usage = %+v", res.Usage)
				}
			})

			t.Run("edit SSE", func(t *testing.T) {
				t.Parallel()
				p0 := []byte("edit-partial")
				final := []byte("edit-final")
				var gotStreamField string
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.URL.Path != "/v1/images/edits" {
						t.Errorf("path = %q", r.URL.Path)
						return
					}
					mr, err := r.MultipartReader()
					if err != nil {
						t.Errorf("multipart reader: %v", err)
						return
					}
					for {
						p, err := mr.NextPart()
						if errors.Is(err, io.EOF) {
							break
						}
						if err != nil {
							t.Errorf("next part: %v", err)
							return
						}
						b, _ := io.ReadAll(p)
						if p.FormName() == "stream" {
							gotStreamField = string(b)
						}
					}
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, `data: {"type":"image_edit.partial_image","b64_json":"`+base64.StdEncoding.EncodeToString(p0)+`","created_at":1,"size":"1024x1024","quality":"medium","background":"auto","output_format":"png","partial_image_index":0}`+"\n\n")
					_, _ = io.WriteString(w, `data: {"type":"image_edit.completed","b64_json":"`+base64.StdEncoding.EncodeToString(final)+`","created_at":2,"size":"1024x1024","quality":"medium","background":"auto","output_format":"png","usage":{"input_tokens":20,"output_tokens":40,"total_tokens":60,"input_tokens_details":{"text_tokens":5,"image_tokens":15}}}`+"\n\n")
				}))
				t.Cleanup(srv.Close)

				c := &Client{
					Impl:    &base.ProviderBase[*ErrorResponse]{Model: "gpt-image-2.5-sunburst", Client: *srv.Client()},
					BaseURL: srv.URL + "/v1",
				}
				msg := genai.Message{
					Requests: []genai.Request{
						{Text: "make it sunny"},
						{Doc: genai.Doc{Filename: "in.png", Src: bytes.NewReader([]byte("in"))}},
					},
				}
				chunks, finish := c.GenDocStream(t.Context(), &msg, &GenOptionImage{PartialImages: 1})
				var gotNames []string
				for r := range chunks {
					gotNames = append(gotNames, r.Doc.Filename)
				}
				res, err := finish()
				if err != nil {
					t.Fatal(err)
				}
				if gotStreamField != "true" {
					t.Fatalf("stream field = %q", gotStreamField)
				}
				if !reflect.DeepEqual(gotNames, []string{"partial_0.png", "content.png"}) {
					t.Fatalf("names = %+v", gotNames)
				}
				if len(res.Replies) != 1 || res.Usage.TotalTokens != 60 {
					t.Fatalf("res = %+v", res)
				}
			})
		})

		t.Run("error", func(t *testing.T) {
			t.Parallel()
			t.Run("api error", func(t *testing.T) {
				t.Parallel()
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusBadRequest)
					_, _ = io.WriteString(w, `{"error":{"type":"invalid_request_error","code":"invalid_value","message":"bad request"}}`)
				}))
				t.Cleanup(srv.Close)

				c := &Client{
					Impl:    &base.ProviderBase[*ErrorResponse]{Model: "gpt-image-2.5-sunburst", Client: *srv.Client()},
					BaseURL: srv.URL + "/v1",
				}
				msg := genai.NewTextMessage("hi")
				chunks, finish := c.GenDocStream(t.Context(), &msg)
				for range chunks {
				}
				_, err := finish()
				if _, ok := errors.AsType[*ErrorResponse](err); !ok {
					t.Fatalf("err = %v", err)
				}
			})

			t.Run("sse error event", func(t *testing.T) {
				t.Parallel()
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, "event: error\n")
					_, _ = io.WriteString(w, `data: {"error":{"type":"server_error","code":"internal_error","message":"boom"}}`+"\n\n")
				}))
				t.Cleanup(srv.Close)

				c := &Client{
					Impl:    &base.ProviderBase[*ErrorResponse]{Model: "gpt-image-2.5-sunburst", Client: *srv.Client()},
					BaseURL: srv.URL + "/v1",
				}
				msg := genai.NewTextMessage("hi")
				chunks, finish := c.GenDocStream(t.Context(), &msg)
				for range chunks {
				}
				_, err := finish()
				if e, ok := errors.AsType[*ErrorResponse](err); !ok || e.ErrorVal.Message != "boom" {
					t.Fatalf("err = %v", err)
				}
			})

			t.Run("no completed event", func(t *testing.T) {
				t.Parallel()
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, "data: [DONE]\n\n")
				}))
				t.Cleanup(srv.Close)

				c := &Client{
					Impl:    &base.ProviderBase[*ErrorResponse]{Model: "gpt-image-2.5-sunburst", Client: *srv.Client()},
					BaseURL: srv.URL + "/v1",
				}
				msg := genai.NewTextMessage("hi")
				chunks, finish := c.GenDocStream(t.Context(), &msg)
				for range chunks {
				}
				if _, err := finish(); err == nil || !strings.Contains(err.Error(), "no reply") {
					t.Fatalf("err = %v", err)
				}
			})
		})
	})

	t.Run("SupportsImageStream", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			name  string
			model string
			opts  []genai.GenOption
			want  bool
		}{
			{name: "gpt-image default", model: "gpt-image-2.5-sunburst", want: true},
			{name: "gpt-image webp", model: "gpt-image-1-mini", opts: []genai.GenOption{&GenOptionImage{OutputFormat: ImageOutputFormatWebP}}, want: true},
			{name: "chatgpt-image-latest", model: "chatgpt-image-latest", want: true},
			{name: "gpt-image gif", model: "gpt-image-2.5-sunburst", opts: []genai.GenOption{&GenOptionImage{OutputFormat: ImageOutputFormatGIF}}, want: false},
			{name: "gpt-image svg", model: "gpt-image-2.5-sunburst", opts: []genai.GenOption{&GenOptionImage{OutputFormat: ImageOutputFormatSVG}}, want: false},
			{name: "dall-e-2", model: "dall-e-2", want: false},
			{name: "dall-e-3", model: "dall-e-3", want: false},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Model: tc.model}}
				if got := c.SupportsImageStream(tc.opts...); got != tc.want {
					t.Fatalf("SupportsImageStream() = %v, want %v", got, tc.want)
				}
			})
		}
	})

	t.Run("FileAdd", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			t.Run("default batch", func(t *testing.T) {
				t.Parallel()
				var gotFields map[string]string
				var gotFileName string
				var gotFileBytes []byte
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.Method != http.MethodPost || r.URL.Path != "/v1/files" {
						t.Errorf("got %s %s", r.Method, r.URL.Path)
						return
					}
					mr, err := r.MultipartReader()
					if err != nil {
						t.Errorf("multipart reader: %v", err)
						return
					}
					gotFields = map[string]string{}
					for {
						p, err := mr.NextPart()
						if errors.Is(err, io.EOF) {
							break
						}
						if err != nil {
							t.Errorf("next part: %v", err)
							return
						}
						data, _ := io.ReadAll(p)
						if p.FileName() != "" {
							gotFileName = p.FileName()
							gotFileBytes = data
						} else {
							gotFields[p.FormName()] = string(data)
						}
					}
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, `{"id":"file_1","object":"file","bytes":5,"created_at":1700000000,"filename":"jobs.jsonl","purpose":"batch"}`)
				}))
				t.Cleanup(srv.Close)

				c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: *srv.Client()}, BaseURL: srv.URL + "/v1"}
				got, err := c.FileAdd(t.Context(), "jobs.jsonl", strings.NewReader("hello"), nil)
				if err != nil {
					t.Fatal(err)
				}
				if got.ID != "file_1" || gotFileName != "jobs.jsonl" || string(gotFileBytes) != "hello" || !reflect.DeepEqual(gotFields, map[string]string{"purpose": "batch"}) {
					t.Fatalf("got=%+v file=%q/%q fields=%+v", got, gotFileName, gotFileBytes, gotFields)
				}
			})

			t.Run("purpose and expires_after", func(t *testing.T) {
				t.Parallel()
				var gotFields map[string]string
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					mr, err := r.MultipartReader()
					if err != nil {
						t.Errorf("multipart reader: %v", err)
						return
					}
					gotFields = map[string]string{}
					for {
						p, err := mr.NextPart()
						if errors.Is(err, io.EOF) {
							break
						}
						if err != nil {
							t.Errorf("next part: %v", err)
							return
						}
						data, _ := io.ReadAll(p)
						if p.FileName() == "" {
							gotFields[p.FormName()] = string(data)
						}
					}
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, `{"id":"file_2","object":"file","bytes":4,"created_at":1700000000,"expires_at":1700003600,"filename":"doc.pdf","purpose":"user_data"}`)
				}))
				t.Cleanup(srv.Close)

				c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: *srv.Client()}, BaseURL: srv.URL + "/v1"}
				got, err := c.FileAdd(t.Context(), "doc.pdf", strings.NewReader("data"), &FileAddOptions{
					Purpose:      FilePurposeUserData,
					ExpiresAfter: &FileExpiresAfter{Seconds: 3600},
				})
				if err != nil {
					t.Fatal(err)
				}
				wantFields := map[string]string{
					"purpose":                "user_data",
					"expires_after[anchor]":  "created_at",
					"expires_after[seconds]": "3600",
				}
				if !reflect.DeepEqual(gotFields, wantFields) || got.ID != "file_2" || got.Purpose != "user_data" || got.ExpiresAt != 1700003600 {
					t.Fatalf("fields=%+v got=%+v", gotFields, got)
				}
			})
		})

		t.Run("error", func(t *testing.T) {
			t.Parallel()
			c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: http.Client{Transport: internaltest.NoTransport{T: t}}}, BaseURL: "http://localhost/v1"}
			for _, tc := range []struct {
				name string
				opts *FileAddOptions
			}{
				{"bad purpose", &FileAddOptions{Purpose: "invalid"}},
				{"bad anchor", &FileAddOptions{ExpiresAfter: &FileExpiresAfter{Anchor: "updated_at", Seconds: 3600}}},
				{"seconds too low", &FileAddOptions{ExpiresAfter: &FileExpiresAfter{Seconds: 3599}}},
				{"seconds too high", &FileAddOptions{ExpiresAfter: &FileExpiresAfter{Seconds: 2592001}}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					if _, err := c.FileAdd(t.Context(), "a.txt", strings.NewReader("x"), tc.opts); err == nil {
						t.Fatalf("expected error for %+v", tc.opts)
					}
				})
			}
		})
	})

	t.Run("FileGetMeta", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			var gotMethod, gotEscapedPath string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				gotMethod = r.Method
				gotEscapedPath = r.URL.EscapedPath()
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"id":"file/1","object":"file","bytes":12,"created_at":1700000000,"filename":"a.jsonl","purpose":"batch"}`)
			}))
			t.Cleanup(srv.Close)

			c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: *srv.Client()}, BaseURL: srv.URL + "/v1"}
			got, err := c.FileGetMeta(t.Context(), "file/1")
			if err != nil {
				t.Fatal(err)
			}
			if gotMethod != http.MethodGet || gotEscapedPath != "/v1/files/file%2F1" || got.ID != "file/1" || got.Bytes != 12 {
				t.Fatalf("method=%q path=%q got=%+v", gotMethod, gotEscapedPath, got)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: http.Client{Transport: internaltest.NoTransport{T: t}}}, BaseURL: "http://localhost/v1"}
			if _, err := c.FileGetMeta(t.Context(), ""); err == nil {
				t.Fatal("expected error for empty file ID")
			}
		})
	})

	t.Run("FilesList", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			var gotMethod, gotPath, gotQuery string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				gotMethod = r.Method
				gotPath = r.URL.Path
				gotQuery = r.URL.RawQuery
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"object":"list","data":[{"id":"file_2","object":"file","bytes":9,"created_at":1700000000,"filename":"b.jsonl","purpose":"batch"}],"first_id":"file_2","last_id":"file_2","has_more":true}`)
			}))
			t.Cleanup(srv.Close)

			c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: *srv.Client()}, BaseURL: srv.URL + "/v1"}
			got, err := c.FilesList(t.Context(), &FilesListOptions{
				After:   "file_1",
				Limit:   25,
				Order:   ListOrderAsc,
				Purpose: FilePurposeBatch,
			})
			if err != nil {
				t.Fatal(err)
			}
			if gotMethod != http.MethodGet || gotPath != "/v1/files" || gotQuery != "after=file_1&limit=25&order=asc&purpose=batch" {
				t.Fatalf("method=%q path=%q query=%q", gotMethod, gotPath, gotQuery)
			}
			if len(got.Data) != 1 || got.Data[0].ID != "file_2" || got.FirstID != "file_2" || got.LastID != "file_2" || !got.HasMore {
				t.Fatalf("got=%+v", got)
			}
			gotDefault, err := c.FilesList(t.Context(), nil)
			if err != nil {
				t.Fatal(err)
			}
			if gotQuery != "" || len(gotDefault.Data) != 1 || gotDefault.Data[0].ID != "file_2" {
				t.Fatalf("default query=%q got=%+v", gotQuery, gotDefault)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: http.Client{Transport: internaltest.NoTransport{T: t}}}, BaseURL: "http://localhost/v1"}
			for _, tc := range []struct {
				name string
				opts *FilesListOptions
			}{
				{"negative limit", &FilesListOptions{Limit: -1}},
				{"limit over max", &FilesListOptions{Limit: 10001}},
				{"bad order", &FilesListOptions{Order: "random"}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					if _, err := c.FilesList(t.Context(), tc.opts); err == nil {
						t.Fatalf("expected error for %+v", tc.opts)
					}
				})
			}
		})
	})

	t.Run("Uploads", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			var gotCreateReq UploadCreateRequest
			var gotPartField string
			var gotPartBytes []byte
			var gotCompleteReq UploadCompleteRequest
			var gotPaths []string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				gotPaths = append(gotPaths, r.Method+" "+r.URL.EscapedPath())
				w.Header().Set("Content-Type", "application/json")
				switch {
				case r.Method == http.MethodPost && r.URL.Path == "/v1/uploads":
					if err := json.UnmarshalRead(r.Body, &gotCreateReq); err != nil {
						t.Errorf("unmarshal create: %v", err)
						return
					}
					_, _ = io.WriteString(w, `{"id":"upload/1","object":"upload","bytes":10,"created_at":1700000000,"expires_at":1700003600,"filename":"big.jsonl","purpose":"batch","status":"pending","file":null}`)
				case r.Method == http.MethodPost && r.URL.EscapedPath() == "/v1/uploads/upload%2F1/parts":
					mr, err := r.MultipartReader()
					if err != nil {
						t.Errorf("multipart reader: %v", err)
						return
					}
					p, err := mr.NextPart()
					if err != nil {
						t.Errorf("next part: %v", err)
						return
					}
					gotPartField = p.FormName()
					gotPartBytes, _ = io.ReadAll(p)
					_, _ = io.WriteString(w, `{"id":"part_1","object":"upload.part","created_at":1700000001,"upload_id":"upload/1"}`)
				case r.Method == http.MethodPost && r.URL.EscapedPath() == "/v1/uploads/upload%2F1/complete":
					if err := json.UnmarshalRead(r.Body, &gotCompleteReq); err != nil {
						t.Errorf("unmarshal complete: %v", err)
						return
					}
					_, _ = io.WriteString(w, `{"id":"upload/1","object":"upload","bytes":10,"created_at":1700000000,"expires_at":1700003600,"filename":"big.jsonl","purpose":"batch","status":"completed","file":{"id":"file_99","object":"file","bytes":10,"created_at":1700000002,"filename":"big.jsonl","purpose":"batch"}}`)
				case r.Method == http.MethodPost && r.URL.EscapedPath() == "/v1/uploads/upload%2F1/cancel":
					_, _ = io.WriteString(w, `{"id":"upload/1","object":"upload","bytes":10,"created_at":1700000000,"expires_at":1700003600,"filename":"big.jsonl","purpose":"batch","status":"cancelled","file":null}`)
				default:
					http.NotFound(w, r)
				}
			}))
			t.Cleanup(srv.Close)

			c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: *srv.Client()}, BaseURL: srv.URL + "/v1"}
			createReq := &UploadCreateRequest{
				Bytes:        10,
				Filename:     "big.jsonl",
				MIMEType:     "application/jsonl",
				Purpose:      FilePurposeBatch,
				ExpiresAfter: &FileExpiresAfter{Seconds: 7200},
			}
			up, err := c.UploadCreate(t.Context(), createReq)
			if err != nil {
				t.Fatal(err)
			}
			if createReq.ExpiresAfter.Anchor != "" {
				t.Fatal("UploadCreate mutated caller ExpiresAfter.Anchor")
			}
			if gotCreateReq.ExpiresAfter == nil || gotCreateReq.ExpiresAfter.Anchor != "created_at" || gotCreateReq.ExpiresAfter.Seconds != 7200 {
				t.Fatalf("create req = %+v", gotCreateReq)
			}
			if up.ID != "upload/1" || up.Status != UploadStatusPending || up.File != nil {
				t.Fatalf("upload = %+v", up)
			}

			part, err := c.UploadPartAdd(t.Context(), up.ID, strings.NewReader("0123456789"))
			if err != nil {
				t.Fatal(err)
			}
			if gotPartField != "data" || string(gotPartBytes) != "0123456789" || part.ID != "part_1" || part.UploadID != "upload/1" {
				t.Fatalf("field=%q bytes=%q part=%+v", gotPartField, gotPartBytes, part)
			}

			done, err := c.UploadComplete(t.Context(), up.ID, &UploadCompleteRequest{PartIDs: []string{part.ID}, MD5: "abc"})
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(gotCompleteReq.PartIDs, []string{"part_1"}) || gotCompleteReq.MD5 != "abc" {
				t.Fatalf("complete req = %+v", gotCompleteReq)
			}
			if done.Status != UploadStatusCompleted || done.File == nil || done.File.ID != "file_99" {
				t.Fatalf("completed = %+v", done)
			}

			cancelled, err := c.UploadCancel(t.Context(), up.ID)
			if err != nil {
				t.Fatal(err)
			}
			if cancelled.Status != UploadStatusCancelled || cancelled.File != nil {
				t.Fatalf("cancelled = %+v", cancelled)
			}
			wantPaths := []string{
				"POST /v1/uploads",
				"POST /v1/uploads/upload%2F1/parts",
				"POST /v1/uploads/upload%2F1/complete",
				"POST /v1/uploads/upload%2F1/cancel",
			}
			if !reflect.DeepEqual(gotPaths, wantPaths) {
				t.Fatalf("paths = %+v, want %+v", gotPaths, wantPaths)
			}
		})

		t.Run("error", func(t *testing.T) {
			t.Parallel()
			c := &Client{Impl: &base.ProviderBase[*ErrorResponse]{Client: http.Client{Transport: internaltest.NoTransport{T: t}}}, BaseURL: "http://localhost/v1"}
			if _, err := c.UploadCreate(t.Context(), nil); err == nil {
				t.Fatal("expected error for nil UploadCreateRequest")
			}
			for _, tc := range []struct {
				name string
				req  *UploadCreateRequest
			}{
				{"zero bytes", &UploadCreateRequest{Filename: "a", MIMEType: "text/plain", Purpose: FilePurposeBatch}},
				{"empty filename", &UploadCreateRequest{Bytes: 1, MIMEType: "text/plain", Purpose: FilePurposeBatch}},
				{"empty mime", &UploadCreateRequest{Bytes: 1, Filename: "a", Purpose: FilePurposeBatch}},
				{"empty purpose", &UploadCreateRequest{Bytes: 1, Filename: "a", MIMEType: "text/plain"}},
				{"bad purpose", &UploadCreateRequest{Bytes: 1, Filename: "a", MIMEType: "text/plain", Purpose: "bad"}},
				{"bad expires", &UploadCreateRequest{Bytes: 1, Filename: "a", MIMEType: "text/plain", Purpose: FilePurposeBatch, ExpiresAfter: &FileExpiresAfter{Seconds: 10}}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					if _, err := c.UploadCreate(t.Context(), tc.req); err == nil {
						t.Fatalf("expected error for %+v", tc.req)
					}
				})
			}
			if _, err := c.UploadPartAdd(t.Context(), "", strings.NewReader("x")); err == nil {
				t.Fatal("expected error for empty uploadID")
			}
			if _, err := c.UploadPartAdd(t.Context(), "upload_1", nil); err == nil {
				t.Fatal("expected error for nil part data")
			}
			if _, err := c.UploadComplete(t.Context(), "", &UploadCompleteRequest{PartIDs: []string{"p1"}}); err == nil {
				t.Fatal("expected error for empty uploadID")
			}
			if _, err := c.UploadComplete(t.Context(), "upload_1", nil); err == nil {
				t.Fatal("expected error for nil complete request")
			}
			if _, err := c.UploadComplete(t.Context(), "upload_1", &UploadCompleteRequest{}); err == nil {
				t.Fatal("expected error for empty part_ids")
			}
			if _, err := c.UploadCancel(t.Context(), ""); err == nil {
				t.Fatal("expected error for empty uploadID")
			}
		})
	})
}

func TestGenOptionImage(t *testing.T) {
	t.Parallel()
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		opt := &GenOptionImage{
			Background:        BackgroundTransparent,
			Quality:           ImageQualityXHigh,
			OutputFormat:      ImageOutputFormatWebP,
			OutputCompression: 75,
			Moderation:        ImageModerationAuto,
			Complexity:        ImageComplexityMedium,
			SafetyIdentifier:  "user-123",
			PartialImages:     3,
		}
		if err := opt.Validate(); err != nil {
			t.Fatal(err)
		}
		var req ImageRequest
		msg := genai.NewTextMessage("hello")
		if err := req.Init(&msg, "gpt-image-1", opt); err != nil {
			t.Fatal(err)
		}
		if req.Background != BackgroundTransparent || req.Quality != "xhigh" || req.OutputFormat != "webp" ||
			req.OutputCompression != 75 || req.Moderation != "auto" || req.Complexity != ImageComplexityMedium ||
			req.SafetyIdentifier != "user-123" || req.PartialImages != 3 {
			t.Fatalf("req = %+v", req)
		}
		// Unset Moderation preserves gpt-image-1 default "low".
		var reqDefault ImageRequest
		if err := reqDefault.Init(&msg, "gpt-image-1", &GenOptionImage{Quality: ImageQualityLow}); err != nil {
			t.Fatal(err)
		}
		if reqDefault.Moderation != "low" || reqDefault.Quality != "low" {
			t.Fatalf("reqDefault = %+v", reqDefault)
		}
	})

	t.Run("error", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			name string
			opt  GenOptionImage
		}{
			{"background", GenOptionImage{Background: "invalid"}},
			{"quality", GenOptionImage{Quality: "ultra"}},
			{"output_format", GenOptionImage{OutputFormat: "bmp"}},
			{"compression negative", GenOptionImage{OutputCompression: -1}},
			{"compression over 100", GenOptionImage{OutputCompression: 101}},
			{"moderation", GenOptionImage{Moderation: "strict"}},
			{"complexity", GenOptionImage{Complexity: "extreme"}},
			{"partial_images negative", GenOptionImage{PartialImages: -1}},
			{"partial_images over 3", GenOptionImage{PartialImages: 4}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				if err := tc.opt.Validate(); err == nil {
					t.Fatalf("expected error for %+v", tc.opt)
				}
			})
		}
	})
}

type batchTransport struct {
	body    string
	method  string
	url     string
	reqBody string
}

func (b *batchTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	b.method = r.Method
	b.url = r.URL.String()
	if r.Body != nil {
		raw, _ := io.ReadAll(r.Body)
		b.reqBody = string(raw)
	}
	return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"application/json"}}, Body: io.NopCloser(strings.NewReader(b.body)), Request: r}, nil
}

type embeddingResponseTransport struct {
	body   string
	status int
}

func (e embeddingResponseTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	status := e.status
	if status == 0 {
		status = http.StatusOK
	}
	return &http.Response{StatusCode: status, Header: http.Header{"Content-Type": {"application/json"}}, Body: io.NopCloser(strings.NewReader(e.body)), Request: r}, nil
}

type embeddingResponseCase struct{ name, body string }

type embeddingAPIErrorCase struct {
	name        string
	body        string
	dimensions  int
	unsupported bool
}

// openaibase tests do not use internaltest, which sets strict mode for the
// other provider tests.
func init() {
	internal.BeLenient = false
}
