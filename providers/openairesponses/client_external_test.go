// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the OpenAI Responses provider client.

package openairesponses_test

import (
	"encoding/json/v2"
	"errors"
	"io"
	"net/http"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/coder/websocket"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/providers/openaibase"
	"github.com/maruel/genai/providers/openairesponses"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
	"github.com/maruel/genai/smoke/smoketest"
	"github.com/maruel/genai/websocketrecord"
)

//nolint:paralleltest,tparallel // A helper calls t.Setenv, which forbids t.Parallel in this test chain.
func TestClient(t *testing.T) {
	t.Run("New", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			t.Run("embedding modality", func(t *testing.T) {
				t.Parallel()

				for _, id := range []string{"text-embedding-3-small", "gpt-6-luna", "unknown-model"} {
					t.Run(id, func(t *testing.T) {
						t.Parallel()

						c, err := openairesponses.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel(id), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return internaltest.NoTransport{T: t} }))
						if err != nil {
							t.Fatal(err)
						}
						internaltest.CleanupCloser(t, c)
						want := genai.Modalities{genai.ModalityText}
						if id == "text-embedding-3-small" {
							want = genai.Modalities{genai.ModalityEmbedding}
						}
						sb := c.Scoreboard()
						if !slices.Equal(c.OutputModalities(), want) || (sb.Embedding(id) != nil) != (id == "text-embedding-3-small") {
							t.Fatalf("modalities %v, qualification %+v", c.OutputModalities(), sb.Embedding(id))
						}
					})
				}
			})
			t.Run("realtime audio model", func(t *testing.T) {
				t.Parallel()

				for _, tc := range []struct {
					name string
					opts []genai.ProviderOption
					want genai.Modalities
				}{
					{"default", nil, genai.Modalities{genai.ModalityAudio, genai.ModalityText}},
					{"audio and text", []genai.ProviderOption{genai.ProviderOptionModalities{genai.ModalityAudio, genai.ModalityText}}, genai.Modalities{genai.ModalityAudio, genai.ModalityText}},
					{"text", []genai.ProviderOption{genai.ProviderOptionModalities{genai.ModalityText}}, genai.Modalities{genai.ModalityText}},
				} {
					t.Run(tc.name, func(t *testing.T) {
						t.Parallel()

						c, err := openairesponses.New(t.Context(), append(tc.opts, genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("gpt-realtime-2.1"), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return internaltest.SentTransport{} }))...)
						if err != nil {
							t.Fatal(err)
						}
						internaltest.CleanupCloser(t, c)
						if got := c.OutputModalities(); !slices.Equal(got, tc.want) {
							t.Fatalf("modalities %v, want %v", got, tc.want)
						}
						// Text is allowed, so chat sends its request.
						for name, err := range internaltest.ChatErrors(t, c) {
							if !errors.Is(err, internaltest.ErrSent) {
								t.Fatalf("%s: %v", name, err)
							}
						}
					})
				}
			})
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("chat with audio alone", func(t *testing.T) {
				t.Parallel()

				c, err := openairesponses.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("gpt-realtime-2.1"), genai.ProviderOptionModalities{genai.ModalityAudio}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return internaltest.NoTransport{T: t} }))
				if err != nil {
					t.Fatal(err)
				}
				internaltest.CleanupCloser(t, c)
				// The Responses API cannot speak, so chat refuses before sending a
				// request.
				const want = "OpenAI Responses API does not support audio output as of December 2025; see https://platform.openai.com/docs/guides/audio"
				for name, err := range internaltest.ChatErrors(t, c) {
					if err == nil || err.Error() != want {
						t.Fatalf("%s: %v", name, err)
					}
				}
			})
			t.Run("realtime image", func(t *testing.T) {
				t.Parallel()

				const want = "unexpected option Modalities image, model gpt-realtime-2.1 supports only audio,text"
				c, err := openairesponses.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("gpt-realtime-2.1"), genai.ProviderOptionModalities{genai.ModalityImage}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return internaltest.NoTransport{T: t} }))
				if err == nil || c != nil || err.Error() != want {
					t.Fatalf("client %v, error %v", c, err)
				}
			})
			t.Run("embedding preference", func(t *testing.T) {
				t.Parallel()

				c, err := openairesponses.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ModelCheap, genai.ProviderOptionModalities{genai.ModalityEmbedding}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return internaltest.NoTransport{T: t} }))
				if err == nil || c != nil {
					t.Fatalf("client %v, error %v", c, err)
				}
			})
		})
	})

	testRecorder := internaltest.NewRecords()
	t.Cleanup(func() {
		if err := testRecorder.Close(); err != nil {
			t.Error(err)
		}
	})
	t.Run("CodexAuth", func(t *testing.T) {
		testCodexAuth(t, testRecorder)
	})
	cl, err2 := getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
		return testRecorder.RecordWithName(t, t.Name()+"/Warmup", h)
	})
	if err2 != nil {
		t.Fatal(err2)
	}
	cachedModels, err2 := cl.ListModels(t.Context())
	if err2 != nil {
		t.Fatal(err2)
	}
	getClient := func(t *testing.T, m string) genai.Provider {
		opts := []genai.ProviderOption{genai.ProviderOptionPreloadedModels(cachedModels)}
		if m != "" {
			opts = append(opts, genai.ProviderOptionModel(m))
		}
		ci, err := getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
			return testRecorder.Record(t, h)
		}, opts...)
		if err != nil {
			t.Fatal(err)
		}
		return ci
	}

	t.Run("Capabilities", func(t *testing.T) {
		t.Parallel()

		internaltest.TestCapabilities(t, getClient(t, ""))
	})

	t.Run("ConnectRealtime", func(t *testing.T) {
		t.Parallel()

		c := getClient(t, "gpt-realtime-2.1")
		for _, tc := range []struct {
			name string
			opts []genai.RealtimeOption
		}{
			{name: "nil", opts: []genai.RealtimeOption{nil}},
			{name: "image", opts: []genai.RealtimeOption{genai.Modalities{genai.ModalityImage}}},
			{name: "endpoint", opts: []genai.RealtimeOption{&openairesponses.RealtimeOption{Endpoint: "https://example.com"}}},
			{name: "duplicate", opts: []genai.RealtimeOption{&openairesponses.RealtimeOption{}, &openairesponses.RealtimeOption{}}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				s, err := c.ConnectRealtime(t.Context(), tc.opts...)
				if s != nil || err == nil {
					t.Fatalf("session %v, error %v", s, err)
				}
			})
		}
	})

	t.Run("Scoreboard", func(t *testing.T) {
		t.Parallel()

		c := getClient(t, "")
		genaiModels, err := c.ListModels(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		sb := c.Scoreboard()
		scenarios := sb.Models()
		models := make([]scoreboard.Model, 0, len(genaiModels))
		for _, m := range genaiModels {
			id := m.GetID()
			if strings.HasPrefix(id, "gpt-5") {
				continue
			}
			found := false
			for _, sc := range scenarios {
				if sc.Model == id {
					models = append(models, scoreboard.Model{Model: id, Reason: sc.Reason})
					found = true
				}
			}
			if !found {
				reason := (strings.HasPrefix(id, "gpt-6") || strings.HasPrefix(id, "o")) && !strings.Contains(id, "moderation")
				models = append(models, scoreboard.Model{Model: id, Reason: reason})
			}
		}
		if !slices.Contains(models, scoreboard.Model{Model: "text-embedding-3-small"}) {
			models = append(models, scoreboard.Model{Model: "text-embedding-3-small"})
		}
		getClientRT := func(t testing.TB, model scoreboard.Model, fn func(http.RoundTripper) http.RoundTripper) genai.Provider {
			opts := []genai.ProviderOption{genai.ProviderOptionPreloadedModels(cachedModels)}
			if model.Model != "" {
				opts = append(opts, genai.ProviderOptionModel(model.Model))
			}
			if !model.Reason && slices.ContainsFunc(sb.SystemOne, func(r scoreboard.SystemOne) bool { return slices.Contains(r.Models, model.Model) }) {
				// Decisions have no reasoning mode; the reasoning run of the same model
				// measures chat.
				opts = append(opts, genai.ProviderOptionModalities{genai.ModalityDecision})
			}
			key := internaltest.GetEnv("OPENAI_API_KEY")
			if key == "" {
				key = "<insert_api_key_here>"
			}
			opts = append(opts, genai.ProviderOptionAPIKey(key))
			if fn != nil {
				opts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, opts...)
			}
			c, err := openairesponses.New(t.Context(), opts...)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			if err != nil {
				t.Fatal(err)
			}
			transcribe := strings.Contains(model.Model, "transcribe")
			live := strings.HasPrefix(model.Model, "gpt-live-") && !transcribe
			if transcribe || live || strings.Contains(model.Model, "realtime") {
				target := "wss://api.openai.com/v1/realtime"
				var skip websocketrecord.SkipFunc
				if live {
					target = "wss://api.openai.com/v1/live/sessions"
					skip = isLiveKeepalive
				}
				rec := &internaltest.RealtimeRecorder{
					Skip:      skip,
					Provider:  c,
					T:         t,
					Target:    target,
					Dir:       filepath.Join("testdata", filepath.FromSlash(t.Name())),
					Mode:      internaltest.RecordMode(t),
					Normalize: internaltest.RedactOpenAILive,
					Mutation: func(opts []genai.RealtimeOption, endpoint string) []genai.RealtimeOption {
						out := slices.Clone(opts)
						for i, opt := range out {
							if o, ok := opt.(*openairesponses.RealtimeOption); ok {
								clone := *o
								clone.Endpoint = endpoint
								out[i] = &clone
								return out
							}
						}
						return append(out, &openairesponses.RealtimeOption{Endpoint: endpoint})
					},
				}
				if transcribe || live {
					// Transcription sessions take no effort. GPT-Live has no reasoning
					// control and always transcribes input with its own model.
					return rec
				}
				effort := genai.EffortOff
				if model.Reason {
					effort = genai.EffortHigh
				}
				return &internaltest.InjectRealtimeOptions{
					// The input transcript probe needs a transcription model.
					Provider: &internaltest.InjectInputTranscriptionOptions{Provider: rec, Opts: []genai.RealtimeOption{&openairesponses.RealtimeOption{InputTranscriptionModel: "gpt-4o-mini-transcribe"}}},
					Opts:     []genai.RealtimeOption{effort},
				}
			}
			// This will lead to spurious HTTP 500 but it is 25% of the cost.
			tier := openairesponses.ServiceTierFlex
			if model.Model == "gpt-6.3-astra" {
				// Astra rejects Flex and suggests background mode, which these probes do not exercise.
				tier = openairesponses.ServiceTierDefault
			}
			res := genai.EffortLow
			if model.Reason {
				var p genai.Provider = &internaltest.InjectOptions{
					Provider: c,
					Opts: []genai.GenOption{
						&openairesponses.GenOptionText{
							ServiceTier: tier,
						}, res,
					},
				}
				if tier == openairesponses.ServiceTierFlex {
					p = &internaltest.RetryOnRateLimit{
						Provider: p,
						FallbackOpts: []genai.GenOption{
							&openairesponses.GenOptionText{ServiceTier: openairesponses.ServiceTierDefault},
						},
					}
				}
				return p
			}
			if slices.Equal(c.OutputModalities(), []genai.Modality{genai.ModalityText}) {
				// See https://platform.openai.com/docs/guides/flex-processing
				if id := c.ModelID(); id == "o3" || id == "o4-mini" || strings.HasPrefix(id, "gpt-6") {
					var p genai.Provider = &internaltest.InjectOptions{
						Provider: c,
						Opts:     []genai.GenOption{&openairesponses.GenOptionText{ServiceTier: tier}},
					}
					if tier == openairesponses.ServiceTierFlex {
						p = &internaltest.RetryOnRateLimit{
							Provider: p,
							FallbackOpts: []genai.GenOption{
								&openairesponses.GenOptionText{ServiceTier: openairesponses.ServiceTierDefault},
							},
						}
					}
					return p
				}
			}
			return c
		}
		smoketest.Run(t, smoke.HTTPSession(testRecorder.Records, getClientRT), models, &smoketest.RunOptions{RealtimeVoices: openaibase.RealtimeVoices(), Qualify: []scoreboard.Model{{Model: "text-embedding-3-small"}}})

		// The Responses API travels over WebSocket too. One model proves the wire; the
		// rows of the other models stay with the HTTP run because a row records its
		// wire. The socket always carries reasoning summaries, so its row is a
		// thinking row.
		t.Run("WebSocket", func(t *testing.T) {
			t.Parallel()

			getClientWS := func(t testing.TB, model scoreboard.Model, name string) genai.Provider {
				key := internaltest.GetEnv("OPENAI_API_KEY")
				if key == "" {
					key = "<insert_api_key_here>"
				}
				opts := []genai.ProviderOption{
					genai.ProviderOptionAPIKey(key),
					genai.ProviderOptionPreloadedModels(cachedModels),
				}
				if model.Model != "" {
					opts = append(opts, genai.ProviderOptionModel(model.Model))
				}
				if name == "" {
					// The harness asks a model what it can do before it records; the
					// answer does not need a socket.
					c, err := openairesponses.New(t.Context(), opts...)
					if err != nil {
						t.Fatal(err)
					}
					internaltest.CleanupCloser(t, c)
					return c
				}
				proxy := internaltest.NewWebSocketProxy(t, name, "https://api.openai.com/v1")
				c, err := openairesponses.New(t.Context(), append(opts, genai.ProviderOptionRemote(proxy.URL()))...)
				if err != nil {
					t.Fatal(err)
				}
				internaltest.CleanupCloser(t, c)
				ws, err := c.WebSocket(t.Context())
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() {
					if err := ws.Close(); err != nil {
						t.Error(err)
					}
				})
				return ws
			}
			m := scoreboard.Model{Model: "gpt-6-luna", Reason: true}
			smoketest.Run(t, smoke.WebSocket(getClientWS), []scoreboard.Model{m}, &smoketest.RunOptions{Qualify: []scoreboard.Model{m}})
		})
	})

	t.Run("Preferred", func(t *testing.T) {
		t.Parallel()

		internaltest.TestPreferredModels(t, func(st *testing.T, model string, modality genai.Modality) (genai.Provider, error) {
			opts := []genai.ProviderOption{
				genai.ProviderOptionModalities{modality},
				genai.ProviderOptionPreloadedModels(cachedModels),
			}
			if model != "" {
				opts = append(opts, genai.ProviderOptionModel(model))
			}
			return getClientInner(st, func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.Record(st, h)
			}, opts...)
		})
	})

	t.Run("SystemOne", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			c, err := getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.Record(t, h)
			}, genai.ModelCheap, genai.ProviderOptionModalities{genai.ModalityDecision})
			if err != nil {
				t.Fatal(err)
			}
			if c.ModelID() != "gpt-6-luna" || !c.Capabilities().SystemOne || !slices.Equal(c.OutputModalities(), genai.Modalities{genai.ModalityDecision}) {
				t.Fatalf("model %q, capabilities %+v, modalities %s", c.ModelID(), c.Capabilities(), c.OutputModalities())
			}
			// The two predicates differ only by their criteria, so opposite answers
			// prove that the model reads them.
			instructions := genai.Object{"task": "Classify the ticket code.", "question": "Does the code need a review?"}
			res, err := c.SystemOne(t.Context(), &genai.SystemOneRequest{
				Docs: []genai.Doc{{Filename: "state.json", Src: strings.NewReader(`{"ticket": {"code": "K7"}}`)}},
				Questions: genai.Questions{
					"k": {Type: genai.QuestionNoul, Instructions: instructions, Noul: &genai.NoulCriteria{True: genai.Text("the code starts with K"), False: genai.Text("the code starts with any other letter")}},
					"z": {Type: genai.QuestionNoul, Instructions: instructions, Noul: &genai.NoulCriteria{True: genai.Text("the code starts with Z"), False: genai.Text("the code starts with any other letter")}},
					"letter": {Type: genai.QuestionChoice, Instructions: genai.Text("Which letter starts the ticket code?"), Choice: map[string]genai.DecisionContent{
						"K": nil, "Z": genai.Object{"letter": "Z"},
					}},
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			if k, z := res.Answers["k"].Noul, res.Answers["z"].Noul; k <= 0.5 || z >= 0.5 {
				t.Errorf("k = %g, z = %g", k, z)
			}
			if got := res.Answers["letter"].Choice; got != "K" {
				t.Errorf("letter = %q", got)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			newClient := func(t *testing.T, rt http.RoundTripper, m genai.Modality) genai.Provider {
				c, err := openairesponses.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("gpt-6-luna"), genai.ProviderOptionModalities{m}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return rt }))
				if err != nil {
					t.Fatal(err)
				}
				internaltest.CleanupCloser(t, c)
				return c
			}
			noul := &genai.Question{Type: genai.QuestionNoul, Instructions: genai.Text("yes?")}
			t.Run("chat modality", func(t *testing.T) {
				t.Parallel()

				_, err := newClient(t, internaltest.NoTransport{T: t}, genai.ModalityText).SystemOne(t.Context(), &genai.SystemOneRequest{State: genai.Text("x"), Questions: genai.Questions{"q": noul}})
				if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
					t.Fatalf("got %v, want ErrNotSupported", err)
				}
			})
			for _, tc := range []struct {
				name string
				q    *genai.Question
				docs []genai.Doc
				want string
			}{
				{"instructions", &genai.Question{Type: genai.QuestionNoul, Noul: &genai.NoulCriteria{True: genai.Text("yes")}}, nil, `question "q": instructions are required`},
				{"choices", &genai.Question{Type: genai.QuestionChoice, Instructions: genai.Text("which?"), Choice: map[string]genai.DecisionContent{"a": nil}}, nil, `question "q": 2 to 255 choices are required`},
				{"levels", &genai.Question{Type: genai.QuestionScore, Instructions: genai.Text("how?"), Score: []genai.DecisionContent{nil}}, nil, "question \"q\": 2 to 10 score levels are required\nscore level 0 must be described"},
				{"document", noul, []genai.Doc{{Filename: "a.pdf", Src: strings.NewReader("%PDF")}}, `document #0: unsupported document type "application/pdf"`},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					_, err := newClient(t, internaltest.NoTransport{T: t}, genai.ModalityDecision).SystemOne(t.Context(), &genai.SystemOneRequest{State: genai.Text("x"), Questions: genai.Questions{"q": tc.q}, Docs: tc.docs})
					if err == nil || err.Error() != tc.want {
						t.Fatalf("got %v, want %s", err, tc.want)
					}
				})
			}
			t.Run("refusal", func(t *testing.T) {
				t.Parallel()

				// No recording holds a refusal.
				rt := decisionTransport(`{"model":"gpt-6-luna","answers":[{"type":"refusal","name":"a"},{"type":"predicate","name":"b","probability":0.75}],"usage":{"input_tokens":3,"input_tokens_details":{"cached_tokens":1,"cache_write_tokens":2},"output_tokens":0,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":3}}`)
				res, err := newClient(t, rt, genai.ModalityDecision).SystemOne(t.Context(), &genai.SystemOneRequest{State: genai.Text("x"), Questions: genai.Questions{"a": noul, "b": noul}})
				if e, ok := errors.AsType[*openairesponses.DecisionRefusedError](err); !ok || !slices.Equal(e.Questions, []string{"a"}) {
					t.Fatalf("got %v, want a refusal of a", err)
				}
				if len(res.Answers) != 1 || res.Answers["b"].Noul != 0.75 || res.Usage != (genai.DecisionUsage{InputTokens: 3, InputCachedTokens: 1, InputCacheWriteTokens: 2}) {
					t.Fatalf("unexpected response %+v", res)
				}
			})
			for _, tc := range []struct{ name, answers string }{
				{"missing answer", `[{"type":"predicate","name":"other","probability":0.5}]`},
				{"refusal of another question", `[{"type":"refusal","name":"other"}]`},
				{"unknown answer type", `[{"type":"future","name":"q"}]`},
				{"probability", `[{"type":"predicate","name":"q","probability":1.5}]`},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					res, err := newClient(t, decisionTransport(`{"model":"gpt-6-luna","answers":`+tc.answers+`}`), genai.ModalityDecision).SystemOne(t.Context(), &genai.SystemOneRequest{State: genai.Text("x"), Questions: genai.Questions{"q": noul}})
					if err == nil || res != nil {
						t.Fatalf("got %+v, %v", res, err)
					}
				})
			}
		})
	})

	t.Run("TextOutputDocInput", func(t *testing.T) {
		t.Parallel()

		internaltest.TestTextOutputDocInput(t, func(t *testing.T) genai.Provider {
			return getClient(t, string(genai.ModelCheap))
		})
	})

	t.Run("errors", func(t *testing.T) {
		t.Parallel()

		data := []internaltest.ProviderError{
			{
				Name: "bad apiKey",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionAPIKey("bad apiKey"),
					genai.ProviderOptionModel("gpt-6-luna"),
				},
				ErrGenSync:   "http 401\ninvalid_request_error/invalid_api_key: Incorrect API key provided: bad apiKey. You can find your API key at https://platform.openai.com/account/api-keys.",
				ErrGenStream: "http 401\ninvalid_request_error/invalid_api_key: Incorrect API key provided: bad apiKey. You can find your API key at https://platform.openai.com/account/api-keys.",
				ErrListModel: "http 401\ninvalid_request_error/invalid_api_key: Incorrect API key provided: bad apiKey. You can find your API key at https://platform.openai.com/account/api-keys.",
			},
			{
				Name: "bad apiKey image",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionAPIKey("bad apiKey"),
					genai.ProviderOptionModel("gpt-image-1"),
					genai.ProviderOptionModalities{genai.ModalityImage},
				},
				ErrGenSync:   "http 401\ninvalid_request_error/invalid_api_key: Incorrect API key provided: bad apiKey. You can find your API key at https://platform.openai.com/account/api-keys.",
				ErrGenStream: "http 401\ninvalid_request_error/invalid_api_key: Incorrect API key provided: bad apiKey. You can find your API key at https://platform.openai.com/account/api-keys.",
			},
			{
				Name: "bad model",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionModel("bad model"),
				},
				ErrGenSync:   "http 400\ninvalid_request_error/model_not_found for \"model\": The requested model 'bad model' does not exist.",
				ErrGenStream: "http 400\ninvalid_request_error/model_not_found for \"model\": The requested model 'bad model' does not exist.",
			},
			{
				Name: "bad model image",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionModel("bad model"),
					genai.ProviderOptionModalities{genai.ModalityImage},
				},
				ErrGenSync:   "http 400\nimage_generation_user_error/invalid_value for \"model\": The model 'bad model' does not exist.",
				ErrGenStream: "http 400\ninvalid_request_error/invalid_value for \"model\": Invalid model ID.",
			},
			/* TODO:
			{
				Name: "audio not supported",
				Opts: []genai.ProviderOption{
					genai.ModelGood,
					genai.ProviderOptionModalities{genai.ModalityAudio},
				},
				ErrGenSync:   "OpenAI Responses API does not support audio output as of December 2025; see https://platform.openai.com/docs/guides/audio",
				ErrGenStream: "OpenAI Responses API does not support audio output as of December 2025; see https://platform.openai.com/docs/guides/audio",
			},
			*/
		}
		f := func(t *testing.T, opts ...genai.ProviderOption) (genai.Provider, error) {
			return getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.Record(t, h)
			}, opts...)
		}
		internaltest.TestClientProviderErrors(t, f, data)
	})
}

func TestPreviousResponseID(t *testing.T) {
	t.Parallel()

	t.Run("empty_messages_without_prev_id", func(t *testing.T) {
		t.Parallel()

		var req openairesponses.Response
		err := req.Init(nil, "gpt-6-luna")
		if err == nil {
			t.Fatal("expected error for empty messages without PreviousResponseID")
		}
		if !strings.Contains(err.Error(), "no messages provided") {
			t.Errorf("unexpected error: %v", err)
		}
	})
}

func TestGenOptionWeb(t *testing.T) {
	t.Parallel()

	msgs := genai.Messages{genai.NewTextMessage("hello")}
	t.Run("fetch unsupported", func(t *testing.T) {
		t.Parallel()

		var req openairesponses.Response
		err := req.Init(msgs, "gpt-5.6-luna", &genai.GenOptionWeb{Fetch: true})
		uerr, ok := errors.AsType[*base.ErrNotSupported](err)
		if !ok {
			t.Fatalf("Init() error = %T: %v, want *base.ErrNotSupported", err, err)
		}
		if len(uerr.Options) != 1 || uerr.Options[0] != "GenOptionWeb.Fetch" {
			t.Errorf("unsupported options = %#v, want [GenOptionWeb.Fetch]", uerr.Options)
		}
	})
}

func TestWebSearchActions(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		tests := []struct {
			name string
			in   openairesponses.MessageAction
			want []genai.CitationSource
		}{
			{
				name: "find in page",
				in:   openairesponses.MessageAction{Type: openairesponses.WebSearchActionFindInPage, URL: "https://go.dev/dl/", Pattern: "go1.26"},
				want: []genai.CitationSource{{Type: genai.CitationWeb, URL: "https://go.dev/dl/"}},
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()

				m := openairesponses.Message{
					Type:   openairesponses.MessageWebSearchCall,
					Status: "completed",
					Action: tt.in,
				}
				res, err := (&openairesponses.Response{Output: []openairesponses.Message{m}}).ToResult()
				if err != nil {
					t.Fatal(err)
				}
				if err := res.Validate(); err != nil {
					t.Fatal(err)
				}
				if len(res.Replies) != 1 {
					t.Fatalf("replies = %d, want 1", len(res.Replies))
				}
				assertCitationSources(t, res.Replies[0].Citation.Sources, tt.want)

				fragments, finish := openairesponses.ProcessStream(slices.Values([]openairesponses.ResponseStreamChunkResponse{{
					Type: openairesponses.ResponseOutputItemDone,
					Item: m,
				}}))
				got := slices.Collect(fragments)
				_, _, err = finish()
				if err != nil {
					t.Fatal(err)
				}
				if len(got) != 1 {
					t.Fatalf("fragments = %d, want 1", len(got))
				}
				if err := got[0].Validate(); err != nil {
					t.Fatal(err)
				}
				assertCitationSources(t, got[0].Citation.Sources, tt.want)
			})
		}
	})

	t.Run("error", func(t *testing.T) {
		t.Parallel()

		m := openairesponses.Message{
			Type:   openairesponses.MessageWebSearchCall,
			Status: "completed",
			Action: openairesponses.MessageAction{Type: "visit"},
		}
		if _, err := (&openairesponses.Response{Output: []openairesponses.Message{m}}).ToResult(); err == nil || err.Error() != `implement action type "visit"` {
			t.Fatalf("ToResult() error = %v, want implement action type", err)
		}
		fragments, finish := openairesponses.ProcessStream(slices.Values([]openairesponses.ResponseStreamChunkResponse{{
			Type: openairesponses.ResponseOutputItemDone,
			Item: m,
		}}))
		for range fragments {
		}
		if _, _, err := finish(); err == nil || err.Error() != `implement action type "visit"` {
			t.Fatalf("ProcessStream() error = %v, want implement action type", err)
		}
	})
}

func getClientInner(t *testing.T, fn func(http.RoundTripper) http.RoundTripper, opts ...genai.ProviderOption) (genai.Provider, error) {
	hasAPIKey := false
	for _, opt := range opts {
		if _, ok := opt.(genai.ProviderOptionAPIKey); ok {
			hasAPIKey = true
			break
		}
	}
	if !hasAPIKey {
		key := internaltest.GetEnv("OPENAI_API_KEY")
		if key == "" {
			key = "<insert_api_key_here>"
		}
		opts = append(opts, genai.ProviderOptionAPIKey(key))
	}
	if fn != nil {
		opts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, opts...)
	}
	c, err := openairesponses.New(t.Context(), opts...)
	if c != nil {
		internaltest.CleanupCloser(t, c)
	}
	return c, err
}

// decisionTransport answers every request with a JSON body.
type decisionTransport string

func (d decisionTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"application/json"}}, Body: io.NopCloser(strings.NewReader(string(d))), Request: r}, nil
}

func assertCitationSources(t *testing.T, got, want []genai.CitationSource) {
	if len(got) != len(want) {
		t.Fatalf("sources = %#v, want %#v", got, want)
	}
	for i := range got {
		if got[i].Type != want[i].Type || got[i].URL != want[i].URL || got[i].Snippet != want[i].Snippet {
			t.Errorf("source %d = %#v, want %#v", i, got[i], want[i])
		}
	}
}

// isLiveKeepalive reports whether a client message is the silence a
// LiveSession sends at wall-clock pace while the caller is idle, so the count
// between two recorded messages varies.
func isLiveKeepalive(_ websocket.MessageType, data []byte) bool {
	var m openairesponses.LiveAudioAppendMessage
	return json.Unmarshal(data, &m) == nil && m.Type == openairesponses.LiveEventInputAudioAppend && m.EventID == openairesponses.LiveKeepaliveEventID
}
