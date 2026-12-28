// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the Alibaba provider client.

package alibaba_test

import (
	"encoding/json/v2"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/providers/alibaba"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
	"github.com/maruel/genai/smoke/smoketest"
)

const realtimeFlash = "qwen-audio-3.1-realtime-flash"

func TestClient(t *testing.T) {
	t.Parallel()

	testRecorder := internaltest.NewRecords()
	t.Cleanup(func() {
		if err := testRecorder.Close(); err != nil {
			t.Error(err)
		}
	})

	backends := []struct {
		name           string
		opt            alibaba.ProviderOptionBackend
		envKey         string
		sbFile         string
		docModel       string // model for TextOutputDocInput (must support GenSync)
		errModel       string // model for error tests
		errBadAPIKeyRE string // error substring for bad API key (differs per region)
	}{
		{"US", alibaba.BackendUS, "DASHSCOPE_API_KEY_US", "scoreboard_us.json", string(genai.ModelCheap), "qwen3-30b-a3b", "help.aliyun.com/zh/"},
		{"Intl", alibaba.BackendIntl, "DASHSCOPE_API_KEY_INTL", "scoreboard_intl.json", string(genai.ModelSOTA), "qwen3.5-35b-a3b", "www.alibabacloud.com/help/en/"},
	}
	for _, b := range backends {
		t.Run(b.name, func(t *testing.T) {
			t.Parallel()

			// Skip if no recordings and no API key.
			warmupPath := filepath.Join("testdata", t.Name(), "Warmup.yaml")
			hasKey := internaltest.GetEnv(b.envKey) != "" || internaltest.GetEnv("DASHSCOPE_API_KEY") != ""
			if _, err := os.Stat(warmupPath); err != nil && !hasKey {
				t.Skipf("no recordings and no API key for %s", b.name)
			}

			cl, err2 := getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.RecordWithName(t, t.Name()+"/Warmup", h)
			}, b.opt)
			if err2 != nil {
				t.Fatal(err2)
			}
			cachedModels, err2 := cl.ListModels(t.Context())
			if err2 != nil {
				t.Fatal(err2)
			}
			getClient := func(t *testing.T, m string) genai.Provider {
				opts := []genai.ProviderOption{
					genai.ProviderOptionPreloadedModels(cachedModels),
					b.opt,
				}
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

			t.Run("Scoreboard", func(t *testing.T) {
				t.Parallel()

				// Preserve every thinking mode listed in the scoreboard.
				reasonModels := map[string][]bool{}
				sb := alibaba.ScoreboardForBackend(b.opt)
				for i := range sb.Chat {
					sc := &sb.Chat[i]
					for _, m := range sc.Models {
						if !slices.Contains(reasonModels[m], sc.Reason) {
							reasonModels[m] = append(reasonModels[m], sc.Reason)
						}
					}
				}
				// Build model list from ListModels so new models are discovered.
				models := make([]scoreboard.Model, 0, len(cachedModels))
				for _, m := range cachedModels {
					id := m.GetID()
					modes := reasonModels[id]
					if len(modes) == 0 {
						modes = []bool{strings.Contains(id, "thinking") || strings.Contains(id, "qwq") || strings.Contains(id, "qvq")}
					}
					for _, reason := range modes {
						models = append(models, scoreboard.Model{Model: id, Reason: reason})
					}
				}
				getClientRT := func(t testing.TB, model scoreboard.Model, fn func(http.RoundTripper) http.RoundTripper) genai.Provider {
					opts := []genai.ProviderOption{
						genai.ProviderOptionPreloadedModels(cachedModels),
						b.opt,
					}
					if model.Model != "" {
						opts = append(opts, genai.ProviderOptionModel(model.Model))
					}
					opts = append(opts, genai.ProviderOptionAPIKey(resolveAPIKey(opts)))
					if fn != nil {
						opts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, opts...)
					}
					c, err := alibaba.New(t.Context(), opts...)
					if c != nil {
						internaltest.CleanupCloser(t, c)
					}
					if err != nil {
						t.Fatal(err)
					}
					if model.Model == realtimeFlash && c.Capabilities().Realtime {
						rec := &internaltest.RealtimeRecorder{
							Provider: c,
							T:        t,
							Target:   "wss://ap-southeast-1.maas.qwencloudapi.com/api-ws/v1/realtime",
							Dir:      filepath.Join("testdata", filepath.FromSlash(t.Name())),
							Mode:     internaltest.RecordMode(t),
							Mutation: func(opts []genai.RealtimeOption, endpoint string) []genai.RealtimeOption {
								return append(slices.Clip(opts), &alibaba.RealtimeOption{Endpoint: endpoint}, genai.RealtimeTurnManual)
							},
						}
						return rec
					}
					thinking := genai.EffortOff
					if model.Reason {
						thinking = genai.EffortLow
					}
					return &internaltest.InjectOptions{
						Provider: c,
						Opts:     []genai.GenOption{thinking},
					}
				}
				smoketest.Run(t, smoke.HTTPSession(testRecorder.Records, getClientRT), models, &smoketest.RunOptions{
					ScoreboardFile: b.sbFile,
					RealtimeVoices: []string{"longanqian_v3.1"},
				})
			})

			t.Run("Preferred", func(t *testing.T) {
				t.Parallel()

				internaltest.TestPreferredModels(t, func(st *testing.T, model string, modality genai.Modality) (genai.Provider, error) {
					opts := []genai.ProviderOption{
						genai.ProviderOptionModalities{modality},
						genai.ProviderOptionPreloadedModels(cachedModels),
						b.opt,
					}
					if model != "" {
						opts = append(opts, genai.ProviderOptionModel(model))
					}
					return getClientInner(st, func(h http.RoundTripper) http.RoundTripper {
						return testRecorder.Record(st, h)
					}, opts...)
				})
			})

			t.Run("TextOutputDocInput", func(t *testing.T) {
				t.Parallel()

				internaltest.TestTextOutputDocInput(t, func(t *testing.T) genai.Provider {
					return getClient(t, b.docModel)
				})
			})

			t.Run("errors", func(t *testing.T) {
				t.Parallel()

				errBadAPIKey := "http 401\ninvalid_request_error: Incorrect API key provided. For details, see: https://" + b.errBadAPIKeyRE + "model-studio/error-code#apikey-error\nget a new API key at https://modelstudio.console.alibabacloud.com/"
				data := []internaltest.ProviderError{
					{
						Name: "bad apiKey",
						Opts: []genai.ProviderOption{
							genai.ProviderOptionAPIKey("bad apiKey"),
							genai.ProviderOptionModel(b.errModel),
						},
						ErrGenSync:   errBadAPIKey,
						ErrGenStream: errBadAPIKey,
					},
					{
						Name: "bad model",
						Opts: []genai.ProviderOption{
							genai.ProviderOptionModel("bad model"),
						},
						ErrGenSync:   "http 404\ninvalid_request_error: The model `bad model` does not exist or you do not have access to it.",
						ErrGenStream: "http 404\ninvalid_request_error: The model `bad model` does not exist or you do not have access to it.",
					},
				}
				f := func(t *testing.T, opts ...genai.ProviderOption) (genai.Provider, error) {
					opts = append(opts, genai.ProviderOptionModalities{genai.ModalityText}, b.opt)
					return getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
						return testRecorder.Record(t, h)
					}, opts...)
				}
				internaltest.TestClientProviderErrors(t, f, data)
			})
		})
	}
	t.Run("ConnectRealtime", testConnectRealtime)
}

func TestListModels(t *testing.T) {
	t.Parallel()

	newClient := func(t *testing.T, path string, pages []internaltest.PageExchange) *alibaba.Client {
		c, err := alibaba.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
			return internaltest.NewPageTransport(t, path, pages)
		}))
		if err != nil {
			t.Fatal(err)
		}
		internaltest.CleanupCloser(t, c)
		return c
	}
	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		c := newClient(t, "/compatible-mode/v1/models", []internaltest.PageExchange{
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

		c := newClient(t, "/compatible-mode/v1/models", []internaltest.PageExchange{
			{Query: "", Body: `{"object":"list","data":[{"id":"a"}],"has_more":true}`},
		})
		if got, err := c.ListModels(t.Context()); err == nil || !strings.Contains(err.Error(), "missing after cursor") || got != nil {
			t.Fatalf("got %v, err = %v", got, err)
		}
	})
}

func TestNew(t *testing.T) {
	t.Parallel()

	newClient := func(t *testing.T, opts ...genai.ProviderOption) (*alibaba.Client, error) {
		opts = append(opts, genai.ProviderOptionAPIKey("test"), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return internaltest.SentTransport{} }))
		c, err := alibaba.New(t.Context(), opts...)
		if c != nil {
			internaltest.CleanupCloser(t, c)
		}
		return c, err
	}
	t.Run("valid", func(t *testing.T) {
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

				c, err := newClient(t, append(tc.opts, alibaba.BackendIntl, genai.ProviderOptionModel(realtimeFlash))...)
				if err != nil {
					t.Fatal(err)
				}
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
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		t.Run("chat with audio alone", func(t *testing.T) {
			t.Parallel()

			c, err := newClient(t, alibaba.BackendIntl, genai.ProviderOptionModel(realtimeFlash), genai.ProviderOptionModalities{genai.ModalityAudio})
			if err != nil {
				t.Fatal(err)
			}
			// Chat cannot speak, so it refuses before sending a request.
			const want = `chat cannot produce audio with model "qwen-audio-3.1-realtime-flash"; use ConnectRealtime, or include text in ProviderOptionModalities: not supported: ProviderOptionModalities`
			for name, err := range internaltest.ChatErrors(t, c) {
				if !internaltest.IsNotSupported(err) || err.Error() != want {
					t.Fatalf("%s: %v", name, err)
				}
			}
		})
		for _, tc := range []struct {
			name string
			opts []genai.ProviderOption
			want string
		}{
			{"text model", []genai.ProviderOption{alibaba.BackendIntl, genai.ProviderOptionModel("qwen-plus"), genai.ProviderOptionModalities{genai.ModalityAudio}}, "unexpected option Modalities audio, only text is supported; audio requires a realtime model that outputs it"},
			{"US backend", []genai.ProviderOption{alibaba.BackendUS, genai.ProviderOptionModel(realtimeFlash), genai.ProviderOptionModalities{genai.ModalityAudio}}, "unexpected option Modalities audio, only text is supported; audio requires a realtime model that outputs it"},
			{"realtime image", []genai.ProviderOption{alibaba.BackendIntl, genai.ProviderOptionModel(realtimeFlash), genai.ProviderOptionModalities{genai.ModalityImage}}, "unexpected option Modalities image, model qwen-audio-3.1-realtime-flash supports only audio,text"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				if _, err := newClient(t, tc.opts...); err == nil || err.Error() != tc.want {
					t.Fatalf("got %v, want %q", err, tc.want)
				}
			})
		}
	})
}

func TestGenOption(t *testing.T) {
	t.Parallel()

	msgs := genai.Messages{genai.NewTextMessage("test")}
	t.Run("web_search", func(t *testing.T) {
		t.Parallel()

		t.Run("default", func(t *testing.T) {
			t.Parallel()

			var req alibaba.ChatRequest
			if err := req.Init(msgs, "qwen3.7-max", &genai.GenOptionWeb{Search: true}); err != nil {
				t.Fatal(err)
			}
			if !req.EnableSearch {
				t.Error("EnableSearch = false, want true")
			}
			b, err := json.Marshal(&req)
			if err != nil {
				t.Fatal(err)
			}
			if strings.Contains(string(b), `"search_options"`) {
				t.Errorf("unexpected search_options in JSON: %s", b)
			}
		})
		t.Run("strategy", func(t *testing.T) {
			t.Parallel()

			var req alibaba.ChatRequest
			if err := req.Init(msgs, "qwen3.7-max", &alibaba.GenOption{SearchStrategy: alibaba.SearchStrategyAgentMax}); err != nil {
				t.Fatal(err)
			}
			if !req.EnableSearch {
				t.Error("EnableSearch = false, want true")
			}
			if req.SearchOptions.Strategy != alibaba.SearchStrategyAgentMax {
				t.Errorf("SearchOptions.Strategy = %q, want %q", req.SearchOptions.Strategy, alibaba.SearchStrategyAgentMax)
			}
			b, err := json.Marshal(&req)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(string(b), `"search_options":{"search_strategy":"agent_max"}`) {
				t.Errorf("expected search_options in JSON, got: %s", b)
			}
		})
	})
	t.Run("invalid_web_search_strategy", func(t *testing.T) {
		t.Parallel()

		var req alibaba.ChatRequest
		err := req.Init(msgs, "qwen3.7-max", &alibaba.GenOption{SearchStrategy: "bad"})
		if err == nil || !strings.Contains(err.Error(), `unknown web search strategy "bad"`) {
			t.Errorf("Init() error = %v, want invalid strategy error", err)
		}
	})
}

func TestEffortLevel(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		level  genai.EffortLevel
		budget int64
	}{
		{genai.EffortLow, 1024}, {genai.EffortMedium, 8192}, {genai.EffortHigh, 16384}, {genai.EffortXHigh, 32768},
	} {
		t.Run(string(tc.level), func(t *testing.T) {
			t.Parallel()

			var req alibaba.ChatRequest
			if err := req.Init(genai.Messages{genai.NewTextMessage("test")}, "qwen3.8", tc.level); err != nil {
				t.Fatal(err)
			}
			if req.EnableThinking == nil || !*req.EnableThinking || req.ThinkingBudget != tc.budget {
				t.Fatalf("thinking=%v budget=%d", req.EnableThinking, req.ThinkingBudget)
			}
		})
	}
}

// hasRegionKey reports whether any region-specific DASHSCOPE_API_KEY_* env var is set.
func hasRegionKey() bool {
	return internaltest.GetEnv("DASHSCOPE_API_KEY_INTL") != "" || internaltest.GetEnv("DASHSCOPE_API_KEY_US") != "" || internaltest.GetEnv("DASHSCOPE_API_KEY_CN") != ""
}

// resolveAPIKey picks the DASHSCOPE API key value to pass explicitly,
// mirroring the resolution order in Client.New: the region key matching the
// backend requested in opts (or, with no explicit backend, the first region
// key found), else the generic key, else a placeholder for cassette
// playback.
func resolveAPIKey(opts []genai.ProviderOption) string {
	var backend alibaba.ProviderOptionBackend
	for _, opt := range opts {
		if b, ok := opt.(alibaba.ProviderOptionBackend); ok {
			backend = b
		}
	}
	switch backend {
	case alibaba.BackendIntl:
		if v := internaltest.GetEnv("DASHSCOPE_API_KEY_INTL"); v != "" {
			return v
		}
	case alibaba.BackendUS:
		if v := internaltest.GetEnv("DASHSCOPE_API_KEY_US"); v != "" {
			return v
		}
	case alibaba.BackendCN:
		if v := internaltest.GetEnv("DASHSCOPE_API_KEY_CN"); v != "" {
			return v
		}
	default:
		if v := internaltest.GetEnv("DASHSCOPE_API_KEY_INTL"); v != "" {
			return v
		}
		if v := internaltest.GetEnv("DASHSCOPE_API_KEY_US"); v != "" {
			return v
		}
		if v := internaltest.GetEnv("DASHSCOPE_API_KEY_CN"); v != "" {
			return v
		}
	}
	if v := internaltest.GetEnv("DASHSCOPE_API_KEY"); v != "" {
		return v
	}
	return "<insert_api_key_here>"
}

func getClientInner(t *testing.T, fn func(http.RoundTripper) http.RoundTripper, opts ...genai.ProviderOption) (genai.Provider, error) {
	hasAPIKey := false
	hasBackend := false
	for _, opt := range opts {
		switch opt.(type) {
		case genai.ProviderOptionAPIKey:
			hasAPIKey = true
		case genai.ProviderOptionRemote, alibaba.ProviderOptionBackend:
			hasBackend = true
		}
	}
	if !hasBackend {
		if u := internaltest.GetEnv("DASHSCOPE_BASE_URL"); u != "" {
			opts = append(opts, genai.ProviderOptionRemote(u))
		} else if !hasRegionKey() {
			// Default to US for recording playback.
			opts = append(opts, alibaba.BackendUS)
		}
	}
	if !hasAPIKey {
		opts = append(opts, genai.ProviderOptionAPIKey(resolveAPIKey(opts)))
	}
	if fn != nil {
		opts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, opts...)
	}
	c, err := alibaba.New(t.Context(), opts...)
	if c != nil {
		internaltest.CleanupCloser(t, c)
	}
	return c, err
}
