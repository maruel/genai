// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the TogetherAI provider client.

package togetherai_test

import (
	"context"
	_ "embed"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/adapters"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/providers/togetherai"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
	"github.com/maruel/genai/smoke/smoketest"
)

func getClientInner(t *testing.T, fn func(http.RoundTripper) http.RoundTripper, opts ...genai.ProviderOption) (genai.Provider, error) {
	hasAPIKey := false
	for _, opt := range opts {
		if _, ok := opt.(genai.ProviderOptionAPIKey); ok {
			hasAPIKey = true
			break
		}
	}
	if !hasAPIKey {
		key := internaltest.GetEnv("TOGETHER_API_KEY")
		if key == "" {
			key = "<insert_api_key_here>"
		}
		opts = append(opts, genai.ProviderOptionAPIKey(key))
	}
	if fn != nil {
		opts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, opts...)
	}
	c, err := togetherai.New(t.Context(), opts...)
	if c != nil {
		internaltest.CleanupCloser(t, c)
	}
	return c, err
}

func TestClient(t *testing.T) {
	t.Parallel()

	testRecorder := internaltest.NewRecords()
	t.Cleanup(func() {
		if err := testRecorder.Close(); err != nil {
			t.Error(err)
		}
	})
	cl, err2 := getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
		return testRecorder.RecordWithName(t, t.Name()+"/Warmup", h)
	}, genai.ProviderOptionModel("deepseek-ai/DeepSeek-V4.1-Flash-1017"), genai.ProviderOptionModalities{genai.ModalityText})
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

	t.Run("Scoreboard", func(t *testing.T) {
		t.Parallel()

		genaiModels, err := getClient(t, "").ListModels(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		models := make([]scoreboard.Model, 0, len(genaiModels))
		for _, m := range genaiModels {
			// TODO: This is weak.
			id := m.GetID()
			switch id {
			case "deepseek-ai/DeepSeek-V4.1-Flash", "openai/gpt-oss-20b", "openai/gpt-oss-120b", "zai-org/GLM-5.1":
				continue
			}
			reason := (strings.Contains(id, "-Thinking") ||
				strings.HasPrefix(id, "openai/gpt") ||
				strings.HasPrefix(id, "deepseek-ai/DeepSeek") ||
				(strings.HasPrefix(id, "Qwen/Qwen3") && !strings.Contains(id, "Instruct")) ||
				strings.HasPrefix(id, "zai-org/GLM"))
			models = append(models, scoreboard.Model{Model: m.GetID(), Reason: reason})
		}
		getClientRT := func(t testing.TB, model scoreboard.Model, fn func(http.RoundTripper) http.RoundTripper) genai.Provider {
			provOpts := []genai.ProviderOption{
				genai.ProviderOptionPreloadedModels(cachedModels),
			}
			if model.Model != "" {
				provOpts = append(provOpts, genai.ProviderOptionModel(model.Model))
			}
			key := internaltest.GetEnv("TOGETHER_API_KEY")
			if key == "" {
				key = "<insert_api_key_here>"
			}
			provOpts = append(provOpts, genai.ProviderOptionAPIKey(key))
			if fn != nil {
				provOpts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, provOpts...)
			}
			c, err := togetherai.New(t.Context(), provOpts...)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			if err != nil {
				t.Fatal(err)
			}
			if model.Reason {
				sb := c.Scoreboard()
				for i := range sb.Chat {
					sc := &sb.Chat[i]
					if sc.ReasoningTokenEnd != "" && slices.Contains(sc.Models, model.Model) {
						return &adapters.ProviderReasoning{
							Provider:            c,
							ReasoningTokenStart: sc.ReasoningTokenStart,
							ReasoningTokenEnd:   sc.ReasoningTokenEnd,
						}
					}
				}
			}
			size := 256
			if strings.Contains(model.Model, "FLUX.2-dev") || strings.Contains(model.Model, "FLUX.2-max") {
				size = 512
			}
			// If anyone at Together.AI reads this, please get your shit together.
			return &smallImage{Provider: &internaltest.HideHTTPCode{Provider: c, StatusCode: 500}, size: size}
		}

		smoketest.Run(t, smoke.HTTP(testRecorder.Records, getClientRT), models, &smoketest.RunOptions{
			Qualify: []scoreboard.Model{
				{Model: "black-forest-labs/FLUX.2-pro"},
			},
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
		t.Run("unavailable_text_model", func(t *testing.T) {
			t.Parallel()

			models := []genai.Model{
				&togetherai.Model{ID: "deepseek-ai/DeepSeek-V4.1-Flash-1017", Type: "image"},
			}
			c, err := togetherai.New(t.Context(),
				genai.ProviderOptionAPIKey("<insert_api_key_here>"),
				genai.ProviderOptionPreloadedModels(models),
				genai.ModelGood,
			)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			const want = "failed to automatically select the text model: deepseek-ai/DeepSeek-V4.1-Flash-1017 is not available"
			if err == nil || err.Error() != want {
				t.Fatalf("New: got %v, want %s", err, want)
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
					genai.ProviderOptionModel("meta-llama/Llama-3.2-3B-Instruct-Turbo"),
				},
				ErrGenSync:   "http 401\ninvalid_api_key (invalid_request_error): Invalid API key provided. You can find your API key at https://api.together.ai/settings/api-keys.",
				ErrGenStream: "http 401\ninvalid_api_key (invalid_request_error): Invalid API key provided. You can find your API key at https://api.together.ai/settings/api-keys.",
				ErrListModel: "http 401\nUnauthorized\nget a new API key at https://api.together.ai/settings/api-keys",
			},
			{
				Name: "bad apiKey image",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionAPIKey("bad apiKey"),
					genai.ProviderOptionModel("black-forest-labs/FLUX.1-schnell"),
					genai.ProviderOptionModalities{genai.ModalityImage},
				},
				ErrGenSync:   "http 401\ninvalid_api_key (invalid_request_error): Invalid API key provided. You can find your API key at https://api.together.ai/settings/api-keys.",
				ErrGenStream: "http 401\ninvalid_api_key (invalid_request_error): Invalid API key provided. You can find your API key at https://api.together.ai/settings/api-keys.",
			},
			{
				Name: "bad model",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionModel("bad model"),
				},
				ErrGenSync:   "http 404\nmodel_not_available (invalid_request_error): Unable to access model bad model. Please visit https://api.together.ai/models to view the list of supported models.",
				ErrGenStream: "http 404\nmodel_not_available (invalid_request_error): Unable to access model bad model. Please visit https://api.together.ai/models to view the list of supported models.",
			},
			{
				Name: "bad model image",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionModel("bad model"),
					genai.ProviderOptionModalities{genai.ModalityImage},
				},
				ErrGenSync:   "http 404\nmodel_not_available (invalid_request_error): Unable to access model bad model. Please visit https://api.together.ai/models to view the list of supported models.",
				ErrGenStream: "http 404\nmodel_not_available (invalid_request_error): Unable to access model bad model. Please visit https://api.together.ai/models to view the list of supported models.",
			},
		}
		f := func(t *testing.T, opts ...genai.ProviderOption) (genai.Provider, error) {
			if !hasModalities(opts) {
				opts = append(opts, genai.ProviderOptionModalities{genai.ModalityText})
			}
			return getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.Record(t, h)
			}, opts...)
		}
		internaltest.TestClientProviderErrors(t, f, data)
	})
}

// smallImage speeds up image generation.
type smallImage struct {
	genai.Provider

	size int
}

func (h *smallImage) Unwrap() genai.Provider {
	return h.Provider
}

func (h *smallImage) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Result, error) {
	for i := range opts {
		if v, ok := opts[i].(*genai.GenOptionImage); ok {
			// Ask for a smaller size.
			n := *v
			n.Width = h.size
			n.Height = h.size
			opts[i] = &n
		}
	}
	return h.Provider.GenSync(ctx, msgs, opts...)
}

func hasModalities(opts []genai.ProviderOption) bool {
	return slices.ContainsFunc(opts, func(o genai.ProviderOption) bool {
		_, ok := o.(genai.ProviderOptionModalities)
		return ok
	})
}
