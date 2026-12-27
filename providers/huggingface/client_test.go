// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the HuggingFace provider client.

package huggingface_test

import (
	"net/http"
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/providers/huggingface"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
	"github.com/maruel/genai/smoke/smoketest"
)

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

	t.Run("Scoreboard", func(t *testing.T) {
		t.Parallel()

		// We do not want to test thousands of models, so get the ones already in the scoreboard.
		sb := getClient(t, "").Scoreboard()
		models := sb.Models()
		getClientRT := func(t testing.TB, model scoreboard.Model, fn func(http.RoundTripper) http.RoundTripper) genai.Provider {
			opts := []genai.ProviderOption{
				genai.ProviderOptionAPIKey(getAPIKeyTest(t)),
				genai.ProviderOptionPreloadedModels(cachedModels),
			}
			if model.Model != "" {
				opts = append(opts, genai.ProviderOptionModel(model.Model))
			}
			if fn != nil {
				opts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, opts...)
			}
			c, err := huggingface.New(t.Context(), opts...)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			if err != nil {
				t.Fatal(err)
			}
			return c
		}
		smoketest.Run(t, smoke.HTTP(testRecorder.Records, getClientRT), models, nil)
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

	t.Run("TextOutputDocInput", func(t *testing.T) {
		t.Parallel()

		internaltest.TestTextOutputDocInput(t, func(t *testing.T) genai.Provider {
			return getClient(t, string(genai.ModelGood))
		})
	})

	t.Run("errors", func(t *testing.T) {
		t.Parallel()

		data := []internaltest.ProviderError{
			{
				Name: "bad apiKey",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionAPIKey("bad apiKey"),
					genai.ProviderOptionModel("Qwen/Qwen3-4B"),
				},
				ErrGenSync:   "http 401\nInvalid credentials in Authorization header\nget a new API key at https://huggingface.co/settings/tokens",
				ErrGenStream: "http 401\nInvalid credentials in Authorization header\nget a new API key at https://huggingface.co/settings/tokens",
				ErrListModel: "http 401\nInvalid credentials in Authorization header\nget a new API key at https://huggingface.co/settings/tokens",
			},
			{
				Name: "bad model",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionModel("bad model"),
				},
				ErrGenSync:   "http 400\ninvalid_request_error (model_not_found): model: The requested model 'bad model' does not exist.",
				ErrGenStream: "http 400\ninvalid_request_error (model_not_found): model: The requested model 'bad model' does not exist.",
			},
		}
		f := func(t *testing.T, opts ...genai.ProviderOption) (genai.Provider, error) {
			opts = append(opts, genai.ProviderOptionModalities{genai.ModalityText})
			return getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.Record(t, h)
			}, opts...)
		}
		internaltest.TestClientProviderErrors(t, f, data)
	})
}

func TestEffortLevel(t *testing.T) {
	t.Parallel()

	tests := []struct {
		level       genai.EffortLevel
		model, want string
	}{
		{genai.EffortLow, "Qwen/Qwen3.8", "low"},
		{genai.EffortMedium, "Qwen/Qwen3.8", "medium"},
		{genai.EffortHigh, "Qwen/Qwen3.8", "high"},
		{genai.EffortXHigh, "Qwen/Qwen3.8", "xhigh"},
		{genai.EffortMinimal, "custom", "minimal"},
		{genai.EffortOff, "openai/gpt-oss-120b", "low"},
		{genai.EffortMax, "openai/gpt-oss-120b", "high"},
	}
	for _, tc := range tests {
		t.Run(tc.model+"/"+string(tc.level), func(t *testing.T) {
			t.Parallel()

			var req huggingface.ChatRequest
			if err := req.Init(genai.Messages{genai.NewTextMessage("test")}, tc.model, tc.level); err != nil {
				t.Fatal(err)
			}
			if got := string(req.ReasoningEffort); got != tc.want {
				t.Fatalf("reasoning_effort=%q, want %q", got, tc.want)
			}
		})
	}
}

func TestListModels(t *testing.T) {
	t.Parallel()

	newClient := func(t *testing.T, limit int, pages []internaltest.PageExchange) *huggingface.Client {
		c, err := huggingface.New(t.Context(), genai.ProviderOptionAPIKey("test"), huggingface.ProviderOptionMaxModels(limit),
			genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
				return internaltest.NewPageTransport(t, "/api/models", pages)
			}))
		if err != nil {
			t.Fatal(err)
		}
		internaltest.CleanupCloser(t, c)
		return c
	}
	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		// The server caps pages below the requested limit. The last page exceeds what remains.
		c := newClient(t, 3, []internaltest.PageExchange{
			{Query: "inference=warm&limit=3", Body: `[{"id":"a"},{"id":"b"}]`, Link: `<https://other.example/api/models?cursor=x%2F1%3D>; rel="next"`},
			{Query: "cursor=x%2F1%3D&inference=warm&limit=1", Body: `[{"id":"c"},{"id":"d"}]`, Link: `<https://huggingface.co/api/models?cursor=y>; rel="next"`},
		})
		got, err := c.ListModels(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != 3 || got[0].GetID() != "a" || got[2].GetID() != "c" {
			t.Fatalf("got %v", got)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		t.Run("missing cursor", func(t *testing.T) {
			t.Parallel()

			c := newClient(t, 2000, []internaltest.PageExchange{
				{Query: "inference=warm", Body: `[{"id":"a"}]`, Link: `<https://huggingface.co/api/models>; rel="next"`},
			})
			if got, err := c.ListModels(t.Context()); err == nil || !strings.Contains(err.Error(), "missing cursor") || got != nil {
				t.Fatalf("got %v, err = %v", got, err)
			}
		})
		t.Run("limit", func(t *testing.T) {
			t.Parallel()

			if _, err := huggingface.New(t.Context(), genai.ProviderOptionAPIKey("test"), huggingface.ProviderOptionMaxModels(0)); err == nil {
				t.Fatal("accepted a zero limit")
			}
		})
	})
}

func getClientInner(t *testing.T, fn func(http.RoundTripper) http.RoundTripper, opts ...genai.ProviderOption) (genai.Provider, error) {
	// Check if apiKey is provided in opts.
	hasAPIKey := false
	for _, opt := range opts {
		if _, ok := opt.(genai.ProviderOptionAPIKey); ok {
			hasAPIKey = true
			break
		}
	}
	if !hasAPIKey {
		opts = append([]genai.ProviderOption{genai.ProviderOptionAPIKey(getAPIKeyTest(t))}, opts...)
	}
	if fn != nil {
		opts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, opts...)
	}
	c, err := huggingface.New(t.Context(), opts...)
	if c != nil {
		internaltest.CleanupCloser(t, c)
	}
	return c, err
}

func getAPIKeyTest(t testing.TB) string {
	if v := internaltest.GetEnv("HUGGINGFACE_API_KEY"); v != "" {
		return v
	}
	apiKey, err := getAPIKey()
	if err != nil {
		t.Fatal(err)
	}
	return apiKey
}
