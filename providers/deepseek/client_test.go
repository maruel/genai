// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the DeepSeek provider client.

package deepseek_test

import (
	"net/http"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/providers/deepseek"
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
		key := internaltest.GetEnv("DEEPSEEK_API_KEY")
		if key == "" {
			key = "<insert_api_key_here>"
		}
		opts = append(opts, genai.ProviderOptionAPIKey(key))
	}
	if fn != nil {
		opts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, opts...)
	}
	c, err := deepseek.New(t.Context(), opts...)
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

		sb := deepseek.Scoreboard()
		// Derive models to test from the scoreboard scenarios.
		// Each scenario may declare Reason: true (thinking) or
		// Reason: false (non-thinking via GenOption).
		var models []scoreboard.Model
		for i := range sb.Chat {
			sc := &sb.Chat[i]
			if sc.Untested() {
				continue
			}
			for _, model := range sc.Models {
				models = append(models, scoreboard.Model{Model: model, Reason: sc.Reason})
			}
		}
		getClientRT := func(t testing.TB, model scoreboard.Model, fn func(http.RoundTripper) http.RoundTripper) genai.Provider {
			opts := []genai.ProviderOption{genai.ProviderOptionPreloadedModels(cachedModels)}
			if model.Model != "" {
				opts = append(opts, genai.ProviderOptionModel(model.Model))
			}
			key := internaltest.GetEnv("DEEPSEEK_API_KEY")
			if key == "" {
				key = "<insert_api_key_here>"
			}
			opts = append(opts, genai.ProviderOptionAPIKey(key))
			if fn != nil {
				opts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, opts...)
			}
			c, err := deepseek.New(t.Context(), opts...)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			if err != nil {
				t.Fatal(err)
			}
			thinking := genai.EffortOff
			if model.Reason {
				thinking = ""
			}
			return &internaltest.InjectOptions{
				Provider: c,
				Opts:     []genai.GenOption{thinking},
			}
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
					genai.ProviderOptionModel("deepseek-chat"),
				},
				ErrGenSync:   "http 401\nauthentication_error: Authentication Fails, Your api key: ****iKey is invalid\nget a new API key at https://platform.deepseek.com/api_keys",
				ErrGenStream: "http 401\nauthentication_error: Authentication Fails, Your api key: ****iKey is invalid\nget a new API key at https://platform.deepseek.com/api_keys",
				ErrListModel: "http 401\nauthentication_error: Authentication Fails, Your api key: ****iKey is invalid\nget a new API key at https://platform.deepseek.com/api_keys",
			},
			{
				Name: "bad model",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionModel("bad model"),
				},
				ErrGenSync:   "http 400\ninvalid_request_error: The supported API model names are deepseek-v4-pro or deepseek-v4-flash, but you passed bad model.",
				ErrGenStream: "http 400\ninvalid_request_error: The supported API model names are deepseek-v4-pro or deepseek-v4-flash, but you passed bad model.",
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
		{genai.EffortLow, "deepseek-v4-pro", "low"},
		{genai.EffortMedium, "deepseek-v4-pro", "high"},
		{genai.EffortMax, "deepseek-v4-pro", "max"},
	}
	for _, tc := range tests {
		t.Run(tc.model+"/"+string(tc.level), func(t *testing.T) {
			t.Parallel()

			var req deepseek.ChatRequest
			if err := req.Init(genai.Messages{genai.NewTextMessage("test")}, tc.model, tc.level); err != nil {
				t.Fatal(err)
			}
			if got := string(req.ReasoningEffort); got != tc.want {
				t.Fatalf("reasoning_effort=%q, want %q", got, tc.want)
			}
		})
	}
}
