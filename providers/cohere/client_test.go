// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the Cohere provider client.

package cohere_test

import (
	"bytes"
	"errors"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/providers/cohere"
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
		key := internaltest.GetEnv("COHERE_API_KEY")
		if key == "" {
			key = "<insert_api_key_here>"
		}
		opts = append(opts, genai.ProviderOptionAPIKey(key))
	}
	if fn != nil {
		opts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, opts...)
	}
	c, err := cohere.New(t.Context(), opts...)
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

		genaiModels, err := getClient(t, "").ListModels(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		var models []scoreboard.Model
		for _, m := range genaiModels {
			mdl := internaltest.AssertType[*cohere.Model](t, m)
			if !slices.Contains(mdl.Endpoints, "chat") || strings.Contains(mdl.Name, "nightly") {
				continue
			}
			// All models "reason" when tool calling except light because it doesn't support tool calling.
			if !strings.Contains(mdl.Name, "light") {
				models = append(models, scoreboard.Model{Model: mdl.Name, Reason: true})
			} else {
				models = append(models, scoreboard.Model{Model: mdl.Name})
			}
		}
		getClientRT := func(t testing.TB, model scoreboard.Model, fn func(http.RoundTripper) http.RoundTripper) genai.Provider {
			provOpts := []genai.ProviderOption{
				genai.ProviderOptionPreloadedModels(cachedModels),
			}
			if model.Model != "" {
				provOpts = append(provOpts, genai.ProviderOptionModel(model.Model))
			}
			key := internaltest.GetEnv("COHERE_API_KEY")
			if key == "" {
				key = "<insert_api_key_here>"
			}
			provOpts = append(provOpts, genai.ProviderOptionAPIKey(key))
			if fn != nil {
				provOpts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, provOpts...)
			}
			c, err := cohere.New(t.Context(), provOpts...)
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
			return getClient(t, string(genai.ModelCheap))
		})
	})

	t.Run("Transcribe", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			for _, tc := range []struct {
				model, file, language string
			}{
				{model: "cohere-transcribe-2.0", file: "audio.wav", language: "en-US"},
				// An empty language sends auto.
				{model: "cohere-transcribe-2.0-nano", file: "audio.mp3"},
			} {
				t.Run(tc.model, func(t *testing.T) {
					t.Parallel()

					c, ok := getClient(t, tc.model).(*cohere.Client)
					if !ok {
						t.Fatal("not a cohere client")
					}
					d, err := scoreboard.TestdataFiles.ReadFile("testdata/" + tc.file)
					if err != nil {
						t.Fatal(err)
					}
					got, err := c.Transcribe(t.Context(), genai.Doc{Filename: tc.file, Src: bytes.NewReader(d)}, tc.language)
					if err != nil {
						t.Fatal(err)
					}
					if !strings.Contains(strings.ToLower(got), "orange") {
						t.Fatalf("transcript %q", got)
					}
				})
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			c, err := cohere.New(t.Context(), genai.ProviderOptionAPIKey("key"), genai.ProviderOptionModel("cohere-transcribe-2.0"))
			if err != nil {
				t.Fatal(err)
			}
			internaltest.CleanupCloser(t, c)
			for name, tc := range map[string]struct {
				doc      genai.Doc
				language string
			}{
				"language": {genai.Doc{Filename: "a.wav", Src: strings.NewReader("RIFF")}, "ru"},
				"URL":      {genai.Doc{URL: "https://example.com/a.wav"}, ""},
			} {
				_, err := c.Transcribe(t.Context(), tc.doc, tc.language)
				if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
					t.Errorf("%s: got %v, want ErrNotSupported", name, err)
				}
			}
		})
	})

	t.Run("errors", func(t *testing.T) {
		t.Parallel()

		data := []internaltest.ProviderError{
			{
				Name: "bad apiKey",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionAPIKey("bad apiKey"),
					genai.ProviderOptionModel("command-r7b-12-2024"),
				},
				ErrGenSync:   "http 401\nIncorrect API key provided: ***. You can find your API key at https://dashboard.cohere.com/api-keys.",
				ErrGenStream: "http 401\nIncorrect API key provided: ***. You can find your API key at https://dashboard.cohere.com/api-keys.",
				ErrListModel: "http 401\nIncorrect API key provided: ***. You can find your API key at https://dashboard.cohere.com/api-keys.",
			},
			{
				Name: "bad model",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionModel("bad model"),
				},
				ErrGenSync:   "http 404\nmodel 'bad model' not found, make sure the correct model ID was used and that you have access to the model.",
				ErrGenStream: "http 404\nmodel 'bad model' not found, make sure the correct model ID was used and that you have access to the model.",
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
