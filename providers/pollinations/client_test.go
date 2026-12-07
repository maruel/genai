// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the Pollinations provider client.

package pollinations_test

import (
	"context"
	_ "embed"
	"encoding/json/v2"
	"net/http"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/adapters"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/providers/pollinations"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
	"github.com/maruel/genai/smoke/smoketest"
)

// providerOptions is a convenience struct used only in tests to group provider options.
type providerOptions struct {
	apiKey           string
	Model            string
	OutputModalities genai.Modalities
	PreloadedModels  []genai.Model
}

func (o *providerOptions) toOptions() []genai.ProviderOption {
	var opts []genai.ProviderOption
	if o.Model != "" {
		opts = append(opts, genai.ProviderOptionModel(o.Model))
	}
	if o.apiKey != "" {
		opts = append(opts, genai.ProviderOptionAPIKey(o.apiKey))
	}
	if len(o.OutputModalities) > 0 {
		opts = append(opts, genai.ProviderOptionModalities(o.OutputModalities))
	}
	if len(o.PreloadedModels) > 0 {
		opts = append(opts, genai.ProviderOptionPreloadedModels(o.PreloadedModels))
	}
	return opts
}

func getClientInner(t *testing.T, opts *providerOptions, fn func(http.RoundTripper) http.RoundTripper) (genai.Provider, error) {
	// Pollinations API rejects invalid keys but works without auth.
	// Don't use a placeholder key for playback - leave empty to skip auth header.
	provOpts := opts.toOptions()
	if fn != nil {
		provOpts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, provOpts...)
	}
	c, err := pollinations.New(t.Context(), provOpts...)
	if c != nil {
		internaltest.CleanupCloser(t, c)
	}
	return c, err
}

func TestImageModelsResponse(t *testing.T) {
	t.Parallel()

	t.Run("metadata fields", func(t *testing.T) {
		t.Parallel()

		body := `[{"name":"klein","aliases":["flux-klein"],"category":"image","brand":"Black Forest Labs","publisher":"Black Forest Labs","brand_icon_url":"https://media.pollinations.ai/test.png","pricing":{"currency":"pollen","completionImageTokens":"0.01"},"title":"FLUX.2 Klein 4B","description":"FLUX.2 Klein 4B - Fast image generation and editing","input_modalities":["text","image"],"output_modalities":["image"],"max_reference_images":10,"capabilities":[],"alpha":true,"added_date":1768608000000,"min_duration":6,"max_duration":120,"default_duration":6,"duration_step":6,"health":{"status":"healthy","success_rate":99.9,"requests":42}}]`
		var resp pollinations.ImageModelsResponse
		if err := json.Unmarshal([]byte(body), &resp, json.RejectUnknownMembers(true)); err != nil {
			t.Fatal(err)
		}
		if !resp[0].Alpha {
			t.Fatal("Alpha = false, want true")
		}
		if resp[0].AddedDate != 1768608000000 {
			t.Fatalf("AddedDate = %d, want 1768608000000", resp[0].AddedDate)
		}
		if got := resp[0].MaxDuration.AsDuration(); got != 2*time.Minute {
			t.Fatalf("MaxDuration = %s, want 2m", got)
		}
		if got := resp[0].MinDuration.AsDuration(); got != 6*time.Second {
			t.Fatalf("MinDuration = %s, want 6s", got)
		}
		if got := resp[0].DefaultDuration.AsDuration(); got != 6*time.Second {
			t.Fatalf("DefaultDuration = %s, want 6s", got)
		}
		if got := resp[0].DurationStep.AsDuration(); got != 6*time.Second {
			t.Fatalf("DurationStep = %s, want 6s", got)
		}
		if got := resp[0].BrandIconURL; got != "https://media.pollinations.ai/test.png" {
			t.Fatalf("BrandIconURL = %q, want test URL", got)
		}
		if got := resp[0].Health.Status; got != "healthy" {
			t.Fatalf("Health.Status = %q, want healthy", got)
		}
		if got := float64(resp[0].Health.SuccessRate); got != 99.9 {
			t.Fatalf("Health.SuccessRate = %v, want 99.9", got)
		}
		if got := resp[0].Health.Requests; got != 42 {
			t.Fatalf("Health.Requests = %d, want 42", got)
		}
	})
}

func TestClient(t *testing.T) {
	t.Parallel()

	testRecorder := internaltest.NewRecords()
	t.Cleanup(func() {
		if err := testRecorder.Close(); err != nil {
			t.Error(err)
		}
	})
	cl, err2 := getClientInner(t, &providerOptions{}, func(h http.RoundTripper) http.RoundTripper {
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
		opts := providerOptions{Model: m, PreloadedModels: cachedModels}
		ci, err := getClientInner(t, &opts, func(h http.RoundTripper) http.RoundTripper {
			return testRecorder.Record(t, h)
		})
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

		sbModels := make([]scoreboard.Model, 0, len(cachedModels))
		for _, m := range cachedModels {
			id := m.GetID()
			name := id[strings.LastIndexByte(id, '/')+1:]
			if strings.HasPrefix(name, "gpt-5") {
				continue
			}
			reason := id == "deepseek-reasoning"
			for _, sc := range cl.Scoreboard().Models() {
				if sc.Reason && sc.Model == id {
					reason = true
					break
				}
			}
			sbModels = append(sbModels, scoreboard.Model{Model: id, Reason: reason})
		}
		getClientRT := func(t testing.TB, model scoreboard.Model, fn func(http.RoundTripper) http.RoundTripper) genai.Provider {
			opts := []genai.ProviderOption{
				genai.ProviderOptionPreloadedModels(cachedModels),
			}
			if model.Model != "" {
				opts = append(opts, genai.ProviderOptionModel(model.Model))
			}
			if fn != nil {
				opts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, opts...)
			}
			c, err := pollinations.New(t.Context(), opts...)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			if err != nil {
				t.Fatal(err)
			}
			c2 := &smallImage{Provider: &internaltest.HideHTTPCode{Provider: c, StatusCode: 500}}
			if model.Reason {
				sb := c.Scoreboard()
				for i := range sb.Chat {
					sc := &sb.Chat[i]
					if sc.Reason && slices.Contains(sc.Models, model.Model) {
						if sc.ReasoningTokenStart != "" && sc.ReasoningTokenEnd != "" {
							return &adapters.ProviderReasoning{
								Provider:            c2,
								ReasoningTokenStart: sc.ReasoningTokenStart,
								ReasoningTokenEnd:   sc.ReasoningTokenEnd,
							}
						}
						break
					}
				}
			}
			return c2
		}
		smoketest.Run(t, smoke.HTTP(testRecorder.Records, getClientRT), sbModels, nil)
	})

	t.Run("Preferred", func(t *testing.T) {
		t.Parallel()

		internaltest.TestPreferredModels(t, func(t *testing.T, model string, modality genai.Modality) (genai.Provider, error) {
			return getClientInner(t, &providerOptions{Model: model, OutputModalities: genai.Modalities{modality}, PreloadedModels: cachedModels}, func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.Record(t, h)
			})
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
				Name: "bad model",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionModel("bad model"),
				},
				ErrGenSync:   "model \"bad model\" not supported by pollinations",
				ErrGenStream: "model \"bad model\" not supported by pollinations",
			},
			{
				Name: "bad model image",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionModel("bad model"),
					genai.ProviderOptionModalities{genai.ModalityImage},
				},
				ErrGenSync:   "model \"bad model\" not supported by pollinations",
				ErrGenStream: "model \"bad model\" not supported by pollinations",
			},
		}
		f := func(t *testing.T, opts ...genai.ProviderOption) (genai.Provider, error) {
			if !hasModalities(opts) {
				opts = append(opts, genai.ProviderOptionModalities{genai.ModalityText})
			}
			c, err := pollinations.New(t.Context(), append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.Record(t, h)
			})}, opts...)...)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			return c, err
		}
		internaltest.TestClientProviderErrors(t, f, data)
	})
}

// smallImage speeds up image generation.
type smallImage struct {
	genai.Provider
}

func (h *smallImage) Unwrap() genai.Provider {
	return h.Provider
}

func (h *smallImage) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Result, error) {
	for i := range opts {
		if v, ok := opts[i].(*genai.GenOptionImage); ok {
			// Ask for a smaller size.
			n := *v
			n.Width = 256
			n.Height = 256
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

func TestEffortLevel(t *testing.T) {
	t.Parallel()

	tests := []struct {
		level       genai.EffortLevel
		model, want string
	}{
		{genai.EffortOff, "openai", "none"},
		{genai.EffortLow, "openai", "low"},
		{genai.EffortMedium, "openai", "medium"},
		{genai.EffortHigh, "openai", "high"},
		{genai.EffortXHigh, "openai", "xhigh"},
		{genai.EffortMax, "openai", "max"},
	}
	for _, tc := range tests {
		t.Run(tc.model+"/"+string(tc.level), func(t *testing.T) {
			t.Parallel()

			var req pollinations.ChatRequest
			if err := req.Init(genai.Messages{genai.NewTextMessage("test")}, tc.model, tc.level); err != nil {
				t.Fatal(err)
			}
			if got := string(req.ReasoningEffort); got != tc.want {
				t.Fatalf("reasoning_effort=%q, want %q", got, tc.want)
			}
		})
	}
}
