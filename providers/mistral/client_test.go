// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the Mistral provider client.

package mistral_test

import (
	"bytes"
	"context"
	_ "embed"
	"errors"
	"net/http"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/coder/websocket"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/internal/realtimetest"
	"github.com/maruel/genai/providers/mistral"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
	"github.com/maruel/genai/smoke/smoketest"
)

func getClientInner(t *testing.T, opts []genai.ProviderOption, fn func(http.RoundTripper) http.RoundTripper) (genai.Provider, error) {
	if !slices.ContainsFunc(opts, func(o genai.ProviderOption) bool { _, ok := o.(genai.ProviderOptionAPIKey); return ok }) {
		key := internaltest.GetEnv("MISTRAL_API_KEY")
		if key == "" {
			key = "<insert_api_key_here>"
		}
		opts = append(opts, genai.ProviderOptionAPIKey(key))
	}
	if fn != nil {
		opts = append(opts, genai.ProviderOptionTransportWrapper(fn))
	}
	c, err := mistral.New(t.Context(), opts...)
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
	cl, err2 := getClientInner(t, nil, func(h http.RoundTripper) http.RoundTripper {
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
		ci, err := getClientInner(t, opts, func(h http.RoundTripper) http.RoundTripper {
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

		c := getClient(t, "")
		genaiModels, err := c.ListModels(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		scenarios := c.Scoreboard().Models()
		models := make([]scoreboard.Model, 0, len(genaiModels))
		for _, m := range genaiModels {
			id := m.GetID()
			reason := false
			for _, sc := range scenarios {
				if sc.Model == id {
					reason = sc.Reason
					break
				}
			}
			models = append(models, scoreboard.Model{Model: id, Reason: reason})
		}
		getClientRT := func(t testing.TB, model scoreboard.Model, fn func(http.RoundTripper) http.RoundTripper) genai.Provider {
			opts := []genai.ProviderOption{genai.ProviderOptionPreloadedModels(cachedModels)}
			if model.Model != "" {
				opts = append(opts, genai.ProviderOptionModel(model.Model))
			}
			key := internaltest.GetEnv("MISTRAL_API_KEY")
			if key == "" {
				key = "<insert_api_key_here>"
			}
			opts = append(opts, genai.ProviderOptionAPIKey(key))
			if fn != nil {
				opts = append(opts, genai.ProviderOptionTransportWrapper(fn))
			}
			c, err := mistral.New(t.Context(), opts...)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			if err != nil {
				t.Fatal(err)
			}
			rec := &internaltest.RealtimeRecorder{
				Provider: c,
				T:        t,
				Target:   "wss://api.mistral.ai/v1/audio/transcriptions/realtime",
				Dir:      filepath.Join("testdata", filepath.FromSlash(t.Name())),
				Updating: internaltest.UpdatingRecordings(),
				Mutation: func(opts []genai.RealtimeOption, endpoint string) []genai.RealtimeOption {
					out := slices.Clone(opts)
					for i, opt := range out {
						if o, ok := opt.(*mistral.RealtimeOption); ok {
							clone := *o
							clone.Endpoint = endpoint
							out[i] = &clone
							return out
						}
					}
					return append(out, &mistral.RealtimeOption{Endpoint: endpoint})
				},
			}
			if strings.HasPrefix(model.Model, "voxtral") {
				// If anyone at Mistral reads this, please get your shit together.
				return &internaltest.HideHTTPCode{Provider: rec, StatusCode: 500}
			}
			return rec
		}

		smoketest.Run(t, smoke.HTTPSession(testRecorder.Records, getClientRT), models, nil)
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
			return getClientInner(st, opts, func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.Record(st, h)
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
				Name: "bad apiKey",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionAPIKey("bad apiKey"),
					genai.ProviderOptionModel("ministral-3b-latest"),
				},
				ErrGenSync:   "http 401\nUnauthorized\nget a new API key at https://console.mistral.ai/api-keys",
				ErrGenStream: "http 401\nUnauthorized\nget a new API key at https://console.mistral.ai/api-keys",
				ErrListModel: "http 401\nUnauthorized\nget a new API key at https://console.mistral.ai/api-keys",
			},
			{
				Name: "bad model",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionModel("bad model"),
				},
				ErrGenSync:   "http 400\ninvalid_model: Invalid model: bad model",
				ErrGenStream: "http 400\ninvalid_model: Invalid model: bad model",
			},
		}
		f := func(t *testing.T, opts ...genai.ProviderOption) (genai.Provider, error) {
			opts = append(opts, genai.ProviderOptionModalities{genai.ModalityText})
			return getClientInner(t, opts, func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.Record(t, h)
			})
		}
		internaltest.TestClientProviderErrors(t, f, data)
	})

	t.Run("ConnectRealtime", func(t *testing.T) {
		t.Parallel()

		const sessionJSON = `{"request_id":"r","model":"m","audio_format":{"encoding":"pcm_s16le","sample_rate":16000}}`
		peer := func(t *testing.T, script func(context.Context, *websocket.Conn)) string {
			return "ws" + strings.TrimPrefix(realtimetest.Peer(t, nil, script), "http")
		}
		c, err := mistral.New(t.Context(), genai.ProviderOptionAPIKey("k"), genai.ProviderOptionModel("voxtral-mini-transcribe-realtime-3"))
		if err != nil {
			t.Fatal(err)
		}
		t.Run("options", func(t *testing.T) {
			t.Parallel()

			for _, opts := range [][]genai.RealtimeOption{
				{},
				{genai.RealtimeOptionTranscription{}, &genai.RealtimeOptionAudio{Voice: "v", OutputTranscription: true}},
				{genai.RealtimeOptionTranscription{}, genai.RealtimeTurnServer},
				{genai.RealtimeOptionTranscription{}, genai.RealtimeOptionInstructions("x")},
				{genai.RealtimeOptionTranscription{}, &genai.RealtimeOptionAudio{InputLanguage: "fil"}},
			} {
				if _, err := c.ConnectRealtime(t.Context(), opts...); !errors.As(err, new(*base.ErrNotSupported)) {
					t.Errorf("%+v: %v", opts, err)
				}
			}
			_, err := c.ConnectRealtime(t.Context(), genai.RealtimeOptionTranscription{}, &genai.RealtimeOptionAudio{OutputLanguage: "fr-CA"})
			if e, ok := errors.AsType[*base.ErrNotSupported](err); !ok || !slices.Equal(e.Options, []string{"RealtimeOptionAudio.OutputLanguage"}) {
				t.Errorf("output language: got %v, want ErrNotSupported for RealtimeOptionAudio.OutputLanguage", err)
			}
			for _, opts := range [][]genai.RealtimeOption{
				{nil},
				{genai.RealtimeOptionTranscription{}, genai.RealtimeOptionTranscription{}},
				{genai.RealtimeOptionTranscription{}, &mistral.RealtimeOption{Endpoint: "http://x"}},
			} {
				if _, err := c.ConnectRealtime(t.Context(), opts...); err == nil {
					t.Errorf("%+v accepted", opts)
				}
			}
		})
		t.Run("rejected update", func(t *testing.T) {
			t.Parallel()

			endpoint := peer(t, func(ctx context.Context, ws *websocket.Conn) {
				realtimetest.Write(t, ctx, ws, `{"type":"session.created","session":`+sessionJSON+`}`)
				realtimetest.Read(t, ctx, ws)
				realtimetest.Write(t, ctx, ws, `{"type":"error","error":{"message":"bad language","code":4000}}`)
			})
			_, err := c.ConnectRealtime(t.Context(), genai.RealtimeOptionTranscription{}, &genai.RealtimeOptionAudio{InputLanguage: "fr"}, &mistral.RealtimeOption{Endpoint: endpoint})
			if e, ok := errors.AsType[*genai.RealtimeError](err); !ok || e.Code != "4000" || e.Message != "bad language" {
				t.Fatal(err)
			}
		})
		t.Run("SendRaw", func(t *testing.T) {
			t.Parallel()

			// A mid-session update, which the session never sends, as one JSON
			// text frame.
			raw := []byte(`{"type":"session.update","session":{"target_streaming_delay_ms":480}}`)
			type frame struct {
				typ  websocket.MessageType
				data []byte
			}
			got := make(chan frame, 1)
			endpoint := peer(t, func(ctx context.Context, ws *websocket.Conn) {
				realtimetest.Write(t, ctx, ws, `{"type":"session.created","session":`+sessionJSON+`}`)
				realtimetest.Read(t, ctx, ws)
				realtimetest.Write(t, ctx, ws, `{"type":"session.updated","session":`+sessionJSON+`}`)
				typ, b, err := ws.Read(ctx)
				if err != nil {
					t.Error(err)
				}
				got <- frame{typ, b}
			})
			s, err := c.ConnectRealtime(t.Context(), genai.RealtimeOptionTranscription{}, &mistral.RealtimeOption{Endpoint: endpoint})
			if err != nil {
				t.Fatal(err)
			}
			realtimetest.Close(t, s)
			rs, ok := s.(*mistral.RealtimeSession)
			if !ok {
				t.Fatalf("session type %T", s)
			}
			if err := rs.SendRaw(t.Context(), raw); err != nil {
				t.Fatal(err)
			}
			if f := <-got; f.typ != websocket.MessageText || !bytes.Equal(f.data, raw) {
				t.Fatalf("peer received %v %q, want text %q", f.typ, f.data, raw)
			}
		})
		t.Run("session", func(t *testing.T) {
			t.Parallel()

			endpoint := peer(t, func(ctx context.Context, ws *websocket.Conn) {
				realtimetest.Write(t, ctx, ws, `{"type":"session.created","session":`+sessionJSON+`}`)
				realtimetest.Read(t, ctx, ws)
				realtimetest.Write(t, ctx, ws, `{"type":"session.updated","session":`+sessionJSON+`}`)
				realtimetest.Write(t, ctx, ws, `{"type":"error","error":{"message":{"detail":"x"},"code":5000}}`)
				_, _, _ = ws.Read(ctx)
			})
			s, err := c.ConnectRealtime(t.Context(), genai.RealtimeOptionTranscription{}, &mistral.RealtimeOption{Endpoint: endpoint})
			if err != nil {
				t.Fatal(err)
			}
			realtimetest.Close(t, s)
			for _, in := range []genai.RealtimeInput{genai.RealtimeInputContent{Audio: []byte{0, 0}, Generate: true}, genai.RealtimeCancel{}} {
				if err := s.Send(t.Context(), in); !errors.As(err, new(*base.ErrNotSupported)) {
					t.Errorf("%+v: %v", in, err)
				}
			}
			if err := s.Send(t.Context(), genai.RealtimeInputContent{Commit: true}); err != nil {
				t.Fatal(err)
			}
			if err := s.Send(t.Context(), genai.RealtimeInputContent{Audio: []byte{0, 0}}); err == nil {
				t.Error("audio after commit accepted")
			}
			e := realtimetest.Receive(t, s, genai.RealtimeEventError)
			if e.Error.Code != "5000" || e.Error.Message != `{"detail":"x"}` {
				t.Errorf("%+v", e.Error)
			}
		})
	})
}

func TestEffortLevel(t *testing.T) {
	t.Parallel()

	tests := []struct {
		level       genai.EffortLevel
		model, want string
	}{
		{genai.EffortMinimal, "custom", "minimal"},
		{genai.EffortHigh, "custom", "high"},
		{genai.EffortXHigh, "custom", "xhigh"},
		{genai.EffortLow, "mistral-small-latest", "high"},
		{genai.EffortOff, "mistral-large-4", "low"},
		{genai.EffortMedium, "mistral-large-4", "medium"},
		{genai.EffortMax, "mistral-large-4", "high"},
		{genai.EffortOff, "zai-glm-5-3", "low"},
		{genai.EffortMedium, "zai-glm-5-3", "high"},
		{genai.EffortMax, "zai-glm-5-3", "max"},
	}
	for _, tc := range tests {
		t.Run(tc.model+"/"+string(tc.level), func(t *testing.T) {
			t.Parallel()

			var req mistral.ChatRequest
			if err := req.Init(genai.Messages{genai.NewTextMessage("test")}, tc.model, tc.level); err != nil {
				t.Fatal(err)
			}
			if got := string(req.ReasoningEffort); got != tc.want {
				t.Fatalf("reasoning_effort=%q, want %q", got, tc.want)
			}
		})
	}
}
