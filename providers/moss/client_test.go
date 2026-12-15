// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the MOSS provider client against recorded realtime sessions.

package moss_test

import (
	"net/http"
	"path/filepath"
	"slices"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/providers/moss"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
	"github.com/maruel/genai/smoke/smoketest"
)

func TestClient(t *testing.T) {
	t.Parallel()

	t.Run("Scoreboard", func(t *testing.T) {
		t.Parallel()

		testRecorder := internaltest.NewRecords()
		t.Cleanup(func() {
			if err := testRecorder.Close(); err != nil {
				t.Error(err)
			}
		})
		getClientRT := func(t testing.TB, model scoreboard.Model, fn func(http.RoundTripper) http.RoundTripper) genai.Provider {
			key := internaltest.GetEnv("MOSS_API_KEY")
			if key == "" {
				key = "<insert_api_key_here>"
			}
			opts := []genai.ProviderOption{genai.ProviderOptionAPIKey(key)}
			if model.Model != "" {
				opts = append(opts, genai.ProviderOptionModel(model.Model))
			}
			if fn != nil {
				opts = append(opts, genai.ProviderOptionTransportWrapper(fn))
			}
			c, err := moss.New(t.Context(), opts...)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			if err != nil {
				t.Fatal(err)
			}
			return &internaltest.RealtimeRecorder{
				Provider: c,
				T:        t,
				Target:   "wss://api.mosi.cn/v1/realtime",
				Dir:      filepath.Join("testdata", filepath.FromSlash(t.Name())),
				Updating: internaltest.UpdatingRecordings(),
				Mutation: func(opts []genai.RealtimeOption, endpoint string) []genai.RealtimeOption {
					out := slices.Clone(opts)
					for i, opt := range out {
						if o, ok := opt.(*moss.RealtimeOption); ok {
							clone := *o
							clone.Endpoint = endpoint
							out[i] = &clone
							return out
						}
					}
					return append(out, &moss.RealtimeOption{Endpoint: endpoint})
				},
			}
		}
		smoketest.Run(t, smoke.HTTPSession(testRecorder.Records, getClientRT), moss.Scoreboard().Models(), &smoketest.RunOptions{
			Qualify: []scoreboard.Model{{Model: "moss-live-1.1"}},
		})
	})

	t.Run("ConnectRealtime", testConnectRealtime)
}
