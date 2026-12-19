// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the MOSS provider client against recorded realtime sessions.

package moss_test

import (
	"net/http"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/internal/realtimetest"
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
			opts := []genai.ProviderOption{}
			if model.Model != "" {
				opts = append(opts, genai.ProviderOptionModel(model.Model))
			}
			if fn != nil {
				opts = append(opts, genai.ProviderOptionTransportWrapper(fn))
			}
			return realtimeRecorder(t, opts...)
		}
		smoketest.Run(t, smoke.HTTPSession(testRecorder.Records, getClientRT), moss.Scoreboard().Models(), &smoketest.RunOptions{
			Qualify: []scoreboard.Model{{Model: "moss-live-1.1"}},
		})
	})

	t.Run("BackgroundTool", func(t *testing.T) {
		t.Parallel()
		empty := genai.JSONSchema(`{"type":"object","properties":{}}`)
		cases := []struct {
			name         string
			instructions string
			tool         genai.RealtimeTool
			prompt       string
			result       string
			want         string
		}{
			{
				name:         "Query",
				instructions: "Reply in English. When the user asks for the access code, call lookup_code and tell them it is on its way. Read the code once the result arrives.",
				tool:         genai.RealtimeTool{Name: "lookup_code", Description: "Look up the current access code", InputSchemaOverride: empty, ReadOnly: true, Async: true},
				prompt:       "What is the access code? Call lookup_code, then tell me the code.",
				result:       `{"code":"violet seven"}`,
				want:         "violet",
			},
			{
				name:         "Effect",
				instructions: "Reply in English. When the user asks to open the garage, call open_garage and tell them it is opening. Confirm once the result arrives.",
				tool:         genai.RealtimeTool{Name: "open_garage", Description: "Open the garage door", InputSchemaOverride: empty, Async: true},
				prompt:       "Open the garage. Call open_garage, then tell me when it is open.",
				result:       `{"door":"open"}`,
				want:         "open",
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				s, err := realtimeRecorder(t, genai.ProviderOptionModel("moss-live-1.1")).ConnectRealtime(smoke.WithRealtimeSessionName(t.Context(), "background_tool"),
					genai.RealtimeOptionInstructions(tc.instructions), &genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{tc.tool}})
				if err != nil {
					t.Fatal(err)
				}
				realtimetest.Close(t, s)
				got := internaltest.BackgroundToolTurn(t, s, tc.prompt, tc.tool.Name, tc.result)
				if !strings.Contains(strings.ToLower(got), tc.want) {
					t.Fatalf("reply %q does not contain the result", got)
				}
			})
		}
	})

	t.Run("ConnectRealtime", testConnectRealtime)
}

// realtimeRecorder returns a client that records or replays its realtime
// sessions under testdata/<test name>.
func realtimeRecorder(t testing.TB, opts ...genai.ProviderOption) *internaltest.RealtimeRecorder {
	key := internaltest.GetEnv("MOSS_API_KEY")
	if key == "" {
		key = "<insert_api_key_here>"
	}
	c, err := moss.New(t.Context(), append([]genai.ProviderOption{genai.ProviderOptionAPIKey(key)}, opts...)...)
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
