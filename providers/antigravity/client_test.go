// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the Antigravity CLI provider client.

package antigravity

import (
	"bytes"
	"context"
	"encoding/json/v2"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/acp"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/internal/msgutil"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
	"github.com/maruel/genai/smoke/smoketest"
)

// testModel is the cheapest Gemini 4 model, used for the recorded unit tests.
const testModel = "gemini-4-hydrogen"

func newTestClient(t *testing.T, name string, opts ...genai.ProviderOption) *Client {
	rec := internaltest.NewSubprocessRecorder(t, name, "agy", nil)
	opts = append(opts, genai.ProviderOptionStarterWrapper(rec.Wrap))
	c, err := New(t.Context(), opts...)
	if c != nil {
		internaltest.CleanupCloser(t, c)
	}
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return c
}

// newCaptureClient returns a client whose subprocess prints output and records
// its arguments and stdin into args and the returned buffer.
func newCaptureClient(t *testing.T, output string, args *[]string, opts ...genai.ProviderOption) (*Client, *bytes.Buffer) {
	var written bytes.Buffer
	opts = append(opts, genai.ProviderOptionModel(testModel), genai.ProviderOptionStarterWrapper(func(genai.Starter) genai.Starter {
		return func(_ context.Context, a []string) (io.WriteCloser, io.ReadCloser, func() error, error) {
			if args != nil {
				*args = slices.Clone(a)
			}
			return nopWriteCloser{&written}, io.NopCloser(strings.NewReader(output)), func() error { return nil }, nil
		}
	}))
	c, err := New(t.Context(), opts...)
	if c != nil {
		internaltest.CleanupCloser(t, c)
	}
	if err != nil {
		t.Fatal(err)
	}
	return c, &written
}

type nopWriteCloser struct{ io.Writer }

func (nopWriteCloser) Close() error { return nil }

func replyText(res *genai.Result) string {
	var sb strings.Builder
	for i := range res.Replies {
		sb.WriteString(res.Replies[i].Text)
	}
	return sb.String()
}

func TestClient(t *testing.T) {
	t.Parallel()

	testRecorder := internaltest.NewRecords()
	t.Cleanup(func() {
		if err := testRecorder.Close(); err != nil {
			t.Error(err)
		}
	})

	t.Run("Capabilities", func(t *testing.T) {
		t.Parallel()

		internaltest.TestCapabilities(t, newTestClient(t, "TestClient_Capabilities"))
	})

	t.Run("Scoreboard", func(t *testing.T) {
		t.Parallel()

		all, err := newTestClient(t, "ListModels").listModels(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		scenarios := Scoreboard().Models()
		model := func(id string) scoreboard.Model {
			for i := range scenarios {
				if scenarios[i].Model == id {
					return scoreboard.Model{Model: id, Reason: scenarios[i].Reason}
				}
			}
			return scoreboard.Model{Model: id}
		}
		models := make([]scoreboard.Model, len(all))
		for i := range all {
			models[i] = model(all[i].ID)
		}
		if err := os.MkdirAll(filepath.Join("testdata", "TestClient", "Scoreboard"), 0o750); err != nil {
			t.Fatal(err)
		}
		getClient := func(t testing.TB, model scoreboard.Model, name string) genai.Provider {
			var opts []genai.ProviderOption
			if model.Model != "" {
				opts = append(opts, genai.ProviderOptionModel(model.Model))
			}
			if name != "" {
				r := internaltest.NewSubprocessRecorder(t, name, "agy", nil)
				opts = append(opts, genai.ProviderOptionStarterWrapper(r.Wrap))
			}
			c, err := New(t.Context(), opts...)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			if err != nil {
				t.Fatal(err)
			}
			return c
		}
		// agy's tools can read this repository's answer files, so skip URL media
		// probes other than document URLs.
		smoketest.Run(t, smoke.Subprocess(getClient), models, &smoketest.RunOptions{SkipURLMedia: true})
	})

	t.Run("model_markers", func(t *testing.T) {
		t.Parallel()

		for m, want := range map[genai.ProviderOptionModel]string{
			genai.ModelCheap: "gemini-4-hydrogen",
			genai.ModelGood:  "gemini-4-carbon",
			genai.ModelSOTA:  "gemini-4-neon",
		} {
			if got := newTestClient(t, "ListModels", m).ModelID(); got != want {
				t.Errorf("%s: ModelID() = %q, want %q", m, got, want)
			}
		}
		all, err := newTestClient(t, "ListModels").listModels(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		others := slices.DeleteFunc(all, func(m Model) bool { return strings.HasPrefix(m.ID, "gemini-") })
		if _, err := selectModel(others, genai.ModelSOTA); err == nil {
			t.Error("selectModel() without gemini models: expected error")
		}
	})

	t.Run("ListModels", func(t *testing.T) {
		t.Parallel()

		models, err := newTestClient(t, "ListModels").ListModels(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if !slices.ContainsFunc(models, func(m genai.Model) bool { return m.GetID() == testModel }) {
			t.Errorf("ListModels() lacks %q", testModel)
		}
	})

	t.Run("GenSync", func(t *testing.T) {
		t.Parallel()

		t.Run("hello", func(t *testing.T) {
			t.Parallel()

			c := newTestClient(t, "GenSync_hello", genai.ProviderOptionModel(testModel))
			res, err := c.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("Say hello. Reply with one word.")}, genai.EffortLow)
			if err != nil {
				t.Fatal(err)
			}
			if got := replyText(&res); !strings.Contains(strings.ToLower(got), "hello") {
				t.Errorf("text = %q, want hello", got)
			}
			if res.Usage.InputTokens == 0 || res.Usage.OutputTokens == 0 {
				t.Errorf("Usage = %+v, want input and output tokens", res.Usage)
			}
			if res.Usage.FinishReason != genai.FinishedStop {
				t.Errorf("FinishReason = %q, want %q", res.Usage.FinishReason, genai.FinishedStop)
			}
			if msgutil.ExtractOpaqueID(genai.Messages{res.Message}, acp.SessionIDKey) == "" {
				t.Error("missing session ID")
			}
		})
		t.Run("session", func(t *testing.T) {
			t.Parallel()

			c1 := newTestClient(t, "GenSync_session_turn1", genai.ProviderOptionModel(testModel))
			first := genai.NewTextMessage("Remember the number 42. Reply with OK.")
			res, err := c1.GenSync(t.Context(), genai.Messages{first}, genai.EffortLow)
			if err != nil {
				t.Fatal(err)
			}
			msgs := genai.Messages{first, res.Message, genai.NewTextMessage("Which number did I ask you to remember? Reply with only the number.")}
			c2 := newTestClient(t, "GenSync_session_turn2", genai.ProviderOptionModel(testModel))
			res, err = c2.GenSync(t.Context(), msgs, genai.EffortLow)
			if err != nil {
				t.Fatal(err)
			}
			if got := replyText(&res); !strings.Contains(got, "42") {
				t.Errorf("text = %q, want 42", got)
			}
		})
		t.Run("SystemPrompt", func(t *testing.T) {
			t.Parallel()

			c := newTestClient(t, "GenSync_SystemPrompt", genai.ProviderOptionModel(testModel))
			res, err := c.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("Say hello.")},
				genai.EffortLow,
				&genai.GenOptionText{SystemPrompt: "Whatever the user says, reply only with the word PINEAPPLE."})
			if err != nil {
				t.Fatal(err)
			}
			if got := strings.TrimSpace(replyText(&res)); got != "PINEAPPLE" {
				t.Errorf("text = %q, want PINEAPPLE", got)
			}
		})
		t.Run("Bare", func(t *testing.T) {
			t.Parallel()

			c := newTestClient(t, "GenSync_Bare", genai.ProviderOptionModel(testModel), genai.ProviderOptionBare{})
			res, err := c.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("Say hello. Reply with one word.")}, genai.EffortLow)
			if err != nil {
				t.Fatal(err)
			}
			if got := replyText(&res); !strings.Contains(strings.ToLower(got), "hello") {
				t.Errorf("text = %q, want hello", got)
			}
			if res.Usage.InputTokens > 1000 {
				t.Errorf("InputTokens = %d, want under 1000 without agy's default prompt", res.Usage.InputTokens)
			}
		})
	})

	t.Run("GenStream", func(t *testing.T) {
		t.Parallel()

		c := newTestClient(t, "GenStream_hello", genai.ProviderOptionModel(testModel))
		seq, finish := c.GenStream(t.Context(), genai.Messages{genai.NewTextMessage("Say hello. Reply with one word.")}, genai.EffortLow)
		var sb strings.Builder
		for r := range seq {
			sb.WriteString(r.Text)
		}
		res, err := finish()
		if err != nil {
			t.Fatal(err)
		}
		if got := replyText(&res); got != sb.String() || !strings.Contains(strings.ToLower(got), "hello") {
			t.Errorf("result text = %q, streamed = %q, want equal and containing hello", got, sb.String())
		}
	})
}

func TestNew(t *testing.T) {
	t.Parallel()

	t.Run("error", func(t *testing.T) {
		t.Parallel()

		for _, opt := range []genai.ProviderOption{
			genai.ProviderOptionRemote("http://localhost"),
		} {
			if cl, err := New(t.Context(), opt); err == nil {
				internaltest.CleanupCloser(t, cl)
				t.Errorf("%v: expected error", opt)
			}
		}
	})
}

func TestProviderOption(t *testing.T) {
	t.Parallel()

	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for _, p := range []ProviderOption{
				{Mode: "auto"},
				{ExtraArgs: []string{"--login"}},
				{ExtraArgs: []string{"--stdio"}},
				{ExtraArgs: []string{"--worker"}},
			} {
				if err := p.Validate(); err == nil {
					t.Errorf("%+v: expected error", p)
				}
			}
		})
	})
}

func TestGenSync(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		t.Run("args_and_handshake", func(t *testing.T) {
			t.Parallel()

			cfgOpts := `[{"id":"model","name":"Model","category":"model","type":"select","currentValue":"gemini-4-hydrogen","options":[{"value":"gemini-4-hydrogen","name":"Hydrogen"}]},{"id":"thought_level","name":"Thinking Level","category":"thought_level","type":"select","currentValue":"high","options":[{"value":"low","name":"Low"},{"value":"high","name":"High"}]},{"id":"mode","name":"Mode","category":"mode","type":"select","currentValue":"default","options":[{"value":"default","name":"Default"},{"value":"plan","name":"Plan"}]}]`
			out := strings.Join([]string{
				`{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}`,
				`{"jsonrpc":"2.0","id":2,"result":{}}`,
				`{"jsonrpc":"2.0","id":3,"result":{"sessionId":"prev","configOptions":` + cfgOpts + `}}`,
				`{"jsonrpc":"2.0","id":4,"result":{"configOptions":` + cfgOpts + `}}`,
				`{"jsonrpc":"2.0","id":5,"result":{"configOptions":` + cfgOpts + `}}`,
				`{"jsonrpc":"2.0","id":6,"result":{"configOptions":` + cfgOpts + `}}`,
				`{"jsonrpc":"2.0","id":7,"result":{"stopReason":"end_turn"}}`,
			}, "\n")
			resumed := genai.Messages{
				genai.NewTextMessage("first"),
				{Replies: []genai.Reply{{Opaque: map[string]any{conversationIDKey: "prev"}}}},
				genai.NewTextMessage("second"),
			}
			var args []string
			c, written := newCaptureClient(t, out, &args, &ProviderOption{
				Mode: ModePlan, DangerouslySkipPermissions: true, Sandbox: true,
				ExtraArgs: []string{"--add-dir", "/tmp/x"},
			})
			if _, err := c.GenSync(t.Context(), resumed, genai.EffortHigh, &genai.GenOptionText{SystemPrompt: "sys"}); err != nil {
				t.Fatal(err)
			}
			joined := " " + strings.Join(args, " ") + " "
			for _, w := range []string{"acp", "--agent " + agentName, "--dangerously-skip-permissions", "--sandbox", "--add-dir /tmp/x"} {
				if !strings.Contains(joined, " "+w+" ") {
					t.Errorf("args = %q, want %q", args, w)
				}
			}
			for _, want := range []string{`"method":"authenticate"`, `"method":"session/resume"`, `"sessionId":"prev"`, `"configId":"mode","value":"plan"`} {
				if !strings.Contains(written.String(), want) {
					t.Errorf("stdin missing %s:\n%s", want, written.String())
				}
			}
		})
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name string
			out  string
			want string
		}{
			{"auth_failed", `{"jsonrpc":"2.0","id":1,"result":{}}` + "\n" + `{"jsonrpc":"2.0","id":2,"error":{"code":-32603,"message":"Run agy acp --login"}}`, "Run agy acp --login"},
			{"no_result", "", "exited during handshake"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				c, _ := newCaptureClient(t, tc.out, nil)
				_, err := c.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("hi")})
				if err == nil || !strings.Contains(err.Error(), tc.want) {
					t.Errorf("err = %v, want %q", err, tc.want)
				}
			})
		}
	})
}

func TestStreamInputUserMessage(t *testing.T) {
	t.Parallel()

	t.Run("string content", func(t *testing.T) {
		t.Parallel()

		var m StreamInputUserMessage
		if err := json.Unmarshal([]byte(`{"content":"hello"}`), &m); err != nil {
			t.Fatal(err)
		}
		if len(m.Content) != 1 || m.Content[0].Type != "text" || m.Content[0].Text != "hello" {
			t.Fatalf("unexpected content: %+v", m.Content)
		}
	})
	t.Run("array content", func(t *testing.T) {
		t.Parallel()

		var m StreamInputUserMessage
		if err := json.Unmarshal([]byte(`{"content":[{"type":"text","text":"hi"}]}`), &m); err != nil {
			t.Fatal(err)
		}
		if len(m.Content) != 1 || m.Content[0].Type != "text" || m.Content[0].Text != "hi" {
			t.Fatalf("unexpected content: %+v", m.Content)
		}
	})
	t.Run("null content", func(t *testing.T) {
		t.Parallel()

		var m StreamInputUserMessage
		if err := json.Unmarshal([]byte(`{"content":null}`), &m); err != nil {
			t.Fatal(err)
		}
		if m.Content != nil {
			t.Fatalf("unexpected content: %+v", m.Content)
		}
	})
}

func TestParseOpts(t *testing.T) {
	t.Parallel()

	t.Run("thinking", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			level genai.EffortLevel
			want  Effort
		}{
			{genai.EffortOff, EffortLow},
			{genai.EffortMedium, EffortMedium},
			{genai.EffortXHigh, EffortXHigh},
		} {
			t.Run(string(tc.level), func(t *testing.T) {
				t.Parallel()

				got, err := parseOpts([]genai.GenOption{tc.level})
				if err != nil {
					t.Fatal(err)
				}
				if got.effort != tc.want {
					t.Errorf("native effort = %q, want %q", got.effort, tc.want)
				}
			})
		}
	})
}
