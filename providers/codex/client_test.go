// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the Codex provider client.

package codex

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json/v2"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/internal/myrecorder"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
	"github.com/maruel/genai/smoke/smoketest"
)

func TestSanitizeCodexFixtureLine(t *testing.T) {
	t.Parallel()

	input := []byte(`{"method":"remoteControl/status/changed","params":{"serverName":"host","installationId":"uuid","runtimeWorkspaceRoots":["/tmp/work","/home/maruel/.cache/go-build"]}}`)
	got, err := sanitizeCodexFixtureLine(input)
	if err != nil {
		t.Fatal(err)
	}
	for _, secret := range [][]byte{[]byte("serverName"), []byte("installationId"), []byte("/home/maruel")} {
		if bytes.Contains(got, secret) {
			t.Errorf("sanitized fixture contains %q: %s", secret, got)
		}
	}
	if !bytes.Contains(got, []byte(`"$HOME/.cache/go-build"`)) {
		t.Errorf("sanitized fixture = %s, want normalized home", got)
	}
}

func TestRecordedFixturesSanitized(t *testing.T) {
	t.Parallel()

	var fixtures []string
	err := filepath.WalkDir("testdata", func(path string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !entry.IsDir() && filepath.Ext(path) == ".ndjson" {
			fixtures = append(fixtures, path)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, fixture := range fixtures {
		data, err := os.ReadFile(fixture) //nolint:gosec // Test-owned path.
		if err != nil {
			t.Fatal(err)
		}
		for _, secret := range [][]byte{[]byte(`"serverName"`), []byte(`"installationId"`), []byte("/home/"), []byte("/Users/")} {
			if bytes.Contains(data, secret) {
				t.Errorf("%s contains host identifier %q", fixture, secret)
			}
		}
	}
}

func TestGenStreamErrors(t *testing.T) {
	t.Parallel()

	prefix := []string{
		`{"id":1,"result":{"userAgent":"genai-codex/0.154.0"}}`,
		`{"id":2,"result":{"data":[],"nextCursor":null}}`,
		`{"id":3,"result":{"thread":{"id":"thread"}}}`,
	}
	for _, tc := range []struct {
		name string
		line string
		want string
	}{
		{
			name: "error notification",
			line: `{"method":"error","params":{"error":{"message":"internal server error","codexErrorInfo":null,"additionalDetails":null,"misalignment":null},"willRetry":false,"threadId":"thread","turnId":"turn"}}`,
			want: "codex error: internal server error",
		},
		{
			name: "server request",
			line: `{"id":7,"method":"item/tool/requestUserInput","params":{"threadId":"thread","turnId":"turn","itemId":"item","questions":[]}}`,
			want: `unsupported server request "item/tool/requestUserInput" (id 7)`,
		},
		{
			name: "malformed JSON",
			line: `{"method":"turn/completed"`,
			want: "decode app-server message",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			lines := append(slices.Clone(prefix), tc.line)
			c := newOutputClient(t, lines...)
			seq, finish := c.GenStream(t.Context(), genai.Messages{genai.NewTextMessage("hello")})
			for range seq {
			}
			_, err := finish()
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want %q", err, tc.want)
			}
		})
	}
}

//nolint:paralleltest,tparallel // It calls t.Parallel except in a live RECORD run, which needs t.Setenv.
func TestClient(t *testing.T) {
	// Replays never launch codex. A live RECORD run gives codex an isolated
	// home through t.Setenv, which forbids t.Parallel.
	if internaltest.RecordMode(t) == myrecorder.ModeReplay {
		t.Parallel()
	} else {
		home, codexHome := setupCodexSmokeHome(t)
		if filepath.Dir(codexHome) != home {
			t.Fatalf("CODEX_HOME %q is not under HOME %q", codexHome, home)
		}
		for _, name := range []string{"AGENTS.md", "AGENTS.override.md"} {
			if _, err := os.Stat(filepath.Join(codexHome, name)); !os.IsNotExist(err) {
				t.Fatalf("%s copied unexpectedly: %v", name, err)
			}
		}
	}
	testRecorder := internaltest.NewRecords()
	t.Cleanup(func() {
		if err := testRecorder.Close(); err != nil {
			t.Error(err)
		}
	})

	t.Run("Capabilities", func(t *testing.T) {
		t.Parallel()

		c := newTestClient(t, "TestClient_Capabilities")
		internaltest.TestCapabilities(t, c)
	})

	t.Run("Scoreboard", func(t *testing.T) {
		t.Parallel()

		c := newTestClient(t, "ListModels")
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
		if err := os.MkdirAll(filepath.Join("testdata", "TestClient", "Scoreboard"), 0o750); err != nil {
			t.Fatal(err)
		}
		getClient := func(t testing.TB, model scoreboard.Model, name string) genai.Provider {
			var opts []genai.ProviderOption
			if model.Model != "" {
				opts = append(opts, genai.ProviderOptionModel(model.Model))
			}
			if name != "" {
				r := internaltest.NewSubprocessRecorder(t, name, "codex", sanitizeCodexFixtureLine)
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
		smoketest.Run(t, smoke.Subprocess(getClient), models, nil)
	})

	t.Run("gen_sync", func(t *testing.T) {
		t.Parallel()

		t.Run("hello", func(t *testing.T) {
			t.Parallel()

			c := newTestClient(t, "GenSync_hello", genai.ProviderOptionModel("gpt-6.1-terra"))
			msgs := genai.Messages{genai.NewTextMessage("say hello")}
			res, err := c.GenSync(t.Context(), msgs)
			if err != nil {
				t.Fatalf("GenSync: %v", err)
			}
			if len(res.Replies) == 0 {
				t.Fatal("expected at least one reply")
			}
			got := res.Replies[0].Text
			if got == "" {
				t.Error("expected non-empty reply text")
			}
			if res.Usage.InputTokens == 0 {
				t.Error("InputTokens: got 0, want > 0")
			}
			if res.Usage.OutputTokens == 0 {
				t.Error("OutputTokens: got 0, want > 0")
			}
			if res.Usage.FinishReason != genai.FinishedStop {
				t.Errorf("FinishReason: got %q, want %q", res.Usage.FinishReason, genai.FinishedStop)
			}
			if res.Usage.ContextTokens != 15098 || res.Usage.ContextWindow != 475000 {
				t.Errorf("context usage: got %d/%d, want 15098/475000", res.Usage.ContextTokens, res.Usage.ContextWindow)
			}
		})
		t.Run("Bare", func(t *testing.T) {
			t.Parallel()

			c := newTestClient(t, "GenSync_Bare", genai.ProviderOptionModel("gpt-6-luna"), genai.ProviderOptionBare{})
			msgs := genai.Messages{genai.NewTextMessage("say hello")}
			res, err := c.GenSync(t.Context(), msgs, &genai.GenOptionText{SystemPrompt: "You are a helpful assistant."})
			if err != nil {
				t.Fatalf("GenSync: %v", err)
			}
			// The default harness costs about 18000 input tokens.
			if res.Usage.InputTokens == 0 || res.Usage.InputTokens > 5000 {
				t.Errorf("InputTokens = %d, want 1..5000", res.Usage.InputTokens)
			}
			if !strings.Contains(strings.ToLower(res.String()), "hello") {
				t.Errorf("reply = %q, want hello", res.String())
			}
		})
		t.Run("thread_id_always_in_opaque", func(t *testing.T) {
			t.Parallel()

			c := newTestClient(t, "GenSync_hello")
			msgs := genai.Messages{genai.NewTextMessage("hello")}
			res, err := c.GenSync(t.Context(), msgs)
			if err != nil {
				t.Fatalf("GenSync: %v", err)
			}
			var found string
			for _, r := range res.Replies {
				if id, ok := r.Opaque[threadIDKey].(string); ok {
					found = id
				}
			}
			if found == "" {
				t.Fatal("thread_id not found in Reply.Opaque")
			}
		})
		t.Run("thread_resumed_from_opaque", func(t *testing.T) {
			t.Parallel()

			// Turn 1: establish a session with a unique fact.
			c1 := newTestClient(t, "GenSync_session_turn1", genai.ProviderOptionModel("gpt-6.1-terra"))
			msgs1 := genai.Messages{genai.NewTextMessage("Remember this test marker: blue-fox-42. Just confirm you noted it.")}
			res1, err := c1.GenSync(t.Context(), msgs1)
			if err != nil {
				t.Fatalf("turn 1: %v", err)
			}
			var threadID string
			for _, r := range res1.Replies {
				if id, ok := r.Opaque[threadIDKey].(string); ok {
					threadID = id
				}
			}
			if threadID == "" {
				t.Fatal("turn 1 did not return a thread_id")
			}

			// Turn 2: resume the session and ask it to recall the fact.
			c2 := newTestClient(t, "GenSync_session_turn2", genai.ProviderOptionModel("gpt-6.1-terra"))
			msgs2 := genai.Messages{
				msgs1[0],
				{Replies: res1.Replies},
				genai.NewTextMessage("What was the test marker I told you?"),
			}
			res2, err := c2.GenSync(t.Context(), msgs2)
			if err != nil {
				t.Fatalf("turn 2: %v", err)
			}
			if len(res2.Replies) == 0 {
				t.Fatal("turn 2: expected at least one reply")
			}
			got := strings.ToLower(res2.Replies[0].Text)
			if !strings.Contains(got, "blue-fox-42") {
				t.Errorf("turn 2: expected reply to contain 'blue-fox-42', got %q", res2.Replies[0].Text)
			}
		})
	})

	t.Run("gen_stream", func(t *testing.T) {
		t.Parallel()

		t.Run("hello", func(t *testing.T) {
			t.Parallel()

			c := newTestClient(t, "GenStream_hello", genai.ProviderOptionModel("gpt-6.1-terra"))
			msgs := genai.Messages{genai.NewTextMessage("say hello")}
			seq, finish := c.GenStream(t.Context(), msgs)

			var sb strings.Builder
			for r := range seq {
				sb.WriteString(r.Text)
			}
			res, err := finish()
			if err != nil {
				t.Fatalf("finish: %v", err)
			}

			got := sb.String()
			if !strings.Contains(strings.ToLower(got), "hello") {
				t.Errorf("streamed text: got %q, want something containing hello", got)
			}
			if res.Usage.InputTokens == 0 {
				t.Error("InputTokens: got 0, want > 0")
			}
			if res.Usage.OutputTokens == 0 {
				t.Error("OutputTokens: got 0, want > 0")
			}
			if len(res.Replies) == 0 || !strings.Contains(strings.ToLower(res.Replies[0].Text), "hello") {
				t.Errorf("Result text: got %v", res.Replies)
			}
			if res.Usage.ContextTokens != 15098 || res.Usage.ContextWindow != 475000 {
				t.Errorf("context usage: got %d/%d, want 15098/475000", res.Usage.ContextTokens, res.Usage.ContextWindow)
			}
		})
		t.Run("thinking_delta", func(t *testing.T) {
			t.Parallel()

			c := newTestClient(t, "GenStream_thinking", genai.ProviderOptionModel("gpt-6.1-terra"))
			msgs := genai.Messages{genai.NewTextMessage("Without using tools or running code, think carefully: is 104729 prime? Explain briefly, then say hello.")}
			seq, finish := c.GenStream(t.Context(), msgs)

			var text strings.Builder
			for r := range seq {
				text.WriteString(r.Text)
			}
			res, err := finish()
			if err != nil {
				t.Fatalf("finish: %v", err)
			}
			if !strings.Contains(strings.ToLower(text.String()), "hello") {
				t.Errorf("streamed text: got %q, want something containing hello", text.String())
			}
			var hasText bool
			for _, r := range res.Replies {
				if strings.Contains(strings.ToLower(r.Text), "hello") {
					hasText = true
				}
			}
			if !hasText {
				t.Errorf("result missing text reply")
			}
			if res.Usage.ReasoningTokens == 0 {
				t.Error("ReasoningTokens: got 0, want > 0")
			}
		})
	})

	t.Run("ModelCheap", func(t *testing.T) {
		t.Parallel()

		if got := newTestClient(t, "ListModels", genai.ModelCheap).ModelID(); got != "gpt-6-luna" {
			t.Errorf("ModelID() = %q, want %q", got, "gpt-6-luna")
		}
	})

	t.Run("ListModels", func(t *testing.T) {
		t.Parallel()

		c := newTestClient(t, "ListModels")
		models, err := c.ListModels(t.Context())
		if err != nil {
			t.Fatalf("ListModels: %v", err)
		}
		if len(models) == 0 {
			t.Fatal("expected at least one model")
		}
		var found bool
		for _, m := range models {
			if m.GetID() == "gpt-6-astra" {
				found = true
			}
		}
		if !found {
			ids := make([]string, len(models))
			for i, m := range models {
				ids[i] = m.GetID()
			}
			t.Errorf("gpt-6-astra not found in models: %v", ids)
		}
	})
}

func TestAccumulateUsageContext(t *testing.T) {
	t.Parallel()

	window := int64(475000)
	var u genai.Usage
	accumulateUsage(&u, &ThreadTokenUsage{
		Last:               TokenUsageBreakdown{TotalTokens: 15255},
		Total:              TokenUsageBreakdown{TotalTokens: 45615},
		ModelContextWindow: &window,
	})
	if u.ContextTokens != 15255 || u.ContextWindow != 475000 {
		t.Errorf("context usage: got %d/%d, want 15255/475000", u.ContextTokens, u.ContextWindow)
	}
}

func TestProviderOption(t *testing.T) {
	t.Parallel()

	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			for _, p := range []ProviderOption{
				{},
				{DangerouslySkipPermissions: true, ExtraArgs: []string{"-c", "model_verbosity=\"low\""}},
			} {
				if err := p.Validate(); err != nil {
					t.Errorf("%+v: %v", p, err)
				}
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for _, p := range []ProviderOption{
				{ExtraArgs: []string{"--listen", "ws://127.0.0.1:1"}},
			} {
				if err := p.Validate(); err == nil {
					t.Errorf("%+v: expected error", p)
				}
			}
		})
	})
}

func TestParseOpts(t *testing.T) {
	t.Parallel()

	t.Run("thinking", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			level genai.EffortLevel
			want  string
		}{
			{genai.EffortMinimal, "minimal"},
			{genai.EffortOff, "none"},
			{genai.EffortLow, "low"},
			{genai.EffortMedium, "medium"},
			{genai.EffortXHigh, "xhigh"},
			{genai.EffortMax, "max"},
		} {
			t.Run(string(tc.level), func(t *testing.T) {
				t.Parallel()

				got, err := parseOpts(&ProviderOption{}, []genai.GenOption{tc.level})
				if err != nil {
					t.Fatal(err)
				}
				if string(got.effort) != tc.want {
					t.Errorf("native effort = %q, want %q", string(got.effort), tc.want)
				}
			})
		}
	})

	t.Run("default_effort", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name string
			p    ProviderOption
			opts []genai.GenOption
			want ReasoningEffort
		}{
			{"default", ProviderOption{}, nil, ReasoningEffortMedium},
			{"turn", ProviderOption{}, []genai.GenOption{genai.EffortHigh}, ReasoningEffortHigh},
		} {
			co, err := parseOpts(&tc.p, tc.opts)
			if err != nil {
				t.Fatal(err)
			}
			if co.effort != tc.want {
				t.Errorf("%s: effort = %q, want %q", tc.name, co.effort, tc.want)
			}
		}
	})
	t.Run("unsupported", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name string
			opts []genai.GenOption
			want string
		}{
			{"Temperature", []genai.GenOption{&genai.GenOptionText{Temperature: 0.5}}, "GenOptionText.Temperature"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				_, err := parseOpts(&ProviderOption{}, tc.opts)
				uerr, ok := errors.AsType[*base.ErrNotSupported](err)
				if !ok {
					t.Fatalf("expected ErrNotSupported, got %v", err)
				}
				if !slices.Contains(uerr.Options, tc.want) {
					t.Errorf("expected %q in unsupported, got %v", tc.want, uerr.Options)
				}
			})
		}
	})
}

func TestHandshake(t *testing.T) {
	t.Parallel()

	t.Run("dangerously_skip_permissions", func(t *testing.T) {
		t.Parallel()

		responses := strings.Join([]string{
			`{"id":1,"result":{}}`,
			`{"id":2,"result":{"data":[]}}`,
			`{"id":3,"result":{"thread":{"id":"thread"}}}`,
		}, "\n")
		var out bytes.Buffer
		co := callOpts{skipPermissions: true}
		if _, err := handshake(&out, bufio.NewScanner(strings.NewReader(responses)), "model", "", &co); err != nil {
			t.Fatal(err)
		}
		lines := strings.Split(strings.TrimSpace(out.String()), "\n")
		var req JSONRPCRequest
		if err := json.Unmarshal([]byte(lines[3]), &req); err != nil {
			t.Fatal(err)
		}
		var params ThreadStartParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			t.Fatal(err)
		}
		if string(params.ApprovalPolicy) != `"never"` || params.Sandbox != SandboxModeDangerFullAccess {
			t.Errorf("approval = %s, sandbox = %q, want never and danger-full-access", params.ApprovalPolicy, params.Sandbox)
		}
	})
	t.Run("bare", func(t *testing.T) {
		t.Parallel()

		responses := strings.Join([]string{
			`{"id":1,"result":{}}`,
			`{"id":2,"result":{"data":[]}}`,
			`{"id":3,"result":{"thread":{"id":"thread"}}}`,
		}, "\n")
		var out bytes.Buffer
		co := callOpts{systemPrompt: "Be terse.", bare: true}
		if _, err := handshake(&out, bufio.NewScanner(strings.NewReader(responses)), "model", "", &co); err != nil {
			t.Fatal(err)
		}
		lines := strings.Split(strings.TrimSpace(out.String()), "\n")
		var req JSONRPCRequest
		if err := json.Unmarshal([]byte(lines[3]), &req); err != nil {
			t.Fatal(err)
		}
		var params ThreadStartParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			t.Fatal(err)
		}
		if params.DeveloperInstructions != "" {
			t.Errorf("developerInstructions = %q, want empty", params.DeveloperInstructions)
		}
		if got := string(params.Config["instructions"]); got != `"Be terse."` {
			t.Errorf("config.instructions = %s", got)
		}
		if got := string(params.Config["features.shell_tool"]); got != "false" {
			t.Errorf("config.features.shell_tool = %s", got)
		}
	})
}

func TestInitAndListModels(t *testing.T) {
	t.Parallel()

	t.Run("pagination", func(t *testing.T) {
		t.Parallel()

		responses := strings.Join([]string{
			`{"id":1,"result":{}}`,
			`{"id":2,"result":{"data":[{"id":"one"}],"nextCursor":"next"}}`,
			`{"id":3,"result":{"data":[{"id":"two"}],"nextCursor":null}}`,
		}, "\n")
		var out bytes.Buffer
		models, nextID, err := initAndListModels(&out, bufio.NewScanner(strings.NewReader(responses)))
		if err != nil {
			t.Fatal(err)
		}
		if nextID != 3 || len(models) != 2 || models[0].ID != "one" || models[1].ID != "two" {
			t.Fatalf("models = %#v, nextID = %d", models, nextID)
		}
		lines := strings.Split(strings.TrimSpace(out.String()), "\n")
		if !strings.Contains(lines[0], `"experimentalApi":false`) || !strings.Contains(lines[0], `"requestAttestation":false`) {
			t.Fatalf("initialize request = %s", lines[0])
		}
		var req JSONRPCRequest
		if err := json.Unmarshal([]byte(lines[3]), &req); err != nil {
			t.Fatal(err)
		}
		var params ModelListParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			t.Fatal(err)
		}
		if req.ID != 3 || params.Cursor != "next" {
			t.Fatalf("request = %#v, params = %#v", req, params)
		}
	})
}

func TestReadResponse(t *testing.T) {
	t.Parallel()

	t.Run("server_request", func(t *testing.T) {
		t.Parallel()

		_, err := readResponse(bufio.NewScanner(strings.NewReader(`{"id":7,"method":"item/tool/requestUserInput","params":{}}`)), 1)
		if err == nil || !strings.Contains(err.Error(), "unsupported server request") {
			t.Fatalf("error = %v", err)
		}
	})
	t.Run("wrong_id", func(t *testing.T) {
		t.Parallel()

		_, err := readResponse(bufio.NewScanner(strings.NewReader(`{"id":2,"result":{}}`)), 1)
		if err == nil || !strings.Contains(err.Error(), "unexpected JSON-RPC response id") {
			t.Fatalf("error = %v", err)
		}
	})
}

func TestParseCompletedItem(t *testing.T) {
	t.Parallel()

	t.Run("reasoning", func(t *testing.T) {
		t.Parallel()

		const input = `{"item":{"type":"reasoning","id":"r","summary":["first","second"],"content":[]},"threadId":"t","turnId":"u","completedAtMs":1}`
		r, ok, err := parseCompletedItem([]byte(input))
		if err != nil {
			t.Fatal(err)
		}
		if !ok || r.Reasoning != "first\nsecond" {
			t.Fatalf("reply = %#v", r)
		}
	})
}

func TestReadTurnSync(t *testing.T) {
	t.Parallel()

	t.Run("server_request", func(t *testing.T) {
		t.Parallel()

		_, err := readTurnSync(bufio.NewScanner(strings.NewReader(`{"id":7,"method":"item/tool/requestUserInput","params":{}}`)), "thread")
		if err == nil || !strings.Contains(err.Error(), "unsupported server request") {
			t.Fatalf("error = %v", err)
		}
	})
	t.Run("notification_decode_error", func(t *testing.T) {
		t.Parallel()

		_, err := readTurnSync(bufio.NewScanner(strings.NewReader(`{"method":"turn/completed","params":{"unknown":true}}`)), "thread")
		if err == nil || !strings.Contains(err.Error(), "decode turn/completed") {
			t.Fatalf("error = %v", err)
		}
	})
	t.Run("error_notification", func(t *testing.T) {
		t.Parallel()

		line := `{"method":"error","params":{"error":{"message":"internal server error","codexErrorInfo":null,"additionalDetails":null,"misalignment":null},"willRetry":false,"threadId":"thread","turnId":"turn"}}`
		_, err := readTurnSync(bufio.NewScanner(strings.NewReader(line)), "thread")
		if err == nil || err.Error() != "codex error: internal server error" {
			t.Fatalf("error = %v", err)
		}
	})
	t.Run("misalignment", func(t *testing.T) {
		t.Parallel()

		line := `{"method":"turn/completed","params":{"threadId":"thread","turn":{"id":"turn","items":[],"itemsView":"full","status":"failed","error":{"message":"blocked","codexErrorInfo":null,"additionalDetails":null,"misalignment":{"errorType":"policy","detailedExplanation":"details","steer":{"message":"continue"},"reviewTarget":"opaque-block"}},"startedAt":null,"completedAt":null,"durationMs":null}}}`
		_, err := readTurnSync(bufio.NewScanner(strings.NewReader(line)), "thread")
		if err == nil || err.Error() != "blocked" {
			t.Fatalf("error = %v", err)
		}
	})
}

func newTestClient(t *testing.T, name string, opts ...genai.ProviderOption) *Client {
	rec := internaltest.NewSubprocessRecorder(t, name, "codex", sanitizeCodexFixtureLine)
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

func newOutputClient(t *testing.T, lines ...string) *Client {
	starter := genai.ProviderOptionStarterWrapper(func(genai.Starter) genai.Starter {
		return func(_ context.Context, _ []string) (io.WriteCloser, io.ReadCloser, func() error, error) {
			pr, pw := io.Pipe()
			go func() { _, _ = io.Copy(io.Discard, pr) }()
			return pw, io.NopCloser(strings.NewReader(strings.Join(lines, "\n"))), func() error { return nil }, nil
		}
	})
	c, err := New(t.Context(), starter)
	if c != nil {
		internaltest.CleanupCloser(t, c)
	}
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return c
}

func sanitizeCodexFixtureLine(line []byte) ([]byte, error) {
	var value any
	if err := json.Unmarshal(line, &value, internal.RawNumbers); err != nil {
		return nil, err
	}
	sanitizeCodexFixtureValue(value)
	return json.Marshal(value)
}

func sanitizeCodexFixtureValue(value any) {
	switch value := value.(type) {
	case map[string]any:
		delete(value, "installationId")
		delete(value, "serverName")
		for key, child := range value {
			if path, ok := child.(string); ok {
				value[key] = sanitizeHostHome(path)
				continue
			}
			sanitizeCodexFixtureValue(child)
		}
	case []any:
		for i, child := range value {
			if path, ok := child.(string); ok {
				value[i] = sanitizeHostHome(path)
				continue
			}
			sanitizeCodexFixtureValue(child)
		}
	}
}

func sanitizeHostHome(value string) string {
	for _, prefix := range []string{"/home/", "/Users/"} {
		if !strings.HasPrefix(value, prefix) {
			continue
		}
		rest := strings.TrimPrefix(value, prefix)
		if i := strings.IndexByte(rest, '/'); i >= 0 {
			return "$HOME" + rest[i:]
		}
	}
	return value
}

func setupCodexSmokeHome(t testing.TB) (home, codexHome string) {
	src := os.Getenv("CODEX_HOME")
	if src == "" {
		h, err := os.UserHomeDir()
		if err != nil {
			t.Fatalf("find user home: %v", err)
		}
		src = filepath.Join(h, ".codex")
	}
	home = t.TempDir()
	codexHome = filepath.Join(home, ".codex")
	if err := os.MkdirAll(codexHome, 0o700); err != nil {
		t.Fatalf("create temp CODEX_HOME: %v", err)
	}
	for _, name := range []string{"auth.json", ".credentials.json", "config.toml"} {
		copyCodexSmokeFile(t, src, codexHome, name)
	}
	t.Setenv("HOME", home)
	t.Setenv("CODEX_HOME", codexHome)
	return home, codexHome
}

func copyCodexSmokeFile(t testing.TB, src, dst, name string) {
	data, err := os.ReadFile(filepath.Join(src, name)) //nolint:gosec // Test-owned path.
	if os.IsNotExist(err) {
		return
	}
	if err != nil {
		t.Fatalf("read Codex %s: %v", name, err)
	}
	if err := os.WriteFile(filepath.Join(dst, name), data, 0o600); err != nil { //nolint:gosec // Test-owned path.
		t.Fatalf("write temp Codex %s: %v", name, err)
	}
}
