// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the Claude Code provider client.

package claudecode

import (
	"bytes"
	"context"
	"encoding/json/v2"
	"errors"
	"io"
	"iter"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/internal/msgutil"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
	"github.com/maruel/genai/smoke/smoketest"
)

// accountPattern matches the signed-in account object of the CLI's initialize
// response.
var accountPattern = regexp.MustCompile(`"account":\{[^{}]*\}`)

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

		c := newTestClient(t, "TestClient_Capabilities")
		internaltest.TestCapabilities(t, c)
	})

	t.Run("Scoreboard", func(t *testing.T) {
		t.Parallel()

		c, err := New(t.Context())
		if c != nil {
			internaltest.CleanupCloser(t, c)
		}
		if err != nil {
			t.Fatal(err)
		}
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
		// Ensure the recordings directory exists for the Stale Recordings check.
		if err := os.MkdirAll(filepath.Join("testdata", "TestClient", "Scoreboard"), 0o750); err != nil {
			t.Fatal(err)
		}
		getClient := func(t testing.TB, model scoreboard.Model, name string) genai.Provider {
			var opts []genai.ProviderOption
			if model.Model != "" {
				opts = append(opts, genai.ProviderOptionModel(model.Model))
			}
			if name != "" {
				r := internaltest.NewSubprocessRecorder(t, name, "claude", sanitizeAccount)
				opts = append(opts, genai.ProviderOptionStarterWrapper(r.Wrap))
			}
			c, err := New(t.Context(), opts...)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			if err != nil {
				t.Fatal(err)
			}
			if model.Reason {
				return &thinkingClient{Provider: c}
			}
			return c
		}
		smoketest.Run(t, smoke.Subprocess(getClient), models, nil)
	})

	t.Run("model_markers", func(t *testing.T) {
		t.Parallel()

		for m, want := range map[genai.ProviderOptionModel]string{
			genai.ModelCheap: "haiku",
			genai.ModelGood:  "sonnet",
			genai.ModelSOTA:  "opus",
		} {
			c, err := New(t.Context(), m)
			if err != nil {
				t.Fatal(err)
			}
			if got := c.ModelID(); got != want {
				t.Errorf("%s: ModelID() = %q, want %q", m, got, want)
			}
		}
	})
	t.Run("usage_limit", func(t *testing.T) {
		t.Parallel()

		for _, name := range []string{"GenSync", "GenStream"} {
			t.Run(name, func(t *testing.T) {
				t.Parallel()

				output, err := os.ReadFile("testdata/UsageLimit.jsonl")
				if err != nil {
					t.Fatal(err)
				}
				c := newOutputClient(t, string(output), nil)
				msgs := genai.Messages{genai.NewTextMessage("say hello")}
				if name == "GenSync" {
					_, err = c.GenSync(t.Context(), msgs)
				} else {
					seq, finish := c.GenStream(t.Context(), msgs)
					for range seq {
					}
					_, err = finish()
				}
				if err == nil || !strings.HasPrefix(err.Error(), "claude error (success): You've hit your monthly spend limit") {
					t.Fatalf("error = %v, want Claude usage-limit error", err)
				}
			})
		}
	})
	t.Run("gen_sync", func(t *testing.T) {
		t.Parallel()

		t.Run("hello", func(t *testing.T) {
			t.Parallel()

			c := newTestClient(t, "GenSync_hello", genai.ProviderOptionModel("sonnet"))
			msgs := genai.Messages{genai.NewTextMessage("say hello")}
			res, err := c.GenSync(t.Context(), msgs)
			if err != nil {
				t.Fatalf("GenSync: %v", err)
			}
			if len(res.Replies) == 0 {
				t.Fatal("expected at least one reply")
			}
			got := res.Replies[0].Text
			if !strings.Contains(got, "Hello") {
				t.Errorf("unexpected reply text %q", got)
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
		})
		t.Run("session_id_always_in_opaque", func(t *testing.T) {
			t.Parallel()

			c := newTestClient(t, "GenSync_hello")
			msgs := genai.Messages{genai.NewTextMessage("hello")}
			res, err := c.GenSync(t.Context(), msgs)
			if err != nil {
				t.Fatalf("GenSync: %v", err)
			}
			var found string
			for _, r := range res.Replies {
				if id, ok := r.Opaque[sessionIDKey].(string); ok {
					found = id
				}
			}
			if found == "" {
				t.Fatal("session_id not found in Reply.Opaque")
			}
		})
		t.Run("session_resumed_from_opaque", func(t *testing.T) {
			t.Parallel()

			const output = `{"type":"system","subtype":"init","session_id":"new-session"}
{"type":"assistant","message":{"content":[{"type":"text","text":"You said hello."}],"usage":{"input_tokens":1,"output_tokens":1},"stop_reason":"end_turn"}}
{"type":"result","subtype":"success","is_error":false,"duration_ms":1,"num_turns":1,"result":"You said hello.","stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1},"session_id":"new-session"}
`
			var args []string
			c := newOutputClient(t, output, &args)
			prevAssistant := genai.Message{
				Replies: []genai.Reply{
					{Text: "Hello!"},
					{Opaque: map[string]any{sessionIDKey: "550e8400-e29b-41d4-a716-446655440000"}},
				},
			}
			msgs := genai.Messages{
				genai.NewTextMessage("hello"),
				prevAssistant,
				genai.NewTextMessage("what did I say?"),
			}
			res, err := c.GenSync(t.Context(), msgs)
			if err != nil {
				t.Fatalf("GenSync: %v", err)
			}
			if len(res.Replies) == 0 {
				t.Fatal("expected at least one reply")
			}
			if !strings.Contains(res.Replies[0].Text, "hello") {
				t.Errorf("unexpected reply: %q", res.Replies[0].Text)
			}
			if !hasArg(args, "--resume", "550e8400-e29b-41d4-a716-446655440000") {
				t.Errorf("--resume not found in args %v", args)
			}
		})
		t.Run("live_session_resume", func(t *testing.T) {
			t.Parallel()

			if os.Getenv("CLAUDECODE_LIVE_SESSION_TEST") == "" {
				t.Skip("set CLAUDECODE_LIVE_SESSION_TEST=1 to check CLI session persistence")
			}
			c, err := New(t.Context(), genai.ProviderOptionModel("sonnet"), &ProviderOption{MaxBudgetUSD: 0.05, SessionPersistence: true})
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			first := genai.NewTextMessage("Remember the token cedar-ember-47. Reply with exactly that token and nothing else.")
			res, err := c.GenSync(t.Context(), genai.Messages{first})
			if err != nil {
				t.Fatalf("first GenSync: %v", err)
			}
			if id := msgutil.ExtractOpaqueID(genai.Messages{res.Message}, sessionIDKey); id == "" {
				t.Fatal("first result has no session ID")
			}
			msgs := genai.Messages{first, res.Message, genai.NewTextMessage("What token did I ask you to remember? Reply with exactly that token and nothing else.")}
			res, err = c.GenSync(t.Context(), msgs)
			if err != nil {
				t.Fatalf("resumed GenSync: %v", err)
			}
			if len(res.Replies) == 0 || !strings.Contains(res.Replies[0].Text, "cedar-ember-47") {
				t.Errorf("resumed reply = %#v, want cedar-ember-47", res.Replies)
			}
		})
		t.Run("live_hello_without_session_persistence", func(t *testing.T) {
			t.Parallel()

			if os.Getenv("CLAUDECODE_LIVE_SESSION_TEST") == "" {
				t.Skip("set CLAUDECODE_LIVE_SESSION_TEST=1 to check a stateless CLI call")
			}
			c, err := New(t.Context(), genai.ProviderOptionModel("sonnet"), &ProviderOption{MaxBudgetUSD: 0.05})
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			res, err := c.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("Reply with exactly hello and nothing else.")})
			if err != nil {
				t.Fatalf("GenSync: %v", err)
			}
			if len(res.Replies) == 0 || !strings.Contains(strings.ToLower(res.Replies[0].Text), "hello") {
				t.Errorf("reply = %#v, want hello", res.Replies)
			}
		})
		t.Run("malformed_output", func(t *testing.T) {
			t.Parallel()

			c := newOutputClient(t, "not-json\n", nil)
			_, err := c.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("hello")})
			if err == nil || !strings.Contains(err.Error(), "parse output envelope") {
				t.Fatalf("GenSync error = %v, want parse output envelope", err)
			}
		})
		t.Run("ask_user_question_haiku", func(t *testing.T) {
			t.Parallel()

			const question = "Which login boundary should Google use in caic?"
			const answer = "Identity only"
			msg := genai.NewTextMessage(`Use the AskUserQuestion tool exactly once.
Set the question field exactly to: "` + question + `"
Use exactly two options with labels "Identity only" and "Forge-coupled".
Do not answer the question yourself.`)
			po := &ProviderOption{
				Tools:        []string{"AskUserQuestion"},
				MaxBudgetUSD: 0.05,
				ControlHandler: func(_ context.Context, req OutputControlRequestMsg) (InputControlResponseMsg, error) {
					can, err := req.DecodeCanUseTool()
					if err != nil {
						return InputControlResponseMsg{}, err
					}
					if can.Subtype != ControlCanUseTool {
						return InputControlResponseMsg{}, errors.New("unexpected control request subtype " + string(can.Subtype))
					}
					if can.ToolName != "AskUserQuestion" {
						return InputControlResponseMsg{}, errors.New("unexpected tool " + can.ToolName)
					}
					rawInput, err := json.Marshal(can.Input)
					if err != nil {
						return InputControlResponseMsg{}, err
					}
					var input AskUserQuestionInput
					if err := json.Unmarshal(rawInput, &input); err != nil {
						return InputControlResponseMsg{}, err
					}
					if len(input.Questions) != 1 || input.Questions[0].Question != question {
						return InputControlResponseMsg{}, errors.New("unexpected AskUserQuestion input")
					}
					updatedInput, err := json.Marshal(AskUserQuestionUpdatedInput{
						Questions: input.Questions,
						Answers:   map[string]string{question: answer},
					})
					if err != nil {
						return InputControlResponseMsg{}, err
					}
					return InputControlResponseMsg{
						Response: ControlResponse{
							Subtype: ControlResponseSuccess,
							Response: ControlResponsePayload{
								Behavior:     ControlCanUseToolBehaviorAllow,
								UpdatedInput: updatedInput,
							},
						},
					}, nil
				},
			}
			c := newTestClient(t, "GenSync_ask_user_question_haiku", genai.ProviderOptionModel("haiku"), po)
			raw, err := c.GenSyncRaw(t.Context(), genai.Messages{msg})

			var got, toolUseID string
			var controlSeen bool
			for _, line := range raw {
				var p OutputTypeProbe
				if json.Unmarshal(line, &p) != nil {
					continue
				}
				switch p.Type {
				case OutputControlRequest:
					var m OutputControlRequestMsg
					if err := json.Unmarshal(line, &m); err != nil {
						t.Fatalf("parse control request: %v", err)
					}
					can, err := m.DecodeCanUseTool()
					if err != nil {
						t.Fatalf("parse can_use_tool: %v", err)
					}
					if can.ToolName == "AskUserQuestion" {
						controlSeen = true
					}
				case OutputAssistant:
					var m OutputAssistantMsg
					if err := json.Unmarshal(line, &m); err != nil {
						t.Fatalf("parse assistant: %v", err)
					}
					for i := range m.Message.Content {
						b := &m.Message.Content[i]
						if b.Type != "tool_use" || b.Name != "AskUserQuestion" {
							continue
						}
						rawInput, err := json.Marshal(b.Input)
						if err != nil {
							t.Fatalf("marshal AskUserQuestion input: %v", err)
						}
						var input AskUserQuestionInput
						if err := json.Unmarshal(rawInput, &input); err != nil {
							t.Fatalf("parse AskUserQuestion input: %v", err)
						}
						if len(input.Questions) == 0 {
							t.Fatal("AskUserQuestion input has no questions")
						}
						got = input.Questions[0].Question
						toolUseID = b.ID
						break
					}
				default:
				}
			}
			if toolUseID == "" {
				if err != nil {
					t.Fatalf("GenSyncRaw: %v; AskUserQuestion tool call not found", err)
				}
				t.Fatal("AskUserQuestion tool call not found")
			}
			if err != nil {
				t.Fatalf("GenSyncRaw after AskUserQuestion %s: %v", toolUseID, err)
			}
			if !controlSeen {
				t.Fatal("AskUserQuestion control request not found")
			}

			var result OutputResultMsg
			for _, line := range raw {
				var p OutputTypeProbe
				if json.Unmarshal(line, &p) != nil || p.Type != OutputResult {
					continue
				}
				if err := json.Unmarshal(line, &result); err != nil {
					t.Fatalf("parse result: %v", err)
				}
				break
			}
			if result.Type == "" {
				t.Fatal("result record not found")
			}
			if result.Result == "" {
				t.Fatal("result text is empty")
			}
			if got != question {
				t.Errorf("question = %q, want %q", got, question)
			}
			if len(result.PermissionDenials) != 0 {
				t.Fatalf("PermissionDenials = %d, want 0", len(result.PermissionDenials))
			}

			var toolResultText string
			for _, line := range raw {
				var p OutputTypeProbe
				if json.Unmarshal(line, &p) != nil || p.Type != OutputUser {
					continue
				}
				var m OutputUserMsg
				if err := json.Unmarshal(line, &m); err != nil {
					t.Fatalf("parse user: %v", err)
				}
				for i := range m.Message.Content.Blocks {
					b := &m.Message.Content.Blocks[i]
					if b.Type == "tool_result" && b.ToolUseID == toolUseID {
						if b.IsError {
							t.Fatalf("tool_result for %s is an error: %q", toolUseID, b.Content.Text)
						}
						toolResultText = b.Content.Text
						break
					}
				}
				if toolResultText != "" {
					break
				}
			}
			if toolResultText == "" {
				t.Fatalf("answered tool_result not found for %s", toolUseID)
			}
			if !strings.Contains(toolResultText, answer) {
				t.Errorf("tool_result = %q, want answer %q", toolResultText, answer)
			}
		})
	})
	t.Run("gen_stream", func(t *testing.T) {
		t.Parallel()

		t.Run("hello", func(t *testing.T) {
			t.Parallel()

			c := newTestClient(t, "GenStream_hello", genai.ProviderOptionModel("sonnet"))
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
			if !strings.Contains(got, "Hello") {
				t.Errorf("streamed text: got %q, want something containing Hello", got)
			}
			if res.Usage.InputTokens == 0 {
				t.Error("InputTokens: got 0, want > 0")
			}
			if res.Usage.OutputTokens == 0 {
				t.Error("OutputTokens: got 0, want > 0")
			}
			if len(res.Replies) == 0 || !strings.Contains(res.Replies[0].Text, "Hello") {
				t.Errorf("Result text: got %v", res.Replies)
			}
		})
		t.Run("thinking_delta", func(t *testing.T) {
			t.Parallel()

			const output = `{"type":"control_response","response":{"subtype":"success","request_id":"genai-init","response":{}}}
{"type":"system","subtype":"init","session_id":"session"}
{"type":"stream_event","event":{"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello"}}}
{"type":"assistant","message":{"content":[{"type":"text","text":"Hello"}],"usage":{"input_tokens":1,"output_tokens":1},"stop_reason":"end_turn"}}
{"type":"system","subtype":"post_turn_summary","summarizes_uuid":"assistant-1","status_category":"completed","status_detail":"thinking summary: greeted the user.","needs_action":"","uuid":"summary-1","session_id":"session"}
{"type":"result","subtype":"success","is_error":false,"duration_ms":1,"num_turns":1,"result":"Hello","stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1},"session_id":"session"}
`
			c := newOutputClient(t, output, nil, genai.ProviderOptionModel("claude-opus-4-6"))
			msgs := genai.Messages{genai.NewTextMessage("say hello")}
			seq, finish := c.GenStream(t.Context(), msgs, genai.EffortMedium, genai.IncludeReasoning)

			var text, reasoning strings.Builder
			for r := range seq {
				text.WriteString(r.Text)
				reasoning.WriteString(r.Reasoning)
			}
			res, err := finish()
			if err != nil {
				t.Fatalf("finish: %v", err)
			}
			if !strings.Contains(text.String(), "Hello") {
				t.Errorf("streamed text: got %q, want something containing Hello", text.String())
			}
			if !strings.Contains(reasoning.String(), "think") {
				t.Errorf("streamed reasoning: got %q, want something containing think", reasoning.String())
			}
			var hasText, hasReasoning bool
			for _, r := range res.Replies {
				if strings.Contains(r.Text, "Hello") {
					hasText = true
				}
				if strings.Contains(r.Reasoning, "think") {
					hasReasoning = true
				}
			}
			if !hasText {
				t.Error("result missing text reply")
			}
			if !hasReasoning {
				t.Error("result missing reasoning reply")
			}
			for _, r := range res.Replies {
				if r.Opaque != nil {
					if _, ok := r.Opaque["duration_ms"]; ok {
						return
					}
				}
			}
			t.Error("result missing duration_ms in opaque")
		})
		t.Run("error_event", func(t *testing.T) {
			t.Parallel()

			const output = `{"type":"stream_event","event":{"type":"error"}}
`
			c := newOutputClient(t, output, nil)
			msgs := genai.Messages{genai.NewTextMessage("hello")}
			seq, finish := c.GenStream(t.Context(), msgs)
			for range seq {
			}
			_, err := finish()
			if err == nil {
				t.Fatal("expected error from stream error event")
			}
			if !strings.Contains(err.Error(), "stream error") {
				t.Errorf("unexpected error: %v", err)
			}
		})
	})

	t.Run("ListModels", func(t *testing.T) {
		t.Parallel()

		c := newTestClient(t, "GenSync_hello")
		models, err := c.ListModels(t.Context())
		if err != nil {
			t.Fatalf("ListModels: %v", err)
		}
		if len(models) == 0 {
			t.Fatal("expected at least one model")
		}
		for _, m := range models {
			if m.GetID() == "" {
				t.Error("model with empty ID")
			}
		}
	})
}

func TestBuildResultContextUsage(t *testing.T) {
	t.Parallel()

	t.Run("context_usage", func(t *testing.T) {
		t.Parallel()

		res := buildResult(&OutputResultMsg{
			ModelUsage: map[string]ModelUsageEntry{"m": {ContextWindow: 200000}},
		}, nil, nil, "s", 1234, 10000)
		if res.Usage.ContextTokens != 1234 || res.Usage.ContextWindow != 10000 {
			t.Errorf("context usage: got %d/%d, want 1234/10000", res.Usage.ContextTokens, res.Usage.ContextWindow)
		}
	})
	t.Run("cost", func(t *testing.T) {
		t.Parallel()

		res := buildResult(&OutputResultMsg{TotalCostUSD: 1.25}, nil, nil, "s", 0, 0)
		if res.Usage.Cost.Total != 1.25 || res.Usage.Cost.Currency != "USD" {
			t.Errorf("cost: got %+v, want 1.25 USD", res.Usage.Cost)
		}
	})
	t.Run("model_usage_window", func(t *testing.T) {
		t.Parallel()

		res := buildResult(&OutputResultMsg{
			ModelUsage: map[string]ModelUsageEntry{"m": {ContextWindow: 200000}},
		}, nil, nil, "s", 0, 0)
		if res.Usage.ContextTokens != 0 || res.Usage.ContextWindow != 200000 {
			t.Errorf("context usage: got %d/%d, want 0/200000", res.Usage.ContextTokens, res.Usage.ContextWindow)
		}
	})
}

func TestClientContextUsage(t *testing.T) {
	t.Parallel()

	output := `{"type":"assistant","message":{"content":[{"type":"text","text":"Hello"}]},"context_usage":{"model":"m","total_tokens":1234,"raw_max_tokens":10000}}` + "\n" + `{"type":"result","subtype":"success","is_error":false,"stop_reason":"end_turn","result":"Hello"}`
	for _, mode := range []string{"GenSync", "GenStream"} {
		t.Run(mode, func(t *testing.T) {
			t.Parallel()

			c := newOutputClient(t, output, nil)
			var res genai.Result
			var err error
			if mode == "GenSync" {
				res, err = c.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("say hello")})
			} else {
				seq, finish := c.GenStream(t.Context(), genai.Messages{genai.NewTextMessage("say hello")})
				for range seq {
				}
				res, err = finish()
			}
			if err != nil {
				t.Fatalf("%s: %v", mode, err)
			}
			if res.Usage.ContextTokens != 1234 || res.Usage.ContextWindow != 10000 {
				t.Errorf("context usage: got %d/%d, want 1234/10000", res.Usage.ContextTokens, res.Usage.ContextWindow)
			}
		})
	}
}

func TestBuildArgs(t *testing.T) {
	t.Parallel()

	t.Run("dangerously_skip_permissions_and_extra_args", func(t *testing.T) {
		t.Parallel()

		co, err := parseOpts(&ProviderOption{DangerouslySkipPermissions: true, ExtraArgs: []string{"--add-dir", "/src"}}, nil)
		if err != nil {
			t.Fatal(err)
		}
		c := &Client{}
		internaltest.CleanupCloser(t, c)
		args := c.buildArgs(&co, "", false)
		if i := slices.Index(args, "--permission-mode"); i < 0 || args[i+1] != "bypassPermissions" {
			t.Errorf("want --permission-mode bypassPermissions: %v", args)
		}
		if !slices.Equal(args[len(args)-2:], []string{"--add-dir", "/src"}) {
			t.Errorf("want ExtraArgs last: %v", args)
		}
	})
	t.Run("with_system_prompt", func(t *testing.T) {
		t.Parallel()

		c := &Client{}
		internaltest.CleanupCloser(t, c)
		co := callOpts{systemPrompt: "Be helpful"}
		args := c.buildArgs(&co, "", false)
		check := func(flag, val string) {
			for i, a := range args {
				if a == flag && i+1 < len(args) && args[i+1] == val {
					return
				}
			}
			t.Errorf("flag %q %q not found in args %v", flag, val, args)
		}
		check("--system-prompt", "Be helpful")
	})
	t.Run("bare", func(t *testing.T) {
		t.Parallel()

		c, err := New(t.Context(), genai.ProviderOptionBare{})
		if err != nil {
			t.Fatal(err)
		}
		internaltest.CleanupCloser(t, c)
		args := c.buildArgs(&callOpts{}, "", false)
		if i := slices.Index(args, "--system-prompt"); i < 0 || args[i+1] != "" {
			t.Errorf("want --system-prompt \"\": %v", args)
		}
	})
}

func TestHandleControlRequest(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		const data = `{"type":"control_request","request_id":"r1","request":{"subtype":"can_use_tool","tool_name":"AskUserQuestion","input":{"questions":[{"question":"Which option?","options":[{"label":"A"},{"label":"B"}]}]},"tool_use_id":"toolu_1"}}`
		h := func(context.Context, OutputControlRequestMsg) (InputControlResponseMsg, error) {
			return InputControlResponseMsg{
				Response: ControlResponse{
					Subtype:  ControlResponseSuccess,
					Response: ControlResponsePayload{Behavior: ControlCanUseToolBehaviorAllow},
				},
			}, nil
		}
		var buf bytes.Buffer
		if err := handleControlRequest(t.Context(), &buf, h, []byte(data)); err != nil {
			t.Fatal(err)
		}
		var got InputControlResponseMsg
		if err := internal.UnmarshalJSON(buf.Bytes(), &got); err != nil {
			t.Fatal(err)
		}
		if got.Type != InputControlResponse {
			t.Errorf("Type = %q, want %q", got.Type, InputControlResponse)
		}
		if got.Response.RequestID != "r1" {
			t.Errorf("RequestID = %q, want r1", got.Response.RequestID)
		}
		if got.Response.Response.Behavior != ControlCanUseToolBehaviorAllow {
			t.Errorf("behavior = %q, want %q", got.Response.Response.Behavior, ControlCanUseToolBehaviorAllow)
		}
		var updated AskUserQuestionInput
		if err := json.Unmarshal(got.Response.Response.UpdatedInput, &updated); err != nil {
			t.Fatal(err)
		}
		if len(updated.Questions) != 1 || updated.Questions[0].Question != "Which option?" {
			t.Errorf("updatedInput = %+v, want original AskUserQuestion input", updated)
		}
	})
	t.Run("missing_handler", func(t *testing.T) {
		t.Parallel()

		const data = `{"type":"control_request","request_id":"r1","request":{"subtype":"can_use_tool","tool_name":"Bash","input":{"command":"git status"},"tool_use_id":"toolu_1"}}`
		var buf bytes.Buffer
		err := handleControlRequest(t.Context(), &buf, nil, []byte(data))
		if err == nil {
			t.Fatal("expected error, got nil")
		}
		if !strings.Contains(err.Error(), "no control handler") {
			t.Errorf("error = %v, want no control handler", err)
		}
	})
	t.Run("malformed_can_use_tool", func(t *testing.T) {
		t.Parallel()

		const data = `{"type":"control_request","request_id":"r1","request":42}`
		h := func(context.Context, OutputControlRequestMsg) (InputControlResponseMsg, error) {
			return InputControlResponseMsg{
				Response: ControlResponse{
					Subtype:  ControlResponseSuccess,
					Response: ControlResponsePayload{Behavior: ControlCanUseToolBehaviorAllow},
				},
			}, nil
		}
		var buf bytes.Buffer
		err := handleControlRequest(t.Context(), &buf, h, []byte(data))
		if err == nil {
			t.Fatal("expected error, got nil")
		}
		if !strings.Contains(err.Error(), "decode can_use_tool control request") {
			t.Errorf("error = %v, want decode can_use_tool control request", err)
		}
	})
}

func TestWriteUserMsg(t *testing.T) {
	t.Parallel()

	t.Run("error", func(t *testing.T) {
		t.Parallel()

		t.Run("unsupported_url", func(t *testing.T) {
			t.Parallel()

			// A clip is refused with ErrNotSupported, so the harness skips the case
			// instead of reading hallucinated shell commands as an answer.
			msg := genai.Message{Requests: []genai.Request{{Doc: genai.Doc{URL: "https://example.com/input.wav"}}}}
			var buf strings.Builder
			err := writeUserMsg(&buf, &msg)
			if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
				t.Fatalf("writeUserMsg error = %v, want ErrNotSupported", err)
			}
			if buf.Len() != 0 {
				t.Fatal("wrote an unsupported URL message")
			}
		})
	})
	t.Run("empty_message", func(t *testing.T) {
		t.Parallel()

		msg := genai.NewTextMessage("")
		var buf strings.Builder
		if err := writeUserMsg(&buf, &msg); err == nil {
			t.Fatal("expected error for empty message")
		}
	})
}

func TestProviderOption(t *testing.T) {
	t.Parallel()

	t.Run("errors", func(t *testing.T) {
		t.Parallel()

		if err := (&ProviderOption{Tools: []string{""}}).Validate(); err == nil {
			t.Error("expected error for empty tool name")
		}
		if err := (&ProviderOption{MaxBudgetUSD: -1}).Validate(); err == nil {
			t.Error("expected error for negative budget")
		}
		if err := (&ProviderOption{PermissionMode: "hack"}).Validate(); err == nil {
			t.Error("expected error for invalid mode")
		}
		if err := (&ProviderOption{DangerouslySkipPermissions: true, PermissionMode: "plan"}).Validate(); err == nil {
			t.Error("expected error for conflicting permission mode")
		}
		if err := (&ProviderOption{ExtraArgs: []string{"--output-format", "text"}}).Validate(); err == nil {
			t.Error("expected error for reserved ExtraArgs flag")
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

func TestParseOpts(t *testing.T) {
	t.Parallel()

	t.Run("thinking", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			level genai.EffortLevel
			want  string
		}{
			{genai.EffortOff, "low"},
			{genai.EffortHigh, "high"},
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
}

// sanitizeAccount empties the account object, which holds the user's email,
// organization and subscription type.
func sanitizeAccount(line []byte) ([]byte, error) {
	return accountPattern.ReplaceAll(line, []byte(`"account":{}`)), nil
}

func newTestClient(t *testing.T, name string, opts ...genai.ProviderOption) *Client {
	rec := internaltest.NewSubprocessRecorder(t, name, "claude", sanitizeAccount)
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

func newOutputClient(t *testing.T, output string, captureArgs *[]string, opts ...genai.ProviderOption) *Client {
	opts = append(opts, genai.ProviderOptionStarterWrapper(func(genai.Starter) genai.Starter {
		return func(_ context.Context, args []string) (io.WriteCloser, io.ReadCloser, func() error, error) {
			if captureArgs != nil {
				*captureArgs = slices.Clone(args)
			}
			pr, pw := io.Pipe()
			go func() { _, _ = io.Copy(io.Discard, pr) }()
			return pw, io.NopCloser(strings.NewReader(output)), func() error { return nil }, nil
		}
	}))
	c, err := New(t.Context(), opts...)
	if c != nil {
		internaltest.CleanupCloser(t, c)
	}
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return c
}

func hasArg(args []string, flag, val string) bool {
	for i, a := range args {
		if a == flag && i+1 < len(args) && args[i+1] == val {
			return true
		}
	}
	return false
}

// thinkingClient enables the model's reasoning scoreboard scenario.
type thinkingClient struct{ genai.Provider }

func (c *thinkingClient) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Result, error) {
	return c.Provider.GenSync(ctx, msgs, append(opts, genai.EffortMedium, genai.IncludeReasoning)...)
}

func (c *thinkingClient) GenStream(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], finish func() (genai.Result, error)) {
	return c.Provider.GenStream(ctx, msgs, append(opts, genai.EffortMedium, genai.IncludeReasoning)...)
}
