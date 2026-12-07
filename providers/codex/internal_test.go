// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Internal tests for the Codex provider.

package codex

import (
	"bufio"
	"bytes"
	"encoding/json/v2"
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
)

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

func TestNotificationTimeMS(t *testing.T) {
	t.Parallel()

	t.Run("item_started", func(t *testing.T) {
		t.Parallel()

		const input = `{"item":{"id":"u1","type":"userMessage"},"threadId":"t1","turnId":"turn_1","startedAtMs":1780832660165}`
		var got ItemStartedNotification
		if err := json.Unmarshal([]byte(input), &got); err != nil {
			t.Fatal(err)
		}
		if got.StartedAt != base.TimeMS(1780832660165) {
			t.Errorf("StartedAt = %v, want 1780832660165", got.StartedAt)
		}
		if got.StartedAt.AsTime() != time.Date(2026, 6, 7, 11, 44, 20, 165000000, time.UTC) {
			t.Errorf("StartedAt.AsTime() = %v", got.StartedAt.AsTime())
		}
	})
}

func TestDurationMS(t *testing.T) {
	t.Parallel()

	t.Run("dynamic_tool_call", func(t *testing.T) {
		t.Parallel()

		const input = `{"id":"dyn_1","type":"dynamicToolCall","durationMs":7.75}`
		var got DynamicToolCallItem
		if err := json.Unmarshal([]byte(input), &got); err != nil {
			t.Fatal(err)
		}
		if got.Duration != base.DurationMS(7.75) {
			t.Errorf("Duration = %v, want 7.75", got.Duration)
		}
		if got.Duration.AsDuration() != 7*time.Millisecond+750*time.Microsecond {
			t.Errorf("Duration.AsDuration() = %v", got.Duration.AsDuration())
		}
	})
}

func TestDurationS(t *testing.T) {
	t.Parallel()

	const input = `{"threadId":"t1","objective":"ship","status":"active","tokensUsed":12,"timeUsedSeconds":3.25,"createdAt":1,"updatedAt":2}`
	var got ThreadGoal
	if err := json.Unmarshal([]byte(input), &got); err != nil {
		t.Fatal(err)
	}
	if got.TimeUsed != base.DurationS(3.25) {
		t.Errorf("TimeUsed = %v, want 3.25", got.TimeUsed)
	}
	if got.TimeUsed.AsDuration() != 3*time.Second+250*time.Millisecond {
		t.Errorf("TimeUsed.AsDuration() = %v", got.TimeUsed.AsDuration())
	}
	if got.CreatedAt != base.TimeS(1) {
		t.Errorf("CreatedAt = %v, want 1", got.CreatedAt)
	}
	if got.UpdatedAt != base.TimeS(2) {
		t.Errorf("UpdatedAt = %v, want 2", got.UpdatedAt)
	}
}

func TestTimeS(t *testing.T) {
	t.Parallel()

	t.Run("thread", func(t *testing.T) {
		t.Parallel()

		const input = `{"id":"t1","createdAt":1780832660.165,"updatedAt":1780832661.25}`
		var got Thread
		if err := json.Unmarshal([]byte(input), &got); err != nil {
			t.Fatal(err)
		}
		if got.CreatedAt != base.TimeS(1780832660.165) {
			t.Errorf("CreatedAt = %v, want 1780832660.165", got.CreatedAt)
		}
		if got.UpdatedAt != base.TimeS(1780832661.25) {
			t.Errorf("UpdatedAt = %v, want 1780832661.25", got.UpdatedAt)
		}
		if got.CreatedAt.AsTime() != time.Date(2026, 6, 7, 11, 44, 20, 165000000, time.UTC) {
			t.Errorf("CreatedAt.AsTime() = %v", got.CreatedAt.AsTime())
		}
	})
}

func TestInitializeResponse(t *testing.T) {
	t.Parallel()

	t.Run("Version", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			userAgent string
			want      string
		}{
			{"caic/0.169.0 (Debian 13.0.0; x86_64) unknown (caic; 1.0.0)", "0.169.0"},
			{"codex_cli_rs/0.164.0", "0.164.0"},
			{"", ""},
		} {
			r := InitializeResponse{UserAgent: tc.userAgent}
			if got := r.Version(); got != tc.want {
				t.Errorf("Version(%q) = %q, want %q", tc.userAgent, got, tc.want)
			}
		}
	})
}
