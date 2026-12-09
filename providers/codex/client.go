// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Package codex implements a genai provider backed by the Codex CLI.
//
// Instead of making HTTP requests directly, it launches `codex app-server` as
// a subprocess and communicates over stdin/stdout using the JSON-RPC 2.0
// protocol.
//
// See https://codex.openai.com/ for Codex CLI documentation.
//
// # Protocol
//
// The provider performs a JSON-RPC handshake (initialize → initialized →
// model/list → thread/start) on each call, then sends a turn/start request
// and reads notifications until turn/completed.
//
// # Session / multi-turn
//
// Each GenSync or GenStream call launches a fresh subprocess. The thread ID is
// always returned inside Reply.Opaque["thread_id"]. When the message history
// contains a previous thread ID, it is automatically picked up: thread/resume
// is used instead of thread/start and only the last user message is sent.
//
// # System prompt
//
// GenOptionText.SystemPrompt is sent as the thread's developer instructions,
// on top of Codex's own base instructions.
//
// # Bare
//
// [genai.ProviderOptionBare] sends config overrides with thread/start and
// thread/resume that disable built-in tools, sub-agents, skills, plugins,
// apps, memories, MCP servers, web search, AGENTS.md, and the environment,
// permissions, and collaboration instructions. GenOptionText.SystemPrompt
// replaces the base instructions, which are empty when it is unset.
// DangerouslySkipPermissions and ExtraArgs still apply. What remains:
//
//   - A model whose catalog entry forces code mode, such as gpt-6-luna, keeps
//     the exec and wait tools. exec nests the tools the catalog lists, such as
//     apply_patch, clock, and the MCP resource tools.
//   - Threads persist under $CODEX_HOME.
package codex

import (
	"bufio"
	"context"
	_ "embed"
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"maps"
	"net/http"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/msgutil"
	"github.com/maruel/genai/scoreboard"
)

//go:embed scoreboard.json
var scoreboardJSON []byte

// Scoreboard for the Codex CLI provider.
func Scoreboard() scoreboard.Score {
	var s scoreboard.Score
	if err := json.Unmarshal(scoreboardJSON, &s, json.RejectUnknownMembers(true)); err != nil {
		panic(fmt.Errorf("failed to unmarshal scoreboard.json: %w", err))
	}
	return s
}

// ProviderOption configures the codex process. It implements
// [genai.ProviderOption].
//
// All fields are opt-in. By default turns run at [ReasoningEffortMedium] and
// Codex fails the call when it requests an approval.
type ProviderOption struct {
	// DangerouslySkipPermissions starts or resumes the thread with approval
	// policy "never" and sandbox "danger-full-access", so shell commands run
	// unsandboxed without approval requests.
	DangerouslySkipPermissions bool
	// ExtraArgs are appended to the `codex app-server` command line, e.g.
	// []string{"-c", "key=value"}. --listen is rejected because the provider
	// owns the stdio transport.
	ExtraArgs []string

	_ struct{}
}

// Validate implements [genai.ProviderOption].
func (p *ProviderOption) Validate() error {
	return msgutil.CheckExtraArgs(p.ExtraArgs, "listen")
}

// callOpts holds the settings of one call.
type callOpts struct {
	systemPrompt    string
	effort          ReasoningEffort
	skipPermissions bool
	bare            bool
}

// parseOpts collects the call settings from the process settings p and opts.
func parseOpts(p *ProviderOption, opts []genai.GenOption) (callOpts, error) {
	co := callOpts{effort: ReasoningEffortMedium, skipPermissions: p.DangerouslySkipPermissions}
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return co, err
	}
	var unsupported []string
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return callOpts{}, err
		}
		switch v := opt.(type) {
		case genai.EffortLevel:
			switch v {
			case "":
			case genai.EffortOff:
				co.effort = ReasoningEffortNone
			case genai.EffortMinimal:
				co.effort = ReasoningEffortMinimal
			case genai.EffortLow:
				co.effort = ReasoningEffortLow
			case genai.EffortMedium:
				co.effort = ReasoningEffortMedium
			case genai.EffortHigh:
				co.effort = ReasoningEffortHigh
			case genai.EffortXHigh:
				co.effort = ReasoningEffortXHigh
			case genai.EffortMax:
				co.effort = ReasoningEffortMax
			default:
				return callOpts{}, &base.ErrNotSupported{Options: []string{"EffortLevel"}}
			}
		case genai.ReasoningOutput:
		case *genai.GenOptionText:
			co.systemPrompt = v.SystemPrompt
			if v.Temperature != 0 {
				unsupported = append(unsupported, "GenOptionText.Temperature")
			}
			if v.TopP != 0 {
				unsupported = append(unsupported, "GenOptionText.TopP")
			}
			if v.MaxTokens != 0 {
				unsupported = append(unsupported, "GenOptionText.MaxTokens")
			}
			if v.TopLogprobs != 0 {
				unsupported = append(unsupported, "GenOptionText.TopLogprobs")
			}
			if v.TopK != 0 {
				unsupported = append(unsupported, "GenOptionText.TopK")
			}
			if len(v.Stop) != 0 {
				unsupported = append(unsupported, "GenOptionText.Stop")
			}
			if v.ReplyAsJSON {
				unsupported = append(unsupported, "GenOptionText.ReplyAsJSON")
			}
			if v.DecodeAs != nil {
				unsupported = append(unsupported, "GenOptionText.DecodeAs")
			}
		case genai.GenOptionSeed:
			unsupported = append(unsupported, "GenOptionSeed")
		case *genai.GenOptionTools:
			unsupported = append(unsupported, "GenOptionTools")
		case *genai.GenOptionWeb:
			unsupported = append(unsupported, "GenOptionWeb")
		default:
			return callOpts{}, fmt.Errorf("unsupported option %T", opt)
		}
	}
	if len(unsupported) != 0 {
		return co, &base.ErrNotSupported{Options: unsupported}
	}
	return co, nil
}

// threadIDKey is the key used in Reply.Opaque to carry thread IDs.
const threadIDKey = "thread_id"

// optOutMethods are notification methods we opt out of during initialization.
// These reduce noise for a text-generation-only use case.
var optOutMethods = []Method{
	MethodCommandTerminalInteract,
	MethodFileChangeOutputDelta,
	MethodFileChangePatchUpdated,
	MethodReasoningSummaryPartAdded,
	MethodReasoningTextDelta,
	MethodPlanDelta,
	MethodTurnDiffUpdated,
	MethodTurnPlanUpdated,
	MethodThreadNameUpdated,
}

func marshalJSONRaw(v any) (jsontext.Value, error) {
	b, err := json.Marshal(v, internal.JSONMarshalOptions)
	if err != nil {
		return nil, err
	}
	return jsontext.Value(b), nil
}

// cmdExecutor is the production executor backed by exec.Cmd.
type cmdExecutor struct{ bin string }

func (e *cmdExecutor) start(ctx context.Context, args []string) (io.WriteCloser, io.ReadCloser, func() error, error) {
	dir, err := os.MkdirTemp("", "genai-codex-*")
	if err != nil {
		return nil, nil, nil, fmt.Errorf("create temp dir: %w", err)
	}
	cmd := exec.CommandContext(ctx, e.bin, args...) //nolint:gosec // The provider option selects the CLI executable; arguments use no shell.
	cmd.Dir = dir
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, nil, nil, errors.Join(fmt.Errorf("stdin pipe: %w", err), os.RemoveAll(dir))
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, nil, nil, errors.Join(fmt.Errorf("stdout pipe: %w", err), os.RemoveAll(dir))
	}
	if err := cmd.Start(); err != nil {
		return nil, nil, nil, errors.Join(fmt.Errorf("start codex: %w", err), os.RemoveAll(dir))
	}
	return stdin, stdout, func() error {
		return errors.Join(cmd.Wait(), os.RemoveAll(dir))
	}, nil
}

// newScanner wraps an io.Reader in a bufio.Scanner sized for large JSON-RPC
// messages (up to 32 MB).
func newScanner(r io.Reader) *bufio.Scanner {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<20), 32<<20) // 1 MB initial, 32 MB max
	return sc
}

// Client is a genai provider that delegates to the local `codex` CLI.
type Client struct {
	base.NotImplemented

	exec           genai.Starter
	starterWrapper genai.ProviderOptionStarterWrapper
	bin            string
	model          string
	opts           ProviderOption
	bare           bool
	binOnce        sync.Once
	binErr         error
}

// New creates a Client for the `codex` CLI.
//
// The binary is located lazily on the first call to GenSync, GenStream, or
// Ping, so New succeeds even when the CLI is not installed, unless a model
// marker requires listing models.
//
// Supported ProviderOptions:
//   - genai.ProviderOptionModel — model ID (e.g. "gpt-6-astra", "gpt-6.1-terra").
//     genai.ModelCheap, genai.ModelGood, and genai.ModelSOTA select the newest
//     luna, terra, or astra model that `model/list` returns.
//   - *ProviderOption — process settings.
//   - genai.ProviderOptionStarterWrapper — intercepts subprocess creation.
//   - genai.ProviderOptionBare — runs codex as a plain model; see the package
//     documentation.
func New(ctx context.Context, opts ...genai.ProviderOption) (*Client, error) {
	c := &Client{}
	var marker genai.ProviderOptionModel
	if err := base.CheckDuplicateProviderOptions(opts); err != nil {
		return nil, err
	}
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return nil, err
		}
		switch v := opt.(type) {
		case genai.ProviderOptionModel:
			switch v {
			case genai.ModelCheap, genai.ModelGood, genai.ModelSOTA:
				marker = v
			default:
				c.model = string(v)
			}
		case *ProviderOption:
			c.opts = *v
		case genai.ProviderOptionStarterWrapper:
			c.starterWrapper = v
		case genai.ProviderOptionBare:
			c.bare = true
		default:
			return nil, fmt.Errorf("unsupported provider option %T", opt)
		}
	}
	if marker != "" {
		models, err := c.ListModels(ctx)
		if err != nil {
			return nil, err
		}
		if c.model, err = msgutil.SelectGPTTier(models, "", marker); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// Close implements [io.Closer]. It currently does nothing.
func (c *Client) Close() error {
	return nil
}

// Name implements [genai.Provider].
func (c *Client) Name() string { return "codex" }

// ModelID implements [genai.Provider].
func (c *Client) ModelID() string { return c.model }

// OutputModalities implements [genai.Provider].
func (c *Client) OutputModalities() genai.Modalities {
	return genai.Modalities{genai.ModalityText}
}

// Capabilities implements [genai.Provider].
func (c *Client) Capabilities() genai.ProviderCapabilities {
	return genai.ProviderCapabilities{}
}

// Scoreboard implements [genai.Provider].
func (c *Client) Scoreboard() scoreboard.Score { return Scoreboard() }

// HTTPClient implements [genai.Provider]. The CLI provider does not use HTTP.
func (c *Client) HTTPClient() *http.Client { return nil }

// Ping implements [genai.ProviderPing] by running `codex --version`.
func (c *Client) Ping(ctx context.Context) error {
	if err := c.ensureBin(); err != nil {
		return err
	}
	cmd := exec.CommandContext(ctx, c.bin, "--version") //nolint:gosec // The provider option selects the CLI executable; arguments use no shell.
	out, err := cmd.Output()
	if err != nil {
		return fmt.Errorf("codex --version: %w", err)
	}
	if !strings.Contains(strings.ToLower(string(out)), "codex") {
		return fmt.Errorf("unexpected codex --version output: %q", string(out))
	}
	return nil
}

// ListModels implements [genai.Provider] by querying the codex app-server's
// model/list RPC. It launches a subprocess, performs the JSON-RPC handshake
// (initialize → initialized → model/list), and returns the live model list.
func (c *Client) ListModels(ctx context.Context) ([]genai.Model, error) {
	if err := c.ensureBin(); err != nil {
		return nil, err
	}
	stdin, stdout, wait, err := c.exec(ctx, []string{"app-server"})
	if err != nil {
		return nil, err
	}
	defer func() {
		_ = stdin.Close()
		_ = wait()
	}()

	sc := newScanner(stdout)
	models, _, err := initAndListModels(stdin, sc)
	if err != nil {
		return nil, err
	}
	out := make([]genai.Model, len(models))
	for i := range models {
		name := models[i].DisplayName
		if name == "" {
			name = models[i].ID
		}
		out[i] = &model{id: models[i].ID, displayName: name}
	}
	return out, nil
}

// GenSync implements [genai.Provider].
func (c *Client) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (r genai.Result, err error) {
	if err := c.ensureBin(); err != nil {
		return genai.Result{}, err
	}
	co, optsErr := parseOpts(&c.opts, opts)
	co.bare = c.bare
	if optsErr != nil {
		if _, ok := errors.AsType[*base.ErrNotSupported](optsErr); !ok {
			return genai.Result{}, optsErr
		}
		defer func() {
			if err == nil {
				err = optsErr
			}
		}()
	}
	userMsg, err := msgutil.LastUserMsg(msgs)
	if err != nil {
		return genai.Result{}, err
	}
	threadID := msgutil.ExtractOpaqueID(msgs, threadIDKey)

	stdin, stdout, wait, err := c.exec(ctx, append([]string{"app-server"}, c.opts.ExtraArgs...))
	if err != nil {
		return genai.Result{}, err
	}
	defer func() {
		_ = stdin.Close()
		err = errors.Join(err, wait())
	}()

	sc := newScanner(stdout)
	newThreadID, err := handshake(stdin, sc, c.model, threadID, &co)
	if err != nil {
		return genai.Result{}, err
	}

	if err := sendTurnStart(stdin, newThreadID, co.effort, &userMsg); err != nil {
		return genai.Result{}, err
	}

	return readTurnSync(sc, newThreadID)
}

// GenStream implements [genai.Provider].
func (c *Client) GenStream(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], finish func() (genai.Result, error)) {
	if err := c.ensureBin(); err != nil {
		return yieldNothing, errFinish(err)
	}
	co, optsErr := parseOpts(&c.opts, opts)
	co.bare = c.bare
	if optsErr != nil {
		if _, ok := errors.AsType[*base.ErrNotSupported](optsErr); !ok {
			return yieldNothing, errFinish(optsErr)
		}
	}
	userMsg, err := msgutil.LastUserMsg(msgs)
	if err != nil {
		return yieldNothing, errFinish(err)
	}
	threadID := msgutil.ExtractOpaqueID(msgs, threadIDKey)

	var (
		result   genai.Result
		finalErr error
	)
	seq := func(yield func(genai.Reply) bool) {
		stdin, stdout, wait, startErr := c.exec(ctx, append([]string{"app-server"}, c.opts.ExtraArgs...))
		if startErr != nil {
			finalErr = startErr
			return
		}
		defer func() {
			_ = stdin.Close()
			finalErr = errors.Join(finalErr, wait())
		}()

		sc := newScanner(stdout)
		newThreadID, hsErr := handshake(stdin, sc, c.model, threadID, &co)
		if hsErr != nil {
			finalErr = hsErr
			return
		}
		if err := sendTurnStart(stdin, newThreadID, co.effort, &userMsg); err != nil {
			finalErr = err
			return
		}

		var (
			replies []genai.Reply
			usage   genai.Usage
		)
		for sc.Scan() {
			var msg JSONRPCMessage
			if err := json.Unmarshal(sc.Bytes(), &msg); err != nil {
				finalErr = fmt.Errorf("decode app-server message: %w", err)
				return
			}
			if msg.IsServerRequest() {
				finalErr = unsupportedServerRequest(&msg)
				return
			}
			if msg.IsResponse() {
				if msg.Error != nil {
					finalErr = jsonRPCError(msg.Error)
					return
				}
				continue
			}
			if msg.Method == "" {
				continue
			}

			switch msg.Method {
			case MethodItemDelta:
				var p AgentMessageDeltaNotification
				if err := internal.UnmarshalJSON(msg.Params, &p); err != nil {
					finalErr = fmt.Errorf("decode %s: %w", msg.Method, err)
					return
				}
				if p.Delta != "" && !yield(genai.Reply{Text: p.Delta}) {
					return
				}
			case MethodReasoningSummaryTextDelta:
				var p ReasoningSummaryTextDeltaNotification
				if err := internal.UnmarshalJSON(msg.Params, &p); err != nil {
					finalErr = fmt.Errorf("decode %s: %w", msg.Method, err)
					return
				}
				if p.Delta != "" && !yield(genai.Reply{Reasoning: p.Delta}) {
					return
				}
			case MethodItemCompleted:
				r, ok, err := parseCompletedItem(msg.Params)
				if err != nil {
					finalErr = fmt.Errorf("decode %s: %w", msg.Method, err)
					return
				}
				if ok {
					replies = append(replies, r)
				}
			case MethodTokenUsageUpdated:
				var p ThreadTokenUsageUpdatedNotification
				if err := internal.UnmarshalJSON(msg.Params, &p); err != nil {
					finalErr = fmt.Errorf("decode %s: %w", msg.Method, err)
					return
				}
				accumulateUsage(&usage, &p.TokenUsage)
			case MethodTurnCompleted:
				var p TurnCompletedNotification
				if err := internal.UnmarshalJSON(msg.Params, &p); err != nil {
					finalErr = fmt.Errorf("decode %s: %w", msg.Method, err)
					return
				}
				if p.Turn.Status == TurnStatusFailed || p.Turn.Status == TurnStatusInterrupted {
					errMsg := "codex turn " + string(p.Turn.Status)
					if p.Turn.Error != nil && p.Turn.Error.Message != "" {
						errMsg = p.Turn.Error.Message
					}
					finalErr = errors.New(errMsg)
					return
				}
				result = buildResult(replies, &usage, newThreadID)
				finalErr = base.ValidateUsage(&result.Usage)
				return
			case MethodErrorNotification:
				var p ErrorNotification
				if err := internal.UnmarshalJSON(msg.Params, &p); err != nil {
					finalErr = fmt.Errorf("decode %s: %w", msg.Method, err)
					return
				}
				if !p.WillRetry {
					if p.Error == nil {
						finalErr = errors.New("codex error notification missing error")
					} else {
						finalErr = fmt.Errorf("codex error: %s", p.Error.Message)
					}
					return
				}
			default:
			}
		}
		if err := sc.Err(); err != nil {
			finalErr = fmt.Errorf("read stdout: %w", err)
		} else {
			finalErr = errors.New("codex exited without turn/completed")
		}
	}
	return seq, func() (genai.Result, error) {
		if finalErr == nil {
			finalErr = optsErr
		}
		return result, finalErr
	}
}

// ensureBin locates the codex binary on first call. Safe for concurrent use.
func (c *Client) ensureBin() error {
	c.binOnce.Do(func() {
		bin, err := exec.LookPath("codex")
		if err != nil {
			if c.starterWrapper == nil {
				c.binErr = fmt.Errorf("codex CLI not found on PATH: %w", err)
				return
			}
			bin = "codex"
		}
		c.bin = bin
		s := genai.Starter((&cmdExecutor{bin: bin}).start)
		if c.starterWrapper != nil {
			s = c.starterWrapper(s)
		}
		c.exec = s
	})
	return c.binErr
}

// initAndListModels performs the JSON-RPC initialize → initialized →
// model/list sequence and returns the model list. nextID is set to the last
// used request ID so the caller can continue numbering.
func initAndListModels(stdin io.Writer, sc *bufio.Scanner) ([]ModelInfo, int64, error) {
	// 1. Send initialize request.
	params, err := marshalJSONRaw(InitializeParams{
		ClientInfo:   ClientInfo{Name: "genai-codex", Title: "genai-codex", Version: "1.0.0"},
		Capabilities: Capabilities{OptOutNotificationMethods: optOutMethods},
	})
	if err != nil {
		return nil, 0, fmt.Errorf("marshal initialize params: %w", err)
	}
	if err := msgutil.WriteNDJSON(stdin, JSONRPCRequest{
		JSONRPC: "2.0",
		ID:      1,
		Method:  RequestInitialize,
		Params:  params,
	}); err != nil {
		return nil, 0, fmt.Errorf("write initialize: %w", err)
	}
	if _, err := readResponse(sc, 1); err != nil {
		return nil, 0, fmt.Errorf("read initialize response: %w", err)
	}

	// 2. Send initialized notification.
	if err := msgutil.WriteNDJSON(stdin, JSONRPCNotification{JSONRPC: "2.0", Method: "initialized"}); err != nil {
		return nil, 0, fmt.Errorf("write initialized: %w", err)
	}

	// 3. Fetch every model-list page.
	var models []ModelInfo
	var cursor string
	nextID := int64(2)
	for {
		params, err = marshalJSONRaw(ModelListParams{Cursor: cursor})
		if err != nil {
			return nil, 0, fmt.Errorf("marshal model/list params: %w", err)
		}
		if err := msgutil.WriteNDJSON(stdin, JSONRPCRequest{JSONRPC: "2.0", ID: nextID, Method: RequestModelList, Params: params}); err != nil {
			return nil, 0, fmt.Errorf("write model/list: %w", err)
		}
		mlData, err := readResponse(sc, nextID)
		if err != nil {
			return nil, 0, fmt.Errorf("read model/list response: %w", err)
		}
		var result ModelListResponse
		if err := internal.UnmarshalJSON(mlData, &result); err != nil {
			return nil, 0, fmt.Errorf("parse model/list result: %w", err)
		}
		models = append(models, result.Data...)
		if result.NextCursor == "" {
			return models, nextID, nil
		}
		if result.NextCursor == cursor {
			return nil, 0, fmt.Errorf("model/list repeated cursor %q", cursor)
		}
		cursor = result.NextCursor
		nextID++
	}
}

// bareConfig holds the config overrides that strip codex's agent harness. Keys
// are dotted paths, as with `codex -c`.
var bareConfig = map[string]jsontext.Value{
	"agents.enabled":                                jsontext.Value("false"),
	"features.apply_patch_freeform":                 jsontext.Value("false"),
	"features.apps":                                 jsontext.Value("false"),
	"features.code_mode":                            jsontext.Value("false"),
	"features.default_mode_request_user_input":      jsontext.Value("false"),
	"features.goals":                                jsontext.Value("false"),
	"features.image_generation":                     jsontext.Value("false"),
	"features.js_repl":                              jsontext.Value("false"),
	"features.memories":                             jsontext.Value("false"),
	"features.multi_agent":                          jsontext.Value("false"),
	"features.multi_agent_v2":                       jsontext.Value("false"),
	"features.plugins":                              jsontext.Value("false"),
	"features.request_permissions_tool":             jsontext.Value("false"),
	"features.shell_tool":                           jsontext.Value("false"),
	"features.sleep_tool":                           jsontext.Value("false"),
	"features.tool_search":                          jsontext.Value("false"),
	"features.unified_exec":                         jsontext.Value("false"),
	"features.view_image":                           jsontext.Value("false"),
	"include_apps_instructions":                     jsontext.Value("false"),
	"include_collaboration_mode_instructions":       jsontext.Value("false"),
	"include_environment_context":                   jsontext.Value("false"),
	"include_permissions_instructions":              jsontext.Value("false"),
	"mcp_servers":                                   jsontext.Value("{}"),
	"project_doc_max_bytes":                         jsontext.Value("0"),
	"skills.bundled.enabled":                        jsontext.Value("false"),
	"skills.include_instructions":                   jsontext.Value("false"),
	"tools.experimental_request_user_input.enabled": jsontext.Value("false"),
	"web_search":                                    jsontext.Value(`"disabled"`),
}

// handshake performs the JSON-RPC initialize → initialized → model/list →
// thread/start (or thread/resume) sequence. Returns the thread ID.
func handshake(stdin io.Writer, sc *bufio.Scanner, mdl, resumeThreadID string, co *callOpts) (string, error) {
	_, nextID, err := initAndListModels(stdin, sc)
	if err != nil {
		return "", err
	}
	var approval jsontext.Value
	var sandbox SandboxMode
	if co.skipPermissions {
		approval, sandbox = jsontext.Value(`"never"`), SandboxModeDangerFullAccess
	}
	developer := co.systemPrompt
	var config map[string]jsontext.Value
	if co.bare {
		// The system prompt replaces the base instructions instead.
		developer = ""
		instructions, err := json.Marshal(co.systemPrompt, internal.JSONMarshalOptions)
		if err != nil {
			return "", err
		}
		config = make(map[string]jsontext.Value, len(bareConfig)+1)
		maps.Copy(config, bareConfig)
		config["instructions"] = instructions
	}

	// Send thread/start or thread/resume.
	var threadReq JSONRPCRequest
	if resumeThreadID != "" {
		params, err := marshalJSONRaw(ThreadResumeParams{
			ThreadID:              resumeThreadID,
			ApprovalPolicy:        approval,
			Sandbox:               sandbox,
			DeveloperInstructions: developer,
			Config:                config,
		})
		if err != nil {
			return "", fmt.Errorf("marshal thread/resume params: %w", err)
		}
		threadReq = JSONRPCRequest{
			JSONRPC: "2.0",
			ID:      nextID + 1,
			Method:  RequestThreadResume,
			Params:  params,
		}
	} else {
		params, err := marshalJSONRaw(ThreadStartParams{
			Model:                 mdl,
			ApprovalPolicy:        approval,
			Sandbox:               sandbox,
			DeveloperInstructions: developer,
			Config:                config,
		})
		if err != nil {
			return "", fmt.Errorf("marshal thread/start params: %w", err)
		}
		threadReq = JSONRPCRequest{
			JSONRPC: "2.0",
			ID:      nextID + 1,
			Method:  RequestThreadStart,
			Params:  params,
		}
	}
	if err := msgutil.WriteNDJSON(stdin, threadReq); err != nil {
		return "", fmt.Errorf("write thread/start: %w", err)
	}
	respData, err := readResponse(sc, nextID+1)
	if err != nil {
		return "", fmt.Errorf("read thread/start response: %w", err)
	}

	var id string
	if resumeThreadID != "" {
		var result ThreadResumeResponse
		if err := internal.UnmarshalJSON(respData, &result); err != nil {
			return "", fmt.Errorf("parse thread/resume result: %w", err)
		}
		id = result.Thread.ID
	} else {
		var result ThreadStartResponse
		if err := internal.UnmarshalJSON(respData, &result); err != nil {
			return "", fmt.Errorf("parse thread/start result: %w", err)
		}
		id = result.Thread.ID
	}
	if id == "" {
		if resumeThreadID != "" {
			return resumeThreadID, nil
		}
		return "", errors.New("thread/start response missing thread.id")
	}
	return id, nil
}

// readResponse reads lines from the scanner until a JSON-RPC response (has
// "id" field) is found. Notifications are skipped.
func readResponse(sc *bufio.Scanner, expectedID int64) (jsontext.Value, error) {
	for sc.Scan() {
		var msg JSONRPCMessage
		if err := json.Unmarshal(sc.Bytes(), &msg); err != nil {
			return nil, fmt.Errorf("decode app-server message: %w", err)
		}
		if msg.IsServerRequest() {
			return nil, unsupportedServerRequest(&msg)
		}
		if !msg.IsResponse() {
			continue // Skip notifications during handshake.
		}
		if string(msg.ID) != strconv.FormatInt(expectedID, 10) {
			return nil, fmt.Errorf("unexpected JSON-RPC response id %s; want %d", msg.ID, expectedID)
		}
		if msg.Error != nil {
			return nil, jsonRPCError(msg.Error)
		}
		return msg.Result, nil
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("read response: %w", err)
	}
	return nil, errors.New("codex exited during handshake")
}

func unsupportedServerRequest(msg *JSONRPCMessage) error {
	return fmt.Errorf("unsupported server request %q (id %s)", msg.Method, msg.ID)
}

func jsonRPCError(err *JSONRPCError) error {
	return fmt.Errorf("JSON-RPC error %d: %s", err.Code, err.Message)
}

// sendTurnStart sends a turn/start JSON-RPC request with the user message.
func sendTurnStart(stdin io.Writer, threadID string, effort ReasoningEffort, msg *genai.Message) error {
	input, err := msgToTurnInput(msg)
	if err != nil {
		return err
	}
	params, err := marshalJSONRaw(TurnStartParams{ThreadID: threadID, Input: input, Effort: effort})
	if err != nil {
		return fmt.Errorf("marshal turn/start params: %w", err)
	}
	return msgutil.WriteNDJSON(stdin, JSONRPCRequest{
		JSONRPC: "2.0",
		ID:      100, // Arbitrary; we don't wait for this response.
		Method:  RequestTurnStart,
		Params:  params,
	})
}

// msgToTurnInput converts a genai.Message to turn/start input items.
func msgToTurnInput(msg *genai.Message) ([]TurnInput, error) {
	var items []TurnInput
	for i := range msg.Requests {
		req := &msg.Requests[i]
		if req.Text != "" {
			items = append(items, TurnInput{Type: TurnInputTypeText, Text: req.Text})
		}
		if !req.Doc.IsZero() {
			blk, err := docToTurnInput(req.Doc)
			if err != nil {
				return nil, err
			}
			items = append(items, blk)
		}
	}
	if len(items) == 0 {
		return nil, errors.New("user message has no content")
	}
	return items, nil
}

// docToTurnInput converts a genai.Doc to a TurnInput for the codex CLI.
// Text documents are sent inline; images are sent as data URLs.
func docToTurnInput(doc genai.Doc) (TurnInput, error) {
	if doc.URL != "" {
		return TurnInput{Type: TurnInputTypeImage, URL: doc.URL}, nil
	}
	mimeType, data, err := doc.Read(10 * 1024 * 1024)
	if err != nil {
		return TurnInput{}, fmt.Errorf("read doc: %w", err)
	}
	if strings.HasPrefix(mimeType, "text/") {
		return TurnInput{Type: TurnInputTypeText, Text: string(data)}, nil
	}
	if !strings.HasPrefix(mimeType, "image/") {
		return TurnInput{}, fmt.Errorf("unsupported doc MIME type %q for codex (text and images only)", mimeType)
	}
	dataURL := "data:" + mimeType + ";base64," + base64.StdEncoding.EncodeToString(data)
	return TurnInput{Type: TurnInputTypeImage, URL: dataURL}, nil
}

// readTurnSync reads notifications from the scanner until turn/completed.
func readTurnSync(sc *bufio.Scanner, threadID string) (genai.Result, error) {
	var (
		replies []genai.Reply
		usage   genai.Usage
	)
	for sc.Scan() {
		var msg JSONRPCMessage
		if err := json.Unmarshal(sc.Bytes(), &msg); err != nil {
			return genai.Result{}, fmt.Errorf("decode app-server message: %w", err)
		}
		if msg.IsServerRequest() {
			return genai.Result{}, unsupportedServerRequest(&msg)
		}
		if msg.IsResponse() {
			if msg.Error != nil {
				return genai.Result{}, jsonRPCError(msg.Error)
			}
			continue
		}
		if msg.Method == "" {
			continue
		}

		switch msg.Method {
		case MethodItemCompleted:
			r, ok, err := parseCompletedItem(msg.Params)
			if err != nil {
				return genai.Result{}, fmt.Errorf("decode %s: %w", msg.Method, err)
			}
			if ok {
				replies = append(replies, r)
			}
		case MethodTokenUsageUpdated:
			var p ThreadTokenUsageUpdatedNotification
			if err := internal.UnmarshalJSON(msg.Params, &p); err != nil {
				return genai.Result{}, fmt.Errorf("decode %s: %w", msg.Method, err)
			}
			accumulateUsage(&usage, &p.TokenUsage)
		case MethodTurnCompleted:
			var p TurnCompletedNotification
			if err := internal.UnmarshalJSON(msg.Params, &p); err != nil {
				return genai.Result{}, fmt.Errorf("decode %s: %w", msg.Method, err)
			}
			if p.Turn.Status == TurnStatusFailed || p.Turn.Status == TurnStatusInterrupted {
				errMsg := "codex turn " + string(p.Turn.Status)
				if p.Turn.Error != nil && p.Turn.Error.Message != "" {
					errMsg = p.Turn.Error.Message
				}
				return genai.Result{}, errors.New(errMsg)
			}
			r := buildResult(replies, &usage, threadID)
			return r, base.ValidateUsage(&r.Usage)
		case MethodErrorNotification:
			var p ErrorNotification
			if err := internal.UnmarshalJSON(msg.Params, &p); err != nil {
				return genai.Result{}, fmt.Errorf("decode %s: %w", msg.Method, err)
			}
			if !p.WillRetry {
				if p.Error == nil {
					return genai.Result{}, errors.New("codex error notification missing error")
				}
				return genai.Result{}, fmt.Errorf("codex error: %s", p.Error.Message)
			}
		default:
		}
	}
	if err := sc.Err(); err != nil {
		return genai.Result{}, fmt.Errorf("read stdout: %w", err)
	}
	return genai.Result{}, errors.New("codex exited without turn/completed")
}

// parseCompletedItem extracts a Reply from an item/completed notification if
// the item is an agentMessage or reasoning. Returns nil for other item types.
func parseCompletedItem(params jsontext.Value) (genai.Reply, bool, error) {
	var p ItemCompletedNotification
	if err := internal.UnmarshalJSON(params, &p); err != nil {
		return genai.Reply{}, false, err
	}
	var h ItemHeader
	if err := json.Unmarshal(p.Item, &h); err != nil {
		return genai.Reply{}, false, err
	}
	switch h.Type {
	case ItemTypeAgentMessage:
		var item AgentMessageItem
		if err := internal.UnmarshalJSON(p.Item, &item); err != nil {
			return genai.Reply{}, false, err
		}
		if item.Text == "" {
			return genai.Reply{}, false, nil
		}
		return genai.Reply{Text: item.Text}, true, nil
	case ItemTypeReasoning:
		var item ReasoningItem
		if err := internal.UnmarshalJSON(p.Item, &item); err != nil {
			return genai.Reply{}, false, err
		}
		if len(item.Summary) == 0 {
			return genai.Reply{}, false, nil
		}
		return genai.Reply{Reasoning: strings.Join(item.Summary, "\n")}, true, nil
	default:
	}
	return genai.Reply{}, false, nil
}

// accumulateUsage adds the incremental (Last) token usage into the running total.
func accumulateUsage(usage *genai.Usage, tu *ThreadTokenUsage) {
	var last genai.Usage
	tu.Last.To(&last)
	usage.Add(&last)
	if tu.ModelContextWindow != nil {
		usage.ContextWindow = *tu.ModelContextWindow
	}
	usage.ContextTokens = tu.Last.TotalTokens
}

// buildResult constructs a genai.Result from collected replies, usage, and
// thread ID.
func buildResult(replies []genai.Reply, usage *genai.Usage, threadID string) genai.Result {
	usage.FinishReason = genai.FinishedStop
	r := genai.Result{Usage: *usage}
	r.Replies = append(r.Replies, replies...)
	if threadID != "" {
		r.Replies = append(r.Replies, genai.Reply{
			Opaque: map[string]any{threadIDKey: threadID},
		})
	}
	return r
}

// yieldNothing is an empty iterator used for early error returns in GenStream.
func yieldNothing(func(genai.Reply) bool) {}

// errFinish returns a finish function that always returns the given error.
func errFinish(err error) func() (genai.Result, error) {
	return func() (genai.Result, error) { return genai.Result{}, err }
}

// model is the genai.Model implementation for Codex models.
type model struct {
	id          string
	displayName string
}

func (m *model) GetID() string  { return m.id }
func (m *model) String() string { return m.displayName }
func (m *model) Context() int64 { return 200_000 }

// Compile-time interface checks.
var (
	_ genai.Provider     = (*Client)(nil)
	_ genai.ProviderPing = (*Client)(nil)
)
