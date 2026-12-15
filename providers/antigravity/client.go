// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Package antigravity implements a genai provider backed by the Google
// Antigravity CLI (`agy`).
//
// Instead of making HTTP requests directly, it launches `agy acp` as a
// subprocess and communicates over stdin/stdout using the ACP (Agent Client
// Protocol) JSON-RPC 2.0 protocol.
//
// Install the CLI with:
//
//	curl -fsSL https://antigravity.google/cli/install.sh | bash
//
// then run `agy` once interactively to sign in.
//
// # Side effects
//
// agy exposes its built-in agent tools (file edits, shell commands, web
// search, browser). By default the provider rejects permission requests;
// [ProviderOption.DangerouslySkipPermissions] auto-approves them all. The
// provider runs each subprocess in a fresh empty temporary directory, removed
// after the call, to contain workspace writes.
//
// # Sign-in storage
//
// agy keeps its Google sign-in in the OS keyring unless it detects an SSH
// session, a container, a missing D-Bus session bus, Termux, or WSL; then it
// uses the file ~/.gemini/antigravity-cli/antigravity-oauth-token. After each
// keyring save, such as an hourly token refresh, agy deletes that file. That
// signs out every agy process that can only read the file, such as containers
// that mount the host's ~/.gemini. The provider therefore sets SSH_CONNECTION,
// unless it is already set, so agy uses the file.
// [ProviderOption.KeyringTokenStorage] keeps agy's own choice.
//
// # Session / multi-turn
//
// Each GenSync or GenStream call launches a fresh subprocess. agy persists
// every conversation under ~/.gemini/antigravity-cli and has no flag to
// disable it. The session ID is returned in Reply.Opaque["session_id"]. When
// the message history contains a previous session ID (or a legacy
// "conversation_id"), the provider resumes it via session/resume and sends
// only the last user message.
//
// # System prompt
//
// agy has no system prompt flag. For GenOptionText.SystemPrompt, the provider
// writes a custom agent to .agents/agents/genai.md in the temporary workspace
// and selects it with --agent genai. Consequences:
//
//   - The prompt replaces the default agent's own prompt. agy keeps its default
//     prompt sections and built-in tools; genai.ProviderOptionBare removes
//     them.
//   - agy binds the agent when a conversation starts and ignores --agent when
//     resuming one. A resumed conversation keeps the system prompt of its first
//     turn; a different or removed SystemPrompt on a later turn has no effect.
//   - An --agent flag in ProviderOption.ExtraArgs overrides the generated
//     agent, and the system prompt is ignored.
//
// # Bare
//
// [genai.ProviderOptionBare] always selects the generated agent and sets its
// excludeDefaultComponents, with an empty prompt when GenOptionText.SystemPrompt
// is unset. agy then drops its default prompt sections, built-in tools, and
// global rules such as ~/.gemini/AGENTS.md. What remains:
//
//   - The manage_task tool, which agy grants every custom agent.
//   - agy persists every conversation under ~/.gemini/antigravity-cli.
//   - Like the system prompt, bare mode binds when a conversation starts.
package antigravity

import (
	"bytes"
	"cmp"
	"context"
	_ "embed"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/maruel/genai"
	"github.com/maruel/genai/acp"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/cli"
	"github.com/maruel/genai/internal/msgutil"
	"github.com/maruel/genai/scoreboard"
)

//go:embed scoreboard.json
var scoreboardJSON []byte

// Scoreboard for the Antigravity CLI provider.
func Scoreboard() scoreboard.Score {
	var s scoreboard.Score
	if err := json.Unmarshal(scoreboardJSON, &s, json.RejectUnknownMembers(true)); err != nil {
		panic(fmt.Errorf("failed to unmarshal scoreboard.json: %w", err))
	}
	return s
}

// Mode is an agent execution mode accepted by ACP's [ConfigOptionMode] configuration option.
type Mode string

// Agent execution modes.
const (
	ModeAcceptEdits Mode = "accept-edits"
	ModePlan        Mode = "plan"
)

// Known agy ACP authentication methods advertised by initialize.
const (
	AuthMethodAgentPlatform acp.AuthMethodID = "agent-platform"
	AuthMethodGeminiAPIKey  acp.AuthMethodID = "gemini-api-key"
	AuthMethodOAuthBusiness acp.AuthMethodID = "oauth-business"
	AuthMethodOAuthPersonal acp.AuthMethodID = "oauth-personal"
)

// ProviderOption configures the agy ACP process. It implements
// [genai.ProviderOption].
//
// All fields are opt-in. By default agy runs with its default mode, permission
// requests rejected, and no terminal sandbox.
type ProviderOption struct {
	// DangerouslySkipPermissions auto-approves every tool permission request
	// (--dangerously-skip-permissions), including shell commands and file
	// access outside the temporary workspace.
	DangerouslySkipPermissions bool
	// ExtraArgs are appended to the `agy acp` command line after the provider's
	// flags. A repeated flag overrides the earlier value; --agent overrides the
	// agent that carries GenOptionText.SystemPrompt.
	ExtraArgs []string
	// Mode sets the ACP session execution mode.
	Mode Mode
	// Sandbox runs terminal commands with restrictions (--sandbox).
	Sandbox bool
	// KeyringTokenStorage lets agy keep its sign-in in the OS keyring. By
	// default the provider makes agy use the token file instead; see the
	// package documentation.
	KeyringTokenStorage bool

	_ struct{}
}

// Validate implements [genai.ProviderOption].
func (p *ProviderOption) Validate() error {
	switch p.Mode {
	case "", ModeAcceptEdits, ModePlan:
	default:
		return fmt.Errorf("ProviderOption.Mode: invalid mode %q; must be one of accept-edits, plan", p.Mode)
	}
	return msgutil.CheckExtraArgs(p.ExtraArgs, "login", "stdio", "worker")
}

// Client is a genai provider that delegates to the local `agy acp` CLI.
type Client struct {
	base.NotImplemented

	starterWrapper genai.ProviderOptionStarterWrapper
	bare           bool
	model          string
	opts           ProviderOption
	// env holds "KEY=value" entries added to every agy process's inherited
	// environment.
	env []string

	binOnce sync.Once
	binErr  error
	bin     string
}

// New creates a Client for the `agy` CLI over ACP.
//
// The binary is located lazily, so New succeeds even when the CLI is not
// installed, unless a model marker requires listing models.
//
// Supported ProviderOptions:
//   - genai.ProviderOptionModel — model ID as listed by `agy acp`, e.g.
//     "gemini-4-neon" (or a suffixed ID like "gemini-4-neon-low"). Without one,
//     agy uses its default model. genai.ModelCheap, genai.ModelGood, and
//     genai.ModelSOTA select the preferred hydrogen, carbon, or neon Gemini
//     model (falling back to flash/pro on older catalogs).
//   - *ProviderOption — process settings.
//   - genai.ProviderOptionBare — runs a custom agent without agy's default
//     prompt sections, built-in tools, or global rules. See the package
//     documentation.
//   - genai.ProviderOptionStarterWrapper — intercepts subprocess creation.
func New(ctx context.Context, opts ...genai.ProviderOption) (*Client, error) {
	if err := base.CheckDuplicateProviderOptions(opts); err != nil {
		return nil, err
	}
	c := &Client{}
	var marker genai.ProviderOptionModel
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
		case genai.ProviderOptionBare:
			c.bare = true
		case genai.ProviderOptionStarterWrapper:
			c.starterWrapper = v
		default:
			return nil, fmt.Errorf("unsupported provider option %T", opt)
		}
	}
	if !c.opts.KeyringTokenStorage && os.Getenv("SSH_CONNECTION") == "" {
		// agy then detects an SSH session and stores its sign-in in the token
		// file rather than the OS keyring.
		c.env = []string{"SSH_CONNECTION=127.0.0.1 0 127.0.0.1 0"}
	}
	if marker != "" {
		models, err := c.listModels(ctx)
		if err != nil {
			return nil, err
		}
		if c.model, err = selectModel(models, marker); err != nil {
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
func (c *Client) Name() string { return "antigravity" }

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

// Ping implements [genai.ProviderPing] by running `agy --version`.
func (c *Client) Ping(ctx context.Context) error {
	if err := c.ensureBin(); err != nil {
		return err
	}
	cmd := exec.CommandContext(ctx, c.bin, "--version") //nolint:gosec // The provider option selects the CLI executable; arguments use no shell.
	cmd.Env = append(os.Environ(), c.env...)
	out, err := cmd.Output()
	if err != nil {
		return fmt.Errorf("agy --version: %w", err)
	}
	if len(bytes.TrimSpace(out)) == 0 {
		return errors.New("agy --version returned empty output")
	}
	return nil
}

// ListModels implements [genai.Provider] by querying `agy acp`'s model selector.
func (c *Client) ListModels(ctx context.Context) ([]genai.Model, error) {
	models, err := c.listModels(ctx)
	if err != nil {
		return nil, err
	}
	out := make([]genai.Model, len(models))
	for i := range models {
		out[i] = &models[i]
	}
	return out, nil
}

// GenSync implements [genai.Provider].
func (c *Client) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (r genai.Result, err error) {
	if err := c.ensureBin(); err != nil {
		return genai.Result{}, err
	}
	co, optsErr := parseOpts(opts)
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
	req := c.sessionRequest(msgs, &co)

	stdin, stdout, wait, cwd, err := c.start(ctx, &co)
	if err != nil {
		return genai.Result{}, err
	}
	defer func() {
		_ = stdin.Close()
		err = errors.Join(err, wait())
	}()

	s, err := acp.Handshake(stdin, stdout, acpOptions(cwd), req)
	if err != nil {
		return genai.Result{}, wrapACP(err)
	}
	promptID, err := s.SendPrompt(&userMsg)
	if err != nil {
		return genai.Result{}, wrapACP(err)
	}
	r, err = s.ReadTurn(promptID, c.opts.DangerouslySkipPermissions, func(string, string) bool { return true })
	return r, wrapACP(err)
}

// GenStream implements [genai.Provider].
func (c *Client) GenStream(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], finish func() (genai.Result, error)) {
	if err := c.ensureBin(); err != nil {
		return yieldNothing, errFinish(err)
	}
	co, optsErr := parseOpts(opts)
	if optsErr != nil {
		if _, ok := errors.AsType[*base.ErrNotSupported](optsErr); !ok {
			return yieldNothing, errFinish(optsErr)
		}
	}
	userMsg, err := msgutil.LastUserMsg(msgs)
	if err != nil {
		return yieldNothing, errFinish(err)
	}
	req := c.sessionRequest(msgs, &co)

	var (
		result   genai.Result
		finalErr error
	)
	seq := func(yield func(genai.Reply) bool) {
		stdin, stdout, wait, cwd, startErr := c.start(ctx, &co)
		if startErr != nil {
			finalErr = startErr
			return
		}
		defer func() {
			_ = stdin.Close()
			finalErr = errors.Join(finalErr, wait())
		}()

		s, hsErr := acp.Handshake(stdin, stdout, acpOptions(cwd), req)
		if hsErr != nil {
			finalErr = wrapACP(hsErr)
			return
		}
		promptID, err := s.SendPrompt(&userMsg)
		if err != nil {
			finalErr = wrapACP(err)
			return
		}

		var readErr error
		result, readErr = s.ReadTurn(promptID, c.opts.DangerouslySkipPermissions, func(text, reasoning string) bool {
			if text != "" && !yield(genai.Reply{Text: text}) {
				return false
			}
			if reasoning != "" && !yield(genai.Reply{Reasoning: reasoning}) {
				return false
			}
			return true
		})
		finalErr = wrapACP(readErr)
	}
	return seq, func() (genai.Result, error) {
		if finalErr == nil {
			finalErr = optsErr
		}
		return result, finalErr
	}
}

// conversationIDKey is the legacy Reply.Opaque key from stream-json sessions.
const conversationIDKey = "conversation_id"

// callOpts holds per-call options parsed from the GenOption slice.
type callOpts struct {
	effort       Effort
	systemPrompt string
}

type unsupportedCheck struct {
	name  string
	isSet bool
}

// parseOpts validates and collects per-call options.
//
// It returns a *base.ErrNotSupported alongside valid callOpts when an option
// is ignored, so the call can proceed.
func parseOpts(opts []genai.GenOption) (callOpts, error) {
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return callOpts{}, err
	}
	var co callOpts
	var unsupported []string
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return callOpts{}, err
		}
		switch v := opt.(type) {
		case genai.EffortLevel:
			switch v {
			case "":
			case genai.EffortOff, genai.EffortMinimal, genai.EffortLow:
				co.effort = EffortLow
			case genai.EffortMedium:
				co.effort = EffortMedium
			case genai.EffortHigh:
				co.effort = EffortHigh
			case genai.EffortXHigh, genai.EffortMax:
				co.effort = EffortXHigh
			default:
				return callOpts{}, &base.ErrNotSupported{Options: []string{"EffortLevel"}}
			}
		case genai.ReasoningOutput:
		case *genai.GenOptionText:
			co.systemPrompt = v.SystemPrompt
			for _, f := range []unsupportedCheck{
				{"GenOptionText.DecodeAs", v.DecodeAs != nil},
				{"GenOptionText.MaxTokens", v.MaxTokens != 0},
				{"GenOptionText.ReplyAsJSON", v.ReplyAsJSON},
				{"GenOptionText.Stop", len(v.Stop) != 0},
				{"GenOptionText.Temperature", v.Temperature != 0},
				{"GenOptionText.TopK", v.TopK != 0},
				{"GenOptionText.TopLogprobs", v.TopLogprobs != 0},
				{"GenOptionText.TopP", v.TopP != 0},
			} {
				if f.isSet {
					unsupported = append(unsupported, f.name)
				}
			}
		default:
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}
	if len(unsupported) != 0 {
		return co, &base.ErrNotSupported{Options: unsupported}
	}
	return co, nil
}

// ensureBin locates the agy binary on first call. Safe for concurrent use.
func (c *Client) ensureBin() error {
	c.binOnce.Do(func() {
		bin, err := exec.LookPath("agy")
		if err != nil {
			if c.starterWrapper == nil {
				c.binErr = fmt.Errorf("agy CLI not found on PATH: %w", err)
				return
			}
			// A wrapper (e.g. test replay) may never call the inner starter.
			bin = "agy"
		}
		c.bin = bin
	})
	return c.binErr
}

// agentName names the custom agent that carries GenOptionText.SystemPrompt.
const agentName = "genai"

// start launches `agy acp` in a fresh empty temporary workspace, removed by
// wait. A custom agent is written when systemPrompt or bare mode is active.
func (c *Client) start(ctx context.Context, co *callOpts) (in io.WriteCloser, out io.ReadCloser, stop func() error, cwd string, err error) {
	dir, err := os.MkdirTemp("", "genai-antigravity-*")
	if err != nil {
		return nil, nil, nil, "", fmt.Errorf("create temp dir: %w", err)
	}
	if ag := c.agent(co); ag != nil {
		if err := writeAgent(dir, ag); err != nil {
			return nil, nil, nil, "", errors.Join(err, os.RemoveAll(dir))
		}
	}
	s := cli.NewStarter(c.bin, dir, c.env)
	if c.starterWrapper != nil {
		s = c.starterWrapper(s)
	}
	stdin, stdout, wait, err := s(ctx, c.args(co))
	if err != nil {
		return nil, nil, nil, "", errors.Join(err, os.RemoveAll(dir))
	}
	return stdin, stdout, func() error {
		return errors.Join(wait(), os.RemoveAll(dir))
	}, dir, nil
}

func (c *Client) args(co *callOpts) []string {
	args := []string{"acp"}
	if c.customAgent(co) {
		args = append(args, "--agent", agentName)
	}
	if c.opts.DangerouslySkipPermissions {
		args = append(args, "--dangerously-skip-permissions")
	}
	if c.opts.Sandbox {
		args = append(args, "--sandbox")
	}
	return append(args, c.opts.ExtraArgs...)
}

// customAgent reports whether a call selects the custom agent agentName.
func (c *Client) customAgent(co *callOpts) bool {
	return co != nil && (co.systemPrompt != "" || c.bare)
}

// agent returns the custom agent definition for a call, or nil when the call
// uses agy's default agent.
func (c *Client) agent(co *callOpts) []byte {
	if !c.customAgent(co) {
		return nil
	}
	b := []byte("---\nname: " + agentName + "\n" +
		"description: genai\n" +
		"mainAgent: true\n" +
		"subagent: false\n")
	if c.bare {
		b = append(b, "excludeDefaultComponents: true\n"...)
	}
	b = append(b, "---\n\n"...)
	return append(b, co.systemPrompt+"\n"...)
}

// writeAgent writes the agent definition b as agentName into the workspace dir.
func writeAgent(dir string, b []byte) error {
	agents := filepath.Join(dir, ".agents", "agents")
	if err := os.MkdirAll(agents, 0o700); err != nil {
		return fmt.Errorf("create agents dir: %w", err)
	}
	if err := os.WriteFile(filepath.Join(agents, agentName+".md"), b, 0o600); err != nil {
		return fmt.Errorf("write agent: %w", err)
	}
	return nil
}

func (c *Client) listModels(ctx context.Context) ([]Model, error) {
	if err := c.ensureBin(); err != nil {
		return nil, err
	}
	stdin, stdout, wait, cwd, err := c.start(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer func() {
		_ = stdin.Close()
		_ = wait()
	}()
	s, err := acp.Handshake(stdin, stdout, acpOptions(cwd), acp.SessionRequest{})
	if err != nil {
		return nil, wrapACP(err)
	}
	choices := s.ModelChoices()
	out := make([]Model, 0, len(choices))
	for _, ch := range choices {
		name := ch.Name
		if name == "" {
			name = ch.Value
		}
		out = append(out, Model{ID: ch.Value, Label: name})
	}
	return out, nil
}

// selectModel picks the newest model matching marker. It prefers the Gemini 4
// tier names (hydrogen/carbon/neon) and falls back to flash/pro on older
// catalogs.
func selectModel(models []Model, marker genai.ProviderOptionModel) (string, error) {
	tiers := []string{"hydrogen", "flash"}
	switch marker {
	case genai.ModelGood:
		tiers = []string{"carbon", "flash"}
	case genai.ModelSOTA:
		tiers = []string{"neon", "pro"}
	default:
	}
	for _, tier := range tiers {
		var best string
		var bestVer [2]int
		for i := range models {
			baseID, _ := splitModelEffort(models[i].ID)
			ver, ok := parseGeminiTier(baseID, tier)
			if ok && (best == "" || cmp.Or(cmp.Compare(ver[0], bestVer[0]), cmp.Compare(ver[1], bestVer[1])) > 0) {
				best, bestVer = models[i].ID, ver
			}
		}
		if best != "" {
			return best, nil
		}
	}
	return "", fmt.Errorf("no gemini model matching %s", marker)
}

// parseGeminiTier returns the version of a "gemini-<major>[.<minor>]-<tier>" ID.
func parseGeminiTier(id, tier string) ([2]int, bool) {
	rest, ok := strings.CutPrefix(id, "gemini-")
	if !ok {
		return [2]int{}, false
	}
	rest, ok = strings.CutSuffix(rest, "-"+tier)
	if !ok {
		return [2]int{}, false
	}
	majorStr, minorStr, hasMinor := strings.Cut(rest, ".")
	major, err := strconv.Atoi(majorStr)
	if err != nil {
		return [2]int{}, false
	}
	minor := 0
	if hasMinor {
		minor, err = strconv.Atoi(minorStr)
		if err != nil {
			return [2]int{}, false
		}
	}
	return [2]int{major, minor}, true
}

// splitModelEffort strips a trailing ACP effort suffix from id.
func splitModelEffort(id string) (model string, effort Effort) {
	for _, e := range []Effort{EffortXHigh, EffortHigh, EffortMedium, EffortLow} {
		if m, ok := strings.CutSuffix(id, "-"+string(e)); ok {
			return m, e
		}
	}
	return id, ""
}

func (c *Client) sessionRequest(msgs genai.Messages, co *callOpts) acp.SessionRequest {
	model, effort := splitModelEffort(c.model)
	if co.effort != "" {
		effort = co.effort
	}
	resumeID := msgutil.ExtractOpaqueID(msgs, acp.SessionIDKey)
	if resumeID == "" {
		resumeID = msgutil.ExtractOpaqueID(msgs, conversationIDKey)
	}
	return acp.SessionRequest{
		Model:           model,
		Effort:          string(effort),
		Mode:            string(c.opts.Mode),
		ResumeSessionID: resumeID,
	}
}

func acpOptions(cwd string) *acp.Options {
	return &acp.Options{
		ClientName:    "genai-antigravity",
		ClientVersion: "1.0.0",
		Cwd:           cwd,
		AuthMethod:    AuthMethodOAuthPersonal,
		ResumeMethod:  acp.MethodSessionResume,
		ModelID:       acp.ConfigOptionModel,
		EffortID:      ConfigOptionEffort,
		ModeID:        ConfigOptionMode,
	}
}

func wrapACP(err error) error {
	if err == nil {
		return nil
	}
	return fmt.Errorf("antigravity: %w", err)
}

func yieldNothing(func(genai.Reply) bool) {}

func errFinish(err error) func() (genai.Result, error) {
	return func() (genai.Result, error) { return genai.Result{}, err }
}

// Compile-time interface checks.
var (
	_ genai.Provider     = (*Client)(nil)
	_ genai.ProviderPing = (*Client)(nil)
)
