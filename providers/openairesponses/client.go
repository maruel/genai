// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenAI Responses client: conversations, compaction, files, WebSocket, realtime, GPT-Live, embeddings, SystemOne

// Package openairesponses implements a client for the OpenAI Responses API.
//
// It is described at https://platform.openai.com/docs/api-reference/responses/create
//
// Embedding requests use [Client.Embed] or [Client.EmbedRaw]. Realtime sessions
// use the shared OpenAI GA /v1/realtime implementation, or /v1/live/sessions
// for GPT-Live models. Shared native types and embedding controls are
// documented in [openaibase].
//
// Typed decisions use [Client.SystemOne] through POST /v1/decisions. Decision
// models also chat, so pass [genai.ProviderOptionModalities] with
// [genai.ModalityDecision] to [New]. [Client.SystemOneRaw] exposes the native
// messages, tool calls, image URLs and prompt caching.
package openairesponses

// See official client at http://pkg.go.dev/github.com/openai/openai-go/responses

import (
	"cmp"
	"context"
	_ "embed"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"maps"
	"net/http"
	"net/url"
	"os"
	"reflect"
	"slices"
	"strings"
	"time"

	"github.com/coder/websocket"
	"github.com/maruel/roundtrippers"

	"github.com/maruel/httpjson"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
	"github.com/maruel/genai/internal/sse"
	"github.com/maruel/genai/providers/openaibase"
	"github.com/maruel/genai/scoreboard"
)

//go:embed scoreboard.json
var scoreboardJSON []byte

// Scoreboard for OpenAI.
func Scoreboard() scoreboard.Score {
	var s scoreboard.Score
	if err := json.Unmarshal(scoreboardJSON, &s, json.RejectUnknownMembers(true)); err != nil {
		panic(fmt.Errorf("failed to unmarshal scoreboard.json: %w", err))
	}
	return s
}

// GenOptionText defines OpenAI Responses specific options.
type GenOptionText struct {
	// ServiceTier specify the priority.
	ServiceTier ServiceTier
	// Truncation controls automatic shortening of long conversations.
	Truncation Truncation
	// PreviousResponseID enables server-side conversation state, avoiding re-transmitting full history.
	PreviousResponseID string
	// PromptCacheKey routes similar requests to improve cache hit rates.
	PromptCacheKey string
	// PromptCacheRetention sets prompt cache retention policy ("in_memory" or "24h").
	PromptCacheRetention string
	// SafetyIdentifier is a stable end-user identifier for abuse detection.
	SafetyIdentifier string
	// Metadata attaches up to 16 key-value pairs to the stored response.
	Metadata map[string]string
	// MaxToolCalls caps the total number of built-in tool calls processed in a response.
	MaxToolCalls int64
	// Verbosity constrains the verbosity of the model's response ("low", "medium", or "high").
	Verbosity Verbosity
	// Store overrides server-side response storage when non-nil (default true).
	Store *bool
	// Include requests additional output fields (e.g. [IncludeReasoningEncryptedContent]).
	Include []string
}

// Validate checks for invalid fields.
func (o *GenOptionText) Validate() error {
	if err := o.ServiceTier.Validate(); err != nil {
		return err
	}
	switch o.Truncation {
	case "", TruncationAuto, TruncationDisabled:
	default:
		return fmt.Errorf("invalid truncation %q", o.Truncation)
	}
	if err := o.Verbosity.Validate(); err != nil {
		return err
	}
	if o.MaxToolCalls < 0 {
		return fmt.Errorf("max tool calls must be nonnegative, got %d", o.MaxToolCalls)
	}
	return nil
}

// RealtimeSession is the concrete OpenAI realtime session returned by
// ConnectRealtime, except for GPT-Live models, which return [*LiveSession].
type RealtimeSession = openaibase.Session

// RealtimeOption configures OpenAI Realtime beyond the portable session contract.
type RealtimeOption = openaibase.RealtimeOption

// Client is a client for the OpenAI Responses API.
type Client struct {
	base.NotImplemented

	impl   base.Provider[*ErrorResponse, *Response, *Response, ResponseStreamChunkResponse]
	shared openaibase.Client

	baseURL string
	auth    Auth
}

// New creates a new client to talk to the OpenAI Responses API.
//
// [ProviderOption] selects API-key authentication (default) or [AuthCodex], which reads
// the existing file-backed Codex login and uses the subscription HTTP endpoint.
// [AuthCodex] always streams with store=false and full conversation history. It
// supports text output and function tools, without realtime, embedding, or jobs.
//
// If ProviderOptionAPIKey is not provided, it tries to load it from the OPENAI_API_KEY environment variable.
// If none is found, it will still return a client coupled with an [base.ErrAPIKeyRequired] error.
// Get your API key at https://platform.openai.com/settings/organization/api-keys
//
// To use multiple models, create multiple clients.
// Use one of the model from https://platform.openai.com/docs/models
//
// A model whose realtime sessions the scoreboard measured speaking, such as
// gpt-realtime-2.1, defaults to those sessions' outputs and accepts only their
// subsets in ProviderOptionModalities. The Responses API does not produce
// audio, so chat calls return text, and fail when the output modalities hold
// audio without text; use [Client.ConnectRealtime] for speech.
//
// With [genai.ModalityDecision] in ProviderOptionModalities, [genai.ModelCheap],
// [genai.ModelGood] and [genai.ModelSOTA] all select gpt-6-luna, the only model
// that supports decisions, without listing the models.
//
// # Documents
//
// OpenAI supports many types of documents, listed at
// https://platform.openai.com/docs/assistants/tools/file-search#supported-files
func New(ctx context.Context, opts ...genai.ProviderOption) (*Client, error) {
	var apiKey, model, remote string
	providerOpts := ProviderOption{}
	var modalities genai.Modalities
	var preloadedModels []genai.Model
	var wrapper func(http.RoundTripper) http.RoundTripper
	if err := base.CheckDuplicateProviderOptions(opts); err != nil {
		return nil, err
	}
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return nil, err
		}
		switch v := opt.(type) {
		case *ProviderOption:
			providerOpts = *v
		case genai.ProviderOptionAPIKey:
			apiKey = string(v)
		case genai.ProviderOptionModel:
			model = string(v)
		case genai.ProviderOptionModalities:
			modalities = genai.Modalities(v)
		case genai.ProviderOptionPreloadedModels:
			preloadedModels = []genai.Model(v)
		case genai.ProviderOptionBare:
			// No agent harness to strip.
		case genai.ProviderOptionTransportWrapper:
			wrapper = v
		case genai.ProviderOptionRemote:
			remote = string(v)
		default:
			return nil, fmt.Errorf("unsupported option type %T", opt)
		}
	}
	if providerOpts.Auth == AuthCodex {
		if apiKey != "" || remote != "" {
			return nil, errors.New("codex authentication cannot be combined with an API key or remote endpoint")
		}
		if len(modalities) > 0 && (len(modalities) != 1 || modalities[0] != genai.ModalityText) {
			return nil, errors.New("codex authentication supports only text output")
		}
		switch model {
		case string(genai.ModelCheap):
			model = "gpt-6-luna"
		case string(genai.ModelGood), string(genai.ModelSOTA):
			return nil, errors.New("codex authentication requires an explicit model for GOOD or SOTA")
		}
		store, err := newCredentialStore()
		if err != nil {
			return nil, err
		}
		doc, credentialErr := store.load()
		if credentialErr == nil {
			store.accountID = doc.tokens.AccountID
			store.userID = doc.userID
		}
		appName := providerOpts.AppName
		if appName == "" {
			appName = "genai"
		}
		t := base.DefaultTransport
		if wrapper != nil {
			t = wrapper(t)
		}
		c := &Client{auth: AuthCodex, baseURL: apiURL, impl: base.Provider[*ErrorResponse, *Response, *Response, ResponseStreamChunkResponse]{GenSyncURL: apiURL + "/responses", GenStreamURL: apiURL + "/responses", ProcessHeaders: openaibase.ProcessHeaders, PreloadedModels: preloadedModels, ProviderBase: base.ProviderBase[*ErrorResponse]{Model: model, OutputModalities: genai.Modalities{genai.ModalityText}, Lenient: true, Client: http.Client{Transport: &authTransport{store: store, transport: t, appName: appName}}}}}
		c.shared = openaibase.Client{Impl: &c.impl.ProviderBase, BaseURL: apiURL, PreloadedModels: preloadedModels}
		return c, credentialErr
	}
	const apiKeyURL = "https://platform.openai.com/settings/organization/api-keys"
	var err error
	if apiKey == "" {
		apiKey = os.Getenv("OPENAI_API_KEY")
		if apiKey == "" && wrapper == nil {
			err = &base.ErrAPIKeyRequired{EnvVar: "OPENAI_API_KEY", URL: apiKeyURL}
		}
	}
	// A model the scoreboard measured speaking in realtime sessions outputs
	// what those sessions measured.
	sb := Scoreboard()
	var rtOutputs genai.Modalities
	if rt := sb.RealtimeOutputs(model); slices.Contains(rt, genai.ModalityAudio) {
		rtOutputs = rt
	}
	switch {
	case len(modalities) == 0:
		// Auto-detect below.
	case rtOutputs != nil:
		if slices.ContainsFunc(modalities, func(m genai.Modality) bool { return !slices.Contains(rtOutputs, m) }) {
			return nil, fmt.Errorf("unexpected option Modalities %s, model %s supports only %s", modalities, model, rtOutputs)
		}
	case len(modalities) == 1:
		switch modalities[0] {
		case genai.ModalityAudio, genai.ModalityDecision, genai.ModalityEmbedding, genai.ModalityImage, genai.ModalityText:
		default:
			return nil, fmt.Errorf("unexpected option Modalities %s, only audio, decision, embedding, image or text are supported", modalities)
		}
	default:
		return nil, fmt.Errorf("unexpected option Modalities %s, only audio, decision, embedding, image or text are supported", modalities)
	}
	baseURL := "https://api.openai.com/v1"
	if remote != "" {
		baseURL = strings.TrimRight(remote, "/")
	}
	t := base.DefaultTransport
	if wrapper != nil {
		t = wrapper(t)
	}
	c := &Client{
		baseURL: baseURL,
		impl: base.Provider[*ErrorResponse, *Response, *Response, ResponseStreamChunkResponse]{
			GenSyncURL:      baseURL + "/responses",
			GenStreamURL:    baseURL + "/responses",
			ProcessStream:   ProcessStream,
			PreloadedModels: preloadedModels,
			ProcessHeaders:  openaibase.ProcessHeaders,
			ProviderBase: base.ProviderBase[*ErrorResponse]{
				APIKeyURL: "", // OpenAI error message prints the api key URL already.
				Lenient:   internal.BeLenient,
				Client: http.Client{
					Transport: &roundtrippers.Header{
						Header:    http.Header{"Authorization": {"Bearer " + apiKey}},
						Transport: &roundtrippers.RequestID{Transport: t},
					},
				},
			},
		},
	}
	c.shared = openaibase.Client{
		Impl:            &c.impl.ProviderBase,
		BaseURL:         baseURL,
		PreloadedModels: preloadedModels,
	}
	if err == nil {
		switch model {
		case "":
		case string(genai.ModelCheap), string(genai.ModelGood), string(genai.ModelSOTA):
			var mod genai.Modality
			switch len(modalities) {
			case 0:
				mod = genai.ModalityText
			case 1:
				mod = modalities[0]
			default:
				// TODO: Maybe it's possible, need to double check.
				return nil, fmt.Errorf("can't use model %s with option Modalities %s", model, modalities)
			}
			switch mod {
			case genai.ModalityText:
				if c.impl.Model, err = c.shared.SelectBestTextModel(ctx, model); err != nil {
					return nil, err
				}
				c.impl.OutputModalities = genai.Modalities{mod}
			case genai.ModalityImage:
				if c.impl.Model, err = c.shared.SelectBestImageModel(ctx, model); err != nil {
					return nil, err
				}
				c.impl.OutputModalities = genai.Modalities{mod}
			case genai.ModalityDecision:
				c.impl.Model = decisionModel
				c.impl.OutputModalities = genai.Modalities{mod}
			case genai.ModalityAudio:
				return nil, errors.New("OpenAI Responses API does not support audio output as of December 2025; see https://platform.openai.com/docs/guides/audio")
			case genai.ModalityDocument:
				// TODO: Implement document modality model selection.
				return nil, fmt.Errorf("automatic model selection is not implemented yet for modality %s (send PR to add support)", modalities)
			default:
				return nil, fmt.Errorf("automatic model selection is not implemented yet for modality %s (send PR to add support)", modalities)
			}
		default:
			c.impl.Model = model
			switch {
			case len(modalities) != 0:
				c.impl.OutputModalities = modalities
			case sb.Embedding(model) != nil:
				c.impl.OutputModalities = genai.Modalities{genai.ModalityEmbedding}
			case rtOutputs != nil:
				c.impl.OutputModalities = rtOutputs
			default:
				c.impl.OutputModalities, err = c.shared.DetectModelModalities(ctx, model)
			}
		}
	}
	return c, err
}

// Close implements [io.Closer].
func (c *Client) Close() error {
	return nil
}

// Name implements [genai.Provider].
//
// It returns the name of the provider.
func (c *Client) Name() string {
	return "openairesponses"
}

// GenSyncRaw provides access to the raw API.
func (c *Client) GenSyncRaw(ctx context.Context, in, out *Response) error {
	if c.auth == AuthCodex {
		return c.codexSyncRaw(ctx, in, out)
	}
	if c.shared.IsAudio() && !slices.Contains(c.impl.OutputModalities, genai.ModalityText) {
		return errors.New("OpenAI Responses API does not support audio output as of December 2025; see https://platform.openai.com/docs/guides/audio")
	}
	return c.impl.GenSyncRaw(ctx, in, out)
}

// GenStreamRaw provides access to the raw API.
func (c *Client) GenStreamRaw(ctx context.Context, in *Response) (events iter.Seq[ResponseStreamChunkResponse], done func() error) {
	if c.auth == AuthCodex {
		if err := prepareCodexRequest(in); err != nil {
			return func(func(ResponseStreamChunkResponse) bool) {}, func() error { return err }
		}
	}
	if c.shared.IsAudio() && !slices.Contains(c.impl.OutputModalities, genai.ModalityText) {
		return func(yield func(ResponseStreamChunkResponse) bool) {}, func() error {
			return errors.New("OpenAI Responses API does not support audio output as of December 2025; see https://platform.openai.com/docs/guides/audio")
		}
	}
	chunks, finish := c.impl.GenStreamRaw(ctx, in)
	if c.auth != AuthCodex {
		return chunks, finish
	}
	completed := false
	var terminalErr error
	observed := iter.Seq[ResponseStreamChunkResponse](func(yield func(ResponseStreamChunkResponse) bool) {
		for p := range chunks {
			switch p.Type {
			case ResponseCompleted:
				completed = true
			case ResponseFailed:
				terminalErr = &p.Response.Error
			case ResponseError:
				terminalErr = &p.ErrorResponse
			case ResponseIncomplete:
				terminalErr = fmt.Errorf("codex response incomplete: %s", p.Response.IncompleteDetails.Reason)
			default:
			}
			if !yield(p) {
				return
			}
		}
	})
	return observed, func() error {
		if err := finish(); err != nil {
			return err
		}
		if terminalErr != nil {
			return terminalErr
		}
		if !completed {
			return errors.New("codex subscription stream ended without response.completed")
		}
		return nil
	}
}

// Capabilities implements [genai.Provider].
func (c *Client) Capabilities() genai.ProviderCapabilities {
	if c.auth == AuthCodex {
		return genai.ProviderCapabilities{}
	}
	return genai.ProviderCapabilities{Realtime: true, RealtimePeer: true, Embed: true, GenAsync: true,
		SystemOne: slices.Contains(c.impl.OutputModalities, genai.ModalityDecision),
	}
}

// SystemOne implements [genai.Provider] using POST /v1/decisions.
//
// It requires a client created with [genai.ModalityDecision]. Docs accepts
// inline images. Instructions are required; [SystemOneRequest.From] documents how
// JSON content and noul criteria are sent.
//
// The model can refuse some questions and answer the others. SystemOne then
// returns both the response, without the refused questions, and a
// [*DecisionRefusedError] that names them.
func (c *Client) SystemOne(ctx context.Context, in *genai.SystemOneRequest) (*genai.SystemOneResponse, error) {
	if !c.Capabilities().SystemOne {
		return nil, &base.ErrNotSupported{Options: []string{"SystemOne"}}
	}
	req := SystemOneRequest{Model: c.impl.Model}
	if err := req.From(in); err != nil {
		return nil, err
	}
	out := SystemOneResponse{}
	if err := c.SystemOneRaw(ctx, &req, &out); err != nil {
		return nil, err
	}
	res := &genai.SystemOneResponse{}
	if err := out.To(res); err != nil {
		refused, ok := errors.AsType[*DecisionRefusedError](err)
		if !ok {
			return nil, &internal.BadError{Err: err}
		}
		// The refusal only accounts for the questions it names.
		qs := maps.Clone(in.Questions)
		for _, name := range refused.Questions {
			delete(qs, name)
		}
		if len(qs) != 0 {
			if err := res.ValidateQuestions(&qs); err != nil {
				return nil, &internal.BadError{Err: err}
			}
		}
		return res, refused
	}
	if err := res.ValidateQuestions(&in.Questions); err != nil {
		return nil, &internal.BadError{Err: err}
	}
	return res, nil
}

// SystemOneRaw answers typed questions using the native /v1/decisions endpoint.
// The request specifies its own model.
func (c *Client) SystemOneRaw(ctx context.Context, in *SystemOneRequest, out *SystemOneResponse) error {
	if c.auth == AuthCodex {
		return &base.ErrNotSupported{}
	}
	if err := in.Validate(); err != nil {
		return err
	}
	return c.impl.DoRequest(ctx, http.MethodPost, c.baseURL+"/decisions", in, out)
}

// GenAsync implements [genai.Provider].
//
// It uses the OpenAI Responses API background mode to submit a request that is processed asynchronously.
// The returned Job is the response ID that can be polled with PokeResult.
//
// https://platform.openai.com/docs/api-reference/responses/create
func (c *Client) GenAsync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Job, error) {
	if c.auth == AuthCodex {
		return "", &base.ErrNotSupported{}
	}
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return "", err
	}
	if err := c.impl.Validate(); err != nil {
		return "", err
	}
	req := Response{}
	if err := req.Init(msgs, c.impl.Model, opts...); err != nil {
		return "", err
	}
	req.Background = true
	resp := Response{}
	if err := c.impl.DoRequest(ctx, "POST", c.impl.GenSyncURL, &req, &resp); err != nil {
		return "", err
	}
	if resp.ID == "" {
		return "", errors.New("no response ID returned")
	}
	return genai.Job(resp.ID), nil
}

// PokeResult implements [genai.Provider].
//
// It polls the status of a background response by its ID.
//
// https://platform.openai.com/docs/api-reference/responses/get
func (c *Client) PokeResult(ctx context.Context, job genai.Job) (genai.Result, error) {
	if c.auth == AuthCodex {
		return genai.Result{}, &base.ErrNotSupported{}
	}
	resp := Response{}
	u := c.impl.GenSyncURL + "/" + string(job)
	if err := c.impl.DoRequest(ctx, "GET", u, nil, &resp); err != nil {
		return genai.Result{}, err
	}
	switch resp.Status {
	case "queued", "in_progress":
		return genai.Result{Usage: genai.Usage{FinishReason: genai.Pending}}, nil
	case "incomplete":
		res, err := resp.ToResult()
		if err != nil {
			return res, err
		}
		return res, errors.New(resp.IncompleteDetails.Reason)
	case "failed":
		return genai.Result{}, &resp.Error
	case "cancelled":
		return genai.Result{}, errors.New("response cancelled")
	case "completed":
		return resp.ToResult()
	default:
		return genai.Result{}, fmt.Errorf("unexpected response status %q", resp.Status)
	}
}

// TODO: Plan and implement shared /v1/batches methods ([BatchRequestInput] and [BatchRequestOutput]
// already defined in dto.go) and [genai.Provider] cache evaluation.

// PokeResultRaw provides raw access to poll a background response.
func (c *Client) PokeResultRaw(ctx context.Context, job genai.Job) (*Response, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	resp := &Response{}
	u := c.impl.GenSyncURL + "/" + string(job)
	if err := c.impl.DoRequest(ctx, "GET", u, nil, resp); err != nil {
		return nil, err
	}
	return resp, nil
}

// CompactRaw compacts a conversation via POST /v1/responses/compact.
//
// https://platform.openai.com/docs/api-reference/responses/compact
func (c *Client) CompactRaw(ctx context.Context, in *CompactRequest) (*CompactedResponse, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if in == nil {
		return nil, errors.New("compact request is required")
	}
	out := &CompactedResponse{}
	if err := c.impl.DoRequest(ctx, http.MethodPost, c.impl.GenSyncURL+"/compact", in, out); err != nil {
		return nil, err
	}
	return out, nil
}

// InputTokensCountRaw counts input tokens via POST /v1/responses/input_tokens.
//
// https://platform.openai.com/docs/api-reference/responses/input-tokens
func (c *Client) InputTokensCountRaw(ctx context.Context, in *InputTokensRequest) (*InputTokensResponse, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if in == nil {
		return nil, errors.New("input tokens request is required")
	}
	out := &InputTokensResponse{}
	if err := c.impl.DoRequest(ctx, http.MethodPost, c.impl.GenSyncURL+"/input_tokens", in, out); err != nil {
		return nil, err
	}
	return out, nil
}

// InputItemsListRaw lists input items for a stored response via GET /v1/responses/{id}/input_items.
//
// https://platform.openai.com/docs/api-reference/responses/input-items
func (c *Client) InputItemsListRaw(ctx context.Context, id string, opts *InputItemsListOptions) (*InputItemsListResponse, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if id == "" {
		return nil, errors.New("response ID is required")
	}
	u := c.impl.GenSyncURL + "/" + url.PathEscape(id) + "/input_items"
	if opts != nil {
		if err := opts.Validate(); err != nil {
			return nil, err
		}
		if q := opts.query(); q != "" {
			u += "?" + q
		}
	}
	out := &InputItemsListResponse{}
	if err := c.impl.DoRequest(ctx, http.MethodGet, u, nil, out); err != nil {
		return nil, err
	}
	return out, nil
}

// DeleteRaw deletes a stored response via DELETE /v1/responses/{id}.
//
// https://platform.openai.com/docs/api-reference/responses/delete
func (c *Client) DeleteRaw(ctx context.Context, id string) error {
	if c.auth == AuthCodex {
		return &base.ErrNotSupported{}
	}
	if id == "" {
		return errors.New("response ID is required")
	}
	u := c.impl.GenSyncURL + "/" + url.PathEscape(id)
	resp, err := c.impl.JSONRequest(ctx, http.MethodDelete, u, nil)
	if err != nil {
		return err
	}
	if resp.StatusCode == http.StatusNoContent {
		return resp.Body.Close()
	}
	var out ResponseDeleteResponse
	return c.impl.DecodeResponse(resp, u, &out)
}

// CancelRaw cancels an in-progress background response via POST /v1/responses/{id}/cancel.
//
// https://platform.openai.com/docs/api-reference/responses/cancel
func (c *Client) CancelRaw(ctx context.Context, id string) (*Response, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if id == "" {
		return nil, errors.New("response ID is required")
	}
	out := &Response{}
	u := c.impl.GenSyncURL + "/" + url.PathEscape(id) + "/cancel"
	if err := c.impl.DoRequest(ctx, http.MethodPost, u, nil, out); err != nil {
		return nil, err
	}
	return out, nil
}

// PokeStreamRaw resumes or streams a background response over SSE via GET /v1/responses/{id}?stream=true.
//
// https://platform.openai.com/docs/api-reference/responses/get
func (c *Client) PokeStreamRaw(ctx context.Context, id string, opts *PokeStreamOptions) (chunks iter.Seq[ResponseStreamChunkResponse], finish func() error) {
	if c.auth == AuthCodex {
		return func(func(ResponseStreamChunkResponse) bool) {}, func() error { return &base.ErrNotSupported{} }
	}
	if id == "" {
		return func(func(ResponseStreamChunkResponse) bool) {}, func() error { return errors.New("response ID is required") }
	}
	q := url.Values{"stream": {"true"}}
	if opts != nil {
		opts.apply(q)
	}
	u := c.impl.GenSyncURL + "/" + url.PathEscape(id) + "?" + q.Encode()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, http.NoBody)
	if err != nil {
		return func(func(ResponseStreamChunkResponse) bool) {}, func() error { return err }
	}
	req.Header.Set("Accept", "text/event-stream")
	resp, err := c.impl.Client.Do(req) //nolint:bodyclose // Body is closed when iteration ends or in finish.
	if err != nil {
		return func(func(ResponseStreamChunkResponse) bool) {}, func() error {
			return &internal.BadError{Err: fmt.Errorf("failed to get server response: %w", err)}
		}
	}
	if resp.StatusCode != http.StatusOK {
		err := c.impl.DecodeError(u, resp)
		return func(func(ResponseStreamChunkResponse) bool) {}, func() error { return err }
	}
	var closed bool
	closeBody := func() error {
		if closed {
			return nil
		}
		closed = true
		return resp.Body.Close()
	}
	decoder := sse.NewJSONDecoder[ResponseStreamChunkResponse](sse.NewReader(resp.Body), &ErrorResponse{}, c.impl.Lenient)
	var streamErr error
	return func(yield func(ResponseStreamChunkResponse) bool) {
			defer func() { _ = closeBody() }()
			for {
				pkt, err := decoder.Next()
				if errors.Is(err, io.EOF) {
					return
				}
				if err != nil {
					streamErr = err
					return
				}
				if !yield(pkt) {
					return
				}
			}
		}, func() error {
			err := streamErr
			if cerr := closeBody(); err == nil {
				err = cerr
			}
			return err
		}
}

// ConversationCreateRaw creates a conversation via POST /v1/conversations.
//
// https://platform.openai.com/docs/api-reference/conversations/create
func (c *Client) ConversationCreateRaw(ctx context.Context, in *ConversationCreateRequest) (*ConversationResource, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if in == nil {
		in = &ConversationCreateRequest{}
	}
	out := &ConversationResource{}
	if err := c.impl.DoRequest(ctx, http.MethodPost, c.baseURL+"/conversations", in, out); err != nil {
		return nil, err
	}
	return out, nil
}

// ConversationGetRaw retrieves a conversation via GET /v1/conversations/{id}.
//
// https://platform.openai.com/docs/api-reference/conversations/retrieve
func (c *Client) ConversationGetRaw(ctx context.Context, id string) (*ConversationResource, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if id == "" {
		return nil, errors.New("conversation ID is required")
	}
	out := &ConversationResource{}
	u := c.baseURL + "/conversations/" + url.PathEscape(id)
	if err := c.impl.DoRequest(ctx, http.MethodGet, u, nil, out); err != nil {
		return nil, err
	}
	return out, nil
}

// ConversationUpdateRaw updates a conversation's metadata via POST /v1/conversations/{id}.
//
// https://platform.openai.com/docs/api-reference/conversations/update
func (c *Client) ConversationUpdateRaw(ctx context.Context, id string, in *ConversationUpdateRequest) (*ConversationResource, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if id == "" {
		return nil, errors.New("conversation ID is required")
	}
	if in == nil {
		return nil, errors.New("conversation update request is required")
	}
	out := &ConversationResource{}
	u := c.baseURL + "/conversations/" + url.PathEscape(id)
	if err := c.impl.DoRequest(ctx, http.MethodPost, u, in, out); err != nil {
		return nil, err
	}
	return out, nil
}

// ConversationDeleteRaw deletes a conversation via DELETE /v1/conversations/{id}.
//
// https://platform.openai.com/docs/api-reference/conversations/delete
func (c *Client) ConversationDeleteRaw(ctx context.Context, id string) (*ConversationDeleteResponse, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if id == "" {
		return nil, errors.New("conversation ID is required")
	}
	out := &ConversationDeleteResponse{}
	u := c.baseURL + "/conversations/" + url.PathEscape(id)
	if err := c.impl.DoRequest(ctx, http.MethodDelete, u, nil, out); err != nil {
		return nil, err
	}
	return out, nil
}

// ConversationItemsCreateRaw adds items to a conversation via POST /v1/conversations/{id}/items.
//
// https://platform.openai.com/docs/api-reference/conversations/create-items
func (c *Client) ConversationItemsCreateRaw(ctx context.Context, conversationID string, in *ConversationItemsCreateRequest) (*ConversationItemsListResponse, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if conversationID == "" {
		return nil, errors.New("conversation ID is required")
	}
	if in == nil {
		return nil, errors.New("conversation items request is required")
	}
	if err := in.Validate(); err != nil {
		return nil, err
	}
	u := c.baseURL + "/conversations/" + url.PathEscape(conversationID) + "/items"
	if len(in.Include) > 0 {
		q := url.Values{}
		for _, inc := range in.Include {
			q.Add("include[]", inc)
		}
		u += "?" + q.Encode()
	}
	out := &ConversationItemsListResponse{}
	if err := c.impl.DoRequest(ctx, http.MethodPost, u, in, out); err != nil {
		return nil, err
	}
	return out, nil
}

// ConversationItemGetRaw retrieves a single conversation item via GET /v1/conversations/{id}/items/{item_id}.
//
// https://platform.openai.com/docs/api-reference/conversations/retrieve-item
func (c *Client) ConversationItemGetRaw(ctx context.Context, conversationID, itemID string, include ...string) (*Message, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if conversationID == "" {
		return nil, errors.New("conversation ID is required")
	}
	if itemID == "" {
		return nil, errors.New("item ID is required")
	}
	u := c.baseURL + "/conversations/" + url.PathEscape(conversationID) + "/items/" + url.PathEscape(itemID)
	if len(include) > 0 {
		q := url.Values{}
		for _, inc := range include {
			q.Add("include[]", inc)
		}
		u += "?" + q.Encode()
	}
	out := &Message{}
	if err := c.impl.DoRequest(ctx, http.MethodGet, u, nil, out); err != nil {
		return nil, err
	}
	return out, nil
}

// ConversationItemsListRaw lists items in a conversation via GET /v1/conversations/{id}/items.
//
// https://platform.openai.com/docs/api-reference/conversations/list-items
func (c *Client) ConversationItemsListRaw(ctx context.Context, conversationID string, opts *ConversationItemsListOptions) (*ConversationItemsListResponse, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if conversationID == "" {
		return nil, errors.New("conversation ID is required")
	}
	u := c.baseURL + "/conversations/" + url.PathEscape(conversationID) + "/items"
	if opts != nil {
		if err := opts.Validate(); err != nil {
			return nil, err
		}
		if q := opts.query(); q != "" {
			u += "?" + q
		}
	}
	out := &ConversationItemsListResponse{}
	if err := c.impl.DoRequest(ctx, http.MethodGet, u, nil, out); err != nil {
		return nil, err
	}
	return out, nil
}

// ConversationItemDeleteRaw deletes a single item from a conversation via DELETE /v1/conversations/{id}/items/{item_id}.
//
// https://platform.openai.com/docs/api-reference/conversations/delete-item
func (c *Client) ConversationItemDeleteRaw(ctx context.Context, conversationID, itemID string) (*ConversationResource, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if conversationID == "" {
		return nil, errors.New("conversation ID is required")
	}
	if itemID == "" {
		return nil, errors.New("item ID is required")
	}
	out := &ConversationResource{}
	u := c.baseURL + "/conversations/" + url.PathEscape(conversationID) + "/items/" + url.PathEscape(itemID)
	if err := c.impl.DoRequest(ctx, http.MethodDelete, u, nil, out); err != nil {
		return nil, err
	}
	return out, nil
}

// FileAdd uploads a file with configurable purpose and optional expiration policy.
// When opts is nil, Purpose defaults to [openaibase.FilePurposeBatch].
func (c *Client) FileAdd(ctx context.Context, filename string, r io.ReadSeeker, opts *FileAddOptions) (*File, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	return c.shared.FileAdd(ctx, filename, r, opts)
}

// FileGet retrieves a file's contents.
func (c *Client) FileGet(ctx context.Context, id string) (io.ReadCloser, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	return c.shared.FileGet(ctx, id)
}

// FileGetMeta retrieves a file's metadata via GET /v1/files/{id}.
func (c *Client) FileGetMeta(ctx context.Context, id string) (*File, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	return c.shared.FileGetMeta(ctx, id)
}

// FileDel deletes a file.
func (c *Client) FileDel(ctx context.Context, id string) error {
	if c.auth == AuthCodex {
		return &base.ErrNotSupported{}
	}
	return c.shared.FileDel(ctx, id)
}

// FilesList lists uploaded files with optional cursor pagination and filtering via GET /v1/files.
func (c *Client) FilesList(ctx context.Context, opts *FilesListOptions) (*FileListResponse, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	return c.shared.FilesList(ctx, opts)
}

// ModelID implements [genai.Provider].
//
// It returns the selected model ID.
func (c *Client) ModelID() string {
	return c.impl.Model
}

// OutputModalities implements [genai.Provider].
//
// It returns the output modalities, i.e. what kind of output the model will generate (text, audio, image,
// video, etc).
func (c *Client) OutputModalities() genai.Modalities {
	return c.impl.OutputModalities
}

// Scoreboard implements [genai.Provider].
func (c *Client) Scoreboard() scoreboard.Score {
	return Scoreboard()
}

// HTTPClient returns the HTTP client to fetch results (e.g. videos) generated by the provider.
func (c *Client) HTTPClient() *http.Client {
	return &c.impl.Client
}

// ListModels implements [genai.Provider].
func (c *Client) ListModels(ctx context.Context) ([]genai.Model, error) {
	if c.auth == AuthCodex {
		if c.impl.PreloadedModels != nil {
			return slices.Clone(c.impl.PreloadedModels), nil
		}
		return c.codexModels(ctx)
	}
	return c.shared.ListModels(ctx)
}

// GenSync implements [genai.Provider].
//
// It handles delta detection: if msgs contains metadata from a prior call (via Reply.Opaque),
// only new messages are sent. The response ID is captured and emitted as metadata for the next call.
func (c *Client) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (res genai.Result, err error) {
	if c.auth == AuthCodex {
		chunks, finish := c.GenStream(ctx, msgs, opts...)
		for range chunks {
		}
		return finish()
	}
	if err := msgs.Validate(); err != nil {
		return genai.Result{}, err
	}
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return genai.Result{}, err
	}
	if c.shared.IsAudio() && !slices.Contains(c.impl.OutputModalities, genai.ModalityText) {
		return genai.Result{}, errors.New("OpenAI Responses API does not support audio output as of December 2025; see https://platform.openai.com/docs/guides/audio")
	}
	if c.shared.IsImage() {
		if len(msgs) != 1 {
			return genai.Result{}, errors.New("must pass exactly one Message")
		}
		return c.shared.GenDoc(ctx, &msgs[0], opts...)
	}
	cleaned, prevRespID := c.prepareDelta(msgs, opts)
	in := &Response{}
	if err := in.Init(cleaned, c.impl.Model, opts...); err != nil {
		return genai.Result{}, err
	}
	in.PreviousResponseID = prevRespID
	out := &Response{}
	if err := c.GenSyncRaw(ctx, in, out); err != nil {
		return genai.Result{}, err
	}
	lastResp := c.impl.LastResponseHeaders()
	res, err = out.ToResult()
	if err != nil {
		return res, err
	}
	if err := res.Validate(); err != nil {
		return res, &internal.BadError{Err: err}
	}
	if c.impl.ProcessHeaders != nil && lastResp != nil {
		res.Usage.Limits = c.impl.ProcessHeaders(lastResp)
	}
	if in.Store && out.ID != "" {
		res.Replies = append(res.Replies, emitMeta(out.ID, len(msgs)))
	}
	return res, nil
}

// GenStream implements [genai.Provider].
//
// It handles delta detection: if msgs contains metadata from a prior call (via Reply.Opaque),
// only new messages are sent. The response ID is captured and emitted as metadata for the next call.
func (c *Client) GenStream(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], wait func() (genai.Result, error)) {
	if err := msgs.Validate(); err != nil {
		return func(yield func(genai.Reply) bool) {}, func() (genai.Result, error) { return genai.Result{}, err }
	}
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return func(yield func(genai.Reply) bool) {}, func() (genai.Result, error) { return genai.Result{}, err }
	}
	if c.shared.IsAudio() && !slices.Contains(c.impl.OutputModalities, genai.ModalityText) {
		return func(yield func(genai.Reply) bool) {}, func() (genai.Result, error) {
			return genai.Result{}, errors.New("OpenAI Responses API does not support audio output as of December 2025; see https://platform.openai.com/docs/guides/audio")
		}
	}
	if c.shared.IsImage() {
		if len(msgs) != 1 {
			return func(yield func(genai.Reply) bool) {}, func() (genai.Result, error) {
				return genai.Result{}, errors.New("must pass exactly one Message")
			}
		}
		if c.shared.SupportsImageStream(opts...) {
			return c.shared.GenDocStream(ctx, &msgs[0], opts...)
		}
		return base.SimulateStream(ctx, c, msgs, opts...)
	}
	cleaned, prevRespID := msgs, ""
	if c.auth != AuthCodex {
		cleaned, prevRespID = c.prepareDelta(msgs, opts)
	}
	in := &Response{}
	if err := in.Init(cleaned, c.impl.Model, opts...); err != nil {
		return func(yield func(genai.Reply) bool) {}, func() (genai.Result, error) {
			return genai.Result{}, err
		}
	}
	if c.auth != AuthCodex {
		in.PreviousResponseID = prevRespID
	}
	chunks, finish := c.GenStreamRaw(ctx, in)
	// Capture headers immediately after the HTTP call, before iterating.
	lastResp := c.impl.LastResponseHeaders()
	var respID string
	filtered := streamWithRespID(chunks, &respID)
	fragments, finish2 := ProcessStream(filtered)
	res := genai.Result{}
	var finalErr error
	msgCount := len(msgs)

	fnFragments := func(yield func(genai.Reply) bool) {
		sent := false
		for f := range fragments {
			if f.IsZero() {
				continue
			}
			if err := f.Validate(); err != nil {
				finalErr = &internal.BadError{Err: err}
				break
			}
			if err := res.Accumulate(&f); err != nil {
				finalErr = &internal.BadError{Err: err}
				break
			}
			sent = true
			if !yield(f) {
				break
			}
		}
		if err := finish(); finalErr == nil {
			finalErr = err
		}
		usage, _, err := finish2()
		res.Usage = usage
		if c.auth == AuthCodex && res.Usage.FinishReason == genai.FinishedStop {
			for i := range res.Replies {
				if !res.Replies[i].ToolCall.IsZero() {
					res.Usage.FinishReason = genai.FinishedToolCalls
					break
				}
			}
		}
		if finalErr == nil {
			finalErr = err
		}
		if !sent && finalErr == nil {
			finalErr = errors.New("model sent no reply")
		}
	}
	fnFinish := func() (genai.Result, error) {
		if finalErr != nil {
			return res, finalErr
		}
		if err := res.Validate(); err != nil {
			return res, &internal.BadError{Err: err}
		}
		if c.impl.ProcessHeaders != nil && lastResp != nil {
			res.Usage.Limits = c.impl.ProcessHeaders(lastResp)
		}
		if c.auth != AuthCodex && in.Store && respID != "" {
			res.Replies = append(res.Replies, emitMeta(respID, msgCount))
		}
		return res, nil
	}
	return fnFragments, fnFinish
}

// ConnectRealtime opens an OpenAI GA realtime conversation with this client's
// explicit model and HTTP authentication transport. It uses the shared OpenAI
// realtime implementation; see [openaibase.ConnectRealtimeSession].
//
// A GPT-Live conversation model, such as gpt-live-1.2, rejects /v1/realtime,
// so it opens over the full-duplex /v1/live/sessions instead. It sends
// session.start and waits for session.started. No model-list request occurs.
//
// The session reports [genai.RealtimeTurnDuplex]: stream audio at playback
// speed without Commit, and the model decides when to speak.
// It does not report [genai.RealtimeCapabilities.TurnEvents]: it emits no
// GenerationDone or TurnDone, so the caller infers turn ends.
// The session timeline advances only as input audio arrives: text sent while
// no audio streams stays pending and can fail with a
// context_injection_incomplete error event. The session therefore streams
// 100 ms of silence each 100 ms while the caller sends no audio for longer
// than 150 ms, so a caller may send speech only. Output audio streams
// continuously, silence included. Input and output share
// one mono PCM16 rate: 24 kHz by default, or 16 kHz when
// [genai.RealtimeOptionAudio] requests it for InputFormat, OutputFormat or both.
// The model always streams input and output transcript deltas, so the
// InputTranscription and OutputTranscription flags are accepted and change
// nothing. Output is audio only.
//
// GPT-Live cannot call tools itself. [genai.RealtimeOptionTools] enables
// Responses delegation: the Live model hands tasks to a backend Responses
// model, [RealtimeOption.LiveDelegationModel] or gpt-6-luna by default, which
// calls the function tools. Backend usage is billed separately. GPT-Live does
// not see the backend tools, so a "Backend tools" section listing each tool's
// name and description, and when to delegate, is appended to the
// instructions.
// [RealtimeOption.ParallelToolCalls] applies to the backend.
//
// Rejected with [base.ErrNotSupported] before dialing: [genai.RealtimeTurnManual],
// [genai.RealtimeTurnServer], [genai.RealtimeOptionTranscription], text output
// [genai.Modalities], InputLanguage, OutputLanguage, a non-empty
// [genai.EffortLevel], and [RealtimeOption] fields other than Endpoint,
// VoiceID, LiveDelegationModel, ParallelToolCalls and the keepalive durations.
// State the reply language in the instructions.
//
// A session is a [*LiveSession]. Type assert the interface result to call
// [LiveSession.SendRaw]. [Client.PrepareRealtimePeer] opens the same session
// with its audio carried by a remote WebRTC client.
//
// Protocol: the live package of github.com/openai/openai-go v4.14.0; see
// dto_live.go.
func (c *Client) ConnectRealtime(ctx context.Context, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if isLiveModel(c.ModelID()) {
		return c.connectLive(ctx, opts)
	}
	s, err := openaibase.ConnectRealtimeSession(ctx, c.HTTPClient(), c.ModelID(), opts...)
	if err != nil {
		return nil, err
	}
	return s, nil
}

// PrepareRealtimePeer implements [genai.Provider]. A gpt-realtime model uses the
// shared OpenAI implementation and returns a [*openaibase.RealtimePeer]; see
// [openaibase.Client.PrepareRealtimePeer].
//
// A GPT-Live model returns a [*LivePeer]. It accepts the options of
// [Client.ConnectRealtime] except PCM formats in [genai.RealtimeOptionAudio],
// which the SDP negotiates, and validates them without a request.
//
// Other models return [base.ErrNotSupported].
func (c *Client) PrepareRealtimePeer(_ context.Context, opts ...genai.RealtimeOption) (genai.RealtimePeer, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if !isLiveModel(c.ModelID()) {
		p, err := c.shared.PrepareRealtimePeer(opts...)
		if err != nil {
			return nil, err
		}
		return p, nil
	}
	cfg, err := c.liveConfig(opts, true)
	if err != nil {
		return nil, err
	}
	// Lock the untrusted client's data channel: the sideband carries all
	// control, so the client can neither send commands nor read events.
	cfg.session.Client = &LiveClientConfig{DataChannel: LiveDataChannelConfig{AllowedClientEvents: []LiveEventType{}, AllowedServerEvents: []LiveServerEventSelector{}}}
	return &LivePeer{peer: realtime.NewPeer("OpenAI Live", &liveCalls{c: c, cfg: cfg}, false)}, nil
}

// RealtimeClientSecretCreate creates an ephemeral client secret for Realtime
// sessions via POST /v1/realtime/client_secrets.
func (c *Client) RealtimeClientSecretCreate(ctx context.Context, req *openaibase.RealtimeClientSecretRequest) (openaibase.RealtimeClientSecretResponse, error) {
	if c.auth == AuthCodex {
		return openaibase.RealtimeClientSecretResponse{}, &base.ErrNotSupported{}
	}
	return c.shared.RealtimeClientSecretCreate(ctx, req)
}

// WebSocket opens a persistent WebSocket connection to the OpenAI Responses API.
//
// The returned connection inherits the client's model, API key, and base URL.
// Call [WebSocketConn.Close] when done.
func (c *Client) WebSocket(ctx context.Context) (*WebSocketConn, error) {
	raw, err := c.dialWebSocket(ctx)
	if err != nil {
		return nil, err
	}
	return newWebSocketConn(ctx, c, raw), nil
}

// ProcessStream converts the raw packets from the streaming API into Reply fragments.
func ProcessStream(chunks iter.Seq[ResponseStreamChunkResponse]) (replies iter.Seq[genai.Reply], finish func() (genai.Usage, [][]genai.Logprob, error)) {
	var finalErr error
	u := genai.Usage{}
	var l [][]genai.Logprob

	return func(yield func(genai.Reply) bool) {
			refused := false
			pendingToolCalls := map[streamItemKey]*genai.ToolCall{}
			for pkt := range chunks {
				f := genai.Reply{}
				for _, lp := range pkt.Logprobs {
					l = append(l, lp.To())
				}
				switch pkt.Type {
				case ResponseCreated, ResponseInProgress, "response.metadata":
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/created
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/in_progress
					// Both are useless.
				case ResponseCompleted:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/completed
					// This message contains all the data duplicated. :( It's clear they never thought about efficiency.
					pkt.Response.Usage.To(&u)
					u.ServiceTier = string(pkt.Response.ServiceTier)
					u.FinishReason = genai.FinishedStop
					if len(pkt.Response.Output) == 0 {
						// Some backends (e.g. ChatGPT) don't include output
						// in the completed event; content was already streamed
						// via delta events.
						break
					}
					for i := range pkt.Response.Output {
						msg := pkt.Response.Output[i]
						switch msg.Status {
						case "":
						case "completed":
							if msg.Type == MessageFunctionCall {
								u.FinishReason = genai.FinishedToolCalls
							}
						case "in_progress":
						case "incomplete":
							u.FinishReason = genai.FinishedLength
						case "failed":
							finalErr = fmt.Errorf("failed: %#v", pkt)
							return
						default:
							finalErr = &internal.BadError{Err: fmt.Errorf("unknown status %q: %#v", msg.Status, pkt)}
							return
						}
					}

				case ResponseFailed:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/failed
					finalErr = &internal.BadError{Err: &pkt.Response.Error}
					return
				case ResponseError:
					// https://platform.openai.com/docs/api-reference/responses_streaming/error
					// This happens fairly consistently with gpt-5-nano_thinking/GenStream-Tools-ToolBias-Canada.yaml.
					// Normally this should be a BadError but that would break the smoke test.
					finalErr = &pkt.ErrorResponse
					if pkt.Status != 0 {
						// The frame reports the status and headers the HTTP path would have carried, so
						// a caller reads a rejected request the same way over both wires.
						h := make(http.Header, len(pkt.ErrorVal.Headers))
						for k, v := range pkt.ErrorVal.Headers {
							h.Set(k, v)
						}
						finalErr = errors.Join(&httpjson.Error{StatusCode: pkt.Status, Header: h}, finalErr)
					}
					return
				case ResponseIncomplete:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/incomplete
					pkt.Response.Usage.To(&u)
					if pkt.Response.IncompleteDetails.Reason == IncompleteReasonSteered {
						// The server stopped at a safe output boundary after response.steer and
						// continues automatically into a successor response on the same lane.
						break
					}
					if pkt.Response.IncompleteDetails.Reason == "max_output_tokens" {
						u.FinishReason = genai.FinishedLength
					}
					finalErr = errors.New(pkt.Response.IncompleteDetails.Reason)
					return

				case ResponseOutputItemAdded:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/output_item/added
					switch pkt.Item.Type {
					case MessageMessage:
						// Unnecessary.
					case MessageFunctionCall:
						key := toolCallKey(pkt.Item.ID, pkt.OutputIndex)
						pendingToolCalls[key] = &genai.ToolCall{
							ID:   pkt.Item.CallID,
							Name: pkt.Item.Name,
						}
					case MessageReasoning:
						var bits []string
						for i := range pkt.Item.Summary {
							bits = append(bits, pkt.Item.Summary[i].Text)
						}
						f.Reasoning = strings.Join(bits, "")
					case MessageWebSearchCall:
						// TODO: Send a fragment to tell the user. It's a server-side tool call, we don't have infrastructure
						// to surface that to the user yet.
					case MessageFileSearchCall:
						// Server-side file search; data arrives in ResponseOutputItemDone.
					case MessageImageGenerationCall:
						// Server-side image generation; data arrives in ResponseOutputItemDone.
					case MessageComputerCall, MessageCodeInterpreterCall, MessageLocalShellCall, MessageMcpListTools, MessageMcpApprovalRequest, MessageMcpCall, MessageShellCall, MessageApplyPatchCall, MessageCustomToolCall, MessageToolSearchCall, MessageToolSearchOutput, MessageProgram, MessageProgramOutput, MessageAdditionalTools, MessageComputerCallOutput, MessageFunctionCallOutput, MessageLocalShellCallOutput, MessageMcpApprovalResponse, MessageShellCallOutput, MessageApplyPatchCallOutput, MessageCustomToolCallOutput, MessageItemReference, MessageCompaction, MessageCompactionTrigger, MessageConfigurationUpdate:
						finalErr = &internal.BadError{Err: fmt.Errorf("implement item: %q", pkt.Item.Type)}
						return
					default:
						finalErr = &internal.BadError{Err: fmt.Errorf("implement item: %q", pkt.Item.Type)}
						return
					}
				case ResponseOutputItemDone:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/output_item/done
					// Perfect place to handle web search, since the "pending" has no data.
					switch pkt.Item.Type {
					case MessageWebSearchCall:
						if pkt.Item.Status == "" || pkt.Item.Status == "completed" {
							c, ok, err := pkt.Item.Action.toCitation()
							if err != nil {
								finalErr = err
								return
							}
							if ok {
								f.Citation = c
							}
						}
					case MessageFileSearchCall:
						// File search completed; yield queries and results as citations.
						if pkt.Item.Status == "" || pkt.Item.Status == "completed" {
							citations := pkt.Item.fileSearchCitations()
							for i := range citations {
								if !yield(citations[i]) {
									return
								}
							}
						}
					case MessageImageGenerationCall:
						if (pkt.Item.Status == "" || pkt.Item.Status == "completed") && pkt.Item.Result != "" {
							doc, err := pkt.Item.imageGenerationDoc()
							if err != nil {
								finalErr = err
								return
							}
							f.Doc = doc
						}
					case MessageReasoning:
						if opaque := reasoningOpaque(pkt.Item.ID, pkt.Item.EncryptedContent); opaque != nil {
							f.Opaque = opaque
						}
					case MessageMessage, MessageComputerCall, MessageFunctionCall, MessageCodeInterpreterCall, MessageLocalShellCall, MessageMcpListTools, MessageMcpApprovalRequest, MessageMcpCall, MessageShellCall, MessageApplyPatchCall, MessageCustomToolCall, MessageToolSearchCall, MessageToolSearchOutput, MessageProgram, MessageProgramOutput, MessageAdditionalTools, MessageComputerCallOutput, MessageFunctionCallOutput, MessageLocalShellCallOutput, MessageMcpApprovalResponse, MessageShellCallOutput, MessageApplyPatchCallOutput, MessageCustomToolCallOutput, MessageItemReference, MessageCompaction, MessageCompactionTrigger, MessageConfigurationUpdate:
					default:
						// The default stance is to ignore this event since it's generally duplicate information.
					}
				case ResponseContentPartAdded:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/content_part/added
					switch pkt.Part.Type {
					case ContentOutputText:
						if len(pkt.Part.Annotations) > 0 {
							finalErr = &internal.BadError{Err: fmt.Errorf("implement citations: %#v", pkt.Part.Annotations)}
							return
						}
						if pkt.Part.Text != "" {
							finalErr = &internal.BadError{Err: fmt.Errorf("unexpected text: %q", pkt.Part.Text)}
							return
						}
					case ContentRefusal:
						// Refusal content part; the actual text arrives via ResponseRefusalDelta.
						refused = true
					case ContentInputText, ContentInputImage, ContentInputFile:
						finalErr = &internal.BadError{Err: fmt.Errorf("implement part: %q", pkt.Part.Type)}
						return
					default:
						finalErr = &internal.BadError{Err: fmt.Errorf("implement part: %q", pkt.Part.Type)}
						return
					}
				case ResponseContentPartDone:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/content_part/done
					// Unnecessary, as we already streamed the content in ResponseContentPartAdded.
				case ResponseOutputTextDelta:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/output_text/delta
					f.Text = pkt.Delta
				case ResponseOutputTextDone:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/output_text/done
					// Unnecessary, we captured the text via ResponseOutputTextDelta.

				case ResponseRefusalDelta:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/refusal/delta
					// Surface refusal text so the caller can see the reason.
					f.Text = pkt.Delta
					refused = true
				case ResponseRefusalDone:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/refusal/done
					refused = true

				case ResponseFunctionCallArgumentsDelta:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/function_call_arguments/delta
					key := toolCallKey(pkt.ItemID, pkt.OutputIndex)
					if tc, ok := pendingToolCalls[key]; ok {
						tc.Arguments += pkt.Delta
					}
				case ResponseFunctionCallArgumentsDone:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/function_call_arguments/done
					key := toolCallKey(pkt.ItemID, pkt.OutputIndex)
					tc, ok := pendingToolCalls[key]
					if !ok {
						finalErr = &internal.BadError{Err: fmt.Errorf("unexpected function call arguments done for item %q (output_index %d)", pkt.ItemID, pkt.OutputIndex)}
						return
					}
					if pkt.Arguments != "" {
						tc.Arguments = pkt.Arguments
					}
					f.ToolCall = *tc
					delete(pendingToolCalls, key)

				case ResponseFileSearchCallInProgress, ResponseFileSearchCallSearching:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/file_search_call/in_progress
					// Data is sent in ResponseOutputItemDone.
				case ResponseFileSearchCallCompleted:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/file_search_call/completed
					// Data is sent in ResponseOutputItemDone.

				case ResponseWebSearchCallInProgress:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/web_search_call/in_progress
					// Data is sent in ResponseOutputItemDone.
				case ResponseWebSearchCallSearching:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/web_search_call/searching
					// Data is sent in ResponseOutputItemDone.
				case ResponseWebSearchCallCompleted:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/web_search_call/completed
					// Data is sent in ResponseOutputItemDone.

				case ResponseReasoningSummaryPartAdded:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/reasoning_summary_part/added
				case ResponseReasoningSummaryPartDone:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/reasoning_summary_part/done
				case ResponseReasoningSummaryTextDelta:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/reasoning_summary_text/delta
					f.Reasoning = pkt.Delta
				case ResponseReasoningSummaryTextDone:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/reasoning_summary_text/done
				case ResponseReasoningTextDelta:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/reasoning_text/delta
					// I'm not sure it will ever happen.
					f.Reasoning = pkt.Delta
				case ResponseReasoningTextDone:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/reasoning_text/done

				case ResponseImageGenerationCallCompleted, ResponseImageGenerationCallGenerating, ResponseImageGenerationCallInProgress, ResponseImageGenerationCallPartialImage:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/image_generation_call/completed
					// Final image data is sent in ResponseOutputItemDone.

				case ResponseMCPCallArgumentsDelta, ResponseMCPCallArgumentsDone, ResponseMCPCallCompleted, ResponseMCPCallFailed, ResponseMCPCallInProgress, ResponseMCPListToolsCompleted, ResponseMCPListToolsFailed, ResponseMCPListToolsInProgress:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/mcp_call_arguments/delta
					finalErr = &internal.BadError{Err: fmt.Errorf("implement packet: %q", pkt.Type)}
					return

				case ResponseCodeInterpreterCallInProgress, ResponseCodeInterpreterCallInterpreting, ResponseCodeInterpreterCallCompleted, ResponseCodeInterpreterCallDelta, ResponseCodeInterpreterCallDone:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/code_interpreter_call/in_progress
					finalErr = &internal.BadError{Err: fmt.Errorf("implement packet: %q", pkt.Type)}
					return

				case ResponseOutputTextAnnotationAdded:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/output_text/annotation/added
					switch pkt.Annotation.Type {
					case "url_citation":
						f.Citation.StartIndex = pkt.Annotation.StartIndex
						f.Citation.EndIndex = pkt.Annotation.EndIndex
						f.Citation.Sources = []genai.CitationSource{
							{Type: genai.CitationWeb, URL: pkt.Annotation.URL, Title: pkt.Annotation.Title},
						}
					case "file_citation", "container_file_citation":
						f.Citation.StartIndex = pkt.Annotation.StartIndex
						f.Citation.EndIndex = pkt.Annotation.EndIndex
						f.Citation.Sources = []genai.CitationSource{
							{Type: genai.CitationDocument, ID: pkt.Annotation.FileID},
						}
					case "file_path":
						f.Citation.Sources = []genai.CitationSource{
							{Type: genai.CitationDocument, ID: pkt.Annotation.FileID},
						}
					default:
						finalErr = &internal.BadError{Err: fmt.Errorf("implement annotation type: %q", pkt.Annotation.Type)}
						return
					}
				case ResponseKeepalive:
					// Heartbeat sent during long reasoning to keep the connection alive.
					// Ignore.
				case ResponseQueued:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/queued
					// Ignore.
				case ResponseSteerAccepted, ResponseSteerPending:
					// WebSocket steering lifecycle notifications; surfaced in full via GenStreamRaw.
				case ResponseSteerFailed:
					if SteerErrorCode(pkt.ErrorVal.Code) == SteerErrorSuccessorCreationFailed {
						finalErr = &pkt.ErrorResponse
						return
					}

				case ResponseCustomToolCallInputDelta, ResponseCustomToolCallInputDone:
					// https://platform.openai.com/docs/api-reference/responses_streaming/response/custom_tool_call_input/delta
					finalErr = &internal.BadError{Err: fmt.Errorf("implement packet: %q", pkt.Type)}
					return

				default:
					finalErr = &internal.BadError{Err: fmt.Errorf("implement packet: %q", pkt.Type)}
					return
				}
				if !yield(f) {
					return
				}
			}
			if len(pendingToolCalls) != 0 {
				finalErr = &internal.BadError{Err: errors.New("unexpected pending tool call")}
				return
			}
			if refused {
				u.FinishReason = genai.FinishedContentFilter
			}
		}, func() (genai.Usage, [][]genai.Logprob, error) {
			return u, l, finalErr
		}
}

// Opaque keys stored in Reply.Opaque between calls.
const (
	opaqueResponseID       = "response_id"
	opaqueSentMsgs         = "sent_msgs"
	opaqueEncryptedContent = "encrypted_content"
	opaqueReasoningID      = "reasoning_id"
	opaquePhase            = "phase"
)

type streamItemKey struct {
	itemID      string
	outputIndex int64
}

func toolCallKey(itemID string, outputIndex int64) streamItemKey {
	if itemID != "" {
		return streamItemKey{itemID: itemID}
	}
	return streamItemKey{outputIndex: outputIndex}
}

// getExplicitPrevID extracts an explicit PreviousResponseID from GenOptionText options.
func getExplicitPrevID(opts []genai.GenOption) string {
	for _, opt := range opts {
		if t, ok := opt.(*GenOptionText); ok && t.PreviousResponseID != "" {
			return t.PreviousResponseID
		}
	}
	return ""
}

// findPrevMeta searches msgs for session metadata stored directly in Reply.Opaque.
func findPrevMeta(msgs genai.Messages) (sentMsgs int, respID string) {
	for _, msg := range slices.Backward(msgs) {
		for j := range msg.Replies {
			if msg.Replies[j].Opaque != nil {
				if id, ok := msg.Replies[j].Opaque[opaqueResponseID].(string); ok && id != "" {
					respID = id
				}
				if n, ok := msg.Replies[j].Opaque[opaqueSentMsgs].(float64); ok {
					sentMsgs = int(n)
				}
				if respID != "" {
					return
				}
			}
		}
	}
	return
}

// deltaMessages computes the delta from msgs based on sentMsgs, and strips
// Opaque-only replies that Init/From rejects.
func deltaMessages(msgs genai.Messages, sentMsgs int) genai.Messages {
	var delta genai.Messages
	if sentMsgs <= len(msgs) {
		delta = msgs[sentMsgs:]
	} else {
		delta = msgs
	}
	cleaned := make(genai.Messages, 0, len(delta))
	for i := range delta {
		m := delta[i]
		if len(m.Replies) > 0 {
			filtered := make([]genai.Reply, 0, len(m.Replies))
			for j := range m.Replies {
				r := m.Replies[j]
				if len(r.Opaque) > 0 {
					// Only remove our session bookkeeping, never caller-owned replay metadata.
					r.Opaque = maps.Clone(r.Opaque)
					delete(r.Opaque, opaqueResponseID)
					delete(r.Opaque, opaqueSentMsgs)
					if len(r.Opaque) == 0 {
						r.Opaque = nil
						if r.Text == "" && r.ToolCall.IsZero() && r.Reasoning == "" && r.Doc.IsZero() && r.Citation.IsZero() {
							continue
						}
					}
				}
				filtered = append(filtered, r)
			}
			if len(filtered) == 0 && len(m.Requests) == 0 && len(m.ToolCallResults) == 0 {
				continue
			}
			m.Replies = filtered
		}
		cleaned = append(cleaned, m)
	}
	return cleaned
}

// emitMeta returns a Reply carrying session metadata for delta tracking.
//
// inputMsgCount is the number of messages provided to the request. The response
// is appended as the next assistant message by callers, but is already stored
// server-side under respID, so the next delta must skip it too.
func emitMeta(respID string, inputMsgCount int) genai.Reply {
	return genai.Reply{Opaque: map[string]any{
		opaqueResponseID: respID,
		opaqueSentMsgs:   float64(inputMsgCount + 1),
	}}
}

// streamWithRespID returns a filtered iterator that passes through all events from src
// while capturing the response ID from terminal events (ResponseCompleted, ResponseFailed,
// ResponseIncomplete).
func streamWithRespID(src iter.Seq[ResponseStreamChunkResponse], respID *string) iter.Seq[ResponseStreamChunkResponse] {
	return func(yield func(ResponseStreamChunkResponse) bool) {
		for pkt := range src {
			switch pkt.Type {
			case ResponseCompleted, ResponseFailed, ResponseIncomplete:
				if pkt.Response.ID != "" {
					*respID = pkt.Response.ID
				}
			default:
			}
			if !yield(pkt) {
				return
			}
		}
	}
}

var _ genai.Provider = &Client{}

// Embed implements [genai.Provider] with the configured model.
func (c *Client) Embed(ctx context.Context, in *genai.EmbeddingRequest) (*genai.EmbeddingResponse, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	return c.shared.Embed(ctx, in)
}

// EmbedRaw exposes the native OpenAI /v1/embeddings endpoint.
// The request specifies its own model independently of generation configuration.
func (c *Client) EmbedRaw(ctx context.Context, in *openaibase.EmbeddingRequest, out *openaibase.EmbeddingResponse) error {
	if c.auth == AuthCodex {
		return &base.ErrNotSupported{}
	}
	return c.shared.EmbedRaw(ctx, in, out)
}

// Ping verifies this client's authentication against its model catalog without inference.
func (c *Client) Ping(ctx context.Context) error {
	if c.auth == AuthCodex {
		_, err := c.codexModels(ctx)
		return err
	}
	shared := c.shared
	shared.PreloadedModels = nil
	_, err := shared.ListModels(ctx)
	return err
}

func (c *Client) codexModels(ctx context.Context) ([]genai.Model, error) {
	var out codexModelsResponse
	if err := c.impl.DoRequest(ctx, "GET", apiURL+"/models?client_version=0.164.0", nil, &out); err != nil {
		return nil, err
	}
	models := make([]genai.Model, 0, len(out.Models))
	for i := range out.Models {
		if out.Models[i].Slug != "" {
			models = append(models, &out.Models[i])
		}
	}
	if len(models) == 0 {
		return nil, errors.New("codex subscription returned an empty model catalog")
	}
	return models, nil
}

// codexSyncRaw collects native output items even when response.completed omits output.
func (c *Client) codexSyncRaw(ctx context.Context, in, out *Response) error {
	chunks, end := c.GenStreamRaw(ctx, in)
	var items []Message
	observed := iter.Seq[ResponseStreamChunkResponse](func(yield func(ResponseStreamChunkResponse) bool) {
		for p := range chunks {
			if p.Type == ResponseOutputItemDone {
				items = append(items, p.Item)
			}
			if p.Type == ResponseCompleted {
				*out = p.Response
			}
			if !yield(p) {
				return
			}
		}
	})
	fragments, finish := ProcessStream(observed)
	for range fragments {
	}
	_, _, err := finish()
	if rawErr := end(); rawErr != nil {
		return rawErr
	}
	if err != nil {
		return err
	}
	if len(out.Output) == 0 {
		out.Output = items
	}
	return nil
}

// prepareDelta resolves the delta messages and previous_response_id for GenSync/GenStream.
//
// It inspects msgs for session metadata (via Reply.Opaque) and GenOptionText for an explicit
// PreviousResponseID (which takes precedence). When metadata is found, only unsent messages are
// returned and Opaque-only bookkeeping replies are stripped.
func (c *Client) prepareDelta(msgs genai.Messages, opts []genai.GenOption) (cleaned genai.Messages, prevRespID string) {
	sentMsgs, respID := findPrevMeta(msgs)
	// An explicit PreviousResponseID in opts takes precedence over Opaque metadata.
	if explicitID := getExplicitPrevID(opts); explicitID != "" {
		respID = explicitID
	}
	if respID != "" {
		cleaned = deltaMessages(msgs, sentMsgs)
		return cleaned, respID
	}
	return msgs, ""
}

func (c *Client) dialWebSocket(ctx context.Context) (*websocket.Conn, error) {
	if c.auth == AuthCodex {
		return nil, &base.ErrNotSupported{}
	}
	if c.impl.Model == "" {
		return nil, errors.New("a model is required")
	}
	// Derive WebSocket URL from the client's base URL.
	wsURL := strings.Replace(c.baseURL, "https://", "wss://", 1)
	wsURL = strings.Replace(wsURL, "http://", "ws://", 1)
	wsURL += "/responses"

	raw, _, err := websocket.Dial(ctx, wsURL, &websocket.DialOptions{ //nolint:bodyclose // coder/websocket owns the response body.
		HTTPClient: &c.impl.Client,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to connect to websocket %s: %w", wsURL, err)
	}
	raw.SetReadLimit(-1)
	return raw, nil
}

// connectLive opens the GPT-Live session documented on
// [Client.ConnectRealtime].
func (c *Client) connectLive(ctx context.Context, opts []genai.RealtimeOption) (genai.RealtimeSession, error) {
	cfg, err := c.liveConfig(opts, false)
	if err != nil {
		return nil, err
	}
	start := LiveStartMessage{Type: LiveEventSessionStart, Session: cfg.session}
	o := &cfg.opt
	data, err := json.Marshal(&start, internal.JSONMarshalOptions)
	if err != nil {
		return nil, fmt.Errorf("encode OpenAI Live setup: %w", err)
	}
	ws, err := realtime.Dial(ctx, o.Endpoint, c.HTTPClient(), maxMessageBytes, o.PingInterval, o.PingTimeout)
	if err != nil {
		return nil, err
	}
	s := newLiveSession(ws, o.PingTimeout, cfg.names)
	if err := s.setup(ctx, data, &start.Session); err != nil {
		return nil, errors.Join(err, ws.Close())
	}
	s.info.Capabilities.ToolResults = cfg.tools
	keepalive, err := json.Marshal(&LiveAudioAppendMessage{Type: LiveEventInputAudioAppend, Audio: make([]byte, s.info.InputFormat.SampleRate*2*int(liveKeepaliveTick)/int(time.Second)), EventID: LiveKeepaliveEventID}, internal.JSONMarshalOptions)
	if err != nil {
		return nil, errors.Join(fmt.Errorf("encode OpenAI Live keepalive: %w", err), ws.Close())
	}
	s.lastAudio = time.Now()
	// The keepalive lives as long as the connection, past the setup context.
	life := context.WithoutCancel(ctx)
	s.wg.Go(func() { s.keepalive(life, keepalive) })
	return s, nil
}

// liveConfig maps the options documented on [Client.ConnectRealtime] to the
// startup configuration. With webrtc, the SDP negotiates the codec, so PCM
// formats are rejected and Audio.Format stays unset.
func (c *Client) liveConfig(opts []genai.RealtimeOption, webrtc bool) (*liveSetup, error) {
	cfg := &liveSetup{session: LiveSessionConfig{Model: c.ModelID()}}
	o := &cfg.opt
	var voice string
	var tools []genai.RealtimeTool
	rate := 0
	var unsupported []string
	// TODO: Replace the nil, duplicate type and Validate checks of this loop
	// with realtime.CheckOptions, and those of the other realtime constructors
	// that copy them: openaibase realtime_session.go and
	// realtime_transcription.go, gemini, llamacpp, mistral and moss client.go.
	// Done when no constructor builds its own seen map.
	seen := make(map[reflect.Type]struct{}, len(opts))
	for _, opt := range opts {
		if opt == nil || (reflect.ValueOf(opt).Kind() == reflect.Pointer && reflect.ValueOf(opt).IsNil()) {
			return nil, errors.New("realtime option must not be nil")
		}
		t := reflect.TypeOf(opt)
		if _, ok := seen[t]; ok {
			return nil, fmt.Errorf("duplicate realtime option type %s", t)
		}
		seen[t] = struct{}{}
		if err := opt.Validate(); err != nil {
			return nil, fmt.Errorf("realtime option %T: %w", opt, err)
		}
		switch v := opt.(type) {
		case genai.RealtimeOptionInstructions:
			cfg.session.Instructions = string(v)
		case *genai.RealtimeOptionTools:
			tools = v.Tools
		case *genai.RealtimeOptionAudio:
			voice = v.Voice
			in, out := v.InputFormat.SampleRate, v.OutputFormat.SampleRate
			badIn := in != 0 && (webrtc || (in != liveRate && in != liveLowRate))
			badOut := out != 0 && (webrtc || (out != liveRate && out != liveLowRate))
			if badIn || (in != 0 && out != 0 && in != out) {
				unsupported = append(unsupported, "RealtimeOptionAudio.InputFormat")
			}
			if badOut || (in != 0 && out != 0 && in != out) {
				unsupported = append(unsupported, "RealtimeOptionAudio.OutputFormat")
			}
			rate = cmp.Or(in, out)
			if v.InputLanguage != "" {
				unsupported = append(unsupported, "RealtimeOptionAudio.InputLanguage")
			}
			if v.OutputLanguage != "" {
				unsupported = append(unsupported, "RealtimeOptionAudio.OutputLanguage")
			}
		case genai.Modalities:
			if len(v) != 0 && !slices.Equal(v, genai.Modalities{genai.ModalityAudio}) {
				unsupported = append(unsupported, "Modalities")
			}
		case genai.RealtimeTurnDetection:
			if v != "" {
				unsupported = append(unsupported, "RealtimeTurnDetection")
			}
		case genai.EffortLevel:
			if v != "" {
				unsupported = append(unsupported, "EffortLevel")
			}
		case genai.ReasoningOutput:
			// The session decodes no reasoning event, and IncludeReasoning
			// only requests reasoning where available.
		case *openaibase.RealtimeOption:
			*o = *v
			unsupported = append(unsupported, unsupportedLiveOptions(o)...)
		default:
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}
	if len(unsupported) != 0 {
		return nil, fmt.Errorf("OpenAI Live: %w", &base.ErrNotSupported{Options: unsupported})
	}
	if voice != "" && o.VoiceID != "" {
		return nil, errors.New("OpenAI Live cannot set both openaibase.Voice and VoiceID")
	}
	if len(tools) != 0 {
		// gpt-6-luna is the default backend recommended by
		// https://developers.openai.com/api/docs/guides/live-delegation
		r := &LiveResponsesDelegation{Model: cmp.Or(o.LiveDelegationModel, "gpt-6-luna"), ParallelToolCalls: o.ParallelToolCalls}
		if err := r.Tools.Init(tools); err != nil {
			return nil, err
		}
		cfg.names = r.Tools.Names()
		cfg.tools = true
		cfg.session.Delegation = &LiveDelegation{Type: LiveDelegationResponses, Responses: r}
		cfg.session.Instructions = liveToolInstructions(cfg.session.Instructions, tools)
	} else if o.LiveDelegationModel != "" || o.ParallelToolCalls != nil {
		return nil, errors.New("OpenAI Live LiveDelegationModel and ParallelToolCalls require RealtimeOptionTools")
	}
	if !webrtc {
		cfg.session.Audio.Format = openaibase.AudioFormat{Type: openaibase.AudioPCM, Rate: cmp.Or(rate, liveRate)}
	}
	if voice != "" || o.VoiceID != "" {
		cfg.session.Audio.Output = &LiveAudioOutput{Voice: openaibase.Voice{Name: voice, ID: o.VoiceID}}
	}
	if o.Endpoint == "" {
		o.Endpoint = "wss://api.openai.com/v1/live/sessions"
	}
	if o.PingInterval == 0 {
		o.PingInterval = 30 * time.Second
	}
	if o.PingTimeout == 0 {
		o.PingTimeout = 10 * time.Second
	}
	return cfg, nil
}
