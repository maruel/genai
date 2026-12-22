// Copyright 2024 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenAI Chat Completions client: audio output, stored completions, batches, files, realtime, embeddings

// Package openaichat implements a client for the OpenAI Chat Completion API.
//
// # When to use Chat Completions
//
// As of December 2026, Chat Completions and Responses accept audio input on
// supported models. Only Chat Completions can return spoken replies in the same
// request. Use [GenOptionAudio] to select the voice and output format.
//
// Responses also lacks several Chat Completions features. Use
// [genai.GenOptionText.Stop] for stop sequences and [genai.GenOptionSeed] for
// best-effort reproducibility. Raw requests via [ChatRequest] also support
// multiple choices (n), predicted outputs (prediction), token bias
// (logit_bias), and repetition penalties
// (frequency_penalty and presence_penalty). Support varies by model.
//
// To reassess these differences, see OpenAI's [migration guide] and compare
// the [Chat Completions] and [Responses] request parameters.
//
// Embedding requests use [Client.Embed] or [Client.EmbedRaw]. Shared native
// types and embedding controls are documented in [openaibase].
//
// [migration guide]: https://developers.openai.com/api/docs/guides/migrate-to-responses
// [Chat Completions]: https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
// [Responses]: https://developers.openai.com/api/reference/resources/responses/methods/create
package openaichat

// See official client at https://github.com/openai/openai-go

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/maruel/roundtrippers"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/bb"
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

// GenOptionText defines OpenAI specific options.
type GenOptionText struct {
	// ServiceTier specify the priority.
	ServiceTier ServiceTier
	// PromptCacheKey routes similar requests to improve cache hit rates.
	PromptCacheKey string
	// PromptCacheRetention sets prompt cache retention policy ("in_memory" or "24h").
	PromptCacheRetention string
	// SafetyIdentifier is a stable end-user identifier for abuse detection.
	SafetyIdentifier string
	// Store overrides server-side completion storage when non-nil (default true).
	Store *bool
	// Verbosity constrains the verbosity of the model's response ("low", "medium", or "high").
	Verbosity Verbosity
}

// Validate checks for invalid fields.
func (o *GenOptionText) Validate() error {
	if err := o.ServiceTier.Validate(); err != nil {
		return err
	}
	return o.Verbosity.Validate()
}

// GenOptionAudio specifies audio generation options for audio models like gpt-audio.
//
// See https://platform.openai.com/docs/guides/audio
type GenOptionAudio struct {
	// Voice is the built-in voice name to use for speech synthesis.
	//
	// Supported voices: "alloy", "ash", "ballad", "cedar", "coral", "echo", "fable", "marin", "nova", "onyx", "sage", "shimmer", "verse".
	// Mutually exclusive with VoiceID. When both Voice and VoiceID are empty, defaults to "alloy".
	Voice string
	// VoiceID is a custom voice ID (e.g. "voice_1234"), serialized as {"id": "..."}.
	//
	// Mutually exclusive with Voice.
	VoiceID string
	// Format is the output audio format.
	//
	// Supported formats: "mp3", "wav", "flac", "opus", "pcm16", "aac".
	// When empty, defaults to "mp3".
	Format string
}

// Validate checks for invalid fields.
func (o *GenOptionAudio) Validate() error {
	if o.Voice != "" && o.VoiceID != "" {
		return errors.New("GenOptionAudio.Voice and VoiceID are mutually exclusive")
	}
	return nil
}

//

// In May 2025, OpenAI started pushing for Response API. They say it's the only way to keep reasoning items.
// It's interesting because Anthropic did that with the old API but OpenAI can't. Shrug.
// https://cookbook.openai.com/examples/responses_api/reasoning_items
// https://platform.openai.com/docs/api-reference/responses/create
// TODO: Switch over.

// RealtimeSession is the concrete OpenAI realtime session returned by
// [Client.ConnectRealtime]. It is [openaibase.Session]; see it for the session
// contract.
type RealtimeSession = openaibase.Session

// RealtimeOption configures OpenAI Realtime beyond the portable session contract.
type RealtimeOption = openaibase.RealtimeOption

// Client implements [genai.Provider].
type Client struct {
	base.NotImplemented

	impl   base.Provider[*ErrorResponse, *ChatRequest, *ChatResponse, ChatStreamChunkResponse]
	shared openaibase.Client
	// realtimeAudio means the scoreboard measured the model speaking in realtime
	// sessions but not in chat.
	realtimeAudio bool
}

// New creates a new client to talk to the OpenAI platform API.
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
// subsets in ProviderOptionModalities. Unless the scoreboard also measured it
// speaking in chat, chat calls return text, and fail with [base.ErrNotSupported]
// when the output modalities hold audio without text; use
// [Client.ConnectRealtime] for speech.
//
// # Documents
//
// OpenAI supports many types of documents, listed at
// https://platform.openai.com/docs/assistants/tools/file-search#supported-files
func New(ctx context.Context, opts ...genai.ProviderOption) (*Client, error) {
	var apiKey, model string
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
		default:
			return nil, fmt.Errorf("unsupported option type %T", opt)
		}
	}
	const apiKeyURL = "https://platform.openai.com/settings/organization/api-keys"
	var err error
	if apiKey == "" {
		if apiKey = os.Getenv("OPENAI_API_KEY"); apiKey == "" {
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
		case genai.ModalityAudio, genai.ModalityEmbedding, genai.ModalityImage, genai.ModalityText:
		default:
			return nil, fmt.Errorf("unexpected option Modalities %s, only audio, embedding, image or text are supported", modalities)
		}
	default:
		return nil, fmt.Errorf("unexpected option Modalities %s, only audio, embedding, image or text are supported", modalities)
	}
	t := base.DefaultTransport
	if wrapper != nil {
		t = wrapper(t)
	}
	const baseURL = "https://api.openai.com/v1"
	c := &Client{
		impl: base.Provider[*ErrorResponse, *ChatRequest, *ChatResponse, ChatStreamChunkResponse]{
			GenSyncURL:      baseURL + "/chat/completions",
			ProcessStream:   ProcessStream,
			PreloadedModels: preloadedModels,
			ProcessHeaders:  openaibase.ProcessHeaders,
			ProviderBase: base.ProviderBase[*ErrorResponse]{
				// OpenAI error message prints the api key URL already.
				APIKeyURL: "",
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
			case genai.ModalityAudio:
				if c.impl.Model, err = c.selectBestAudioModel(ctx, model); err != nil {
					return nil, err
				}
				c.impl.OutputModalities = genai.Modalities{mod}
			case genai.ModalityDocument:
				// TODO: Soon, because it's cool.
				return nil, fmt.Errorf("automatic model selection is not implemented yet for modality %s (send PR to add support)", modalities)
			default:
				// TODO: Soon, because it's cool.
				return nil, fmt.Errorf("automatic model selection is not implemented yet for modality %s (send PR to add support)", modalities)
			}
		default:
			c.impl.Model = model
			c.realtimeAudio = rtOutputs != nil && !slices.Contains(sb.ChatOutputs(model), genai.ModalityAudio)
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
	return "openaichat"
}

// GenSyncRaw provides access to the raw API.
func (c *Client) GenSyncRaw(ctx context.Context, in *ChatRequest, out *ChatResponse) error {
	out.audioFormat = in.Audio.Format
	return c.impl.GenSyncRaw(ctx, in, out)
}

// GenStreamRaw provides access to the raw API.
func (c *Client) GenStreamRaw(ctx context.Context, in *ChatRequest) (events iter.Seq[ChatStreamChunkResponse], finish func() error) {
	return c.impl.GenStreamRaw(ctx, in)
}

// CompletionGetRaw retrieves a stored chat completion via GET /v1/chat/completions/{id}.
//
// https://platform.openai.com/docs/api-reference/chat/get
func (c *Client) CompletionGetRaw(ctx context.Context, id string) (*ChatResponse, error) {
	if id == "" {
		return nil, errors.New("completion ID is required")
	}
	out := &ChatResponse{}
	u := c.shared.BaseURL + "/chat/completions/" + url.PathEscape(id)
	if err := c.impl.DoRequest(ctx, http.MethodGet, u, nil, out); err != nil {
		return nil, err
	}
	return out, nil
}

// CompletionUpdateRaw updates metadata on a stored chat completion via POST /v1/chat/completions/{id}.
//
// https://platform.openai.com/docs/api-reference/chat/update
func (c *Client) CompletionUpdateRaw(ctx context.Context, id string, in *CompletionUpdateRequest) (*ChatResponse, error) {
	if id == "" {
		return nil, errors.New("completion ID is required")
	}
	if in == nil {
		return nil, errors.New("completion update request is required")
	}
	out := &ChatResponse{}
	u := c.shared.BaseURL + "/chat/completions/" + url.PathEscape(id)
	if err := c.impl.DoRequest(ctx, http.MethodPost, u, in, out); err != nil {
		return nil, err
	}
	return out, nil
}

// CompletionDeleteRaw deletes a stored chat completion via DELETE /v1/chat/completions/{id}.
//
// https://platform.openai.com/docs/api-reference/chat/delete
func (c *Client) CompletionDeleteRaw(ctx context.Context, id string) (*CompletionDeleteResponse, error) {
	if id == "" {
		return nil, errors.New("completion ID is required")
	}
	out := &CompletionDeleteResponse{}
	u := c.shared.BaseURL + "/chat/completions/" + url.PathEscape(id)
	if err := c.impl.DoRequest(ctx, http.MethodDelete, u, nil, out); err != nil {
		return nil, err
	}
	return out, nil
}

// CompletionsListRaw lists stored chat completions via GET /v1/chat/completions.
//
// https://platform.openai.com/docs/api-reference/chat/list
func (c *Client) CompletionsListRaw(ctx context.Context, opts *CompletionsListOptions) (*CompletionsListResponse, error) {
	u := c.shared.BaseURL + "/chat/completions"
	if opts != nil {
		if err := opts.Validate(); err != nil {
			return nil, err
		}
		if q := opts.query(); q != "" {
			u += "?" + q
		}
	}
	out := &CompletionsListResponse{}
	if err := c.impl.DoRequest(ctx, http.MethodGet, u, nil, out); err != nil {
		return nil, err
	}
	return out, nil
}

// CompletionMessagesListRaw lists messages in a stored chat completion via GET /v1/chat/completions/{id}/messages.
//
// https://platform.openai.com/docs/api-reference/chat/getMessages
func (c *Client) CompletionMessagesListRaw(ctx context.Context, id string, opts *CompletionMessagesListOptions) (*CompletionMessagesListResponse, error) {
	if id == "" {
		return nil, errors.New("completion ID is required")
	}
	u := c.shared.BaseURL + "/chat/completions/" + url.PathEscape(id) + "/messages"
	if opts != nil {
		if err := opts.Validate(); err != nil {
			return nil, err
		}
		if q := opts.query(); q != "" {
			u += "?" + q
		}
	}
	out := &CompletionMessagesListResponse{}
	if err := c.impl.DoRequest(ctx, http.MethodGet, u, nil, out); err != nil {
		return nil, err
	}
	return out, nil
}

// GenAsync implements [genai.Provider].
//
// It requests the providers' batch API and returns the job ID. It can take up to 24 hours to complete.
func (c *Client) GenAsync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Job, error) {
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return "", err
	}
	fileID, err := c.CacheAddRequest(ctx, msgs, "TODO", "batch.json", 24*time.Hour, opts...)
	if err != nil {
		return "", err
	}
	b := BatchRequest{CompletionWindow: "24h", Endpoint: "/v1/chat/completions", InputFileID: fileID}
	resp, err := c.GenAsyncRaw(ctx, b)
	if len(resp.Errors.Data) != 0 {
		var errs []error
		for _, d := range resp.Errors.Data {
			errs = append(errs, fmt.Errorf("batch error on line %d: %s (%s)", d.Line, d.Message, d.Code))
		}
		err = errors.Join(err, errors.Join(errs...))
	}
	return genai.Job(resp.ID), err
}

// GenAsyncRaw runs an asynchronous generation request.
func (c *Client) GenAsyncRaw(ctx context.Context, b BatchRequest) (Batch, error) {
	return c.shared.BatchCreate(ctx, &b)
}

// PokeResult implements [genai.Provider].
//
// It retrieves the result for a job ID.
func (c *Client) PokeResult(ctx context.Context, id genai.Job) (genai.Result, error) {
	res := genai.Result{}
	resp, err := c.PokeResultRaw(ctx, id)
	if len(resp.Errors.Data) != 0 {
		errs := make([]error, 0, len(resp.Errors.Data))
		for _, d := range resp.Errors.Data {
			errs = append(errs, fmt.Errorf("batch error on line %d: %s (%s)", d.Line, d.Message, d.Code))
		}
		err = errors.Join(err, errors.Join(errs...))
	}
	if resp.Status == "validating" || resp.Status == "in_progress" || resp.Status == "finalizing" {
		res.Usage.FinishReason = genai.Pending
	}
	if resp.OutputFileID != "" {
		f, err2 := c.shared.FileGet(ctx, resp.OutputFileID)
		if f != nil {
			defer func() { _ = f.Close() }()
			out := BatchRequestOutput{}
			if err3 := json.UnmarshalDecode(jsontext.NewDecoder(f), &out, json.RejectUnknownMembers(!c.impl.Lenient)); err3 != nil {
				return res, errors.Join(err, err2, err3)
			}
			var err4 error
			res, err4 = out.Response.Body.ToResult()
			if err4 == nil && out.Error.Message != "" {
				err4 = fmt.Errorf("error %s: %s", out.Error.Code, out.Error.Message)
			}
			err = errors.Join(err, err2, err4)
		} else {
			err = errors.Join(err, err2)
		}
	}
	// TODO: Delete the input and output files.
	return res, err
}

// PokeResultRaw polls an asynchronous generation request.
func (c *Client) PokeResultRaw(ctx context.Context, id genai.Job) (Batch, error) {
	return c.shared.BatchGet(ctx, string(id))
}

// Cancel cancels an in-progress batch. The batch will be in status cancelling for up to 10 minutes, before
// changing to cancelled, where it will have partial results (if any) available in the output file.
func (c *Client) Cancel(ctx context.Context, id genai.Job) error {
	_, err := c.CancelRaw(ctx, id)
	return err
}

// CancelRaw cancels a batch request.
func (c *Client) CancelRaw(ctx context.Context, id genai.Job) (Batch, error) {
	// TODO: Delete the file too.
	return c.shared.BatchCancel(ctx, string(id))
}

// CacheAddRequest adds a cache entry.
func (c *Client) CacheAddRequest(ctx context.Context, msgs genai.Messages, name, displayName string, ttl time.Duration, opts ...genai.GenOption) (string, error) {
	if err := c.impl.Validate(); err != nil {
		return "", err
	}
	// Upload the messages and options as a file.
	b := BatchRequestInput{CustomID: name, Method: "POST", URL: "/v1/chat/completions"}
	if err := b.Body.Init(msgs, c.impl.Model, opts...); err != nil {
		return "", err
	}
	raw, err := json.Marshal(b, internal.JSONMarshalOptions)
	if err != nil {
		return "", err
	}
	f, err := c.shared.FileAdd(ctx, displayName, bytes.NewReader(raw), nil)
	if err != nil {
		return "", err
	}
	return f.ID, nil
}

// CacheList lists cache entries.
func (c *Client) CacheList(ctx context.Context) ([]genai.CacheEntry, error) {
	resp, err := c.shared.FilesList(ctx, nil)
	if err != nil {
		return nil, err
	}
	out := make([]genai.CacheEntry, len(resp.Data))
	for i := range resp.Data {
		out[i] = &resp.Data[i]
	}
	return out, nil
}

// CacheDelete deletes a cache entry.
func (c *Client) CacheDelete(ctx context.Context, name string) error {
	return c.shared.FileDel(ctx, name)
}

// FileAdd uploads a file with configurable purpose and optional expiration policy.
// When opts is nil, Purpose defaults to [openaibase.FilePurposeBatch].
func (c *Client) FileAdd(ctx context.Context, filename string, r io.ReadSeeker, opts *FileAddOptions) (*File, error) {
	return c.shared.FileAdd(ctx, filename, r, opts)
}

// FileGet retrieves a file's contents.
func (c *Client) FileGet(ctx context.Context, id string) (io.ReadCloser, error) {
	return c.shared.FileGet(ctx, id)
}

// FileGetMeta retrieves a file's metadata via GET /v1/files/{id}.
func (c *Client) FileGetMeta(ctx context.Context, id string) (*File, error) {
	return c.shared.FileGetMeta(ctx, id)
}

// FileDel deletes a file.
func (c *Client) FileDel(ctx context.Context, id string) error {
	return c.shared.FileDel(ctx, id)
}

// FilesList lists files with optional cursor pagination and filtering via GET /v1/files.
func (c *Client) FilesList(ctx context.Context, opts *FilesListOptions) (*FileListResponse, error) {
	return c.shared.FilesList(ctx, opts)
}

// Capabilities implements [genai.Provider].
func (c *Client) Capabilities() genai.ProviderCapabilities {
	return genai.ProviderCapabilities{Realtime: true, RealtimePeer: true, Embed: true,
		GenAsync: true,
		Caching:  true,
	}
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

// ConnectRealtime opens an OpenAI GA realtime conversation with this client's
// explicit model and HTTP authentication transport. It uses the shared OpenAI
// realtime implementation; see [openaibase.ConnectRealtimeSession] for setup
// options. A conversation session is a [*RealtimeSession]. Type assert the
// interface result to call [openaibase.Session.SendRaw]. GPT-Live models are
// only served by [github.com/maruel/genai/providers/openairesponses.Client].
func (c *Client) ConnectRealtime(ctx context.Context, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	s, err := openaibase.ConnectRealtimeSession(ctx, c.HTTPClient(), c.ModelID(), opts...)
	if err != nil {
		return nil, err
	}
	return s, nil
}

// PrepareRealtimePeer implements [genai.Provider] for a gpt-realtime model. It
// uses the shared OpenAI implementation and returns a
// [*openaibase.RealtimePeer]; see [openaibase.Client.PrepareRealtimePeer].
//
// Other models return [base.ErrNotSupported].
func (c *Client) PrepareRealtimePeer(_ context.Context, opts ...genai.RealtimeOption) (genai.RealtimePeer, error) {
	p, err := c.shared.PrepareRealtimePeer(opts...)
	if err != nil {
		return nil, err
	}
	return p, nil
}

// RealtimeClientSecretCreate creates an ephemeral client secret for Realtime
// sessions via POST /v1/realtime/client_secrets.
func (c *Client) RealtimeClientSecretCreate(ctx context.Context, req *openaibase.RealtimeClientSecretRequest) (openaibase.RealtimeClientSecretResponse, error) {
	return c.shared.RealtimeClientSecretCreate(ctx, req)
}

// ListModels implements [genai.Provider].
func (c *Client) ListModels(ctx context.Context) ([]genai.Model, error) {
	return c.shared.ListModels(ctx)
}

// GenSync implements [genai.Provider].
func (c *Client) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Result, error) {
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return genai.Result{}, err
	}
	if c.realtimeAudio && slices.Contains(c.impl.OutputModalities, genai.ModalityAudio) && !slices.Contains(c.impl.OutputModalities, genai.ModalityText) {
		return genai.Result{}, fmt.Errorf("chat cannot produce audio with model %q; use ConnectRealtime, or include text in ProviderOptionModalities: %w", c.impl.Model, &base.ErrNotSupported{Options: []string{"ProviderOptionModalities"}})
	}
	if c.shared.IsImage() {
		if len(msgs) != 1 {
			return genai.Result{}, errors.New("must pass exactly one Message")
		}
		return c.shared.GenDoc(ctx, &msgs[0], opts...)
	}
	// Build the request ourselves so GenSyncRaw can track audioFormat on the response.
	in := &ChatRequest{}
	if err := in.Init(msgs, c.impl.Model, opts...); err != nil {
		return genai.Result{}, err
	}
	out := &ChatResponse{}
	if err := c.GenSyncRaw(ctx, in, out); err != nil {
		return genai.Result{}, err
	}
	res, err := out.ToResult()
	if err != nil {
		return res, err
	}
	if err := res.Validate(); err != nil {
		return res, &internal.BadError{Err: err}
	}
	if lastResp := c.impl.LastResponseHeaders(); lastResp != nil {
		res.Usage.Limits = openaibase.ProcessHeaders(lastResp)
	}
	return res, nil
}

// GenStream implements [genai.Provider].
func (c *Client) GenStream(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], finish func() (genai.Result, error)) {
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return func(yield func(genai.Reply) bool) {}, func() (genai.Result, error) { return genai.Result{}, err }
	}
	if c.realtimeAudio && slices.Contains(c.impl.OutputModalities, genai.ModalityAudio) && !slices.Contains(c.impl.OutputModalities, genai.ModalityText) {
		err := fmt.Errorf("chat cannot produce audio with model %q; use ConnectRealtime, or include text in ProviderOptionModalities: %w", c.impl.Model, &base.ErrNotSupported{Options: []string{"ProviderOptionModalities"}})
		return func(yield func(genai.Reply) bool) {}, func() (genai.Result, error) { return genai.Result{}, err }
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
	// Build the request ourselves so makeProcessStream can use the audio format.
	in := &ChatRequest{}
	if err := in.Init(msgs, c.impl.Model, opts...); err != nil {
		return func(yield func(genai.Reply) bool) {}, func() (genai.Result, error) { return genai.Result{}, err }
	}
	// Streaming only supports pcm16 audio format.
	if in.Audio.Format == "mp3" {
		in.Audio.Format = "pcm16"
	}

	res := genai.Result{}
	var finalErr error
	fnFragments := func(yield func(genai.Reply) bool) {
		chunks, finish := c.GenStreamRaw(ctx, in)
		// Capture headers immediately after the HTTP call, before iterating.
		lastResp := c.impl.LastResponseHeaders()
		fragments, finish2 := makeProcessStream(in.Audio.Format)(chunks)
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
		var err error
		res.Usage, res.Logprobs, err = finish2()
		if finalErr == nil {
			finalErr = err
		}
		if !sent && finalErr == nil {
			finalErr = errors.New("model sent no reply")
		}
		if lastResp != nil {
			res.Usage.Limits = openaibase.ProcessHeaders(lastResp)
		}
	}
	return fnFragments, func() (genai.Result, error) {
		return res, finalErr
	}
}

// ProcessStream is the default stream processor (no audio format).
func ProcessStream(chunks iter.Seq[ChatStreamChunkResponse]) (replies iter.Seq[genai.Reply], finish func() (genai.Usage, [][]genai.Logprob, error)) {
	return makeProcessStream("")(chunks)
}

// ProcessStream converts the raw packets from the streaming API into Reply fragments.
func makeProcessStream(audioFormat string) func(iter.Seq[ChatStreamChunkResponse]) (replies iter.Seq[genai.Reply], finish func() (genai.Usage, [][]genai.Logprob, error)) {
	return func(chunks iter.Seq[ChatStreamChunkResponse]) (iter.Seq[genai.Reply], func() (genai.Usage, [][]genai.Logprob, error)) {
		var finalErr error
		u := genai.Usage{}
		var l [][]genai.Logprob
		var audioBuf string

		return func(yield func(genai.Reply) bool) {
				pendingToolCall := ToolCall{}
				for pkt := range chunks {
					if pkt.Error != nil {
						finalErr = fmt.Errorf("stream error: %s", pkt.Error.Message)
						return
					}
					if pkt.Usage.PromptTokens != 0 {
						pkt.Usage.To(&u)
						u.ServiceTier = pkt.ServiceTier
					}
					if len(pkt.Choices) != 1 {
						continue
					}
					l = append(l, pkt.Choices[0].Logprobs.To()...)
					if fr := pkt.Choices[0].FinishReason; fr != "" {
						u.FinishReason = fr.ToFinishReason()
					}
					switch role := pkt.Choices[0].Delta.Role; role {
					case "", "assistant":
					default:
						finalErr = &internal.BadError{Err: fmt.Errorf("unexpected role %q", role)}
						return
					}
					if len(pkt.Choices[0].Delta.ToolCalls) > 1 {
						finalErr = &internal.BadError{Err: fmt.Errorf("implement multiple tool calls: %#v", pkt)}
						return
					}
					if r := pkt.Choices[0].Delta.Refusal; r != "" {
						finalErr = &internal.BadError{Err: fmt.Errorf("refused: %q", r)}
						return
					}

					f := genai.Reply{}
					for _, a := range pkt.Choices[0].Delta.Annotations {
						f.Citation.StartIndex = a.URLCitation.StartIndex
						f.Citation.EndIndex = a.URLCitation.EndIndex
						f.Citation.Sources = []genai.CitationSource{{Type: genai.CitationWeb, URL: a.URLCitation.URL}}
						if !yield(f) {
							return
						}
						f = genai.Reply{}
					}

					f.Text = pkt.Choices[0].Delta.Content
					// gpt-audio streams transcript in delta.audio.transcript, not delta.content.
					if tr := pkt.Choices[0].Delta.Audio.Transcript; tr != "" {
						if f.Text == "" {
							f.Text = tr
						} else {
							f.Text += tr
						}
					}
					// Accumulate streaming audio data; yield when complete.
					if d := pkt.Choices[0].Delta.Audio.Data; d != "" {
						audioBuf += d
					}
					if audioBuf != "" && pkt.Choices[0].FinishReason != "" {
						audioData, err := base64.StdEncoding.DecodeString(audioBuf)
						if err != nil {
							finalErr = &internal.BadError{Err: fmt.Errorf("failed to decode streamed audio: %w", err)}
							return
						}
						audioBuf = ""
						fn := "audio.bin"
						if audioFormat != "" {
							fn = "audio." + audioFormat
						}
						// Yield the audio Doc; reset f so tool call processing can continue.
						if tr := pkt.Choices[0].Delta.Audio.Transcript; tr != "" {
							if !f.IsZero() {
								if !yield(f) {
									return
								}
								f = genai.Reply{}
							}
							if !yield(genai.Reply{Text: tr}) {
								return
							}
						}
						af := genai.Reply{Doc: genai.Doc{Filename: fn, Src: &bb.BytesBuffer{D: audioData}}}
						if !f.IsZero() {
							if !yield(f) {
								return
							}
						}
						if !yield(af) {
							return
						}
						f = genai.Reply{}
					}
					// OpenAI streams the arguments. Buffer the arguments to send the fragment as a whole tool call.
					if len(pkt.Choices[0].Delta.ToolCalls) == 1 {
						if t := pkt.Choices[0].Delta.ToolCalls[0]; t.ID != "" {
							if t.Custom != nil {
								cp := *t.Custom
								t.Custom = &cp
							}
							// A new call.
							if pendingToolCall.ID == "" {
								pendingToolCall = t
								if !f.IsZero() {
									finalErr = &internal.BadError{Err: fmt.Errorf("implement tool call with metadata: %#v", pkt)}
									return
								}
								continue
							}
							// Flush.
							pendingToolCall.To(&f.ToolCall)
							pendingToolCall = t
						} else if pendingToolCall.ID != "" {
							// Continuation.
							pendingToolCall.Function.Arguments += t.Function.Arguments
							if t.Custom != nil {
								if pendingToolCall.Custom == nil {
									pendingToolCall.Custom = &CustomToolCall{}
								}
								if pendingToolCall.Custom.Name == "" {
									pendingToolCall.Custom.Name = t.Custom.Name
								}
								pendingToolCall.Custom.Input += t.Custom.Input
							}
							if !f.IsZero() {
								finalErr = &internal.BadError{Err: fmt.Errorf("implement tool call with metadata: %#v", pkt)}
								return
							}
							continue
						}
					} else if pendingToolCall.ID != "" {
						// Flush.
						pendingToolCall.To(&f.ToolCall)
						pendingToolCall = ToolCall{}
					}
					if !yield(f) {
						return
					}
				}
				// Flush pending tool call at end of stream.
				if pendingToolCall.ID != "" {
					tf := genai.Reply{}
					pendingToolCall.To(&tf.ToolCall)
					if !yield(tf) {
						return
					}
				}
				// Flush accumulated audio at end of stream (gpt-audio doesn't set finish_reason).
				if audioBuf != "" {
					audioData, err := base64.StdEncoding.DecodeString(audioBuf)
					if err != nil {
						finalErr = &internal.BadError{Err: fmt.Errorf("failed to decode streamed audio: %w", err)}
						return
					}
					fn := "audio.bin"
					if audioFormat != "" {
						fn = "audio." + audioFormat
					}
					af := genai.Reply{Doc: genai.Doc{Filename: fn, Src: &bb.BytesBuffer{D: audioData}}}
					if !yield(af) {
						return
					}
				}
			}, func() (genai.Usage, [][]genai.Logprob, error) {
				return u, l, finalErr
			}
	}
}

var _ genai.Provider = (*Client)(nil)

// Embed implements [genai.Provider] with the configured model.
func (c *Client) Embed(ctx context.Context, in *genai.EmbeddingRequest) (*genai.EmbeddingResponse, error) {
	return c.shared.Embed(ctx, in)
}

// EmbedRaw exposes the native OpenAI /v1/embeddings endpoint.
// The request specifies its own model independently of generation configuration.
func (c *Client) EmbedRaw(ctx context.Context, in *openaibase.EmbeddingRequest, out *openaibase.EmbeddingResponse) error {
	return c.shared.EmbedRaw(ctx, in, out)
}

// selectBestAudioModel selects the most appropriate audio model based on the preference (cheap, good, or SOTA).
//
// Audio models are identified by the "audio" in their name.
func (c *Client) selectBestAudioModel(ctx context.Context, preference string) (string, error) {
	mdls, err := c.shared.ListModels(ctx)
	if err != nil {
		return "", fmt.Errorf("failed to automatically select the model: %w", err)
	}
	cheap := preference == string(genai.ModelCheap)
	good := preference == string(genai.ModelGood) || preference == ""
	sota := preference == string(genai.ModelSOTA)
	selectedModel := ""
	for _, mdl := range mdls {
		m := mdl.(*Model) //nolint:forcetypeassert // ListModels constructs only provider Model values.
		// Only consider models with "audio" in their name
		if !strings.Contains(m.ID, "audio") {
			continue
		}
		// Categorize based on model characteristics
		isGPT4O := strings.HasPrefix(m.ID, "gpt-4o-") && strings.Contains(m.ID, "audio")
		isGPT4OMini := isGPT4O && strings.Contains(m.ID, "mini")
		isMini := strings.Contains(m.ID, "mini")
		matches := false
		switch {
		case cheap:
			matches = isMini
		case good:
			matches = !isMini && !isGPT4O
		case sota:
			// SOTA: prefer gpt-4o-audio models (but not mini)
			matches = isGPT4O && !isGPT4OMini
		}
		if !matches {
			continue
		}
		// Select the best available model, preferring newer versions lexicographically
		if selectedModel == "" || m.ID > selectedModel {
			selectedModel = m.ID
		}
	}
	if selectedModel == "" {
		return "", errors.New("failed to find an audio model automatically")
	}
	return selectedModel, nil
}
