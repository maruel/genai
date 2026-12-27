// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// HuggingFace client: serverless inference chat, streaming, model listing

// Package huggingface implements a client for the HuggingFace serverless
// inference API.
//
// It is described at https://huggingface.co/docs/api-inference/
package huggingface

import (
	"context"
	_ "embed"
	"encoding/json/v2"
	"errors"
	"fmt"
	"iter"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/maruel/roundtrippers"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/scoreboard"
)

// Official python SDK: https://github.com/huggingface/huggingface_hub
//
// But the real spec source of truth is
// https://github.com/huggingface/huggingface.js/tree/main/packages/tasks/src/tasks/chat-completion

//go:embed scoreboard.json
var scoreboardJSON []byte

// Scoreboard for Huggingface.
func Scoreboard() scoreboard.Score {
	var s scoreboard.Score
	if err := json.Unmarshal(scoreboardJSON, &s, json.RejectUnknownMembers(true)); err != nil {
		panic(fmt.Errorf("failed to unmarshal scoreboard.json: %w", err))
	}
	return s
}

// modelsPageSize is the largest page the models API returns.
const modelsPageSize = 1000

// ProviderOptionMaxModels limits how many models [Client.ListModels] returns. It defaults to 1000, which takes a
// single request. Each additional 1000 models takes another request.
//
// Hugging Face serves tens of thousands of models, sorted by decreasing trending score.
type ProviderOptionMaxModels int

// Validate implements [genai.ProviderOption].
func (p ProviderOptionMaxModels) Validate() error {
	if p <= 0 {
		return fmt.Errorf("max models must be positive, got %d", int(p))
	}
	return nil
}

// Client implements [genai.Provider].
type Client struct {
	base.NotImplemented

	impl      base.Provider[*ErrorResponse, *ChatRequest, *ChatResponse, ChatStreamChunkResponse]
	maxModels int
}

// New creates a new client to talk to the HuggingFace serverless inference API.
//
// If ProviderOptionAPIKey is not provided, it tries to load it from the HUGGINGFACE_API_KEY environment variable.
// Otherwise, it tries to load it from the huggingface python client's cache.
// If none is found, it will still return a client coupled with an [base.ErrAPIKeyRequired] error.
// Get your API key at https://huggingface.co/settings/tokens
//
// To use multiple models, create multiple clients.
// Use one of the tens of thousands of models to chose from at https://huggingface.co/models?inference=warm&sort=trending
//
// ProviderOptionTransportWrapper can be used to add the HTTP header "X-HF-Bill-To" via [roundtrippers.Header]. See
// https://huggingface.co/docs/inference-providers/pricing#organization-billing
func New(ctx context.Context, opts ...genai.ProviderOption) (*Client, error) {
	var apiKey, model string
	var modalities genai.Modalities
	var preloadedModels []genai.Model
	maxModels := modelsPageSize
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
		case ProviderOptionMaxModels:
			maxModels = int(v)
		case genai.ProviderOptionBare:
			// No agent harness to strip.
		case genai.ProviderOptionTransportWrapper:
			wrapper = v
		default:
			return nil, fmt.Errorf("unsupported option type %T", opt)
		}
	}
	const apiKeyURL = "https://huggingface.co/settings/tokens"
	var err error
	if apiKey == "" {
		if apiKey = os.Getenv("HUGGINGFACE_API_KEY"); apiKey == "" {
			// Fallback to loading from the python client's cache.
			h, errHome := os.UserHomeDir()
			if errHome != nil {
				err = &base.ErrAPIKeyRequired{EnvVar: "HUGGINGFACE_API_KEY", URL: apiKeyURL}
			} else {
				// TODO: Windows.
				b, errRead := os.ReadFile(filepath.Join(h, ".cache", "huggingface", "token")) //nolint:gosec // HuggingFace token in the user's home.
				if errRead != nil {
					err = &base.ErrAPIKeyRequired{EnvVar: "HUGGINGFACE_API_KEY", URL: apiKeyURL}
				} else {
					if apiKey = strings.TrimSpace(string(b)); apiKey == "" {
						err = &base.ErrAPIKeyRequired{EnvVar: "HUGGINGFACE_API_KEY", URL: apiKeyURL}
					}
				}
			}
		}
	}
	mod := genai.Modalities{genai.ModalityText}
	if len(modalities) != 0 && !slices.Equal(modalities, mod) {
		// https://huggingface.co/docs/inference-providers/index
		return nil, fmt.Errorf("unexpected option Modalities %s, only text is implemented (send PR to add support)", modalities)
	}
	t := base.DefaultTransport
	if wrapper != nil {
		t = wrapper(t)
	}
	c := &Client{
		maxModels: maxModels,
		impl: base.Provider[*ErrorResponse, *ChatRequest, *ChatResponse, ChatStreamChunkResponse]{
			GenSyncURL:      "https://router.huggingface.co/v1/chat/completions",
			ProcessStream:   ProcessStream,
			PreloadedModels: preloadedModels,
			ProcessHeaders:  processHeaders,
			ProviderBase: base.ProviderBase[*ErrorResponse]{
				APIKeyURL: apiKeyURL,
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
	if err == nil {
		switch model {
		case "":
		case string(genai.ModelCheap), string(genai.ModelGood), string(genai.ModelSOTA):
			if c.impl.Model, err = c.selectBestTextModel(ctx); err != nil {
				return nil, err
			}
			c.impl.OutputModalities = mod
		default:
			c.impl.Model = model
			c.impl.OutputModalities = mod
		}
	}
	return c, err
}

// TODO: Investigate https://huggingface.co/blog/inference-providers and https://huggingface.co/docs/inference-endpoints/

// Close implements io.Closer. It currently does nothing.
func (c *Client) Close() error {
	return nil
}

// Name implements [genai.Provider].
//
// It returns the name of the provider.
func (c *Client) Name() string {
	return "huggingface"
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

// GenSync implements [genai.Provider].
func (c *Client) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Result, error) {
	return c.impl.GenSync(ctx, msgs, opts...)
}

// GenSyncRaw provides access to the raw API.
func (c *Client) GenSyncRaw(ctx context.Context, in *ChatRequest, out *ChatResponse) error {
	return c.impl.GenSyncRaw(ctx, in, out)
}

// GenStream implements [genai.Provider].
func (c *Client) GenStream(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], finish func() (genai.Result, error)) {
	return c.impl.GenStream(ctx, msgs, opts...)
}

// GenStreamRaw provides access to the raw API.
func (c *Client) GenStreamRaw(ctx context.Context, in *ChatRequest) (events iter.Seq[ChatStreamChunkResponse], finish func() error) {
	return c.impl.GenStreamRaw(ctx, in)
}

// ListModels implements [genai.Provider].
//
// It returns the most trending models first, up to [ProviderOptionMaxModels].
func (c *Client) ListModels(ctx context.Context) ([]genai.Model, error) {
	if c.impl.PreloadedModels != nil {
		return c.impl.PreloadedModels, nil
	}
	// https://huggingface.co/docs/hub/api
	var out ModelsResponse
	var cursors internal.PageCursors
	for {
		q := url.Values{"inference": {"warm"}}
		if n := c.maxModels - len(out); n < modelsPageSize {
			q.Set("limit", strconv.Itoa(n))
		}
		cursors.Current.Set(q)
		u := "https://huggingface.co/api/models?" + q.Encode()
		resp, err := c.impl.JSONRequest(ctx, "GET", u, nil) //nolint:bodyclose // DecodeResponse closes the body.
		if err != nil {
			return nil, err
		}
		next, more := nextCursor(resp.Header)
		var page ModelsResponse
		if err := c.impl.DecodeResponse(resp, u, &page); err != nil {
			return nil, err
		}
		out = append(out, page...)
		if !more || len(out) >= c.maxModels {
			out = out[:min(len(out), c.maxModels)]
			return out.ToModels(), nil
		}
		if err := cursors.Add("cursor", next); err != nil {
			return nil, fmt.Errorf("list Hugging Face models: %w", err)
		}
	}
}

// ProcessStream converts the raw packets from the streaming API into Reply fragments.
func ProcessStream(chunks iter.Seq[ChatStreamChunkResponse]) (replies iter.Seq[genai.Reply], finish func() (genai.Usage, [][]genai.Logprob, error)) {
	var finalErr error
	u := genai.Usage{}
	var l [][]genai.Logprob

	return func(yield func(genai.Reply) bool) {
			pendingToolCall := ToolCall{}
			for pkt := range chunks {
				if pkt.Usage.PromptTokens != 0 {
					pkt.Usage.To(&u)
				}
				if len(pkt.Choices) != 1 {
					continue
				}
				if pkt.Choices[0].FinishReason != "" {
					u.FinishReason = pkt.Choices[0].FinishReason.ToFinishReason()
				}
				if !pkt.Choices[0].Logprobs.IsZero() {
					l = append(l, pkt.Choices[0].Logprobs.To()...)
				}
				switch role := pkt.Choices[0].Delta.Role; role {
				case "assistant", "":
				default:
					finalErr = &internal.BadError{Err: fmt.Errorf("unexpected role %q", role)}
					return
				}
				// Handle one tool-call delta per chunk.
				if len(pkt.Choices[0].Delta.ToolCalls) > 1 {
					finalErr = &internal.BadError{Err: fmt.Errorf("implement multiple tool calls: %#v", pkt.Choices[0].Delta.ToolCalls)}
					return
				}
				if r := pkt.Choices[0].Delta.ReasoningContent + pkt.Choices[0].Delta.Reasoning; r != "" {
					if !yield(genai.Reply{Reasoning: r}) {
						return
					}
				}
				f := genai.Reply{}
				// Huggingface streams the arguments. Buffer the arguments to send the fragment as a whole tool call.
				if len(pkt.Choices[0].Delta.ToolCalls) == 1 {
					// Continuation chunks may omit the ID and function name.
					if t := pkt.Choices[0].Delta.ToolCalls[0]; pendingToolCall.Function.Name != "" &&
						t.Index == pendingToolCall.Index && (t.ID == "" || t.ID == pendingToolCall.ID) &&
						(t.Function.Name == "" || t.Function.Name == pendingToolCall.Function.Name) {
						// Continuation.
						pendingToolCall.Function.Arguments += t.Function.Arguments
					} else {
						// A new call.
						if pendingToolCall.Function.Name != "" {
							pendingToolCall.To(&f.ToolCall)
						}
						pendingToolCall = t
					}
				} else if pendingToolCall.Function.Name != "" {
					// Flush.
					pendingToolCall.To(&f.ToolCall)
					pendingToolCall = ToolCall{}
				}
				if !f.IsZero() && !yield(f) {
					return
				}
				if text := pkt.Choices[0].Delta.Content; text != "" {
					if !yield(genai.Reply{Text: text}) {
						return
					}
				}
			}
			// Flush any call still buffered when the stream ends.
			if pendingToolCall.Function.Name != "" {
				// Flush.
				f := genai.Reply{}
				pendingToolCall.To(&f.ToolCall)
				if !yield(f) {
					return
				}
			}
		}, func() (genai.Usage, [][]genai.Logprob, error) {
			return u, l, finalErr
		}
}

// nextCursor returns the cursor in the Link header and whether there is a next page.
//
// Only the cursor is used, so that the API key is never sent to a URL chosen by the response.
func nextCursor(h http.Header) (string, bool) {
	for l := range strings.SplitSeq(h.Get("Link"), ",") {
		ref, rel, _ := strings.Cut(l, ";")
		if !strings.Contains(rel, `rel="next"`) {
			continue
		}
		u, err := url.Parse(strings.Trim(strings.TrimSpace(ref), "<>"))
		if err != nil {
			return "", true
		}
		return u.Query().Get("cursor"), true
	}
	return "", false
}

func processHeaders(h http.Header) []genai.RateLimit {
	var limits []genai.RateLimit
	requestsLimit, _ := strconv.ParseInt(h.Get("X-Ratelimit-Limit-Requests"), 10, 64)
	requestsRemaining, _ := strconv.ParseInt(h.Get("X-Ratelimit-Remaining-Requests"), 10, 64)
	tokensLimit, _ := strconv.ParseInt(h.Get("X-Ratelimit-Limit-Tokens"), 10, 64)
	tokensRemaining, _ := strconv.ParseInt(h.Get("X-Ratelimit-Remaining-Tokens"), 10, 64)
	reset, _ := time.ParseDuration(h.Get("X-Ratelimit-Dynamic-Period-Remaining"))

	if requestsLimit > 0 {
		limits = append(limits, genai.RateLimit{
			Type:      genai.Requests,
			Period:    genai.PerOther,
			Limit:     requestsLimit,
			Remaining: requestsRemaining,
			Reset:     time.Now().Add(reset).Round(10 * time.Millisecond),
		})
	}
	if tokensLimit > 0 {
		limits = append(limits, genai.RateLimit{
			Type:      genai.Tokens,
			Period:    genai.PerOther,
			Limit:     tokensLimit,
			Remaining: tokensRemaining,
			Reset:     time.Now().Add(reset).Round(10 * time.Millisecond),
		})
	}
	return limits
}

var _ genai.Provider = &Client{}

// selectBestTextModel selects the most popular eligible DeepSeek model for every tier.
func (c *Client) selectBestTextModel(ctx context.Context) (string, error) {
	mdls, err := c.ListModels(ctx)
	if err != nil {
		return "", fmt.Errorf("failed to automatically select the model: %w", err)
	}
	selectedModel := ""
	trending := 0.
	for _, mdl := range mdls {
		m := mdl.(*Model) //nolint:forcetypeassert // ListModels constructs only provider Model values.
		if m.TrendingScore < 2 {
			continue
		}
		if strings.HasPrefix(m.ID, "deepseek-ai/") && !strings.Contains(m.ID, "Qwen") && !strings.Contains(m.ID, "Prover") && !strings.Contains(m.ID, "Distill") && m.TrendingScore > trending {
			trending = m.TrendingScore
			selectedModel = m.ID
		}
	}
	if selectedModel == "" {
		return "", errors.New("failed to find a model automatically")
	}
	return selectedModel, nil
}
