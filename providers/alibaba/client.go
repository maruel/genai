// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Alibaba DashScope client: OpenAI-compatible chat, regional backends, Qwen-Audio realtime, model listing

// Package alibaba implements a client for the Alibaba Cloud DashScope API (Model Studio).
//
// It uses the OpenAI-compatible endpoint documented at
// https://www.alibabacloud.com/help/en/model-studio/compatibility-of-openai-with-dashscope
//
// Regional endpoints:
//   - International: https://dashscope-intl.aliyuncs.com/compatible-mode/v1
//   - US: https://dashscope-us.aliyuncs.com/compatible-mode/v1
//   - China: https://dashscope.aliyuncs.com/compatible-mode/v1
//
// Select qwen-audio-3.1-realtime-flash with [genai.ProviderOptionModel] to open a
// Qwen-Audio-Realtime conversation through [Client.ConnectRealtime]. Realtime
// uses native WebSocket endpoints in Singapore and Beijing.
//
// Select qwen-audio-3.1-live to control a conversation whose audio a WebRTC
// client carries, through [Client.PrepareRealtimePeer].
package alibaba

import (
	"context"
	_ "embed"
	"encoding/json/v2"
	"errors"
	"fmt"
	"iter"
	"math"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"slices"
	"strconv"

	"github.com/maruel/roundtrippers"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
	"github.com/maruel/genai/scoreboard"
)

//go:embed scoreboard_us.json
var scoreboardUSJSON []byte

//go:embed scoreboard_intl.json
var scoreboardIntlJSON []byte

// ScoreboardForBackend returns the scoreboard for a specific backend.
//
// CN falls back to Intl since the model catalog is shared.
func ScoreboardForBackend(b ProviderOptionBackend) scoreboard.Score {
	raw := scoreboardUSJSON
	name := "scoreboard_us.json"
	if b != BackendUS {
		raw = scoreboardIntlJSON
		name = "scoreboard_intl.json"
	}
	var s scoreboard.Score
	if err := json.Unmarshal(raw, &s, json.RejectUnknownMembers(true)); err != nil {
		panic(fmt.Errorf("failed to unmarshal %s: %w", name, err))
	}
	return s
}

// Client implements [genai.Provider] for Alibaba Cloud DashScope.
type Client struct {
	base.NotImplemented

	impl    base.Provider[*ErrorResponse, *ChatRequest, *ChatResponse, ChatStreamChunkResponse]
	baseURL string
	backend ProviderOptionBackend
}

// New creates a new client for the Alibaba Cloud DashScope API.
//
// If ProviderOptionAPIKey is not provided, it tries DASHSCOPE_API_KEY_INTL,
// DASHSCOPE_API_KEY_US, DASHSCOPE_API_KEY_CN (auto-selecting the backend),
// then DASHSCOPE_API_KEY.
//
// [ProviderOptionBackend] selects a named regional endpoint (e.g. BackendUS).
// When set, the matching DASHSCOPE_API_KEY_<region> is tried first.
// ProviderOptionRemote overrides all other endpoint selection with a full URL.
//
// Output defaults to text. A model whose realtime sessions the backend's
// scoreboard measured speaking, such as qwen-audio-3.1-realtime-flash, defaults
// to those sessions' outputs and accepts only their subsets in
// ProviderOptionModalities. Chat calls return text, and fail with
// [base.ErrNotSupported] when the output modalities hold audio without text; use
// [Client.ConnectRealtime] for speech.
func New(ctx context.Context, opts ...genai.ProviderOption) (*Client, error) {
	var apiKey, model, remote string
	var backend ProviderOptionBackend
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
		case genai.ProviderOptionRemote:
			remote = string(v)
		case ProviderOptionBackend:
			backend = v
		default:
			return nil, fmt.Errorf("unsupported option type %T", opt)
		}
	}
	const apiKeyURL = "https://modelstudio.console.alibabacloud.com/"
	var err error
	if apiKey == "" {
		// When backend is set, try its matching region key first.
		switch backend {
		case BackendIntl:
			apiKey = os.Getenv("DASHSCOPE_API_KEY_INTL")
		case BackendUS:
			apiKey = os.Getenv("DASHSCOPE_API_KEY_US")
		case BackendCN:
			apiKey = os.Getenv("DASHSCOPE_API_KEY_CN")
		default:
			// Auto-detect: first region key found sets the backend.
			if v := os.Getenv("DASHSCOPE_API_KEY_INTL"); v != "" {
				apiKey = v
				backend = BackendIntl
			} else if v := os.Getenv("DASHSCOPE_API_KEY_US"); v != "" {
				apiKey = v
				backend = BackendUS
			} else if v := os.Getenv("DASHSCOPE_API_KEY_CN"); v != "" {
				apiKey = v
				backend = BackendCN
			}
		}
		if apiKey == "" {
			if apiKey = os.Getenv("DASHSCOPE_API_KEY"); apiKey == "" {
				err = &base.ErrAPIKeyRequired{EnvVar: "DASHSCOPE_API_KEY", URL: apiKeyURL}
			}
		}
	}
	mod := genai.Modalities{genai.ModalityText}
	sb := ScoreboardForBackend(backend)
	if rt := sb.RealtimeOutputs(model); slices.Contains(rt, genai.ModalityAudio) {
		mod = rt
	}
	if len(modalities) != 0 {
		if slices.ContainsFunc(modalities, func(m genai.Modality) bool { return !slices.Contains(mod, m) }) {
			if !slices.Contains(mod, genai.ModalityAudio) {
				return nil, fmt.Errorf("unexpected option Modalities %s, only text is supported; audio requires a realtime model that outputs it", modalities)
			}
			return nil, fmt.Errorf("unexpected option Modalities %s, model %s supports only %s", modalities, model, mod)
		}
		mod = modalities
	}
	t := base.DefaultTransport
	if wrapper != nil {
		t = wrapper(t)
	}
	if remote == "" {
		switch backend {
		case BackendUS:
			remote = "https://dashscope-us.aliyuncs.com/compatible-mode/v1"
		case BackendCN:
			remote = "https://dashscope.aliyuncs.com/compatible-mode/v1"
		default:
			remote = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
		}
	}
	c := &Client{
		baseURL: remote,
		backend: backend,
		impl: base.Provider[*ErrorResponse, *ChatRequest, *ChatResponse, ChatStreamChunkResponse]{
			GenSyncURL:      remote + "/chat/completions",
			ProcessStream:   ProcessStream,
			PreloadedModels: preloadedModels,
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
			if c.impl.Model, err = c.selectBestTextModel(ctx, model); err != nil {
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

// Close implements [io.Closer]. It currently does nothing.
func (c *Client) Close() error {
	return nil
}

// Name implements [genai.Provider].
func (c *Client) Name() string {
	return "alibaba"
}

// ModelID implements [genai.Provider].
func (c *Client) ModelID() string {
	return c.impl.Model
}

// OutputModalities implements [genai.Provider].
func (c *Client) OutputModalities() genai.Modalities {
	return c.impl.OutputModalities
}

// Scoreboard implements [genai.Provider].
func (c *Client) Scoreboard() scoreboard.Score {
	return ScoreboardForBackend(c.backend)
}

// Capabilities implements [genai.Provider].
func (c *Client) Capabilities() genai.ProviderCapabilities {
	return genai.ProviderCapabilities{Realtime: c.backend != BackendUS, RealtimePeer: c.backend != BackendUS}
}

// ScoreboardVariants implements [genai.ProviderScoreboardVariants].
func (c *Client) ScoreboardVariants() []genai.ScoreboardVariant {
	return []genai.ScoreboardVariant{
		{Name: "Intl", Score: ScoreboardForBackend(BackendIntl)},
		{Name: "US", Score: ScoreboardForBackend(BackendUS)},
	}
}

// HTTPClient returns the HTTP client.
func (c *Client) HTTPClient() *http.Client {
	return &c.impl.Client
}

// ConnectRealtime opens a session for qwen-audio-3.1-realtime-flash.
// It uses the selected [BackendIntl] or [BackendCN] region, independently of the
// chat URL. Server VAD is the default. Audio output includes a transcript.
// Tool calls block the response, so it ignores [genai.RealtimeTool.ReadOnly]
// and [genai.RealtimeTool.Async].
// [genai.RealtimeOptionAudio.OutputLanguage] sets output_audio.language to its
// primary language, one of the [RealtimeLanguage] values. The docs scope it to
// speech synthesis: the model makes "a best effort to produce speech in the
// target language" and "the language of the response text is not changed", so
// state the language in the instructions too. Observed 2026-12-17: fr made no
// difference to an English text turn's reply, nor to the judged accent of a
// French reply. Text-only sessions reject it.
// The native formats are mono PCM16LE at 16 kHz input and 24 kHz output.
// See https://docs.qwencloud.com/api-reference/qwen-audio-realtime/websocket-access.
//
// The session is a [*RealtimeSession]. Type assert the interface result to call
// [RealtimeSession.SendRaw].
func (c *Client) ConnectRealtime(ctx context.Context, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	if !c.Capabilities().Realtime {
		return nil, fmt.Errorf("alibaba realtime is unavailable in US (Virginia): %w", &base.ErrNotSupported{})
	}
	endpoint := realtimeIntlEndpoint
	if c.backend == BackendCN {
		endpoint = realtimeCNEndpoint
	}
	turn := genai.RealtimeTurnServer
	cfg := RealtimeConfig{
		Modalities:    genai.Modalities{genai.ModalityText, genai.ModalityAudio},
		TurnDetection: &RealtimeTurnDetection{Type: RealtimeTurnServerVAD},
	}
	if err := realtime.CheckOptions(opts); err != nil {
		return nil, err
	}
	var outputTranscript bool
	for _, opt := range opts {
		switch o := opt.(type) {
		case *RealtimeOption:
			if o.Endpoint != "" {
				endpoint = o.Endpoint
			}
		case genai.RealtimeOptionInstructions:
			cfg.Instructions = string(o)
		case genai.RealtimeTurnDetection:
			if o == genai.RealtimeTurnManual {
				turn = o
				cfg.TurnDetection = nil
			}
		case genai.Modalities:
			switch {
			case len(o) == 0, len(o) == 1 && o[0] == genai.ModalityAudio,
				len(o) == 2 && slices.Contains(o, genai.ModalityText) && slices.Contains(o, genai.ModalityAudio):
			case len(o) == 1 && o[0] == genai.ModalityText:
				cfg.Modalities = o
			default:
				return nil, fmt.Errorf("alibaba realtime: %w", &base.ErrNotSupported{Options: []string{"Modalities"}})
			}
		case *genai.RealtimeOptionAudio:
			if o.InputFormat.SampleRate != 0 && o.InputFormat.SampleRate != realtimeInputRate {
				return nil, fmt.Errorf("alibaba realtime input is PCM16 at %d Hz: %w", realtimeInputRate, &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.InputFormat"}})
			}
			// output_audio_format has a single value, pcm, at 24 kHz.
			if o.OutputFormat.SampleRate != 0 && o.OutputFormat.SampleRate != realtimeOutputRate {
				return nil, fmt.Errorf("alibaba realtime output is PCM16 at %d Hz: %w", realtimeOutputRate, &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.OutputFormat"}})
			}
			cfg.Voice = o.Voice
			outputTranscript = o.OutputTranscription
			if o.OutputLanguage != "" {
				lang, err := realtime.PrimaryLanguage(c.Name(), "RealtimeOptionAudio.OutputLanguage", o.OutputLanguage)
				if err != nil {
					return nil, err
				}
				if err := RealtimeLanguage(lang).Validate(); err != nil {
					return nil, fmt.Errorf("alibaba realtime: %w: %w", err, &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.OutputLanguage"}})
				}
				cfg.OutputAudio = &RealtimeOutputAudio{Language: RealtimeLanguage(lang)}
			}
			if o.InputTranscription || o.InputLanguage != "" {
				lang, err := realtime.PrimaryLanguage(c.Name(), "RealtimeOptionAudio.InputLanguage", o.InputLanguage)
				if err != nil {
					return nil, err
				}
				cfg.InputTranscription = &RealtimeInputTranscription{Language: RealtimeLanguage(lang)}
			}
		case *genai.RealtimeOptionTools:
			cfg.Tools = make([]Tool, len(o.Tools))
			for i := range o.Tools {
				if err := cfg.Tools[i].from(&o.Tools[i].ToolDef); err != nil {
					return nil, err
				}
			}
		case genai.ReasoningOutput:
			// The session decodes no reasoning event, and IncludeReasoning
			// only requests reasoning where available.
		default:
			return nil, fmt.Errorf("alibaba realtime: %w", &base.ErrNotSupported{Options: []string{internal.TypeName(opt)}})
		}
	}
	if c.impl.Model != realtimeFlash {
		return nil, fmt.Errorf("alibaba realtime model %q: %w", c.impl.Model, &base.ErrNotSupported{})
	}
	audio := slices.Contains(cfg.Modalities, genai.ModalityAudio)
	if !audio && (outputTranscript || cfg.Voice != "" || cfg.OutputAudio != nil) {
		var audioOpts []string
		if cfg.OutputAudio != nil {
			audioOpts = append(audioOpts, "RealtimeOptionAudio.OutputLanguage")
		}
		if outputTranscript {
			audioOpts = append(audioOpts, "RealtimeOptionAudio.OutputTranscription")
		}
		if cfg.Voice != "" {
			audioOpts = append(audioOpts, "RealtimeOptionAudio.Voice")
		}
		return nil, fmt.Errorf("alibaba realtime text output cannot request a voice, a speech language or output transcription: %w", &base.ErrNotSupported{Options: audioOpts})
	}
	ws, err := realtime.Dial(ctx, endpoint+"?model="+realtimeFlash, c.HTTPClient(), 4<<20, 0, 0)
	if err != nil {
		return nil, err
	}
	s := &RealtimeSession{
		ws:     ws,
		sendMu: make(chan struct{}, 1),
		info: genai.RealtimeSessionInfo{
			InputFormat:     genai.AudioFormat{SampleRate: realtimeInputRate},
			InputModalities: []genai.Modality{genai.ModalityAudio, genai.ModalityText},
			TurnDetection:   turn,
			Capabilities: genai.RealtimeCapabilities{
				AudioCommit:    turn == genai.RealtimeTurnManual,
				CancelResponse: true,
				ToolResults:    len(cfg.Tools) != 0,
				TurnEvents:     true,
			},
		},
	}
	if audio {
		s.info.OutputFormat.SampleRate = realtimeOutputRate
	}
	if err := s.setup(ctx, &cfg); err != nil {
		return nil, errors.Join(err, ws.Close())
	}
	names := make([]string, len(cfg.Tools))
	for i := range cfg.Tools {
		names[i] = cfg.Tools[i].Function.Name
	}
	s.calls = realtime.NewToolCalls(names, maxRealtimeTools, maxRealtimeToolHistory)
	return s, nil
}

// GenSync implements [genai.Provider].
func (c *Client) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Result, error) {
	if slices.Contains(c.impl.OutputModalities, genai.ModalityAudio) && !slices.Contains(c.impl.OutputModalities, genai.ModalityText) {
		return genai.Result{}, fmt.Errorf("chat cannot produce audio with model %q; use ConnectRealtime, or include text in ProviderOptionModalities: %w", c.impl.Model, &base.ErrNotSupported{Options: []string{"ProviderOptionModalities"}})
	}
	return c.impl.GenSync(ctx, msgs, opts...)
}

// GenSyncRaw provides access to the raw API.
func (c *Client) GenSyncRaw(ctx context.Context, in *ChatRequest, out *ChatResponse) error {
	return c.impl.GenSyncRaw(ctx, in, out)
}

// GenStream implements [genai.Provider].
func (c *Client) GenStream(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], finish func() (genai.Result, error)) {
	if slices.Contains(c.impl.OutputModalities, genai.ModalityAudio) && !slices.Contains(c.impl.OutputModalities, genai.ModalityText) {
		err := fmt.Errorf("chat cannot produce audio with model %q; use ConnectRealtime, or include text in ProviderOptionModalities: %w", c.impl.Model, &base.ErrNotSupported{Options: []string{"ProviderOptionModalities"}})
		return func(func(genai.Reply) bool) {}, func() (genai.Result, error) { return genai.Result{}, err }
	}
	return c.impl.GenStream(ctx, msgs, opts...)
}

// GenStreamRaw provides access to the raw API.
func (c *Client) GenStreamRaw(ctx context.Context, in *ChatRequest) (events iter.Seq[ChatStreamChunkResponse], finish func() error) {
	return c.impl.GenStreamRaw(ctx, in)
}

// ListModels implements [genai.Provider].
func (c *Client) ListModels(ctx context.Context) ([]genai.Model, error) {
	if c.impl.PreloadedModels != nil {
		return c.impl.PreloadedModels, nil
	}
	var out ModelsResponse
	var cursors internal.PageCursors
	for {
		u := c.baseURL + "/models"
		if cursors.Current.Param != "" {
			q := url.Values{}
			cursors.Current.Set(q)
			u += "?" + q.Encode()
		}
		var resp ModelsResponse
		if err := c.impl.DoRequest(ctx, "GET", u, nil, &resp); err != nil {
			return nil, err
		}
		out.Data = append(out.Data, resp.Data...)
		if !resp.HasMore {
			return out.ToModels(), nil
		}
		if err := cursors.Add("after", resp.LastID); err != nil {
			return nil, fmt.Errorf("list Alibaba models: %w", err)
		}
	}
}

// PrepareRealtimePeer implements [genai.Provider] for qwen-audio-3.1-live,
// served in Singapore and Beijing. It opens no connection: credential and model
// errors surface in [LivePeer.Answer]. The Beijing endpoint is untested.
//
// Instructions, tools and voice are supported. [genai.RealtimeTurnManual],
// [genai.RealtimeTurnServer], languages and PCM formats are
// [base.ErrNotSupported]: the model is full duplex and the SDP negotiates the
// codec.
func (c *Client) PrepareRealtimePeer(_ context.Context, opts ...genai.RealtimeOption) (genai.RealtimePeer, error) {
	if !c.Capabilities().RealtimePeer {
		return nil, fmt.Errorf("alibaba realtime is unavailable in US (Virginia): %w", &base.ErrNotSupported{})
	}
	if c.impl.Model != liveModel {
		return nil, fmt.Errorf("alibaba WebRTC peer for model %q: %w", c.impl.Model, &base.ErrNotSupported{})
	}
	p := &liveCalls{c: c}
	if err := p.cfg.init(c.backend, opts); err != nil {
		return nil, err
	}
	return &LivePeer{peer: realtime.NewPeer("alibaba live", p, false)}, nil
}

// selectBestTextModel selects the most appropriate text model based on the preference (cheap, good, or SOTA).
//
// It calls ListModels and analyzes model IDs by string to find the most recent version family,
// then picks the smallest, middle, or largest model within that family for cheap, good, or SOTA.
// Only canonical base text models matching `qwen{V}-{N}b-a{M}b` or `qwen{V}-max` are considered.
//
// We may want to make this function overridable in the future by the client since this is going to break one
// day or another.
func (c *Client) selectBestTextModel(ctx context.Context, preference string) (string, error) {
	mdls, err := c.ListModels(ctx)
	if err != nil {
		return "", fmt.Errorf("failed to automatically select the model: %w", err)
	}
	// modelRe matches only canonical base text models, capturing version and param count.
	// Examples: "qwen3-30b-a3b", "qwen3.5-122b-a10b", "qwen3-max".
	modelRe := regexp.MustCompile(`^qwen(\d+(?:\.\d+)?)-(?:(\d+)b-a\d+b|max)$`)
	type candidate struct {
		id      string
		version float64
		params  int  // math.MaxInt for "-max" models
		isMax   bool // true for "-max" models
	}
	var candidates []candidate
	for _, mdl := range mdls {
		m := modelRe.FindStringSubmatch(mdl.GetID())
		if m == nil {
			continue
		}
		ver, _ := strconv.ParseFloat(m[1], 64)
		var params int
		isMax := m[2] == ""
		if isMax {
			params = math.MaxInt
		} else {
			params, _ = strconv.Atoi(m[2])
		}
		candidates = append(candidates, candidate{mdl.GetID(), ver, params, isMax})
	}
	if len(candidates) == 0 {
		return "", errors.New("failed to find a model automatically")
	}
	// "-max" models are only appropriate for SOTA, not for cheap or good.
	allowMax := preference == string(genai.ModelSOTA)
	// Find the most recent version family with at least one allowed candidate.
	maxVer := 0.0
	for _, cand := range candidates {
		if (allowMax || !cand.isMax) && cand.version > maxVer {
			maxVer = cand.version
		}
	}
	if maxVer == 0 {
		return "", errors.New("failed to find a model automatically")
	}
	// Filter to only the most recent version family, excluding max models unless SOTA.
	latest := candidates[:0]
	for _, cand := range candidates {
		if cand.version == maxVer && (allowMax || !cand.isMax) {
			latest = append(latest, cand)
		}
	}
	// Sort by parameter count ascending.
	slices.SortFunc(latest, func(a, b candidate) int {
		if a.params < b.params {
			return -1
		}
		if a.params > b.params {
			return 1
		}
		return 0
	})
	switch preference {
	case string(genai.ModelCheap):
		return latest[0].id, nil
	case string(genai.ModelSOTA):
		return latest[len(latest)-1].id, nil
	default: // ModelGood
		return latest[len(latest)/2].id, nil
	}
}

// ProviderOptionBackend selects a DashScope regional endpoint.
type ProviderOptionBackend string

// Validate implements [genai.ProviderOption].
func (p ProviderOptionBackend) Validate() error {
	switch p {
	case BackendIntl, BackendUS, BackendCN:
		return nil
	default:
		return fmt.Errorf("unknown backend %q, use BackendIntl, BackendUS, or BackendCN", string(p))
	}
}

const (
	// BackendIntl is the international (Singapore) endpoint (default).
	BackendIntl ProviderOptionBackend = "dashscope-intl"
	// BackendUS is the US (Virginia) endpoint.
	BackendUS ProviderOptionBackend = "dashscope-us"
	// BackendCN is the China (Beijing) endpoint.
	BackendCN ProviderOptionBackend = "dashscope"
)

// GenOption defines Alibaba DashScope specific generation options.
type GenOption struct {
	// SearchStrategy controls the provider's web search behavior. A non-empty value enables web search, so
	// GenOptionWeb.Search need not also be supplied.
	SearchStrategy SearchStrategy
}

// Validate implements [genai.GenOption].
func (o *GenOption) Validate() error {
	return o.SearchStrategy.Validate()
}

// ProcessStream converts raw stream chunks to [genai.Reply] fragments.
func ProcessStream(chunks iter.Seq[ChatStreamChunkResponse]) (replies iter.Seq[genai.Reply], finish func() (genai.Usage, [][]genai.Logprob, error)) {
	var finalErr error
	u := genai.Usage{}

	return func(yield func(genai.Reply) bool) {
			// pending tracks in-flight tool calls by their stream Index.
			pending := map[int64]*ToolCall{}
			// pendingOrder preserves insertion order so we flush deterministically.
			pendingOrder := []int64{}
			for pkt := range chunks {
				if len(pkt.Choices) != 1 {
					continue
				}
				if pkt.Usage.CompletionTokens != 0 {
					pkt.Usage.To(&u)
					u.FinishReason = pkt.Choices[0].FinishReason.ToFinishReason()
				}
				switch role := pkt.Choices[0].Delta.Role; role {
				case "assistant", "":
				default:
					finalErr = &internal.BadError{Err: fmt.Errorf("unexpected role %q", role)}
					return
				}
				f := genai.Reply{}
				for _, c := range pkt.Choices[0].Delta.Content {
					switch c.Type {
					case ContentText:
						f.Text += c.Text
					default:
						finalErr = &internal.BadError{Err: fmt.Errorf("unsupported stream content type %q", c.Type)}
						return
					}
				}
				// Buffer tool call arguments per Index and flush completed calls.
				for _, tc := range pkt.Choices[0].Delta.ToolCalls {
					if tc.ID != "" {
						// New tool call starting.
						pending[tc.Index] = &tc
						pendingOrder = append(pendingOrder, tc.Index)
					} else if p := pending[tc.Index]; p != nil {
						// Continuation of an existing tool call.
						p.Function.Arguments += tc.Function.Arguments
					}
				}
				if len(pkt.Choices[0].Delta.ToolCalls) == 0 && len(pending) > 0 {
					// No more tool call deltas; flush all pending in order.
					for _, idx := range pendingOrder {
						p := pending[idx]
						r := genai.Reply{}
						p.To(&r.ToolCall)
						if !yield(r) {
							return
						}
					}
					pending = map[int64]*ToolCall{}
					pendingOrder = nil
				}
				if s := pkt.Choices[0].Delta.ReasoningContent; s != "" && !yield(genai.Reply{Reasoning: s}) {
					return
				}
				if !f.IsZero() {
					if !yield(f) {
						return
					}
				}
			}
			// Flush any remaining pending tool calls at end of stream.
			for _, idx := range pendingOrder {
				p := pending[idx]
				r := genai.Reply{}
				p.To(&r.ToolCall)
				if !yield(r) {
					return
				}
			}
		}, func() (genai.Usage, [][]genai.Logprob, error) {
			return u, nil, finalErr
		}
}

var _ genai.Provider = &Client{}
