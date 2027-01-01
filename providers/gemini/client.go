// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Gemini client: generateContent, streaming, caches, files, file search stores, batches, Interactions, embeddings

// Package gemini implements a client for Google's Gemini API.
//
// Not to be confused with Google's Vertex AI.
//
// It is described at https://ai.google.dev/api/?lang=rest but the doc is weirdly organized.
//
// # Speech
//
// [Client.InteractionRaw] and [Client.InteractionStreamRaw] expose native
// speech configuration, annotations and lifecycle events. These APIs are
// independent of Live conversations; agent/tool and non-speech unions are omitted.
//
// [Client.ConnectLiveRaw] sends native Live setup and exposes complete server
// messages without transcript or turn-commit policy.
//
// # Decisions
//
// Decision models such as gemini-decision-1 use [Client.SystemOne] through
// /v1beta/decisions. Select the model explicitly, or use a tier such as
// [genai.ModelGood] with [genai.ModalityDecision]; every tier selects the newest
// decision model. [Client.SystemOneRaw] exposes native content blocks.
//
// # Embeddings
//
// [Client.Embed] embeds text batches with an explicitly configured embedding model.
// Dimensions defaults to the full vector size; compatible models support a
// requested size. Reduced-dimensional vectors can require normalization before
// similarity comparisons. Token usage is included when the model reports it.
// [Client.EmbedRaw] exposes task types, titles and
// native content inputs. Include any model-required task prefixes in text.
// Preloaded model metadata can identify embedding output without qualification;
// [Client.Scoreboard] reports measured support for exact model IDs.
package gemini

// See official client at https://github.com/google/generative-ai-go

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	_ "embed"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"math"
	"mime"
	"net/http"
	"net/url"
	"os"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/maruel/genai/internal/realtime"

	"github.com/maruel/httpjson"
	"github.com/maruel/roundtrippers"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/bb"
	"github.com/maruel/genai/scoreboard"
)

//go:embed scoreboard.json
var scoreboardJSON []byte

// Scoreboard for Gemini.
//
// See the following multi-modal sources:
//
// https://ai.google.dev/gemini-api/docs/image-understanding?hl=en&lang=rest#supported-formats
// https://ai.google.dev/gemini-api/docs/video-understanding?hl=en#supported-formats
// https://ai.google.dev/gemini-api/docs/audio?hl=en#supported-formats
// https://ai.google.dev/gemini-api/docs/document-processing?hl=en&lang=rest#technical-details
func Scoreboard() scoreboard.Score {
	var s scoreboard.Score
	if err := json.Unmarshal(scoreboardJSON, &s, json.RejectUnknownMembers(true)); err != nil {
		panic(fmt.Errorf("failed to unmarshal scoreboard.json: %w", err))
	}
	return s
}

// GenOption defines Gemini specific options.
type GenOption struct {
	// CodeExecution enables the code execution tool, allowing the model to generate and run Python code.
	//
	// https://ai.google.dev/gemini-api/docs/code-execution
	CodeExecution bool

	// URLContext enables the URL context tool, allowing the model to fetch and process web pages.
	//
	// https://ai.google.dev/gemini-api/docs/url-context
	URLContext bool

	// FileSearch enables the file search tool with the specified configuration.
	//
	// https://ai.google.dev/gemini-api/docs/file-search
	FileSearch *FileSearch

	// DisableContinuation makes [Client.GenSync], [Client.GenStream],
	// [Client.Interaction] and [Client.InteractionStream] send exactly one
	// request.
	//
	// When false (the default), a call resends the request while the server
	// stops at its per-request decode limit, and the streaming calls reconnect
	// after a dropped stream. Each request re-bills the full input tokens and
	// adds latency. A call sends at most 5 requests, reconnects included. A
	// reply still stopped at the limit after the fifth ends the call as when
	// true; a stream that drops on the fifth fails as a failed continuation
	// does.
	//
	// When true, a reply stopped at the limit ends the call and a dropped
	// stream returns its error. GenSync and GenStream return a truncated reply
	// with finish reason [genai.Pending] and do not return the token; to resume,
	// use [Client.GenSyncRaw] or [Client.GenStreamRaw], which expose
	// [ResponseCandidate.ContinuationToken], and resend the request with
	// [ChatRequest.ContinuationToken]. Interaction and InteractionStream end
	// with status [InteractionRequiresContinuation] and
	// [InteractionResponse.ContinuationToken]; resume with
	// [InteractionRequest.ContinuationToken].
	DisableContinuation bool
}

// Validate checks for invalid fields.
func (o *GenOption) Validate() error {
	return nil
}

// functionResponseSchema is the fixed JSON Schema for the tool function response wrapper.
var functionResponseSchema = genai.JSONSchema(`{"type":"object","properties":{"response":{"type":"string"}},"required":["response"]}`)

// Client implements [genai.Provider].
type Client struct {
	base.NotImplemented

	impl base.Provider[*ErrorResponse, *ChatRequest, *ChatResponse, ChatStreamChunkResponse]
	// realtime means the scoreboard measured the model speaking in realtime
	// sessions.
	realtime bool
}

// New creates a new client to talk to Google's Gemini platform API.
//
// If ProviderOptionAPIKey is not provided, it tries to load it from the GEMINI_API_KEY environment variable.
// If none is found, it will still return a client coupled with an [base.ErrAPIKeyRequired] error.
// Get your API key at https://ai.google.dev/gemini-api/docs/getting-started
//
// To use multiple models, create multiple clients.
// Use one of the model from https://ai.google.dev/gemini-api/docs/models/gemini
//
// See https://ai.google.dev/gemini-api/docs/file-prompting-strategies?hl=en
// for good ideas on how to prompt with images.
//
// Using large files requires a pinned model with caching support.
//
// Visit https://ai.google.dev/gemini-api/docs/pricing for up to date information.
//
// As of May 2025, price on Pro model increases when more than 200k input tokens are used.
// Cached input tokens are 25% of the price of new tokens.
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
	const apiKeyURL = "https://aistudio.google.com/apikey"
	var err error
	if apiKey == "" {
		if apiKey = os.Getenv("GEMINI_API_KEY"); apiKey == "" {
			err = &base.ErrAPIKeyRequired{EnvVar: "GEMINI_API_KEY", URL: apiKeyURL}
		}
	}
	// A model the scoreboard measured speaking in realtime sessions outputs
	// what those sessions measured.
	var rtOutputs genai.Modalities
	sb := Scoreboard()
	if rt := sb.RealtimeOutputs(strings.TrimPrefix(model, "models/")); slices.Contains(rt, genai.ModalityAudio) {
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
		case genai.ModalityAudio, genai.ModalityDecision, genai.ModalityEmbedding, genai.ModalityImage, genai.ModalityText, genai.ModalityVideo:
		default:
			return nil, fmt.Errorf("unexpected option Modalities %s, only audio, decision, embedding, image, text, or video are supported", modalities)
		}
	case len(modalities) == 2:
		// The only combination supported is image + text.
		mods := slices.Clone(modalities)
		slices.Sort(mods)
		if !slices.Equal(mods, []genai.Modality{genai.ModalityImage, genai.ModalityText}) {
			return nil, fmt.Errorf("unexpected option Modalities %s, only image+text are supported when grouped together", mods)
		}
	default:
		return nil, fmt.Errorf("unexpected option Modalities %s, only audio, decision, embedding, image, text, video, or image+text are supported", modalities)
	}
	// Google supports HTTP POST gzip compression!
	var t http.RoundTripper = &roundtrippers.PostCompressed{
		Transport: base.DefaultTransport,
		Encoding:  "gzip",
	}
	if wrapper != nil {
		t = wrapper(t)
	}
	// Eventually, use OAuth https://ai.google.dev/gemini-api/docs/oauth#curl
	c := &Client{
		impl: base.Provider[*ErrorResponse, *ChatRequest, *ChatResponse, ChatStreamChunkResponse]{
			ProcessStream:   ProcessStream,
			PreloadedModels: preloadedModels,
			ProviderBase: base.ProviderBase[*ErrorResponse]{
				APIKeyURL: apiKeyURL,
				Lenient:   internal.BeLenient,
				Client: http.Client{
					Transport: &roundtrippers.Header{
						Header:    http.Header{"x-goog-api-key": {apiKey}},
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
				if c.impl.Model, err = c.selectBestTextModel(ctx, model); err != nil {
					return nil, err
				}
				c.impl.GenSyncURL = "https://generativelanguage.googleapis.com/v1beta/models/" + url.PathEscape(c.impl.Model) + ":generateContent"
				c.impl.GenStreamURL = "https://generativelanguage.googleapis.com/v1beta/models/" + url.PathEscape(c.impl.Model) + ":streamGenerateContent?alt=sse"
				c.impl.OutputModalities = genai.Modalities{mod}
			case genai.ModalityImage:
				if c.impl.Model, err = c.selectBestImageModel(ctx, model); err != nil {
					return nil, err
				}
				c.impl.OutputModalities = genai.Modalities{mod}
			case genai.ModalityVideo:
				if c.impl.Model, err = c.selectBestVideoModel(ctx, model); err != nil {
					return nil, err
				}
				c.impl.OutputModalities = genai.Modalities{mod}
			case genai.ModalityAudio:
				if c.impl.Model, err = c.selectBestAudioModel(ctx); err != nil {
					return nil, err
				}
				c.impl.OutputModalities = genai.Modalities{mod}
			case genai.ModalityDecision:
				if c.impl.Model, err = c.selectBestDecisionModel(ctx); err != nil {
					return nil, err
				}
				c.impl.OutputModalities = genai.Modalities{mod}
			case genai.ModalityDocument:
				// TODO: Implement document modality model selection.
				return nil, fmt.Errorf("automatic model selection is not implemented yet for modality %s (send PR to add support)", modalities)
			default:
				return nil, fmt.Errorf("automatic model selection is not implemented yet for modality %s (send PR to add support)", modalities)
			}
		default:
			c.impl.Model = model
			c.realtime = rtOutputs != nil
			switch {
			case len(modalities) != 0:
				c.impl.OutputModalities = modalities
			case rtOutputs != nil:
				c.impl.OutputModalities = rtOutputs
			default:
				c.impl.OutputModalities, err = c.detectModelModalities(ctx, c.impl.Model)
			}
			c.impl.GenSyncURL = "https://generativelanguage.googleapis.com/v1beta/models/" + url.PathEscape(c.impl.Model) + ":generateContent"
			c.impl.GenStreamURL = "https://generativelanguage.googleapis.com/v1beta/models/" + url.PathEscape(c.impl.Model) + ":streamGenerateContent?alt=sse"
		}
	}
	return c, err
}

// Close implements [io.Closer]. It currently does nothing.
func (c *Client) Close() error {
	return nil
}

// Name implements [genai.Provider].
//
// It returns the name of the provider.
func (c *Client) Name() string {
	return "gemini"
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

// ConnectRealtime opens a Gemini Live audio conversation using this client's model
// and HTTP authentication. The model must explicitly support Live; use a bare
// model ID, such as gemini-3.8-live. No model-list request occurs. The
// configuration defaults to server VAD, 16 kHz mono PCM input and 24 kHz mono PCM
// output. RealtimeOptionAudio.InputFormat selects another input rate; Gemini
// resamples it. Native-audio models output audio only; request transcripts separately.
//
// Server VAD detects turn ends and interrupts the current response. Manual
// detection disables it: send ActivityStart, audio chunks, then ActivityEnd.
// Manual turns start activity with the first Audio and end it when Commit or
// Generate is set. Gemini responds automatically, so Generate is advisory.
// Server turns send an audio stream end for Commit or Generate. Explicit cancellation and playback truncation are
// unsupported.
//
// Text with Generate=false appends passive context; Generate=true submits a
// completed user turn. Empty text generation is ignored.
//
// [RealtimeOption] adds trusted proxy endpoints, idle ping timing, resumption
// handles and optional sliding-window compression. Interaction
// status, resumption and go-away observations are RealtimeEventProvider events
// with [*InteractionStatus], *Resumption and [*GoAway] payloads; no replay occurs
// automatically. Usage snapshots cover one response. Frames and
// unfinished transcripts are bounded to 16 MiB, and at most 1024 tool
// correlations remain pending. A malformed recognized payload terminates the
// session. Keep Receive running to process ping replies.
//
// RealtimeOptionTranscription opens a transcription session on a
// transcription model, such as gemini-3.5-transcribe-live, with manual
// activity. Each Commit ends one utterance and the session accepts the next.
// RealtimeOptionAudio.InputLanguage is sent as a languageCodes hint, for
// transcription sessions and input transcription alike; it biases recognition
// and does not force the language.
// RealtimeOptionAudio.OutputLanguage is sent as speechConfig.languageCode,
// which https://aistudio.google.com/docs/live-api/capabilities documents for
// gemini-live-1, gemini-3.8-live, gemini-3.8-live-extended-thinking and
// gemini-4-live as "voice language and accent conditioning"; without it,
// prebuilt voices are conditioned on en-US. It does not select the reply
// language: state that in the instructions. Observed 2026-12-17 on all but
// gemini-live-1: fr-FR and ja-JP were accepted, yet an English text turn was
// still answered in English, and with French instructions gemini-3.5-flash
// judged the reply audio "French, standard accent" with or without fr-FR.
// gemini-4-live and gemini-3.8-live also accepted unlisted tags such as fr-CA,
// zh-TW, haw and qaa, so the tag is passed through unchecked. Transcription
// sessions reject it.
//
// The session is a [*RealtimeSession]. Type assert the interface result to call
// [RealtimeSession.SendRaw].
//
// A full-duplex model, such as gemini-live-duplex-1, is served only by Live
// Interactions, so the session is a [*LiveInteractionSession] instead. It
// accepts speech and image frames, instructions, tools, EffortLevel low, medium
// or high, and RealtimeOptionAudio Voice and OutputLanguage. Send rejects text.
// Connecting rejects other input or output formats, an input language, text
// output, a turn mode, transcription sessions and compression. The session
// reports no reasoning, whatever ReasoningOutput requests. Resumption
// reattaches to the interaction; see [LiveInteractionSession].
//
// Protocol source:
// https://github.com/googleapis/go-genai/blob/27375d075c00f610108cf372a47ad59d26f155c5/live.go
func (c *Client) ConnectRealtime(ctx context.Context, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	setup := &LiveSetup{
		GenerationConfig:    LiveGenerationConfig{ResponseModalities: []Modality{ModalityAudio}},
		RealtimeInputConfig: LiveRealtimeInputConfig{ActivityHandling: LiveActivityInterrupts, TurnCoverage: LiveTurnOnlyActivity},
	}
	var inputFormat genai.AudioFormat
	var inputLanguage string
	var transcription bool
	// conversation lists options a transcription session rejects.
	var conversation []string
	var providerOpts []genai.RealtimeOption
	var tools []genai.RealtimeTool
	if err := validateRealtimeOptions(opts); err != nil {
		return nil, err
	}
	if isLiveInteractionModel(c.impl.Model) {
		return c.connectLiveInteraction(ctx, opts)
	}
	for _, opt := range opts {
		switch o := opt.(type) {
		case genai.RealtimeOptionTranscription:
			transcription = true
		case genai.EffortLevel:
			if o == "" {
				continue
			}
			conversation = append(conversation, "EffortLevel")
			cfg, err := thinkingConfig(c.impl.Model, o)
			if err != nil {
				return nil, err
			}
			if setup.GenerationConfig.ThinkingConfig != nil {
				cfg.IncludeThoughts = setup.GenerationConfig.ThinkingConfig.IncludeThoughts
			}
			setup.GenerationConfig.ThinkingConfig = &cfg
		case genai.ReasoningOutput:
			conversation = append(conversation, "ReasoningOutput")
			if setup.GenerationConfig.ThinkingConfig == nil {
				setup.GenerationConfig.ThinkingConfig = &ThinkingConfig{}
			}
			setup.GenerationConfig.ThinkingConfig.IncludeThoughts = true
		case genai.RealtimeOptionInstructions:
			conversation = append(conversation, "RealtimeOptionInstructions")
			setup.SystemInstruction = &LiveContent{Parts: []LivePart{{Text: string(o)}}}
		case *genai.RealtimeOptionTools:
			conversation = append(conversation, "RealtimeOptionTools")
			tools = o.Tools
		case *genai.RealtimeOptionAudio:
			// Gemini Live resamples input at any rate declared in the blob MIME type:
			// https://aistudio.google.com/docs/live-api/capabilities
			inputFormat = o.InputFormat
			inputLanguage = o.InputLanguage
			// Live output audio is always 24 kHz PCM16:
			// https://aistudio.google.com/docs/live-api/capabilities
			if r := o.OutputFormat.SampleRate; r != 0 {
				conversation = append(conversation, "RealtimeOptionAudio.OutputFormat")
				if r != liveOutputRate {
					return nil, fmt.Errorf("gemini live output is PCM16 at %d Hz: %w", liveOutputRate, &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.OutputFormat"}})
				}
			}
			if o.Voice != "" || o.OutputLanguage != "" {
				setup.GenerationConfig.SpeechConfig = &SpeechConfig{LanguageCode: o.OutputLanguage}
			}
			if o.Voice != "" {
				conversation = append(conversation, "RealtimeOptionAudio.Voice")
				setup.GenerationConfig.SpeechConfig.VoiceConfig = VoiceConfig{PrebuiltVoiceConfig: PrebuiltVoiceConfig{VoiceName: o.Voice}}
			}
			if o.OutputLanguage != "" {
				conversation = append(conversation, "RealtimeOptionAudio.OutputLanguage")
			}
			if o.InputTranscription {
				setup.InputAudioTranscription = &AudioTranscriptionConfig{}
			}
			if o.OutputTranscription {
				conversation = append(conversation, "RealtimeOptionAudio.OutputTranscription")
				setup.OutputAudioTranscription = &AudioTranscriptionConfig{}
			}
		case genai.Modalities:
			conversation = append(conversation, "Modalities")
			if len(o) > 1 || (len(o) == 1 && o[0] != genai.ModalityAudio) {
				return nil, fmt.Errorf("gemini live native-audio output: %w", &base.ErrNotSupported{Options: []string{"Modalities"}})
			}
		case genai.RealtimeTurnDetection:
			if o == genai.RealtimeTurnServer {
				conversation = append(conversation, "RealtimeTurnDetection")
			}
			if o == genai.RealtimeTurnManual {
				setup.RealtimeInputConfig.AutomaticActivityDetection = &LiveAutomaticActivityDetection{Disabled: true}
			}
		default:
			providerOpts = append(providerOpts, opt)
		}
	}
	opts = providerOpts
	if c.impl.Model == "" {
		return nil, errors.New("gemini live requires an explicit model")
	}
	o := RealtimeOption{}
	for _, opt := range opts {
		v, ok := opt.(*RealtimeOption)
		if !ok {
			return nil, fmt.Errorf("gemini live: %w", &base.ErrNotSupported{Options: []string{internal.TypeName(opt)}})
		}
		o = *v
	}
	if len(o.ResumeToolCalls) != 0 {
		conversation = append(conversation, "RealtimeOption.ResumeToolCalls")
	}
	if transcription {
		if len(conversation) != 0 {
			return nil, fmt.Errorf("gemini live transcription: %w", &base.ErrNotSupported{Options: conversation})
		}
		// Transcription models answer only with the input transcript; activity
		// bounds each utterance and a new one never interrupts the previous.
		setup.GenerationConfig.ResponseModalities = []Modality{ModalityText}
		setup.InputAudioTranscription = &AudioTranscriptionConfig{}
		setup.RealtimeInputConfig = LiveRealtimeInputConfig{AutomaticActivityDetection: &LiveAutomaticActivityDetection{Disabled: true}, ActivityHandling: LiveActivityNoInterruption, TurnCoverage: LiveTurnOnlyActivity}
	}
	if inputLanguage != "" {
		if setup.InputAudioTranscription == nil {
			return nil, errors.New("gemini live input language requires input transcription")
		}
		// languageCodes biases recognition; it does not force a language.
		setup.InputAudioTranscription.LanguageCodes = []string{inputLanguage}
	}
	if o.Endpoint == "" {
		o.Endpoint = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
	}
	if o.PingInterval == 0 {
		o.PingInterval = 30 * time.Second
	}
	if o.PingTimeout == 0 {
		o.PingTimeout = 10 * time.Second
	}
	setup.Model = c.impl.Model
	if !strings.HasPrefix(setup.Model, "models/") {
		setup.Model = "models/" + setup.Model
	}
	if strings.Contains(c.impl.Model, "extended-thinking") {
		if setup.GenerationConfig.ThinkingConfig == nil {
			setup.GenerationConfig.ThinkingConfig = &ThinkingConfig{}
		}
		if setup.GenerationConfig.ThinkingConfig.ThinkingLevel == "" && setup.GenerationConfig.ThinkingConfig.ThinkingBudget == nil {
			setup.GenerationConfig.ThinkingConfig.ThinkingLevel = ThinkingLevelLow
		}
	}
	behavior := setup.toolBehavior()
	if err := setup.Tools.From(tools, behavior); err != nil {
		return nil, err
	}
	if o.SessionResumption || o.ResumeHandle != "" {
		setup.SessionResumption = &LiveSessionResumption{Handle: o.ResumeHandle}
	}
	if !o.Compression.Disabled {
		setup.ContextWindowCompression = &LiveCompression{TriggerTokens: o.Compression.TriggerTokens, SlidingWindow: LiveSlidingWindow{TargetTokens: o.Compression.TargetTokens}}
	}
	data, err := json.Marshal(LiveClientMessage{Setup: setup}, internal.JSONMarshalOptions)
	if err != nil {
		return nil, fmt.Errorf("encode Gemini Live setup: %w", err)
	}
	ws, err := realtime.Dial(ctx, o.Endpoint, &c.impl.Client, maxMessageBytes, o.PingInterval, o.PingTimeout)
	if err != nil {
		return nil, err
	}
	if inputFormat == (genai.AudioFormat{}) {
		inputFormat = genai.AudioFormat{SampleRate: 16000}
	}
	info := genai.RealtimeSessionInfo{
		InputFormat:   inputFormat,
		OutputFormat:  genai.AudioFormat{SampleRate: liveOutputRate},
		TurnDetection: genai.RealtimeTurnServer,
	}
	if setup.RealtimeInputConfig.AutomaticActivityDetection != nil {
		info.TurnDetection = genai.RealtimeTurnManual
	}
	info.InputModalities = []genai.Modality{genai.ModalityAudio, genai.ModalityImage, genai.ModalityText}
	info.Capabilities.AudioCommit = true
	info.Capabilities.TurnEvents = true
	if transcription {
		info.OutputFormat = genai.AudioFormat{}
		info.InputModalities = []genai.Modality{genai.ModalityAudio}
	} else {
		info.Capabilities.ToolResults = len(setup.Tools) > 0 || len(o.ResumeToolCalls) != 0
		// contextUpdate is preview. It updates instructions and tools only; output
		// modality, token limits, voice and turn detection stay connection-scoped.
		info.Capabilities.Update = genai.RealtimeUpdateCapabilities{Instructions: true, Tools: true, ToolChoice: true}
	}
	s := &RealtimeSession{ws: ws, info: info, toolBehavior: behavior, liveTools: setup.Tools, toolChoice: genai.ToolCallAny, tools: make(map[string]realtimePendingTool, len(o.ResumeToolCalls)), sendMu: make(chan struct{}, 1), transcription: transcription}
	for i := range o.ResumeToolCalls {
		c := &o.ResumeToolCalls[i]
		// A call that Gemini sent without an ID has a local ID; its response
		// carries none, as on the previous connection.
		wireID := c.ID
		if strings.HasPrefix(wireID, localToolIDPrefix) {
			wireID = ""
		}
		s.tools[c.ID] = realtimePendingTool{name: c.Name, wireID: wireID}
	}
	if err := ws.Write(ctx, data); err != nil {
		return nil, errors.Join(err, ws.Close())
	}
	data, err = ws.Read(ctx)
	if err != nil {
		return nil, errors.Join(err, ws.Close())
	}
	var msg LiveServerMessage
	if err := internal.UnmarshalJSON(data, &msg); err != nil {
		return nil, errors.Join(fmt.Errorf("decode Gemini Live setup response: %w", err), ws.Close())
	}
	if msg.Error != nil {
		return nil, errors.Join(&genai.RealtimeError{Code: strconv.FormatInt(msg.Error.Code, 10), Message: cmp.Or(msg.Error.Message, "gemini live setup rejected")}, ws.Close())
	}
	if msg.SetupComplete == nil {
		return nil, errors.Join(errors.New("gemini live expected setupComplete"), ws.Close())
	}
	s.info.ID = msg.SetupComplete.SessionID
	if err := s.translate(&msg); err != nil {
		return nil, errors.Join(err, ws.Close())
	}
	return s, nil
}

// GenSync implements [genai.Provider].
//
// When the server stops at its per-request decode limit (finish reason
// [FinishContinuation]), GenSync resends the same request with the returned
// [ResponseCandidate.ContinuationToken] until the model finishes, as the
// official SDK does. It stops on any other finish reason, including
// [FinishMaxTokens], on a blocked prompt, on a response that repeats the token
// it was sent with, and when ctx is done. Each request is billed and re-bills
// the input tokens. The result concatenates the replies and logprobs in order
// and sums the token usage; the finish reason comes from the last response.
// Continuation is capped; see [GenOption.DisableContinuation].
//
// A blocked prompt ([PromptFeedback.BlockReason]) returns an error naming the
// block reason and message. A continuation request that fails, including on a
// blocked prompt, returns the merged result so far with a
// [*ContinuationInterruptedError].
//
// GenSync and GenStream return [base.ErrNotSupported] when the output
// modalities hold audio without text, as for live models.
func (c *Client) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (res genai.Result, err error) {
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return genai.Result{}, err
	}
	if slices.Contains(c.impl.OutputModalities, genai.ModalityAudio) && !slices.Contains(c.impl.OutputModalities, genai.ModalityText) {
		hint := "use GenSyncRaw with an audio response modality"
		if c.realtime {
			hint = "use ConnectRealtime"
		}
		return genai.Result{}, fmt.Errorf("chat cannot produce audio with model %q; %s: %w", c.impl.Model, hint, &base.ErrNotSupported{Options: []string{"ProviderOptionModalities"}})
	}
	if !slices.Contains(c.impl.OutputModalities, genai.ModalityText) {
		if len(msgs) != 1 {
			return genai.Result{}, errors.New("must pass exactly one Message")
		}
		return c.genDoc(ctx, &msgs[0], opts...)
	}
	// GenSync must be inlined because we need to call our GenSyncRaw.
	in := &ChatRequest{}
	if err := in.Init(msgs, c.impl.Model, opts...); err != nil {
		return res, err
	}
	out := &ChatResponse{}
	if err := c.GenSyncRaw(ctx, in, out); err != nil {
		return res, err
	}
	res, err = out.ToResult()
	if err != nil {
		return res, err
	}
	for n := 1; n < maxContinuationRequests && continuationEnabled(opts); n++ {
		tok := out.continuationToken(in.ContinuationToken)
		if tok == nil {
			break
		}
		in.ContinuationToken = tok
		out = &ChatResponse{}
		if err := c.GenSyncRaw(ctx, in, out); err != nil {
			return res, &ContinuationInterruptedError{ContinuationToken: tok, Err: err}
		}
		hop, err := out.ToResult()
		if err != nil {
			return res, &ContinuationInterruptedError{ContinuationToken: tok, Err: err}
		}
		res.Replies = append(res.Replies, hop.Replies...)
		res.Logprobs = append(res.Logprobs, hop.Logprobs...)
		hop.Usage.Add(&res.Usage)
		res.Usage = hop.Usage
		lieToolCalls(&res)
	}
	if err := res.Validate(); err != nil {
		// Catch provider implementation bugs.
		return res, err
	}

	lastResp := c.impl.LastResponseHeaders()
	if c.impl.ProcessHeaders != nil && lastResp != nil {
		res.Usage.Limits = c.impl.ProcessHeaders(lastResp)
	}
	return res, nil
}

// GenSyncRaw provides access to the raw API.
//
// It calls the Gemini API method generateContent. It sends exactly one request.
func (c *Client) GenSyncRaw(ctx context.Context, in *ChatRequest, out *ChatResponse) error {
	if len(in.GenerationConfig.ResponseModalities) == 0 {
		in.GenerationConfig.ResponseModalities = make([]Modality, len(c.impl.OutputModalities))
		for i, m := range c.impl.OutputModalities {
			switch m {
			case genai.ModalityAudio:
				in.GenerationConfig.ResponseModalities[i] = ModalityAudio
			case genai.ModalityImage:
				in.GenerationConfig.ResponseModalities[i] = ModalityImage
			case genai.ModalityText:
				in.GenerationConfig.ResponseModalities[i] = ModalityText
			case genai.ModalityDocument, genai.ModalityVideo:
				return fmt.Errorf("unsupported modality %s", m)
			default:
				return fmt.Errorf("unsupported modality %s", m)
			}
		}
	}
	return c.impl.GenSyncRaw(ctx, in, out)
}

// GenStream implements [genai.Provider].
//
// When the server stops at its per-request decode limit (finish reason
// [FinishContinuation]), GenStream resends the same request with the returned
// [ResponseCandidate.ContinuationToken] and yields the next request's fragments,
// as the official SDK does. The intermediate finish reason is hidden. When the
// stream drops after a checkpoint token, GenStream resumes from the latest one;
// a stream that drops without content or a new token is resent from the same
// token. A stream that closes without a finish reason after a checkpoint
// counts as dropped with [io.ErrUnexpectedEOF]. An API error before the first
// chunk of a request is returned as is. It stops on the same conditions as
// [Client.GenSync]. Each request is billed and re-bills the input tokens; the
// result sums the token usage of every request.
// Continuation is capped; see [GenOption.DisableContinuation].
//
// A blocked prompt fails as in [Client.GenSync]. A failure after a token was
// received returns a [*ContinuationInterruptedError]; the fragments already
// yielded stand and the result holds the usage so far.
func (c *Client) GenStream(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], finish func() (genai.Result, error)) {
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return func(yield func(genai.Reply) bool) {}, func() (genai.Result, error) { return genai.Result{}, err }
	}
	if !slices.Contains(c.impl.OutputModalities, genai.ModalityText) {
		return base.SimulateStream(ctx, c, msgs, opts...)
	}
	// GenStream must be inlined because we need to call our GenStreamRaw.
	res := genai.Result{}
	var finalErr error

	fnFragments := func(yield func(genai.Reply) bool) {
		in := &ChatRequest{}
		if err := in.Init(msgs, c.impl.Model, opts...); err != nil {
			finalErr = &internal.BadError{Err: err}
			return
		}
		s := streamContinuation{enabled: continuationEnabled(opts)}
		for {
			in.ContinuationToken = s.startHop()
			// Generate parsed chunks from the raw JSON SSE stream.
			chunks, finishRaw := c.GenStreamRaw(ctx, in)
			// Converts raw chunks into fragments.
			fragments, finishHop := c.impl.ProcessStream(s.observe(chunks))
			stopped := false
			for f := range fragments {
				if f.IsZero() {
					continue
				}
				if err := f.Validate(); err != nil {
					// Catch provider implementation bugs.
					finalErr = &internal.BadError{Err: err}
					break
				}
				if err := res.Accumulate(&f); err != nil {
					finalErr = &internal.BadError{Err: err}
					break
				}
				if !yield(f) {
					stopped = true
					break
				}
			}
			hopErr := finishRaw()
			u, logprobs, err := finishHop()
			res.Usage.Add(&u)
			// A hop that ends with a finish reason other than CONTINUATION ends
			// the run, so the last hop's finish reason is the result's.
			res.Usage.FinishReason = u.FinishReason
			res.Logprobs = append(res.Logprobs, logprobs...)
			// A conversion failure would repeat on a new request.
			if finalErr == nil {
				finalErr = err
			}
			if stopped && finalErr == nil {
				finalErr = hopErr
			}
			if finalErr != nil || stopped {
				break
			}
			resume, err := s.endHop(ctx, hopErr)
			if !resume {
				finalErr = err
				break
			}
		}
		if finalErr != nil {
			finalErr = s.interrupted(finalErr)
		}
		lastResp := c.impl.LastResponseHeaders()
		if c.impl.ProcessHeaders != nil && lastResp != nil {
			res.Usage.Limits = c.impl.ProcessHeaders(lastResp)
		}
		lieToolCalls(&res)
	}
	fnFinish := func() (genai.Result, error) {
		if finalErr != nil {
			return res, finalErr
		}
		if err := res.Validate(); err != nil {
			// Catch provider implementation bugs.
			return res, err
		}
		return res, nil
	}
	return fnFragments, fnFinish
}

// GenStreamRaw provides access to the raw API.
//
// It calls the Gemini API method streamGenerateContent?alt=sse. It sends exactly
// one request.
func (c *Client) GenStreamRaw(ctx context.Context, in *ChatRequest) (events iter.Seq[ChatStreamChunkResponse], finish func() error) {
	if len(in.GenerationConfig.ResponseModalities) == 0 {
		in.GenerationConfig.ResponseModalities = make([]Modality, len(c.impl.OutputModalities))
		for i, m := range c.impl.OutputModalities {
			switch m {
			case genai.ModalityAudio:
				in.GenerationConfig.ResponseModalities[i] = ModalityAudio
			case genai.ModalityImage:
				in.GenerationConfig.ResponseModalities[i] = ModalityImage
			case genai.ModalityText:
				in.GenerationConfig.ResponseModalities[i] = ModalityText
			case genai.ModalityDocument, genai.ModalityVideo:
				return yieldNothing[ChatStreamChunkResponse], func() error {
					return &internal.BadError{Err: fmt.Errorf("unsupported modality %s", m)}
				}
			default:
				return yieldNothing[ChatStreamChunkResponse], func() error {
					return &internal.BadError{Err: fmt.Errorf("unsupported modality %s", m)}
				}
			}
		}
	}
	return c.impl.GenStreamRaw(ctx, in)
}

// CacheAddRequest caches the content for later use.
//
// Includes tools and systemprompt.
//
// Default time to live (ttl) is 1 hour.
//
// The minimum cacheable object is 4096 tokens.
//
// Visit https://ai.google.dev/gemini-api/docs/pricing for up to date information.
//
// As of May 2025, price on Pro model cache cost is 4.50$ per 1MTok/hour and Flash is 1$ per 1Mok/hour.
//
// At certain volumes, using cached tokens is lower cost than passing in the same corpus of tokens repeatedly.
// The cost for caching depends on the input token size and how long you want the tokens to persist.
func (c *Client) CacheAddRequest(ctx context.Context, msgs genai.Messages, name, displayName string, ttl time.Duration, opts ...genai.GenOption) (string, error) {
	// See https://ai.google.dev/gemini-api/docs/caching?hl=en&lang=rest#considerations
	// Useful when reusing the same large data multiple times to reduce token usage.
	// This requires a pinned model, with trailing -001.
	if err := c.impl.Validate(); err != nil {
		return "", err
	}
	in := CachedContent{}
	if err := in.Init(msgs, c.impl.Model, name, displayName, ttl, opts...); err != nil {
		return "", err
	}
	out := CachedContent{}
	u := "https://generativelanguage.googleapis.com/v1beta/cachedContents"
	if err := c.impl.DoRequest(ctx, "POST", u, &in, &out); err != nil {
		return "", err
	}
	name = strings.TrimPrefix(out.Name, "cachedContents/")
	return name, nil
}

// CacheExtend extends the TTL of a cached content entry.
func (c *Client) CacheExtend(ctx context.Context, name string, ttl time.Duration) error {
	// https://ai.google.dev/api/caching#method:-cachedcontents.patch
	u := "https://generativelanguage.googleapis.com/v1beta/cachedContents/" + url.PathEscape(name)
	// Model is required.
	in := CachedContent{Model: "models/" + c.impl.Model, TTL: Duration(ttl)}
	out := CachedContent{}
	return c.impl.DoRequest(ctx, "PATCH", u, &in, &out)
}

// CacheList lists cache entries.
func (c *Client) CacheList(ctx context.Context) ([]genai.CacheEntry, error) {
	l, err := c.CacheListRaw(ctx)
	if err != nil {
		return nil, err
	}
	out := make([]genai.CacheEntry, len(l))
	for i := range l {
		out[i] = &l[i]
	}
	return out, nil
}

// CacheListRaw retrieves the list of cached items.
func (c *Client) CacheListRaw(ctx context.Context) ([]CachedContent, error) {
	// https://ai.google.dev/api/caching#method:-cachedcontents.list
	var out []CachedContent
	var cursors internal.PageCursors
	for {
		q := url.Values{"pageSize": {"100"}}
		cursors.Current.Set(q)
		var resp ListCachedContentsResponse
		if err := c.impl.DoRequest(ctx, "GET", "https://generativelanguage.googleapis.com/v1beta/cachedContents?"+q.Encode(), nil, &resp); err != nil {
			return nil, err
		}
		for i := range resp.CachedContents {
			resp.CachedContents[i].Name = strings.TrimPrefix(resp.CachedContents[i].Name, "cachedContents/")
		}
		out = append(out, resp.CachedContents...)
		if resp.NextPageToken == "" {
			return out, nil
		}
		if err := cursors.Add("pageToken", resp.NextPageToken); err != nil {
			return nil, fmt.Errorf("list Gemini cached contents: %w", err)
		}
	}
}

// CacheGetRaw retrieves a cached content entry.
func (c *Client) CacheGetRaw(ctx context.Context, name string) (CachedContent, error) {
	// https://ai.google.dev/api/caching#method:-cachedcontents.get
	u := "https://generativelanguage.googleapis.com/v1beta/cachedContents/" + url.PathEscape(name)
	out := CachedContent{}
	err := c.impl.DoRequest(ctx, "GET", u, nil, &out)
	return out, err
}

// CacheDelete deletes a cached file.
func (c *Client) CacheDelete(ctx context.Context, name string) error {
	// https://ai.google.dev/api/caching#method:-cachedcontents.delete
	u := "https://generativelanguage.googleapis.com/v1beta/cachedContents/" + url.PathEscape(name)
	var out struct{}
	return c.impl.DoRequest(ctx, "DELETE", u, nil, &out)
}

// GenAsync implements [genai.Provider].
//
// It requests the providers' asynchronous API and returns the job ID.
//
// GenAsync is only supported for models that have "predictLongRunning" reported in their
// [Model.SupportedGenerationMethods].
//
// The resulting file is available for 48 hours. It requires the API key in the HTTP header to be fetched, so
// use the client's HTTP client.
func (c *Client) GenAsync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Job, error) {
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return "", err
	}
	// GenAsync only works with video generation models (predictLongRunning endpoint).
	// Text models use generateContent which doesn't support async operations.
	if !slices.Contains(c.impl.OutputModalities, genai.ModalityVideo) {
		return "", &base.ErrNotSupported{}
	}
	if err := c.impl.Validate(); err != nil {
		return "", err
	}
	if len(msgs) != 1 {
		return "", errors.New("only one message can be passed as input")
	}
	req := ImageRequest{}
	if err := req.Init(&msgs[0], c.impl.Model, c.impl.OutputModalities, opts...); err != nil {
		return "", err
	}
	resp, err := c.PredictLongRunningRaw(ctx, &req)
	return genai.Job(resp.Name), err
}

// PokeResult implements [genai.Provider].
//
// It retrieves the result for a job ID.
func (c *Client) PokeResult(ctx context.Context, id genai.Job) (genai.Result, error) {
	res := genai.Result{}
	op, err := c.PokeResultRaw(ctx, id)
	if err != nil {
		return res, err
	}
	if !op.Done {
		res.Usage.FinishReason = genai.Pending
		return res, nil
	}
	if e := &op.Error; e.Code != 0 || e.Message != "" {
		return res, fmt.Errorf("job %q failed (%d): %s", id, e.Code, e.Message)
	}
	res.Usage.FinishReason = genai.FinishedStop
	for _, p := range op.Response.GenerateVideoResponse.GeneratedSamples {
		// This requires the Google API key to fetch!
		res.Replies = []genai.Reply{{Doc: genai.Doc{Filename: "content.mp4", URL: p.Video.URI}}}
	}
	return res, nil
}

// PredictRaw requests the providers' synchronous API to generate an image.
//
// The official documentation https://ai.google.dev/api/models?hl=en#method:-models.predict is not really
// helpful.
func (c *Client) PredictRaw(ctx context.Context, req *ImageRequest) (ImageResponse, error) {
	res := ImageResponse{}
	if err := c.impl.Validate(); err != nil {
		return res, err
	}
	// https://ai.google.dev/api/models?hl=en#method:-models.predict
	u := "https://generativelanguage.googleapis.com/v1beta/models/" + url.PathEscape(c.impl.Model) + ":predict"
	err := c.impl.DoRequest(ctx, "POST", u, &req, &res)
	return res, err
}

// PredictLongRunningRaw requests the providers' asynchronous API to generate a video.
//
// The official documentation https://ai.google.dev/api/models?hl=en#method:-models.predictlongrunning is not really
// helpful.
func (c *Client) PredictLongRunningRaw(ctx context.Context, req *ImageRequest) (Operation, error) {
	res := Operation{}
	if err := c.impl.Validate(); err != nil {
		return res, err
	}
	u := "https://generativelanguage.googleapis.com/v1beta/models/" + url.PathEscape(c.impl.Model) + ":predictLongRunning"
	err := c.impl.DoRequest(ctx, "POST", u, &req, &res)
	return res, err
}

// PokeResultRaw retrieves the result for a job ID if already available.
func (c *Client) PokeResultRaw(ctx context.Context, id genai.Job) (Operation, error) {
	res := Operation{}
	u := "https://generativelanguage.googleapis.com/v1beta/" + string(id)
	err := c.impl.DoRequest(ctx, "GET", u, nil, &res)
	if err != nil {
		return res, fmt.Errorf("failed to get job %q: %w", id, err)
	}
	return res, err
}

// ListModels implements [genai.Provider].
func (c *Client) ListModels(ctx context.Context) ([]genai.Model, error) {
	if c.impl.PreloadedModels != nil {
		return c.impl.PreloadedModels, nil
	}
	// https://ai.google.dev/api/models?hl=en#method:-models.list
	var out ModelsResponse
	var cursors internal.PageCursors
	for {
		q := url.Values{"pageSize": {"1000"}}
		cursors.Current.Set(q)
		var resp ModelsResponse
		if err := c.impl.DoRequest(ctx, "GET", "https://generativelanguage.googleapis.com/v1beta/models?"+q.Encode(), nil, &resp); err != nil {
			return nil, err
		}
		out.Models = append(out.Models, resp.Models...)
		if resp.NextPageToken == "" {
			return out.ToModels(), nil
		}
		if err := cursors.Add("pageToken", resp.NextPageToken); err != nil {
			return nil, fmt.Errorf("list Gemini models: %w", err)
		}
	}
}

// ListVoicesRequest filters the Gemini voice catalog. Multiple
// values within a filter combine with OR; different filters combine with AND.
// Filters use case-insensitive exact matches, except Search, which matches
// substrings of display names and descriptions.
type ListVoicesRequest struct {
	Accent  []string
	Context []string
	Gender  []VoiceGender
	// LanguageCode filters on BCP-47 codes such as fr-CA. The Gemini API
	// endpoint applies it, unlike the Cloud Text-to-Speech list method, which
	// rejects it: recorded 2026-12-18, type=prebuilt with fr-CA returned the 68
	// fr-CA voices of the 2150-voice catalog and no other.
	LanguageCode []string
	Persona      []string
	Pitch        []VoicePitch
	RegionCode   []string
	Search       string
	Type         []VoiceType
	// PageSize defaults to 50. The server caps values above 1000.
	PageSize int
}

// ListVoices lazily iterates Google's voice catalog with all metadata, fetching
// subsequent pages as needed. Breaking iteration stops without fetching another
// page. A zero request uses the service's default filters and page size.
//
// https://ai.google.dev/gemini-api/docs/speech-generation#voices
func (c *Client) ListVoices(ctx context.Context, req *ListVoicesRequest) iter.Seq2[Voice, error] {
	return func(yield func(Voice, error) bool) {
		q := url.Values{}
		q["accent"] = req.Accent
		q["context"] = req.Context
		q["language_code"] = req.LanguageCode
		q["persona"] = req.Persona
		q["region_code"] = req.RegionCode
		for _, g := range req.Gender {
			q.Add("gender", string(g))
		}
		for _, p := range req.Pitch {
			q.Add("pitch", string(p))
		}
		for _, typ := range req.Type {
			q.Add("type", string(typ))
		}
		if req.Search != "" {
			q.Set("search", req.Search)
		}
		if req.PageSize != 0 {
			q.Set("page_size", strconv.Itoa(req.PageSize))
		}
		var resp ListVoicesResponse
		for {
			if err := ctx.Err(); err != nil {
				yield(Voice{}, err)
				return
			}
			u := "https://generativelanguage.googleapis.com/v1beta/voices"
			if query := q.Encode(); query != "" {
				u += "?" + query
			}
			clear(resp.Voices)
			resp.Voices = resp.Voices[:0]
			resp.NextPageToken = ""
			if err := c.impl.DoRequest(ctx, http.MethodGet, u, nil, &resp); err != nil {
				yield(Voice{}, err)
				return
			}
			for i := range resp.Voices {
				if err := ctx.Err(); err != nil {
					yield(Voice{}, err)
					return
				}
				if !yield(resp.Voices[i], nil) {
					return
				}
			}
			if resp.NextPageToken == "" {
				return
			}
			q.Set("page_token", resp.NextPageToken)
		}
	}
}

// GetModel returns the details for a single model.
//
// https://ai.google.dev/api/models?hl=en#method:-models.get
func (c *Client) GetModel(ctx context.Context, id string) (*Model, error) {
	var resp Model
	u := "https://generativelanguage.googleapis.com/v1beta/models/" + url.PathEscape(id)
	if err := c.impl.DoRequest(ctx, "GET", u, nil, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// CountTokens counts the number of tokens in the given messages.
//
// https://ai.google.dev/api/tokens#method:-models.counttokens
func (c *Client) CountTokens(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (*CountTokensResponse, error) {
	var req ChatRequest
	if err := req.Init(msgs, c.impl.Model, opts...); err != nil {
		return nil, err
	}
	var resp CountTokensResponse
	u := "https://generativelanguage.googleapis.com/v1beta/models/" + url.PathEscape(c.impl.Model) + ":countTokens"
	if err := c.impl.DoRequest(ctx, "POST", u, &req, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// FileUpload uploads a file using the Gemini resumable upload protocol.
//
// The file is uploaded in two phases:
//  1. Initiate a resumable upload session with metadata.
//  2. Upload the file bytes to the returned upload URL.
//
// https://ai.google.dev/api/files#method:-media.upload
func (c *Client) FileUpload(ctx context.Context, displayName, mimeType string, r io.Reader) (*FileMetadata, error) {
	// Phase 1: Start the resumable upload.
	meta := CreateFileRequest{File: CreateFileRequestFile{DisplayName: displayName}}
	body, err := json.Marshal(&meta, internal.JSONMarshalOptions)
	if err != nil {
		return nil, err
	}
	startURL := "https://generativelanguage.googleapis.com/upload/v1beta/files"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, startURL, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json; charset=utf-8")
	req.Header.Set("X-Goog-Upload-Protocol", "resumable")
	req.Header.Set("X-Goog-Upload-Command", "start")
	req.Header.Set("X-Goog-Upload-Header-Content-Type", mimeType)
	resp, err := c.impl.Client.Do(req)
	if err != nil {
		return nil, err
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("gemini: file upload start failed with status %d", resp.StatusCode)
	}
	uploadURL := resp.Header.Get("X-Goog-Upload-Url")
	if uploadURL == "" {
		return nil, errors.New("gemini: missing X-Goog-Upload-Url in response")
	}

	// Phase 2: Upload the file bytes.
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	req, err = http.NewRequestWithContext(ctx, http.MethodPut, uploadURL, bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Length", strconv.Itoa(len(data)))
	req.Header.Set("X-Goog-Upload-Offset", "0")
	req.Header.Set("X-Goog-Upload-Command", "upload, finalize")
	resp, err = c.impl.Client.Do(req) //nolint:bodyclose // DecodeResponse closes the body.
	if err != nil {
		return nil, err
	}
	var result UploadFileResponse
	if err := c.impl.DecodeResponse(resp, uploadURL, &result); err != nil {
		return nil, err
	}
	return &result.File, nil
}

// FileGetMetadata retrieves metadata for a single file.
//
// The name parameter should be in the form "files/{id}".
//
// https://ai.google.dev/api/files#method:-files.get
func (c *Client) FileGetMetadata(ctx context.Context, name string) (*FileMetadata, error) {
	u := "https://generativelanguage.googleapis.com/v1beta/" + name
	var resp FileMetadata
	if err := c.impl.DoRequest(ctx, "GET", u, nil, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// FileList returns all files.
//
// https://ai.google.dev/api/files#method:-files.list
func (c *Client) FileList(ctx context.Context) ([]FileMetadata, error) {
	resp, err := c.FileListRaw(ctx)
	if err != nil {
		return nil, err
	}
	return resp.Files, nil
}

// FileListRaw returns the raw paginated response for files.
//
// https://ai.google.dev/api/files#method:-files.list
func (c *Client) FileListRaw(ctx context.Context) (*FileListResponse, error) {
	u := "https://generativelanguage.googleapis.com/v1beta/files?pageSize=100"
	resp := &FileListResponse{}
	if err := c.impl.DoRequest(ctx, "GET", u, nil, resp); err != nil {
		return nil, err
	}
	return resp, nil
}

// FileDelete deletes a file.
//
// The name parameter should be in the form "files/{id}".
//
// https://ai.google.dev/api/files#method:-files.delete
func (c *Client) FileDelete(ctx context.Context, name string) error {
	u := "https://generativelanguage.googleapis.com/v1beta/" + name
	return c.impl.DoRequest(ctx, "DELETE", u, nil, &struct{}{})
}

// FileSearchStoreCreate creates a new file search store.
//
// https://ai.google.dev/gemini-api/docs/file-search
func (c *Client) FileSearchStoreCreate(ctx context.Context, displayName string) (*FileSearchStore, error) {
	req := CreateFileSearchStoreRequest{DisplayName: displayName}
	var resp FileSearchStore
	u := "https://generativelanguage.googleapis.com/v1beta/fileSearchStores"
	if err := c.impl.DoRequest(ctx, "POST", u, &req, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// FileSearchStoreGet retrieves a file search store.
//
// The name parameter should be in the form "fileSearchStores/{id}".
//
// https://ai.google.dev/gemini-api/docs/file-search
func (c *Client) FileSearchStoreGet(ctx context.Context, name string) (*FileSearchStore, error) {
	u := "https://generativelanguage.googleapis.com/v1beta/" + name
	var resp FileSearchStore
	if err := c.impl.DoRequest(ctx, "GET", u, nil, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// FileSearchStoreList returns all file search stores.
//
// https://ai.google.dev/gemini-api/docs/file-search
func (c *Client) FileSearchStoreList(ctx context.Context) ([]FileSearchStore, error) {
	resp, err := c.FileSearchStoreListRaw(ctx)
	if err != nil {
		return nil, err
	}
	return resp.FileSearchStores, nil
}

// FileSearchStoreListRaw returns the raw paginated response for file search stores.
//
// https://ai.google.dev/gemini-api/docs/file-search
func (c *Client) FileSearchStoreListRaw(ctx context.Context) (*FileSearchStoreListResponse, error) {
	u := "https://generativelanguage.googleapis.com/v1beta/fileSearchStores?pageSize=20"
	resp := &FileSearchStoreListResponse{}
	if err := c.impl.DoRequest(ctx, "GET", u, nil, resp); err != nil {
		return nil, err
	}
	return resp, nil
}

// FileSearchStoreDelete deletes a file search store.
//
// The name parameter should be in the form "fileSearchStores/{id}".
// Set force to true to delete the store even if it contains documents.
//
// https://ai.google.dev/gemini-api/docs/file-search
func (c *Client) FileSearchStoreDelete(ctx context.Context, name string, force bool) error {
	u := "https://generativelanguage.googleapis.com/v1beta/" + name + "?force=" + strconv.FormatBool(force)
	return c.impl.DoRequest(ctx, "DELETE", u, nil, &struct{}{})
}

// FileSearchStoreUploadDocument uploads a document to a file search store using the resumable upload protocol.
//
// The store parameter should be in the form "fileSearchStores/{id}".
// Returns an Operation since document processing is asynchronous.
//
// https://ai.google.dev/gemini-api/docs/file-search
func (c *Client) FileSearchStoreUploadDocument(ctx context.Context, store, displayName, mimeType string, r io.Reader) (*Operation, error) {
	// Phase 1: Start the resumable upload.
	meta := UploadToFileSearchStoreRequest{DisplayName: displayName}
	body, err := json.Marshal(&meta, internal.JSONMarshalOptions)
	if err != nil {
		return nil, err
	}
	startURL := "https://generativelanguage.googleapis.com/upload/v1beta/" + store + ":uploadToFileSearchStore"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, startURL, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json; charset=utf-8")
	req.Header.Set("X-Goog-Upload-Protocol", "resumable")
	req.Header.Set("X-Goog-Upload-Command", "start")
	req.Header.Set("X-Goog-Upload-Header-Content-Type", mimeType)
	resp, err := c.impl.Client.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		return nil, fmt.Errorf("gemini: file search store upload start failed with status %d: %s", resp.StatusCode, b)
	}
	_ = resp.Body.Close()
	uploadURL := resp.Header.Get("X-Goog-Upload-Url")
	if uploadURL == "" {
		return nil, errors.New("gemini: missing X-Goog-Upload-Url in response")
	}

	// Phase 2: Upload the file bytes.
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	req, err = http.NewRequestWithContext(ctx, http.MethodPut, uploadURL, bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Length", strconv.Itoa(len(data)))
	req.Header.Set("X-Goog-Upload-Offset", "0")
	req.Header.Set("X-Goog-Upload-Command", "upload, finalize")
	resp, err = c.impl.Client.Do(req) //nolint:bodyclose // DecodeResponse closes the body.
	if err != nil {
		return nil, err
	}
	var result Operation
	if err := c.impl.DecodeResponse(resp, uploadURL, &result); err != nil {
		return nil, err
	}
	return &result, nil
}

// FileSearchStoreImportFile imports an already-uploaded file into a file search store.
//
// The store parameter should be in the form "fileSearchStores/{id}".
// The fileName parameter should be in the form "files/{id}".
//
// https://ai.google.dev/gemini-api/docs/file-search
func (c *Client) FileSearchStoreImportFile(ctx context.Context, store, fileName string) (*Operation, error) {
	req := ImportFileRequest{FileName: fileName}
	var resp Operation
	u := "https://generativelanguage.googleapis.com/v1beta/" + store + ":importFile"
	if err := c.impl.DoRequest(ctx, "POST", u, &req, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// FileSearchStoreDocumentGet retrieves a document from a file search store.
//
// The name parameter should be in the form "fileSearchStores/{storeId}/documents/{docId}".
//
// https://ai.google.dev/gemini-api/docs/file-search
func (c *Client) FileSearchStoreDocumentGet(ctx context.Context, name string) (*FileSearchStoreDocument, error) {
	u := "https://generativelanguage.googleapis.com/v1beta/" + name
	var resp FileSearchStoreDocument
	if err := c.impl.DoRequest(ctx, "GET", u, nil, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// FileSearchStoreDocumentList returns all documents in a file search store.
//
// The store parameter should be in the form "fileSearchStores/{id}".
//
// https://ai.google.dev/gemini-api/docs/file-search
func (c *Client) FileSearchStoreDocumentList(ctx context.Context, store string) ([]FileSearchStoreDocument, error) {
	resp, err := c.FileSearchStoreDocumentListRaw(ctx, store)
	if err != nil {
		return nil, err
	}
	return resp.Documents, nil
}

// FileSearchStoreDocumentListRaw returns the raw paginated response for documents in a file search store.
//
// The store parameter should be in the form "fileSearchStores/{id}".
//
// https://ai.google.dev/gemini-api/docs/file-search
func (c *Client) FileSearchStoreDocumentListRaw(ctx context.Context, store string) (*FileSearchStoreDocumentListResponse, error) {
	u := "https://generativelanguage.googleapis.com/v1beta/" + store + "/documents?pageSize=20"
	resp := &FileSearchStoreDocumentListResponse{}
	if err := c.impl.DoRequest(ctx, "GET", u, nil, resp); err != nil {
		return nil, err
	}
	return resp, nil
}

// FileSearchStoreDocumentDelete deletes a document from a file search store.
//
// The name parameter should be in the form "fileSearchStores/{storeId}/documents/{docId}".
// Set force to true to force deletion even if the document is still being processed.
//
// https://ai.google.dev/gemini-api/docs/file-search
func (c *Client) FileSearchStoreDocumentDelete(ctx context.Context, name string, force bool) error {
	u := "https://generativelanguage.googleapis.com/v1beta/" + name + "?force=" + strconv.FormatBool(force)
	return c.impl.DoRequest(ctx, "DELETE", u, nil, &struct{}{})
}

// TODO: To implement ProviderGenAsync, we need to use the Vertex API, not the API key based Gemini one.
// https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/batch-prediction-api
// This may require creating a whole new provider with Vertex AI API surface.

// Capabilities implements [genai.Provider].
func (c *Client) Capabilities() genai.ProviderCapabilities {
	// GenAsync (predictLongRunning) is only supported for video generation models.
	// Text models use generateContent, which doesn't support async operations.
	return genai.ProviderCapabilities{Realtime: true, RealtimePeer: true, Embed: true,
		GenAsync:  slices.Contains(c.impl.OutputModalities, genai.ModalityVideo),
		Caching:   true,
		SystemOne: slices.Contains(c.impl.OutputModalities, genai.ModalityDecision),
	}
}

// SystemOne implements [genai.Provider] using /v1beta/decisions.
//
// It requires a decision model such as gemini-decision-1. Docs accepts inline
// audio, images, PDFs and video.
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
		return nil, err
	}
	return res, nil
}

// SystemOneRaw answers typed questions using the native /v1beta/decisions endpoint.
func (c *Client) SystemOneRaw(ctx context.Context, in *SystemOneRequest, out *SystemOneResponse) error {
	if err := in.Validate(); err != nil {
		return err
	}
	return c.impl.DoRequest(ctx, "POST", "https://generativelanguage.googleapis.com/v1beta/decisions", in, out)
}

// ProcessStream converts the raw packets from the streaming API into Reply fragments.
//
// A chunk whose [ChatResponse.PromptFeedback] has a block reason ends the
// stream with an error naming the reason and message.
//
// Raw audio samples become one WAV document when they end, because its header
// holds their size. [Client.InteractionStreamRaw] has no such delay.
func ProcessStream(chunks iter.Seq[ChatStreamChunkResponse]) (replies iter.Seq[genai.Reply], finish func() (genai.Usage, [][]genai.Logprob, error)) {
	var finalErr error
	u := genai.Usage{}

	return func(yield func(genai.Reply) bool) {
			var speech Part
			flushSpeech := func() bool {
				if speech.InlineData.MimeType == "" {
					return true
				}
				doc, err := generatedDoc(speech.InlineData.MimeType, speech.InlineData.Data)
				if err != nil {
					finalErr = &internal.BadError{Err: err}
					return false
				}
				r := genai.Reply{Doc: doc}
				addThoughtSignature(&speech, &r)
				speech = Part{}
				return yield(r)
			}
			for pkt := range chunks {
				if err := pkt.PromptFeedback.blocked(); err != nil {
					pkt.UsageMetadata.To(&u)
					finalErr = err
					return
				}
				if len(pkt.Candidates) != 1 {
					continue
				}
				if pkt.UsageMetadata.TotalTokenCount != 0 {
					// Each chunk repeats the cumulative usage; the last one is final.
					// All stream recordings show non-decreasing totals.
					pkt.UsageMetadata.To(&u)
				}
				if pkt.Candidates[0].FinishReason != "" {
					u.FinishReason = pkt.Candidates[0].FinishReason.ToFinishReason()
				}
				switch role := pkt.Candidates[0].Content.Role; role {
				case "model", "":
				default:
					finalErr = &internal.BadError{Err: fmt.Errorf("unexpected role %q", role)}
					return
				}

				f := genai.Reply{}

				if !pkt.Candidates[0].GroundingMetadata.IsZero() {
					replies, err := pkt.Candidates[0].GroundingMetadata.To()
					if err != nil {
						finalErr = &internal.BadError{Err: err}
						return
					}
					// Handle citations as a separate packet.
					for i := range replies {
						f.Citation = replies[i].Citation
						if !yield(f) {
							return
						}
					}
					f = genai.Reply{}
				}

				if len(pkt.Candidates[0].UrlContextMetadata.UrlMetadata) > 0 {
					urlReplies := pkt.Candidates[0].UrlContextMetadata.To()
					for i := range urlReplies {
						f.Citation = urlReplies[i].Citation
						if !yield(f) {
							return
						}
					}
					f = genai.Reply{}
				}

				for i := range pkt.Candidates[0].Content.Parts {
					part := &pkt.Candidates[0].Content.Parts[i]
					if part.InlineData.MimeType != speech.InlineData.MimeType && !flushSpeech() {
						return
					}
					if isL16(part.InlineData.MimeType) {
						speech.InlineData.MimeType = part.InlineData.MimeType
						speech.InlineData.Data = append(speech.InlineData.Data, part.InlineData.Data...)
						if len(part.ThoughtSignature) != 0 {
							speech.ThoughtSignature = part.ThoughtSignature
						}
						continue
					}
					if len(part.ThoughtSignature) != 0 {
						f.Opaque = map[string]any{"signature": part.ThoughtSignature}
					}
					if part.Thought {
						f.Reasoning += part.Text
					} else {
						f.Text += part.Text
					}
					if part.InlineData.MimeType != "" || len(part.InlineData.Data) != 0 {
						doc, err := generatedDoc(part.InlineData.MimeType, part.InlineData.Data)
						if err != nil {
							finalErr = &internal.BadError{Err: err}
							return
						}
						f.Doc = doc
					}
					if part.FunctionCall.ID != "" || part.FunctionCall.Name != "" {
						f.Opaque = nil
						// https://ai.google.dev/api/caching?hl=en#FunctionCall
						if len(part.ThoughtSignature) != 0 {
							f.ToolCall.Opaque = map[string]any{"signature": part.ThoughtSignature}
						}
						if err := part.FunctionCall.To(&f.ToolCall); err != nil {
							finalErr = err
							return
						}
					}
					if part.FunctionResponse.ID != "" {
						// https://ai.google.dev/api/caching?hl=en#FunctionResponse
						finalErr = &internal.BadError{Err: fmt.Errorf("implement function response %#v", part)}
						return
					}
					if part.FileData.MimeType != "" || part.FileData.FileURI != "" {
						ext, err := internal.ExtByMime(part.FileData.MimeType)
						if err != nil {
							finalErr = &internal.BadError{Err: err}
							return
						}
						f.Doc.Filename = "content" + ext
						f.Doc.URL = part.FileData.FileURI
					}
					if part.ExecutableCode.Language != "" || part.ExecutableCode.Code != "" {
						// https://ai.google.dev/api/caching?hl=en#ExecutableCode
						f.Text = part.ExecutableCode.Code
						f.Opaque = map[string]any{"type": "executable_code", "language": part.ExecutableCode.Language}
						if !yield(f) {
							return
						}
						f = genai.Reply{}
					}
					if part.CodeExecutionResult.Outcome != "" || part.CodeExecutionResult.Output != "" {
						// https://ai.google.dev/api/caching?hl=en#CodeExecutionResult
						f.Text = part.CodeExecutionResult.Output
						f.Opaque = map[string]any{"type": "code_execution_result", "outcome": part.CodeExecutionResult.Outcome}
						if !yield(f) {
							return
						}
						f = genai.Reply{}
					}
					if !f.IsZero() && !yield(f) {
						return
					}
					f = genai.Reply{}
				}
			}
			flushSpeech()
		}, func() (genai.Usage, [][]genai.Logprob, error) {
			return u, nil, finalErr
		}
}

// isPinnedModel returns true if the model name ends with a version number (e.g., -001, -002).
func isPinnedModel(name string) bool {
	parts := strings.Split(name, "-")
	if len(parts) == 0 {
		return false
	}
	lastPart := parts[len(parts)-1]
	// A pinned model ends with 3 digits and is not "-latest"
	if lastPart == "latest" {
		return false
	}
	return len(lastPart) == 3 && lastPart[0] >= '0' && lastPart[0] <= '9'
}

// compareVersions compares two model names by their version numbers.
// Returns >0 if a > b, <0 if a < b, 0 if equal or incomparable.
// Example: "gemini-3-flash" > "gemini-2.5-flash".
func compareVersions(a, b string) int {
	// Extract version parts (e.g., "2.5" from "gemini-2.5-flash")
	getVersionParts := func(name string) (major, minor int) {
		parts := strings.Split(name, "-")
		for i, part := range parts {
			if part == "gemini" && i+1 < len(parts) {
				versionStr := parts[i+1]
				// Check if the next meaningful part is a type (flash, pro, etc)
				var isVersionNumber bool
				for j := i + 2; j < len(parts); j++ {
					if parts[j] == "flash" || parts[j] == "pro" || parts[j] == "lite" {
						isVersionNumber = true
						break
					}
				}
				if isVersionNumber {
					// Parse major.minor version
					versionParts := strings.Split(versionStr, ".")
					if len(versionParts) >= 1 {
						if v, err := strconv.Atoi(versionParts[0]); err == nil {
							major = v
						}
					}
					if len(versionParts) >= 2 {
						if v, err := strconv.Atoi(versionParts[1]); err == nil {
							minor = v
						}
					}
					return major, minor
				}
			}
		}
		return major, minor
	}

	aMajor, aMinor := getVersionParts(a)
	bMajor, bMinor := getVersionParts(b)
	if aMajor != bMajor {
		return aMajor - bMajor
	}
	return aMinor - bMinor
}

func yieldNothing[T any](yield func(T) bool) {
}

var _ genai.Provider = &Client{}

// Embed implements [genai.Provider] without selecting a task type.
// Document inputs use native content conversion and require a compatible model;
// a text-only model returns [base.ErrNotSupported].
func (c *Client) Embed(ctx context.Context, in *genai.EmbeddingRequest) (*genai.EmbeddingResponse, error) {
	if in == nil {
		return nil, errors.New("embedding request is required")
	}
	if err := in.Validate(); err != nil {
		return nil, err
	}
	if in.Dimensions > math.MaxInt32 {
		return nil, errors.New("embedding dimensions exceed int32 range")
	}
	model := "models/" + strings.TrimPrefix(c.ModelID(), "models/")
	req := BatchEmbeddingRequest{Requests: make([]EmbeddingRequest, len(in.Inputs))}
	hasDoc := false
	for i := range in.Inputs {
		input := in.Inputs[i]
		hasDoc = hasDoc || !input.Doc.IsZero()
		var part Part
		if err := part.FromRequest(&input); err != nil {
			return nil, fmt.Errorf("embedding input #%d: %w", i, err)
		}
		req.Requests[i] = EmbeddingRequest{Model: model, Content: Content{Parts: []Part{part}}, EmbedContentConfig: EmbedContentConfig{OutputDimensionality: int32(in.Dimensions)}} //nolint:gosec // Bounded by the math.MaxInt32 check above.
	}
	var raw BatchEmbeddingResponse
	if err := c.EmbedRaw(ctx, &req, &raw); err != nil {
		// Text-only models reject a valid media-only input as empty text.
		if e, ok := errors.AsType[*ErrorResponse](err); ok && hasDoc && e.ErrorVal.Code == http.StatusBadRequest && e.ErrorVal.Status == "INVALID_ARGUMENT" && e.ErrorVal.Message == "The text content is empty." {
			return nil, fmt.Errorf("gemini embedding model rejects media: %w", &base.ErrNotSupported{Options: []string{"Request.Doc"}})
		}
		return nil, err
	}
	out := &genai.EmbeddingResponse{Embeddings: make([][]float32, len(raw.Embeddings)), Usage: genai.Usage{InputTokens: raw.UsageMetadata.PromptTokenCount, TotalTokens: raw.UsageMetadata.PromptTokenCount}}
	for i := range raw.Embeddings {
		out.Embeddings[i] = raw.Embeddings[i].Values
	}
	if err := out.Validate(); err != nil {
		return nil, &internal.BadError{Err: fmt.Errorf("invalid embedding response: %w", err)}
	}
	if len(out.Embeddings) != len(in.Inputs) {
		return nil, &internal.BadError{Err: fmt.Errorf("got %d embedding vectors for %d inputs", len(out.Embeddings), len(in.Inputs))}
	}
	if in.Dimensions != 0 && len(out.Embeddings[0]) != in.Dimensions {
		return nil, &internal.BadError{Err: fmt.Errorf("got %d embedding dimensions, want %d", len(out.Embeddings[0]), in.Dimensions)}
	}
	return out, nil
}

// EmbedRaw exposes the native batchEmbedContents endpoint. Models and
// per-content task controls come from the requests, not generation configuration.
func (c *Client) EmbedRaw(ctx context.Context, in *BatchEmbeddingRequest, out *BatchEmbeddingResponse) error {
	if in == nil || out == nil {
		return errors.New("embedding request and response are required")
	}
	if err := in.Validate(); err != nil {
		return err
	}
	u := "https://generativelanguage.googleapis.com/v1beta/models/" + url.PathEscape(strings.TrimPrefix(in.Requests[0].Model, "models/")) + ":batchEmbedContents"
	if err := c.impl.DoRequest(ctx, http.MethodPost, u, in, out); err != nil {
		*out = BatchEmbeddingResponse{}
		return err
	}
	return nil
}

// InteractionRaw creates a batch Interactions speech request. It preserves native
// statuses, annotations and usage; a failed interaction resource is not an HTTP
// error. Callers decide whether the returned status satisfies their operation.
// Responses are limited to 1 MiB unless in.MaxResponseBytes sets an explicit bound.
// Requests are limited to 20 MB JSON; Source inputs are consumed synchronously
// into a private temporary file. Its lifetime extends until all transport-owned
// request bodies close, including uploads continuing after an early response.
// It sends exactly one request; resume an interaction with status
// [InteractionRequiresContinuation] through [InteractionRequest.ContinuationToken].
func (c *Client) InteractionRaw(ctx context.Context, in *InteractionRequest, out *InteractionResponse) (err error) {
	if out == nil {
		return errors.New("interaction response is required")
	}
	*out = InteractionResponse{}
	resp, err := c.interactionRequest(ctx, in, false)
	if err != nil {
		return err
	}
	if resp.StatusCode != http.StatusOK {
		return c.impl.DecodeError(speechEndpoint, resp)
	}
	defer func() {
		err = errors.Join(err, resp.Body.Close())
		if err != nil {
			*out = InteractionResponse{}
		}
	}()
	limit := in.MaxResponseBytes
	if limit == 0 {
		limit = 1024 * 1024
	}
	decoder := jsontext.NewDecoder(http.MaxBytesReader(nil, resp.Body, limit))
	if err := json.UnmarshalDecode(decoder, out); err != nil {
		return err
	}
	if _, err = decoder.ReadValue(); !errors.Is(err, io.EOF) {
		if err == nil {
			err = errors.New("multiple speech response values")
		}
		return err
	}
	return nil
}

// InteractionStreamRaw creates a streaming Interactions speech request. It
// returns a single-use, pull-driven event sequence and an idempotent finalizer.
// Call finish after iteration to obtain protocol/provider/close errors. Breaking
// iteration closes the response without draining it; call finish also if never
// iterating. Finish must not race iteration. Error and terminal events are yielded
// before their errors are returned by finish. SSE events are limited to 1 MiB.
// The request's Stream field is overridden without mutating it. Source ownership
// and request size limits match InteractionRaw. It sends exactly one request.
//
// The stream ends without error on an interaction.completed event whose status
// is [InteractionCompleted] (or empty) or [InteractionRequiresContinuation];
// the event's [InteractionEvent.Interaction] is the final interaction. Resume
// with [InteractionRequest.ContinuationToken]. Status updates with
// [InteractionQueued], [InteractionInProgress], [InteractionCompleted] or
// [InteractionRequiresContinuation] do not end the stream; any other status,
// an error event or a final interaction with errors ends it with an error.
func (c *Client) InteractionStreamRaw(ctx context.Context, in *InteractionRequest) (events iter.Seq[InteractionEvent], finish func() error) {
	stream, _, err := c.openInteractionStream(ctx, in)
	if err != nil {
		return yieldNothing[InteractionEvent], func() error { return err }
	}
	return stream.iterate, stream.finish
}

// Interaction creates an Interactions speech request like [Client.InteractionRaw]
// and continues it while the server stops at its per-request decode limit,
// based on go-genai v1.80.0 interactions/continuation.go Interactions.Create.
//
// While a response has status [InteractionRequiresContinuation], Interaction
// sends in again with the response's [InteractionResponse.ContinuationToken].
// With [InteractionRequest.Store] unset or true, the request also sets
// [InteractionRequest.PreviousInteractionID] to the response's
// [InteractionResponse.ID] and omits [InteractionRequest.Input]; with
// [InteractionRequest.Store] false, it resends [InteractionRequest.Input],
// reading each [InteractionContent.Source] again. It stops on any other status
// or when a response returns the token it was sent with. Each request creates
// an interaction on the server and re-bills the input tokens. Continuation is
// capped; see [GenOption.DisableContinuation].
//
// out merges the responses: [InteractionResponse.Steps] are concatenated in
// order without the user_input steps that later responses repeat,
// [InteractionResponse.Usage] sums every count with
// [InteractionUsage.InitialInputTokens] from the first response,
// [InteractionResponse.ContinuationIDs] lists every interaction ID in order,
// [InteractionResponse.PreviousInteractionID] and
// [InteractionResponse.Created] come from the first response and the other
// fields from the last. Pass its [InteractionResponse.ID] as
// [InteractionRequest.PreviousInteractionID] to continue the conversation.
//
// The only option is [*GenOption] with [GenOption.DisableContinuation], which
// sends a single request. A failure of the first request is returned as by
// [Client.InteractionRaw]; a later failure returns
// [*InteractionInterruptedError] with out holding the merged responses so far.
func (c *Client) Interaction(ctx context.Context, in *InteractionRequest, out *InteractionResponse, opts ...genai.GenOption) error {
	enabled, err := interactionContinuationEnabled(opts)
	if err != nil {
		return err
	}
	if err := c.InteractionRaw(ctx, in, out); err != nil || !enabled {
		return err
	}
	hops := interactionHops{*out}
	sent := in.ContinuationToken
	for len(hops) < maxContinuationRequests {
		last := &hops[len(hops)-1]
		tok := last.nextContinuationToken(sent)
		if tok == "" {
			break
		}
		var hop InteractionResponse
		if err := c.InteractionRaw(ctx, in.resume(tok, last.ID), &hop); err != nil {
			*out = hops.merge()
			e := &InteractionInterruptedError{ContinuationToken: tok, ContinuationIDs: out.ContinuationIDs, Err: err}
			if in.stored() {
				e.InteractionID = last.ID
			}
			return e
		}
		hops = append(hops, hop)
		sent = tok
	}
	*out = hops.merge()
	return nil
}

// InteractionStream creates a streaming Interactions speech request like
// [Client.InteractionStreamRaw] and continues it while the server stops at its
// per-request decode limit or the stream drops, based on go-genai v1.80.0
// interactions/continuation.go Interactions.Create. It sends the first request
// before returning; finish has the contract of the one
// [Client.InteractionStreamRaw] returns. Later requests are sent during
// iteration and read in again, including each [InteractionContent.Source], so
// in and its Source inputs must stay valid and unmodified until finish
// returns.
//
// After an interaction.completed event with status
// [InteractionRequiresContinuation], InteractionStream sends in again with its
// token, built as by [Client.Interaction], and yields the next request's
// events. Every request's events are yielded unchanged, including each
// interaction.created event and the intermediate interaction.completed events.
// It stops when a request ends with another status or returns the token it
// was sent with. Each request re-bills the input tokens.
//
// When a stream drops after a checkpoint token, from an
// interaction.status_update event, and before more output, InteractionStream
// resumes from that token, again after each drop without a new one. A request
// that fails before the server answers, or that the server rejects with an API
// error, is not retried.
//
// Continuation is capped; see [GenOption.DisableContinuation].
//
// The only option is [*GenOption] with [GenOption.DisableContinuation], which
// sends a single request. A failure after a token newer than
// [InteractionRequest.ContinuationToken] returns
// [*InteractionInterruptedError]; the events already yielded stand.
func (c *Client) InteractionStream(ctx context.Context, in *InteractionRequest, opts ...genai.GenOption) (seq iter.Seq[InteractionEvent], wait func() error) {
	enabled, err := interactionContinuationEnabled(opts)
	if err != nil {
		return yieldNothing[InteractionEvent], func() error { return err }
	}
	if !enabled || in == nil {
		return c.InteractionStreamRaw(ctx, in)
	}
	req := *in
	s := interactionStreamState{nextToken: req.ContinuationToken, initialToken: req.ContinuationToken, store: req.stored()}
	var events iter.Seq[InteractionEvent]
	var finishHop func() error
	// open sends the request of the hop [interactionStreamState.startHop]
	// started.
	open := func(r *InteractionRequest) {
		stream, responded, err := c.openInteractionStream(ctx, r)
		s.hop.responded = responded
		s.hop.opened = err == nil
		if err != nil {
			events = yieldNothing[InteractionEvent]
			finishHop = func() error { return err }
			return
		}
		events = stream.iterate
		finishHop = stream.finish
	}
	s.startHop()
	open(&req)
	var finalErr error
	done := false
	fnEvents := func(yield func(InteractionEvent) bool) {
		if done {
			return
		}
		defer func() { done = true }()
		for {
			if finishHop == nil {
				tok, owner := s.startHop()
				open(req.resume(tok, owner))
			}
			stopped := false
			for e := range events {
				s.observe(&e)
				if stopped = !yield(e); stopped {
					break
				}
			}
			hopErr := finishHop()
			finishHop = nil
			if stopped {
				finalErr = hopErr
				return
			}
			more, err := s.endHop(hopErr, ctx.Err() != nil)
			if !more {
				finalErr = err
				return
			}
		}
	}
	fnFinish := func() error {
		if finishHop != nil {
			// Never iterated.
			finalErr = finishHop()
			finishHop = nil
			done = true
		}
		return finalErr
	}
	return fnEvents, fnFinish
}

// ConnectLiveRaw opens the native Gemini Live protocol with the supplied setup.
// Setup is sent unchanged; model and feature configuration belong to the caller.
// Initial preserves the native setupComplete resource. Subsequent server frames,
// including transcription segments, errors and goAway, are returned uncollapsed.
// Authentication, bounded reads, cancellation and teardown use the same transport
// as other Gemini realtime operations. This method does not list models.
func (c *Client) ConnectLiveRaw(ctx context.Context, setup *LiveSetup) (*LiveConn, error) {
	if setup == nil || setup.Model == "" {
		return nil, errors.New("gemini live setup and model are required")
	}
	data, err := json.Marshal(LiveClientMessage{Setup: setup}, internal.JSONMarshalOptions)
	if err != nil {
		return nil, err
	}
	ws, err := realtime.Dial(ctx, "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent", &c.impl.Client, maxMessageBytes, 0, 0)
	if err != nil {
		return nil, err
	}
	conn := &LiveConn{ws: ws}
	if err = ws.Write(ctx, data); err == nil {
		conn.Initial, err = conn.Receive(ctx)
	}
	if err == nil && (conn.Initial.SetupComplete == nil || conn.Initial.Error != nil) {
		err = errors.New("gemini live setup rejected")
	}
	if err != nil {
		return nil, errors.Join(err, conn.Close())
	}
	return conn, nil
}

// PrepareRealtimePeer implements [genai.Provider] for full-duplex
// models served by Live Interactions, such as gemini-live-duplex-1. It
// validates the options without a request and returns a [*LivePeer], whose
// first Answer creates the interaction. It accepts the options of
// [Client.ConnectRealtime] for these models, except audio formats, which the
// SDP negotiates, and resumption, which renegotiation replaces.
func (c *Client) PrepareRealtimePeer(_ context.Context, opts ...genai.RealtimeOption) (genai.RealtimePeer, error) {
	if !isLiveInteractionModel(c.impl.Model) {
		return nil, fmt.Errorf("gemini WebRTC peer for model %q: %w", c.impl.Model, &base.ErrNotSupported{Options: []string{"PrepareRealtimePeer"}})
	}
	if err := validateRealtimeOptions(opts); err != nil {
		return nil, err
	}
	l, err := c.newLiveInteractionSetup(opts, true)
	if err != nil {
		return nil, err
	}
	u, ok := strings.CutSuffix(l.opt.Endpoint, "/live")
	if !ok {
		return nil, errors.New("gemini WebRTC peer: the live interactions endpoint must end with /live")
	}
	if s, ok := strings.CutPrefix(u, "wss://"); ok {
		u = "https://" + s
	} else {
		u = "http://" + strings.TrimPrefix(u, "ws://")
	}
	return &LivePeer{c: c, cfg: l.cfg, url: u, pingTimeout: l.opt.PingTimeout}, nil
}

// detectModelModalities tries its best to figure out the modality of a model
//
// We may want to make this function overridable in the future by the client since this is going to break one
// day or another.
func (c *Client) detectModelModalities(ctx context.Context, model string) (genai.Modalities, error) {
	id := strings.TrimPrefix(model, "models/")
	if sb := c.Scoreboard(); sb.Embedding(id) != nil {
		return genai.Modalities{genai.ModalityEmbedding}, nil
	}
	for _, mdl := range c.impl.PreloadedModels {
		if m, ok := mdl.(*Model); ok && m.GetID() == id && m.embeddingOnly() {
			return genai.Modalities{genai.ModalityEmbedding}, nil
		}
	}

	// It's tricky because modalities are not directly returned by ListModels.
	switch {
	case strings.HasPrefix(model, "gemini-decision-"):
		return genai.Modalities{genai.ModalityDecision}, nil
	case strings.HasPrefix(model, "gemini-") && strings.HasSuffix(model, "-image"):
		return genai.Modalities{genai.ModalityImage}, nil
	case strings.HasPrefix(model, "gem"):
		return genai.Modalities{genai.ModalityText}, nil
	case strings.HasPrefix(model, "ima"):
		return genai.Modalities{genai.ModalityImage}, nil
	case strings.HasPrefix(model, "veo"):
		return genai.Modalities{genai.ModalityVideo}, nil
	}
	// We probably want to fetch SupportedGenerationMethods from the model anyway to make sure the right
	// API is used. We can keep a predefined table for known model, I'd be surprised the generation
	// methods would change per model.
	mdls, err := c.ListModels(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to automatically detect the model modality: %w", err)
	}
	for _, mdl := range mdls {
		if m := mdl.(*Model); m.GetID() == model { //nolint:forcetypeassert // ListModels constructs only provider Model values.
			switch {
			case m.embeddingOnly():
				return genai.Modalities{genai.ModalityEmbedding}, nil
			case slices.Contains(m.SupportedGenerationMethods, "createDecision"):
				return genai.Modalities{genai.ModalityDecision}, nil
			case slices.Contains(m.SupportedGenerationMethods, "generateContent"):
				return genai.Modalities{genai.ModalityText}, nil
			case slices.Contains(m.SupportedGenerationMethods, "predict"):
				return genai.Modalities{genai.ModalityImage}, nil
			case slices.Contains(m.SupportedGenerationMethods, "predictLongRunning"):
				return genai.Modalities{genai.ModalityVideo}, nil
			}
			return nil, fmt.Errorf("failed to automatically detect the model modality with methods: %s", m.SupportedGenerationMethods)
		}
	}
	return nil, fmt.Errorf("failed to automatically detect the model modality: model %s not found", model)
}

// selectBestTextModel selects the most appropriate model based on the preference (cheap, good, or SOTA).
//
// We may want to make this function overridable in the future by the client since this is going to break one
// day or another.
func (c *Client) selectBestTextModel(ctx context.Context, preference string) (string, error) {
	mdls, err := c.ListModels(ctx)
	if err != nil {
		return "", fmt.Errorf("failed to automatically select the model: %w", err)
	}

	// Build a map of available models for quick lookup.
	availableModels := map[string]struct{}{}
	for _, mdl := range mdls {
		availableModels[strings.TrimPrefix(mdl.(*Model).Name, "models/")] = struct{}{} //nolint:forcetypeassert // ListModels constructs only provider Model values.
	}
	cheap := preference == string(genai.ModelCheap)
	good := preference == string(genai.ModelGood) || preference == ""
	preferred := "gemini-4-carbon"
	switch {
	case cheap:
		preferred = "gemini-4-helium"
	case good:
		preferred = "gemini-4-neon"
	}
	if _, ok := availableModels[preferred]; ok {
		return preferred, nil
	}

	// If the preferred Gemini 4 model is not available, find the best from the list.
	selectedModel := ""
	var tokens int64
	selectedPinned := false
	for _, mdl := range mdls {
		m := mdl.(*Model) //nolint:forcetypeassert // ListModels constructs only provider Model values.
		// Skip experimental models
		if !slices.Contains(m.SupportedGenerationMethods, "generateContent") || strings.Contains(m.Name, "tts") || (tokens != 0 && tokens > m.OutputTokenLimit) || strings.Contains(m.Name, "-exp") {
			continue
		}
		name := strings.TrimPrefix(m.Name, "models/")
		var matches bool
		switch {
		case cheap:
			matches = strings.HasPrefix(name, "gemini") && strings.Contains(name, "-flash-lite")
		case good:
			matches = strings.HasPrefix(name, "gemini") && strings.Contains(name, "-flash") && !strings.Contains(name, "-lite")
		default:
			matches = strings.HasPrefix(name, "gemini") && strings.Contains(name, "-pro")
		}
		if !matches {
			continue
		}
		// Check if this model is better than the current selection.
		isCandidatePinned := isPinnedModel(name)
		shouldUpdate := false
		switch {
		case selectedModel == "":
			shouldUpdate = true
		case isCandidatePinned && !selectedPinned:
			// Prefer pinned models (with -NNN suffix) over unpinned ones
			shouldUpdate = true
		case isCandidatePinned == selectedPinned:
			// Both pinned or both unpinned; compare versions
			if compareVersions(name, selectedModel) > 0 {
				shouldUpdate = true
			}
		}
		if shouldUpdate {
			selectedModel = name
			selectedPinned = isCandidatePinned
			tokens = m.OutputTokenLimit
		}
	}
	if selectedModel == "" {
		return "", errors.New("failed to find a model automatically")
	}
	return selectedModel, nil
}

// selectBestImageModel selects the most appropriate model based on the preference (cheap, good, or SOTA).
//
// Image generation models are the gemini-*-image models (a.k.a. Nano Banana).
// The SOTA tier is the pro model, the good tier is the flash model, and the cheap tier is the flash-lite model.
// Preview models are skipped. The newest version wins.
func (c *Client) selectBestImageModel(ctx context.Context, preference string) (string, error) {
	mdls, err := c.ListModels(ctx)
	if err != nil {
		return "", fmt.Errorf("failed to automatically select the model: %w", err)
	}
	cheap := preference == string(genai.ModelCheap)
	good := preference == string(genai.ModelGood) || preference == ""
	selectedModel := ""
	for _, mdl := range mdls {
		m := mdl.(*Model) //nolint:forcetypeassert // ListModels constructs only provider Model values.
		if !slices.Contains(m.SupportedGenerationMethods, "generateContent") || strings.Contains(m.Name, "tts") {
			continue
		}
		name := strings.TrimPrefix(m.Name, "models/")
		if !strings.HasSuffix(name, "-image") || strings.Contains(name, "-preview") {
			continue
		}
		switch {
		case cheap:
			if !strings.Contains(name, "flash-lite") {
				continue
			}
		case good:
			if !strings.Contains(name, "flash") || strings.Contains(name, "flash-lite") {
				continue
			}
		default:
			if !strings.Contains(name, "pro") {
				continue
			}
		}
		if selectedModel == "" || compareVersions(name, selectedModel) > 0 {
			selectedModel = name
		}
	}
	if selectedModel == "" {
		return "", errors.New("failed to find a model automatically")
	}
	return selectedModel, nil
}

// selectBestVideoModel selects the most appropriate video model based on the preference (cheap, good, or SOTA).
//
// Video models are identified by the "veo-" prefix.
func (c *Client) selectBestVideoModel(ctx context.Context, preference string) (string, error) {
	mdls, err := c.ListModels(ctx)
	if err != nil {
		return "", fmt.Errorf("failed to automatically select the model: %w", err)
	}
	cheap := preference == string(genai.ModelCheap)
	good := preference == string(genai.ModelGood) || preference == ""
	selectedModel := ""
	for _, mdl := range mdls {
		m := mdl.(*Model) //nolint:forcetypeassert // ListModels constructs only provider Model values.
		name := strings.TrimPrefix(m.Name, "models/")
		// Only consider models starting with "veo-"
		if !strings.HasPrefix(name, "veo-") {
			continue
		}
		isFast := strings.Contains(name, "fast")
		matches := isFast
		if !cheap && !good {
			matches = !matches
		}
		if !matches {
			continue
		}
		// Select the best available model, preferring newer versions lexicographically
		if selectedModel == "" || name > selectedModel {
			selectedModel = name
		}
	}
	if selectedModel == "" {
		return "", errors.New("failed to find a video model automatically")
	}
	return selectedModel, nil
}

// selectBestAudioModel selects the most appropriate audio model.
//
// Audio models are identified by the "native-audio" suffix in their names.
func (c *Client) selectBestAudioModel(ctx context.Context) (string, error) {
	mdls, err := c.ListModels(ctx)
	if err != nil {
		return "", fmt.Errorf("failed to automatically select the model: %w", err)
	}
	selectedModel := ""
	for _, mdl := range mdls {
		m := mdl.(*Model) //nolint:forcetypeassert // ListModels constructs only provider Model values.
		name := strings.TrimPrefix(m.Name, "models/")
		// Only consider models with "native-audio" in their name
		if !strings.Contains(name, "native-audio") {
			continue
		}
		// Select the best available model, preferring newer versions lexicographically
		if selectedModel == "" || name > selectedModel {
			selectedModel = name
		}
	}
	if selectedModel == "" {
		return "", errors.New("failed to find an audio model automatically")
	}
	return selectedModel, nil
}

// selectBestDecisionModel selects the decision model with the highest version.
//
// Google lists one decision model per version, without price or size, so every tier selects the same one.
// Names with a suffix after the version, such as a preview, are ignored.
func (c *Client) selectBestDecisionModel(ctx context.Context) (string, error) {
	mdls, err := c.ListModels(ctx)
	if err != nil {
		return "", fmt.Errorf("failed to automatically select the model: %w", err)
	}
	selectedModel := ""
	best := 0.
	for _, mdl := range mdls {
		m := mdl.(*Model) //nolint:forcetypeassert // ListModels constructs only provider Model values.
		id := m.GetID()
		s, ok := strings.CutPrefix(id, "gemini-decision-")
		if !ok || !slices.Contains(m.SupportedGenerationMethods, "createDecision") {
			continue
		}
		if v, err := strconv.ParseFloat(s, 64); err == nil && v > best {
			best = v
			selectedModel = id
		}
	}
	if selectedModel == "" {
		return "", errors.New("failed to find a decision model automatically")
	}
	return selectedModel, nil
}

// genDoc is a simplified version of GenSync.
//
// Use it to generate images.
//
// genDoc is only supported for models that have "predict" reported in their Model.SupportedGenerationMethods.
func (c *Client) genDoc(ctx context.Context, msg *genai.Message, opts ...genai.GenOption) (genai.Result, error) {
	// TODO: Smartly decide the method to use instead of hardcoding on the modality.
	if slices.Contains(c.impl.OutputModalities, genai.ModalityVideo) {
		waitForPoll := time.Second
		filtered := make([]genai.GenOption, 0, len(opts))
		for _, opt := range opts {
			if v, ok := opt.(genai.GenOptionPollInterval); ok {
				waitForPoll = time.Duration(v)
			} else {
				filtered = append(filtered, opt)
			}
		}
		id, err := c.GenAsync(ctx, genai.Messages{*msg}, filtered...)
		if err != nil {
			return genai.Result{}, err
		}
		// Loop until the result is available.
		for {
			select {
			case <-ctx.Done():
				return genai.Result{}, ctx.Err()
			case <-time.After(waitForPoll):
				if res, err := c.PokeResult(ctx, id); res.Usage.FinishReason != genai.Pending {
					return res, err
				}
			}
		}
	}
	res := genai.Result{}
	req := ImageRequest{}
	if err := req.Init(msg, c.impl.Model, c.impl.OutputModalities, opts...); err != nil {
		return res, err
	}
	resp, err := c.PredictRaw(ctx, &req)
	if err != nil {
		return res, err
	}
	// As of now, the last item in the list contains ContentType = "Positive Prompt".
	nbImages := 0
	for i := range resp.Predictions {
		if len(resp.Predictions[i].BytesBase64Encoded) > 0 {
			nbImages++
		}
	}
	for i := range resp.Predictions {
		if len(resp.Predictions[i].BytesBase64Encoded) == 0 {
			continue
		}
		if resp.Predictions[i].MimeType != "image/jpeg" {
			return res, fmt.Errorf("unsupported mime type %q", resp.Predictions[i].MimeType)
		}
		n := "content.jpg"
		if nbImages > 1 {
			n = fmt.Sprintf("content%d.jpg", i+1)
		}
		res.Replies = append(res.Replies, genai.Reply{Doc: genai.Doc{Filename: n, Src: &bb.BytesBuffer{D: resp.Predictions[i].BytesBase64Encoded}}})
	}
	if err := res.Validate(); err != nil {
		return res, err
	}
	return res, nil
}

func (c *Client) interactionRequest(ctx context.Context, in *InteractionRequest, stream bool) (resp *http.Response, err error) {
	if err := c.impl.Validate(); err != nil {
		return nil, err
	}
	if in == nil {
		return nil, errors.New("interaction request is required")
	}
	if err := in.Validate(); err != nil {
		return nil, err
	}
	reqBody := *in
	reqBody.Stream = stream
	hasSource := false
	for i := range in.Input {
		hasSource = hasSource || in.Input[i].Source != nil
	}
	var req *http.Request
	if !hasSource {
		data, e := json.Marshal(&reqBody, internal.JSONMarshalOptions)
		err = e
		if err != nil {
			return nil, err
		}
		if len(data) > 20_000_000 {
			return nil, errors.New("inline speech request exceeds 20 MB")
		}
		data = append(data, '\n')
		req, err = http.NewRequestWithContext(ctx, http.MethodPost, speechEndpoint, bytes.NewReader(data))
		if err == nil {
			req.Header.Set("Content-Type", "application/json; charset=utf-8")
		}
	} else {
		var upload *interactionUpload
		upload, err = spoolInteractionRequest(ctx, &reqBody)
		if err != nil {
			return nil, err
		}
		defer func() {
			err = errors.Join(err, upload.release())
			if err != nil && resp != nil {
				err = errors.Join(err, resp.Body.Close())
				resp = nil
			}
		}()
		var body io.ReadCloser
		body, err = upload.open()
		if err != nil {
			return nil, err
		}
		req, err = http.NewRequestWithContext(ctx, http.MethodPost, speechEndpoint, body)
		if err != nil {
			return nil, errors.Join(err, body.Close())
		}
		req.Header.Set("Content-Type", "application/json")
		req.ContentLength = upload.size
		req.GetBody = upload.open
	}
	if err != nil {
		return nil, err
	}
	resp, err = c.impl.Client.Do(req)
	if err != nil {
		return nil, err
	}
	return resp, nil
}

// openInteractionStream sends one streaming Interactions request. It also
// reports whether the server answered, even when it returns an error.
func (c *Client) openInteractionStream(ctx context.Context, in *InteractionRequest) (*interactionStream, bool, error) {
	resp, err := c.interactionRequest(ctx, in, true)
	if err != nil {
		return nil, false, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, true, c.impl.DecodeError(speechEndpoint, resp)
	}
	if typ, _, err := mime.ParseMediaType(resp.Header.Get("Content-Type")); err != nil || typ != "text/event-stream" {
		return nil, true, errors.Join(errors.New("speech response must be an event stream"), resp.Body.Close())
	}
	scan := bufio.NewScanner(resp.Body)
	scan.Buffer(make([]byte, 4096), 1024*1024)
	return &interactionStream{body: resp.Body, scan: scan}, true, nil
}

// validateRealtimeOptions rejects nil or repeated option types and options
// that fail their own validation.
func validateRealtimeOptions(opts []genai.RealtimeOption) error {
	seen := make(map[reflect.Type]struct{}, len(opts))
	for _, opt := range opts {
		if opt == nil || (reflect.ValueOf(opt).Kind() == reflect.Pointer && reflect.ValueOf(opt).IsNil()) {
			return errors.New("realtime option must not be nil")
		}
		t := reflect.TypeOf(opt)
		if _, ok := seen[t]; ok {
			return fmt.Errorf("duplicate realtime option type %s", t)
		}
		seen[t] = struct{}{}
	}
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return fmt.Errorf("realtime option %T: %w", opt, err)
		}
	}
	return nil
}

// liveInteractionSetup is a live interaction's configuration and transport
// options.
type liveInteractionSetup struct {
	cfg LiveInteractionConfig
	opt RealtimeOption
}

// newLiveInteractionSetup maps validated opts to a live interaction. A peer
// leaves the audio formats to the SDP and reconnects through renegotiation,
// so it rejects formats and resumption.
func (c *Client) newLiveInteractionSetup(opts []genai.RealtimeOption, peer bool) (*liveInteractionSetup, error) {
	store := false
	l := &liveInteractionSetup{cfg: LiveInteractionConfig{Model: strings.TrimPrefix(c.impl.Model, "models/"), Store: &store}}
	var gen LiveInteractionGenerationConfig
	var speaker InteractionSpeechConfig
	var unsupported []string
	var tools []genai.RealtimeTool
	for _, opt := range opts {
		switch v := opt.(type) {
		case genai.RealtimeOptionInstructions:
			l.cfg.SystemInstruction = string(v)
		case *genai.RealtimeOptionTools:
			tools = v.Tools
		case genai.EffortLevel:
			// gemini-live-duplex-1 rejects minimal and defaults to medium.
			switch v {
			case "":
			case genai.EffortLow:
				gen.ThinkingLevel = ThinkingLevelLow
			case genai.EffortMedium:
				gen.ThinkingLevel = ThinkingLevelMedium
			case genai.EffortHigh:
				gen.ThinkingLevel = ThinkingLevelHigh
			default:
				unsupported = append(unsupported, "EffortLevel")
			}
		case *genai.RealtimeOptionAudio:
			if r := v.InputFormat.SampleRate; (peer && v.InputFormat != (genai.AudioFormat{})) || (r != 0 && r != liveInteractionInputRate) {
				unsupported = append(unsupported, "RealtimeOptionAudio.InputFormat")
			}
			if r := v.OutputFormat.SampleRate; (peer && v.OutputFormat != (genai.AudioFormat{})) || (r != 0 && r != liveOutputRate) {
				unsupported = append(unsupported, "RealtimeOptionAudio.OutputFormat")
			}
			if v.InputLanguage != "" {
				unsupported = append(unsupported, "RealtimeOptionAudio.InputLanguage")
			}
			speaker = InteractionSpeechConfig{Voice: v.Voice, Language: v.OutputLanguage}
		case genai.Modalities:
			if len(v) > 1 || (len(v) == 1 && v[0] != genai.ModalityAudio) {
				unsupported = append(unsupported, "Modalities")
			}
		case genai.RealtimeTurnDetection:
			if v != "" {
				unsupported = append(unsupported, "RealtimeTurnDetection")
			}
		case genai.ReasoningOutput:
			// The session decodes no reasoning event, and IncludeReasoning
			// only requests reasoning where available.
		case *RealtimeOption:
			l.opt = *v
			if l.opt.Compression != (RealtimeCompression{}) {
				unsupported = append(unsupported, "RealtimeOption.Compression")
			}
			if peer && (l.opt.SessionResumption || l.opt.ResumeHandle != "") {
				unsupported = append(unsupported, "RealtimeOption.SessionResumption")
			}
		default:
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}
	if len(unsupported) != 0 {
		return nil, fmt.Errorf("gemini live interactions: %w", &base.ErrNotSupported{Options: unsupported})
	}
	if speaker != (InteractionSpeechConfig{}) {
		gen.SpeechConfig = &LiveInteractionSpeechConfig{Speakers: []InteractionSpeechConfig{speaker}}
	}
	if gen != (LiveInteractionGenerationConfig{}) {
		l.cfg.GenerationConfig = &gen
	}
	for i := range tools {
		t := &tools[i]
		schema, err := t.GetInputSchema()
		if err != nil {
			return nil, err
		}
		l.cfg.Tools = append(l.cfg.Tools, LiveInteractionTool{Type: "function", Name: t.Name, Description: t.Description, Parameters: schema})
	}
	if l.opt.Endpoint == "" {
		l.opt.Endpoint = liveInteractionsEndpoint
	}
	if l.opt.PingInterval == 0 {
		l.opt.PingInterval = 30 * time.Second
	}
	if l.opt.PingTimeout == 0 {
		l.opt.PingTimeout = 10 * time.Second
	}
	return l, nil
}

// connectLiveInteraction creates a live interaction over its WebSocket and
// returns its session. opts are already validated.
func (c *Client) connectLiveInteraction(ctx context.Context, opts []genai.RealtimeOption) (genai.RealtimeSession, error) {
	l, err := c.newLiveInteractionSetup(opts, false)
	if err != nil {
		return nil, err
	}
	o := &l.opt
	open := &LiveInteractionClientEvent{EventType: LiveInteractionCreate, Config: l.cfg}
	if o.ResumeHandle != "" {
		open = &LiveInteractionClientEvent{EventType: LiveInteractionConnect, ID: o.ResumeHandle}
	}
	data, err := json.Marshal(open, internal.JSONMarshalOptions)
	if err != nil {
		return nil, fmt.Errorf("encode Gemini Live interaction: %w", err)
	}
	keepalive, err := json.Marshal(&LiveInteractionClientEvent{EventType: LiveInteractionAudioAppend, Data: make([]byte, liveInteractionInputRate*2*int(keepaliveTick)/int(time.Second))}, internal.JSONMarshalOptions)
	if err != nil {
		return nil, fmt.Errorf("encode Gemini Live keepalive: %w", err)
	}
	ws, err := realtime.Dial(ctx, o.Endpoint, &c.impl.Client, maxMessageBytes, o.PingInterval, o.PingTimeout)
	if err != nil {
		return nil, err
	}
	if err := ws.Write(ctx, data); err != nil {
		return nil, errors.Join(err, ws.Close())
	}
	data, err = ws.Read(ctx)
	if err != nil {
		return nil, errors.Join(err, ws.Close())
	}
	var e LiveInteractionEvent
	if err := internal.UnmarshalJSON(data, &e); err != nil {
		return nil, errors.Join(fmt.Errorf("decode Gemini Live interaction setup response: %w", err), ws.Close())
	}
	id := e.InteractionID
	switch {
	case e.EventType == LiveInteractionErrorEvent && e.Error != nil:
		return nil, errors.Join(&genai.RealtimeError{Code: e.Error.Code, Message: cmp.Or(e.Error.Message, "gemini live interaction setup rejected")}, ws.Close())
	case o.ResumeHandle != "":
		if e.EventType != LiveInteractionConnected {
			return nil, errors.Join(errors.New("gemini live interaction expected interaction.connected"), ws.Close())
		}
		id = o.ResumeHandle
	case e.EventType != LiveInteractionCreated || id == "":
		return nil, errors.Join(errors.New("gemini live interaction expected interaction.created"), ws.Close())
	}
	s := &LiveInteractionSession{
		conn: ws,
		info: genai.RealtimeSessionInfo{
			ID:              id,
			InputFormat:     genai.AudioFormat{SampleRate: liveInteractionInputRate},
			OutputFormat:    genai.AudioFormat{SampleRate: liveOutputRate},
			InputModalities: []genai.Modality{genai.ModalityAudio, genai.ModalityImage},
			TurnDetection:   genai.RealtimeTurnDuplex,
			Capabilities:    genai.RealtimeCapabilities{ToolResults: len(l.cfg.Tools) != 0 || len(o.ResumeToolCalls) != 0, TurnEvents: true},
		},
		pingTimeout: o.PingTimeout,
		transcripts: map[string]*liveTranscript{},
		sendMu:      make(chan struct{}, 1),
		lastAudio:   time.Now(),
		tools:       make(map[string]string, len(o.ResumeToolCalls)),
		resumable:   o.SessionResumption || o.ResumeHandle != "",
		resumed:     o.ResumeHandle != "",
	}
	for i := range o.ResumeToolCalls {
		s.tools[o.ResumeToolCalls[i].ID] = o.ResumeToolCalls[i].Name
	}
	if s.resumable {
		s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventProvider, ProviderEvent: &Resumption{Handle: id}})
	}
	// The keepalive lives as long as the connection, past the setup context.
	life := context.WithoutCancel(ctx)
	s.wg.Go(func() { s.keepalive(life, keepalive) })
	return s, nil
}

// ContinuationInterruptedError reports a [Client.GenSync] continuation request
// that failed after an earlier request of the same call succeeded, or a
// [Client.GenStream] call that failed after it received a continuation token.
//
// GenSync returns it with the result merged from the successful requests;
// GenStream with the usage so far, after the fragments it yielded. Resume by
// sending the original [ChatRequest] with [ChatRequest.ContinuationToken] set
// to [ContinuationInterruptedError.ContinuationToken] through
// [Client.GenSyncRaw] or [Client.GenStreamRaw].
type ContinuationInterruptedError struct {
	// ContinuationToken is the token to resume from: for GenSync, the token the
	// failed request was sent with; for GenStream, the latest checkpoint token
	// received.
	ContinuationToken []byte
	// Err is the cause: an API, transport, decoding or context error.
	Err error
}

// Error implements [error].
func (e *ContinuationInterruptedError) Error() string {
	return "gemini continuation interrupted: " + e.Err.Error()
}

// Unwrap returns [ContinuationInterruptedError.Err].
func (e *ContinuationInterruptedError) Unwrap() error {
	return e.Err
}

// InteractionInterruptedError reports a [Client.Interaction] or
// [Client.InteractionStream] call that failed after the server returned a
// continuation token, mirroring go-genai v1.80.0
// interactions/models/apierrors [ContinuationInterruptedError].
//
// [Client.Interaction] returns it with the responses so far merged into its
// output; [Client.InteractionStream] after the events it yielded. Resume by
// sending the original [InteractionRequest] with
// [InteractionRequest.ContinuationToken] set to
// [InteractionInterruptedError.ContinuationToken]: with
// [InteractionRequest.Store] unset or true, also set
// [InteractionRequest.PreviousInteractionID] to
// [InteractionInterruptedError.InteractionID] and omit
// [InteractionRequest.Input]; with [InteractionRequest.Store] false, resend
// [InteractionRequest.Input].
type InteractionInterruptedError struct {
	// ContinuationToken is the latest token to resume from. For
	// [Client.InteractionStream] it may be a checkpoint that precedes yielded
	// output, which resuming generates again.
	ContinuationToken string
	// InteractionID is the ID of the interaction that issued
	// [InteractionInterruptedError.ContinuationToken], empty when unknown or
	// when [InteractionRequest.Store] is false.
	InteractionID string
	// ContinuationIDs are the IDs of the interactions the call created, in
	// order.
	ContinuationIDs []string
	// Err is the cause: an API, transport, decoding, stream or context error.
	Err error
}

// Error implements [error].
func (e *InteractionInterruptedError) Error() string {
	return "gemini interaction continuation interrupted: " + e.Err.Error()
}

// Unwrap returns [InteractionInterruptedError.Err].
func (e *InteractionInterruptedError) Unwrap() error {
	return e.Err
}

// maxContinuationRequests is the maximum number of requests one
// [Client.GenSync], [Client.GenStream], [Client.Interaction] or
// [Client.InteractionStream] call sends, reconnects included;
// [GenOption].DisableContinuation documents the outcome. It replaces go-genai
// v1.80.0's budget of 3 reconnects in a row without progress
// (maxStreamReconnectsWithoutProgress, interactions
// MaxStreamReconnectsWithoutProgress): exhausting that budget takes at least 5
// requests, so it could not stop a call before the cap. go-genai has no request
// cap.
const maxContinuationRequests = 5

// continuationEnabled reports whether opts let a call send continuation
// requests.
func continuationEnabled(opts []genai.GenOption) bool {
	for _, opt := range opts {
		if v, ok := opt.(*GenOption); ok && v.DisableContinuation {
			return false
		}
	}
	return true
}

// interactionContinuationEnabled validates the options of [Client.Interaction]
// and [Client.InteractionStream] and reports whether they continue.
func interactionContinuationEnabled(opts []genai.GenOption) (bool, error) {
	for _, opt := range opts {
		if o, ok := opt.(*GenOption); !ok || o == nil || *o != (GenOption{DisableContinuation: o.DisableContinuation}) {
			return false, fmt.Errorf("unsupported interaction option %T; only gemini.GenOption.DisableContinuation applies", opt)
		}
	}
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return false, err
	}
	return continuationEnabled(opts), nil
}

// streamContinuation owns the requests ("hops") of one [Client.GenStream]
// call, based on go-genai v1.80.0 streamContinuation with
// [maxContinuationRequests] in place of its reconnect budget.
//
// A hop resumes the run with the latest checkpoint token when it ends with
// [FinishContinuation] and a new token, or without a finish reason after a new
// token (a dropped stream). A hop that ends without a finish reason, content or
// a new token is resent from its start token. An API error before the hop's
// first chunk is not retried. At most [maxContinuationRequests] hops are sent.
type streamContinuation struct {
	enabled bool
	// requests is the number of hops started.
	requests int
	// resumeToken is the token the next hop resumes from.
	resumeToken []byte
	// lastErr is the latest hop error since the run last made progress.
	lastErr error
	hop     streamHop
}

// startHop resets the hop state and returns the token to send it with.
func (s *streamContinuation) startHop() []byte {
	s.requests++
	s.hop = streamHop{startToken: s.resumeToken}
	return s.resumeToken
}

// observe records the hop state of each chunk.
func (s *streamContinuation) observe(chunks iter.Seq[ChatStreamChunkResponse]) iter.Seq[ChatStreamChunkResponse] {
	return func(yield func(ChatStreamChunkResponse) bool) {
		h := &s.hop
		for pkt := range chunks {
			h.gotChunk = true
			if p := &pkt.PromptFeedback; p.BlockReason != "" || p.BlockReasonMessage != "" || len(p.SafetyRatings) != 0 {
				h.promptFeedback = true
			}
			if len(pkt.Candidates) != 0 {
				cand := &pkt.Candidates[0]
				if len(cand.Content.Parts) != 0 {
					h.content = true
				}
				f := cand.FinishReason
				if f != "" && f != FinishUnspecified {
					h.finishReason = f
				}
				if len(cand.ContinuationToken) != 0 {
					h.token = cand.ContinuationToken
				}
			}
			if !yield(pkt) {
				return
			}
		}
	}
}

// endHop ends the current hop, which failed with hopErr if not nil. It reports
// whether to send another hop; if not, it returns the error to surface.
func (s *streamContinuation) endHop(ctx context.Context, hopErr error) (bool, error) {
	h := &s.hop
	if hopErr != nil && ctx.Err() != nil {
		return false, hopErr
	}
	if hopErr != nil && !h.gotChunk && isAPIError(hopErr) {
		// The server rejected the request; HTTP retries own it.
		return false, hopErr
	}
	if hopErr != nil {
		s.lastErr = hopErr
	} else if h.content || h.newToken() {
		s.lastErr = nil
	}
	s.nextResumeToken()
	if s.enabled && len(s.resumeToken) != 0 && s.requests < maxContinuationRequests {
		return true, nil
	}
	if hopErr != nil {
		return false, hopErr
	}
	if h.finishReason == "" && !h.promptFeedback {
		// Gave up on a stream that never finished.
		if s.lastErr == nil && (len(h.token) != 0 || len(h.startToken) != 0) {
			// It closed between events after a checkpoint: the reply is
			// truncated and resumable.
			return false, io.ErrUnexpectedEOF
		}
		return false, s.lastErr
	}
	return false, nil
}

// nextResumeToken sets the token to resume from after the current hop, nil
// to stop.
func (s *streamContinuation) nextResumeToken() {
	h := &s.hop
	switch {
	case h.promptFeedback:
		s.resumeToken = nil
	case h.finishReason != "":
		s.resumeToken = nil
		if h.finishReason == FinishContinuation && h.newToken() {
			s.resumeToken = h.token
		}
	case h.newToken():
		s.resumeToken = h.token
	case h.content:
		s.resumeToken = nil
	default:
		s.resumeToken = h.startToken
	}
}

// interrupted wraps err with the token to resume from, if the run has one.
func (s *streamContinuation) interrupted(err error) error {
	h := &s.hop
	if !h.finishReason.resumable() {
		return err
	}
	tok := h.token
	if len(tok) == 0 {
		tok = h.startToken
	}
	if len(tok) == 0 {
		return err
	}
	return &ContinuationInterruptedError{ContinuationToken: tok, Err: err}
}

// streamHop is the state of the current hop of a [streamContinuation].
type streamHop struct {
	// startToken is the token the hop was sent with; nil for the first hop.
	startToken []byte
	// token is the latest checkpoint token the hop received.
	token          []byte
	finishReason   FinishReason
	gotChunk       bool
	content        bool
	promptFeedback bool
}

// newToken reports whether the hop received a checkpoint token other than the
// one it was sent with.
func (h *streamHop) newToken() bool {
	return len(h.token) != 0 && !bytes.Equal(h.token, h.startToken)
}

// isAPIError reports whether err is an error response from the API rather
// than a transport or decoding failure.
func isAPIError(err error) bool {
	if e, ok := errors.AsType[base.ErrAPI](err); ok && e.IsAPIError() {
		return true
	}
	_, ok := errors.AsType[*httpjson.Error](err)
	return ok
}
