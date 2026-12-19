// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenAI realtime session setup shared by the Chat and Responses clients.

package openaibase

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/url"
	"reflect"
	"slices"
	"strings"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
)

// TODO: Expose G.711 codecs ([AudioPCMU]/[AudioPCMA]), currently rejected in
// [ConnectRealtimeSession] and acceptSetup.

// RealtimeOption configures OpenAI Realtime beyond the portable session contract.
type RealtimeOption struct {
	// Endpoint replaces the WebSocket URL with a trusted proxy. The client's
	// authentication transport is used for this endpoint too. No query is allowed;
	// [ConnectRealtimeSession] adds the client's explicit model.
	// [ConnectLiveSession] uses it verbatim and sends the model in session.start.
	Endpoint string
	// InputTranscriptionModel is required when InputTranscription is requested.
	// It is explicit because transcription model availability changes separately
	// from realtime models. [genai.RealtimeOptionAudio.InputLanguage] is reduced to its
	// ISO-639-1 primary language, such as fr for fr-CA.
	InputTranscriptionModel string
	// InputTranscriptionPrompt guides input audio transcription.
	InputTranscriptionPrompt string
	// InputTranscriptionLanguages lists candidate BCP 47 / ISO-639-1 languages
	// for input transcription.
	InputTranscriptionLanguages []string
	// InputTranscriptionKeywords lists words or phrases to bias input
	// transcription.
	InputTranscriptionKeywords []string
	// InputTranscriptionDelay selects the input transcription emission latency.
	InputTranscriptionDelay TranscriptDelay
	// IncludeLogprobs requests input transcription token log probabilities.
	IncludeLogprobs bool
	// NoiseReduction configures input audio noise filtering ([NoiseNearField] or
	// [NoiseFarField] with optional Strength in [0, 1]).
	NoiseReduction *NoiseReduction
	// TurnDetection configures server-side turn detection ([TurnServerVAD] with
	// optional thresholds or [TurnSemanticVAD] with optional [Eagerness]). Cannot
	// be combined with [genai.RealtimeTurnManual].
	TurnDetection *TurnDetection
	// AudioOutputSpeed adjusts spoken output speed as a multiplier in [0.25, 1.5].
	// Zero leaves the provider default (1.0).
	AudioOutputSpeed float64
	// VoiceID selects a custom voice identifier ({"id":"voice_..."}). Cannot be
	// combined with [genai.RealtimeOptionAudio.Voice].
	VoiceID string
	// MaxOutputTokens bounds each model response; zero leaves the provider default.
	MaxOutputTokens int64
	// Truncation selects how the server drops the oldest conversation items once
	// the input exceeds the model's context window; dropped items are not
	// summarized. Nil leaves the server default, auto. [TruncationDisabled] fails
	// the response instead. [TruncationRetentionRatio] retains Ratio of the
	// post-instruction tokens, trimming more at once so the cached prompt prefix
	// survives longer; OpenAI suggests 0.8 for long sessions.
	//
	// See https://developers.openai.com/blog/realtime-api
	Truncation *Truncation
	// Tracing enables OpenAI Traces Dashboard recording ("auto" or granular
	// workflow metadata). Nil disables tracing.
	Tracing *Tracing
	// ParallelToolCalls overrides whether the model may invoke multiple tools in
	// one response. Nil keeps the default (true). With [ConnectLiveSession], it
	// applies to the Responses backend and requires tools.
	ParallelToolCalls *bool
	// LiveDelegationModel selects the Responses model that runs tools for a
	// GPT-Live session; empty uses gpt-6-luna. Only [ConnectLiveSession] accepts
	// it, and only with [genai.RealtimeOptionTools].
	LiveDelegationModel string
	// ImageDetail sets the resolution hint ([DetailAuto], [DetailLow], or
	// [DetailHigh]) on user image documents sent through [Session.Send].
	ImageDetail ImageDetail
	// MCPTools declares remote or hosted MCP servers available to the model
	// alongside portable function tools from [genai.RealtimeOptionTools]. Each
	// entry must set Type to [ToolMCP], a non-empty ServerLabel, and either
	// ServerURL or ConnectorID.
	MCPTools []Tool
	// PingInterval and PingTimeout default to 30 and 10 seconds respectively.
	PingInterval time.Duration
	PingTimeout  time.Duration
}

// Validate checks provider-specific controls before opening a socket.
func (o *RealtimeOption) Validate() error {
	if o.Endpoint != "" {
		u, err := url.Parse(o.Endpoint)
		if err != nil || (u.Scheme != "ws" && u.Scheme != "wss") || u.Host == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
			return errors.New("OpenAI realtime endpoint must be an absolute ws/wss URL without credentials, query or fragment")
		}
	}
	if o.MaxOutputTokens < 0 {
		return errors.New("OpenAI realtime MaxOutputTokens must not be negative")
	}
	if o.PingInterval < 0 || o.PingTimeout < 0 {
		return errors.New("OpenAI realtime keepalive durations must not be negative")
	}
	if o.AudioOutputSpeed != 0 {
		if math.IsNaN(o.AudioOutputSpeed) || math.IsInf(o.AudioOutputSpeed, 0) || o.AudioOutputSpeed < 0.25 || o.AudioOutputSpeed > 1.5 {
			return errors.New("OpenAI realtime AudioOutputSpeed must be in [0.25, 1.5]")
		}
	}
	if nr := o.NoiseReduction; nr != nil {
		if nr.Type != NoiseNearField && nr.Type != NoiseFarField {
			return fmt.Errorf("unknown OpenAI realtime noise reduction type %q", nr.Type)
		}
		if nr.Strength != nil && (math.IsNaN(*nr.Strength) || math.IsInf(*nr.Strength, 0) || *nr.Strength < 0 || *nr.Strength > 1) {
			return errors.New("OpenAI realtime noise reduction strength must be in [0, 1]")
		}
	}
	if td := o.TurnDetection; td != nil {
		switch td.Type {
		case TurnServerVAD:
			if td.Eagerness != "" {
				return errors.New("OpenAI realtime turn detection eagerness requires semantic_vad")
			}
			if td.Threshold != nil && (math.IsNaN(*td.Threshold) || math.IsInf(*td.Threshold, 0) || *td.Threshold < 0 || *td.Threshold > 1) {
				return errors.New("OpenAI realtime turn detection threshold must be in [0, 1]")
			}
			if td.PrefixPaddingMS != nil && *td.PrefixPaddingMS < 0 {
				return errors.New("OpenAI realtime turn detection prefix padding must not be negative")
			}
			if td.SilenceDurationMS != nil && *td.SilenceDurationMS < 0 {
				return errors.New("OpenAI realtime turn detection silence duration must not be negative")
			}
			if td.IdleTimeoutMS != nil && *td.IdleTimeoutMS <= 0 {
				return errors.New("OpenAI realtime turn detection idle timeout must be positive")
			}
		case TurnSemanticVAD:
			if td.Threshold != nil || td.PrefixPaddingMS != nil || td.SilenceDurationMS != nil || td.IdleTimeoutMS != nil {
				return errors.New("OpenAI realtime turn detection thresholds and timeouts require server_vad")
			}
			switch td.Eagerness {
			case "", EagernessAuto, EagernessLow, EagernessMedium, EagernessHigh:
			default:
				return fmt.Errorf("unknown OpenAI realtime turn detection eagerness %q", td.Eagerness)
			}
		default:
			return fmt.Errorf("unknown OpenAI realtime turn detection type %q", td.Type)
		}
	}
	if o.InputTranscriptionDelay != "" {
		switch o.InputTranscriptionDelay {
		case TranscriptDelayMinimal, TranscriptDelayLow, TranscriptDelayMedium, TranscriptDelayHigh, TranscriptDelayXHigh:
		default:
			return fmt.Errorf("unknown OpenAI realtime input transcription delay %q", o.InputTranscriptionDelay)
		}
	}
	for _, lang := range o.InputTranscriptionLanguages {
		if lang == "" {
			return errors.New("OpenAI realtime input transcription language must not be empty")
		}
		if _, err := realtime.PrimaryLanguage("OpenAI", "RealtimeOption.InputTranscriptionLanguages", lang); err != nil {
			return err
		}
	}
	if slices.Contains(o.InputTranscriptionKeywords, "") {
		return errors.New("OpenAI realtime input transcription keyword must not be empty")
	}
	if tr := o.Tracing; tr != nil {
		hasGranular := tr.WorkflowName != "" || tr.GroupID != "" || len(tr.Metadata) != 0
		if tr.Auto && hasGranular {
			return errors.New("OpenAI realtime tracing cannot set both Auto and granular fields")
		}
		if !tr.Auto && !hasGranular {
			return errors.New("OpenAI realtime tracing requires Auto or at least one granular field")
		}
		if len(tr.Metadata) != 0 && !tr.Metadata.IsValid() {
			return errors.New("OpenAI realtime tracing metadata must be valid JSON")
		}
	}
	if o.ImageDetail != "" && o.ImageDetail != DetailAuto && o.ImageDetail != DetailLow && o.ImageDetail != DetailHigh {
		return fmt.Errorf("unknown OpenAI realtime image detail %q", o.ImageDetail)
	}
	if len(o.MCPTools) > maxTools {
		return errors.New("OpenAI realtime MCP tool declarations exceed limit")
	}
	for i := range o.MCPTools {
		if err := validateMCPTool(&o.MCPTools[i]); err != nil {
			return fmt.Errorf("OpenAI realtime MCP tool #%d: %w", i, err)
		}
	}
	if t := o.Truncation; t != nil {
		switch t.Strategy {
		case TruncationAuto, TruncationDisabled:
			if t.Ratio != 0 || t.PostInstructionsTokens != 0 {
				return errors.New("OpenAI realtime truncation ratio and token limit require the retention_ratio strategy")
			}
		case TruncationRetentionRatio:
			if t.Ratio <= 0 || t.Ratio > 1 {
				return errors.New("OpenAI realtime truncation retention ratio must be in (0, 1]")
			}
			if t.PostInstructionsTokens < 0 {
				return errors.New("OpenAI realtime truncation token limit must not be negative")
			}
		default:
			return fmt.Errorf("unknown OpenAI realtime truncation strategy %q", t.Strategy)
		}
	}
	return nil
}

// liveUnsupported names the fields Live cannot honor.
func (o *RealtimeOption) liveUnsupported() []string {
	var out []string
	if o.InputTranscriptionModel != "" {
		out = append(out, "RealtimeOption.InputTranscriptionModel")
	}
	if o.InputTranscriptionPrompt != "" {
		out = append(out, "RealtimeOption.InputTranscriptionPrompt")
	}
	if len(o.InputTranscriptionLanguages) != 0 {
		out = append(out, "RealtimeOption.InputTranscriptionLanguages")
	}
	if len(o.InputTranscriptionKeywords) != 0 {
		out = append(out, "RealtimeOption.InputTranscriptionKeywords")
	}
	if o.InputTranscriptionDelay != "" {
		out = append(out, "RealtimeOption.InputTranscriptionDelay")
	}
	if o.IncludeLogprobs {
		out = append(out, "RealtimeOption.IncludeLogprobs")
	}
	if o.NoiseReduction != nil {
		out = append(out, "RealtimeOption.NoiseReduction")
	}
	if o.TurnDetection != nil {
		out = append(out, "RealtimeOption.TurnDetection")
	}
	if o.AudioOutputSpeed != 0 {
		out = append(out, "RealtimeOption.AudioOutputSpeed")
	}
	if o.MaxOutputTokens != 0 {
		out = append(out, "RealtimeOption.MaxOutputTokens")
	}
	if o.Truncation != nil {
		out = append(out, "RealtimeOption.Truncation")
	}
	if o.Tracing != nil {
		out = append(out, "RealtimeOption.Tracing")
	}
	if o.ImageDetail != "" {
		out = append(out, "RealtimeOption.ImageDetail")
	}
	// TODO: Accept hosted tools (MCP, web search, file search, code interpreter
	// and the other ResponsesDelegationConfigToolUnionParam variants of the
	// openai-go v4.14.0 live package) as tools of the Responses backend, in
	// LiveDelegation.Tools. Start with MCPTools, which share the Tool wire type;
	// recording a gpt-live-1.2 session that calls one decides it.
	if len(o.MCPTools) != 0 {
		out = append(out, "RealtimeOption.MCPTools")
	}
	return out
}

var _ genai.RealtimeOption = (*RealtimeOption)(nil)

// ConnectRealtimeSession opens an OpenAI GA realtime conversation with an
// explicit model and HTTP authentication transport. It waits for
// session.updated to acknowledge the setup. Native input and output are mono
// PCM16LE at 24 kHz. No model-list request occurs. parallel_tool_calls is
// enabled at setup. Audio output includes its transcript; text-only output is a
// separate modality and cannot request an audio voice or output transcription.
// Input transcription needs an explicit model in [RealtimeOption] and is
// asynchronous guidance, not an exact record. The caller owns tools and
// playback. The API has no output language setting, so
// [genai.RealtimeOptionAudio.OutputLanguage] is [base.ErrNotSupported]; state the
// reply language in the instructions.
//
// With [genai.RealtimeOptionTranscription], model is a transcription model and
// the session transcribes one utterance instead; see
// connectTranscriptionSession for its options.
//
// A GPT-Live conversation model (gpt-live-*, except transcription models such
// as gpt-live-transcribe) rejects /v1/realtime, so it opens through
// [ConnectLiveSession] instead, with that function's options and limits.
//
// A conversation session is a [*Session], or a [*LiveSession] for GPT-Live.
// Type assert the interface result to call SendRaw.
//
// Protocol: GA /v1/realtime.
func ConnectRealtimeSession(ctx context.Context, hc *http.Client, model string, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	if strings.HasPrefix(model, "gpt-live-") && !strings.Contains(model, "transcribe") {
		return ConnectLiveSession(ctx, hc, model, opts...)
	}
	if slices.ContainsFunc(opts, func(o genai.RealtimeOption) bool { _, ok := o.(genai.RealtimeOptionTranscription); return ok }) {
		return connectTranscriptionSession(ctx, hc, model, opts...)
	}
	parallelToolCalls := true
	setup := &SessionConfig{
		Type:              SessionRealtime,
		OutputModalities:  Modalities{genai.ModalityAudio},
		Audio:             AudioConfig{Input: AudioInput{Format: AudioFormat{Type: AudioPCM, Rate: 24000}}, Output: AudioOutput{Format: AudioFormat{Type: AudioPCM, Rate: 24000}}},
		Tools:             ToolList{},
		ParallelToolCalls: &parallelToolCalls,
	}
	var turnDetection genai.RealtimeTurnDetection
	var outputTranscription bool
	var inputLanguage string
	var providerOpts []genai.RealtimeOption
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
		switch o := opt.(type) {
		case genai.EffortLevel:
			if o != "" {
				e, err := ThinkingEffort(o, model)
				if err != nil {
					return nil, err
				}
				if o == genai.EffortOff || o == genai.EffortMinimal {
					e = ReasoningEffortMinimal
				}
				if e == ReasoningEffortMax {
					e = ReasoningEffortXHigh
				}
				setup.Reasoning = &ReasoningConfig{Effort: e}
			}
		case genai.ReasoningOutput:
			// The session decodes no reasoning event, and IncludeReasoning
			// only requests reasoning where available.
		case genai.RealtimeOptionInstructions:
			setup.Instructions = string(o)
		case *genai.RealtimeOptionTools:
			if err := setup.Tools.Init(o.Tools); err != nil {
				return nil, err
			}
		case *genai.RealtimeOptionAudio:
			if r := o.InputFormat.SampleRate; r != 0 && r != setup.Audio.Input.Format.Rate {
				return nil, fmt.Errorf("OpenAI realtime input is PCM16 at %d Hz: %w", setup.Audio.Input.Format.Rate, &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.InputFormat"}})
			}
			// audio/pcm supports only 24000 Hz; the other output formats are G.711:
			// https://platform.openai.com/docs/api-reference/realtime-client-events/session/update
			if r := o.OutputFormat.SampleRate; r != 0 && r != setup.Audio.Output.Format.Rate {
				return nil, fmt.Errorf("OpenAI realtime output is PCM16 at %d Hz: %w", setup.Audio.Output.Format.Rate, &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.OutputFormat"}})
			}
			if o.OutputLanguage != "" {
				// The GA session's audio.output has format, voice and speed
				// only (openai-go v4.3.0 AudioOutput, and the current realtime
				// API reference); instructions select the reply language.
				return nil, fmt.Errorf("OpenAI realtime has no output language setting: %w", &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.OutputLanguage"}})
			}
			setup.Audio.Output.Voice.Name = o.Voice
			inputLanguage = o.InputLanguage
			outputTranscription = o.OutputTranscription
			if o.InputTranscription {
				setup.Audio.Input.Transcription = &Transcription{}
			}
		case genai.Modalities:
			for i, m := range o {
				if m != genai.ModalityAudio && m != genai.ModalityText {
					return nil, fmt.Errorf("realtime option %T: unsupported realtime output modality %q", opt, m)
				}
				if slices.Contains(o[:i], m) {
					return nil, fmt.Errorf("realtime option %T: duplicate output modality %q", opt, m)
				}
			}
			setup.OutputModalities = Modalities(o)
		case genai.RealtimeTurnDetection:
			turnDetection = o
		default:
			providerOpts = append(providerOpts, opt)
		}
	}
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return nil, fmt.Errorf("realtime option %T: %w", opt, err)
		}
	}
	opts = providerOpts
	if model == "" {
		return nil, errors.New("OpenAI realtime requires an explicit model")
	}
	o := RealtimeOption{}
	for _, opt := range opts {
		v, ok := opt.(*RealtimeOption)
		if !ok {
			return nil, fmt.Errorf("OpenAI realtime: %w", &base.ErrNotSupported{Options: []string{internal.TypeName(opt)}})
		}
		o = *v
	}
	if o.LiveDelegationModel != "" {
		return nil, fmt.Errorf("OpenAI realtime: %w", &base.ErrNotSupported{Options: []string{"RealtimeOption.LiveDelegationModel"}})
	}
	if o.Endpoint == "" {
		o.Endpoint = "wss://api.openai.com/v1/realtime"
	}
	if o.PingInterval == 0 {
		o.PingInterval = 30 * time.Second
	}
	if o.PingTimeout == 0 {
		o.PingTimeout = 10 * time.Second
	}
	u, err := url.Parse(o.Endpoint)
	if err != nil {
		return nil, errors.New("invalid OpenAI realtime endpoint")
	}
	q := u.Query()
	q.Set("model", model)
	u.RawQuery = q.Encode()
	if len(setup.OutputModalities) == 0 {
		setup.OutputModalities = Modalities{genai.ModalityAudio}
	}
	if len(setup.OutputModalities) > 1 {
		return nil, fmt.Errorf("OpenAI realtime accepts audio or text output, not both: %w", &base.ErrNotSupported{Options: []string{"Modalities"}})
	}
	textOutput := setup.OutputModalities[0] == genai.ModalityText
	if o.VoiceID != "" && setup.Audio.Output.Voice.Name != "" {
		return nil, errors.New("OpenAI realtime cannot set both Voice and VoiceID")
	}
	if o.VoiceID != "" {
		setup.Audio.Output.Voice = Voice{ID: o.VoiceID}
	}
	if textOutput {
		var audioOpts []string
		if outputTranscription {
			audioOpts = append(audioOpts, "RealtimeOptionAudio.OutputTranscription")
		}
		if setup.Audio.Output.Voice.Name != "" {
			audioOpts = append(audioOpts, "RealtimeOptionAudio.Voice")
		}
		if o.VoiceID != "" {
			audioOpts = append(audioOpts, "RealtimeOption.VoiceID")
		}
		if o.AudioOutputSpeed != 0 {
			audioOpts = append(audioOpts, "RealtimeOption.AudioOutputSpeed")
		}
		if len(audioOpts) != 0 {
			return nil, fmt.Errorf("OpenAI text output cannot request audio voice, speed or transcription: %w", &base.ErrNotSupported{Options: audioOpts})
		}
	}
	if o.AudioOutputSpeed != 0 {
		setup.Audio.Output.Speed = new(o.AudioOutputSpeed)
	}
	hasTranscriptionOpts := inputLanguage != "" || o.InputTranscriptionModel != "" || o.InputTranscriptionPrompt != "" || len(o.InputTranscriptionLanguages) != 0 || len(o.InputTranscriptionKeywords) != 0 || o.InputTranscriptionDelay != "" || o.IncludeLogprobs
	if setup.Audio.Input.Transcription == nil && hasTranscriptionOpts {
		return nil, errors.New("input transcription options require InputTranscription")
	}
	if o.MaxOutputTokens != 0 {
		setup.MaxOutputTokens = MaxOutputTokens{Value: o.MaxOutputTokens}
	}
	if o.Truncation != nil {
		t := *o.Truncation
		setup.Truncation = &t
	}
	if o.Tracing != nil {
		tr := *o.Tracing
		setup.Tracing = &tr
	}
	if o.ParallelToolCalls != nil {
		setup.ParallelToolCalls = new(*o.ParallelToolCalls)
	}
	if len(o.MCPTools) != 0 {
		if len(setup.Tools)+len(o.MCPTools) > maxTools {
			return nil, errors.New("realtime tool declarations exceed limit")
		}
		setup.Tools = append(setup.Tools, o.MCPTools...)
	}
	if o.NoiseReduction != nil {
		nr := *o.NoiseReduction
		setup.Audio.Input.NoiseReduction = &nr
	}
	if turnDetection == genai.RealtimeTurnManual && o.TurnDetection != nil {
		return nil, errors.New("OpenAI realtime cannot combine RealtimeTurnManual with RealtimeOption.TurnDetection")
	}
	if o.TurnDetection != nil {
		td := *o.TurnDetection
		setup.Audio.Input.TurnDetection = &td
	} else if turnDetection != genai.RealtimeTurnManual {
		setup.Audio.Input.TurnDetection = defaultServerVAD()
	}
	if setup.Audio.Input.Transcription != nil {
		if o.InputTranscriptionModel == "" {
			return nil, errors.New("InputTranscription requires an explicit OpenAI transcription model")
		}
		lang, err := realtime.PrimaryLanguage("OpenAI", "RealtimeOptionAudio.InputLanguage", inputLanguage)
		if err != nil {
			return nil, err
		}
		langs, err := normalizeLanguages(o.InputTranscriptionLanguages)
		if err != nil {
			return nil, err
		}
		setup.Audio.Input.Transcription.Model = o.InputTranscriptionModel
		setup.Audio.Input.Transcription.Language = lang
		setup.Audio.Input.Transcription.Prompt = o.InputTranscriptionPrompt
		setup.Audio.Input.Transcription.Languages = langs
		setup.Audio.Input.Transcription.Keywords = slices.Clone(o.InputTranscriptionKeywords)
		setup.Audio.Input.Transcription.Delay = o.InputTranscriptionDelay
		if o.IncludeLogprobs {
			setup.Include = []IncludeKind{IncludeLogprobs}
		}
	}
	rs, err := ConnectRealtime(ctx, hc, u.String(), o.PingInterval, o.PingTimeout, setup)
	if err != nil {
		return nil, err
	}
	rs.imageDetail = o.ImageDetail
	return rs, nil
}

func defaultServerVAD() *TurnDetection {
	return &TurnDetection{Type: TurnServerVAD, CreateResponse: new(true), InterruptResponse: new(true)}
}

func validateMCPTool(t *Tool) error {
	if t.Type != ToolMCP {
		return fmt.Errorf("type must be %q, got %q", ToolMCP, t.Type)
	}
	if t.ServerLabel == "" {
		return errors.New("ServerLabel is required")
	}
	if t.ServerURL == "" && t.ConnectorID == "" {
		return errors.New("ServerURL or ConnectorID is required")
	}
	if t.ServerURL != "" && t.ConnectorID != "" {
		return errors.New("cannot set both ServerURL and ConnectorID")
	}
	if t.AllowedTools != nil && len(t.AllowedTools.Names) != 0 && t.AllowedTools.Filter != nil {
		return errors.New("AllowedTools cannot set both Names and Filter")
	}
	if t.RequireApproval != nil {
		if t.RequireApproval.Setting != "" && t.RequireApproval.Filter != nil {
			return errors.New("RequireApproval cannot set both Setting and Filter")
		}
		if t.RequireApproval.Setting != "" && t.RequireApproval.Setting != ApprovalAlways && t.RequireApproval.Setting != ApprovalNever {
			return fmt.Errorf("unknown RequireApproval setting %q", t.RequireApproval.Setting)
		}
	}
	return nil
}

func normalizeLanguages(tags []string) ([]string, error) {
	if len(tags) == 0 {
		return nil, nil
	}
	out := make([]string, len(tags))
	for i, tag := range tags {
		lang, err := realtime.PrimaryLanguage("OpenAI", "RealtimeOption.InputTranscriptionLanguages", tag)
		if err != nil {
			return nil, err
		}
		out[i] = lang
	}
	return out, nil
}
