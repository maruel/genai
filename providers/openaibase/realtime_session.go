// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenAI realtime session setup shared by the Chat and Responses clients.

package openaibase

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"reflect"
	"slices"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/realtime"
)

// RealtimeOption configures OpenAI Realtime beyond the portable session contract.
//
// TODO: Expose remaining already-modeled Realtime DTO controls and codecs (openai-go v4.3.0 realtime/):
//   - AudioInput.NoiseReduction (near_field/far_field + Strength), TurnSemanticVAD (Eagerness) and
//     ServerVAD tuning thresholds (Threshold, PrefixPaddingMS, SilenceDurationMS, IdleTimeoutMS;
//     note TurnDetection.CreateResponse/InterruptResponse are plain bools and acceptSetup in
//     realtime.go currently requires TurnServerVAD with both true).
//   - AudioOutput.Speed (0.25-1.5), custom Voice.ID ({"id":"voice_..."}), Tracing, ParallelToolCalls,
//     and image Content.Detail (low/high).
//   - Input transcription extras (Prompt, Languages, Keywords, Delay, IncludeLogprobs) and G.711
//     codecs (AudioPCMU/AudioPCMA, currently rejected in ConnectRealtimeSession and acceptSetup).
type RealtimeOption struct {
	// Endpoint replaces the WebSocket URL with a trusted proxy. The client's
	// authentication transport is used for this endpoint too. No query is allowed;
	// [ConnectRealtime] adds the client's explicit model.
	Endpoint string
	// InputTranscriptionModel is required when InputTranscription is requested.
	// It is explicit because transcription model availability changes separately
	// from realtime models. [genai.RealtimeOptionAudio].InputLanguage is reduced to its
	// ISO-639-1 primary language, such as fr for fr-CA.
	InputTranscriptionModel string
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

var _ genai.RealtimeOption = (*RealtimeOption)(nil)

// ConnectRealtimeSession opens an OpenAI GA realtime conversation with an
// explicit model and HTTP authentication transport. It waits for
// session.updated to acknowledge the setup. Native input and output are mono
// PCM16LE at 24 kHz. No model-list request occurs. Audio output includes its
// transcript; text-only output is a separate modality and cannot request an
// audio voice or output transcription. Input transcription needs an explicit
// model in RealtimeOption and is asynchronous guidance, not an exact record.
// The caller owns tools and playback.
//
// Server VAD is the default and automatically generates and interrupts
// responses. Manual turns send audio chunks, then set Commit to commit without
// replying or Generate to commit pending audio and request the reply. Text with
// Generate=false appends context; Generate=true also requests a response. Empty
// Text with Generate=true requests a response from the current context.
//
// A successful response emits one complete parallel tool batch. Submit every
// call's ID and name in RealtimeInputContent.ToolResults. Tool results always
// request the continuation. Cancelled,
// failed and incomplete responses never authorize tools. Function-call argument
// deltas and completions are informational provider events; execute only the
// complete batch. Sessions retain at most 1024 pending calls and 4096 historical
// call IDs.
//
// Cancel stops the current response and suppresses its late audio and
// transcripts. An explicit ResponseID must match the current observed response.
// Use Truncate with the assistant item ID, content index zero and played duration
// to reconcile unheard audio; playback remains application-owned. Recoverable
// provider errors are events; malformed recognized events terminate the session.
// Frames, input transactions and pending events are bounded.
//
// With [genai.RealtimeOptionTranscription], model is a transcription model and
// the session transcribes one utterance instead; see
// connectTranscriptionSession for its options.
//
// Protocol: GA /v1/realtime. See [Session] for the wire session.
func ConnectRealtimeSession(ctx context.Context, hc *http.Client, model string, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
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
			return nil, &base.ErrNotSupported{Options: []string{"IncludeReasoning"}}
		case genai.RealtimeOptionInstructions:
			setup.Instructions = string(o)
		case *genai.RealtimeOptionTools:
			if err := setup.Tools.Init(o.Tools); err != nil {
				return nil, err
			}
		case *genai.RealtimeOptionAudio:
			if r := o.InputFormat.SampleRate; r != 0 && r != setup.Audio.Input.Format.Rate {
				return nil, fmt.Errorf("OpenAI realtime input is PCM16 at %d Hz: %w", setup.Audio.Input.Format.Rate, &base.ErrNotSupported{Options: []string{"input sample rate"}})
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
			return nil, fmt.Errorf("unsupported OpenAI realtime option %T: %w", opt, &base.ErrNotSupported{Options: []string{fmt.Sprintf("%T", opt)}})
		}
		o = *v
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
		return nil, fmt.Errorf("OpenAI realtime accepts audio or text output, not both: %w", &base.ErrNotSupported{Options: []string{"mixed output modalities"}})
	}
	textOutput := setup.OutputModalities[0] == genai.ModalityText
	if textOutput && (outputTranscription || setup.Audio.Output.Voice.Name != "") {
		return nil, fmt.Errorf("OpenAI text output cannot request audio voice or transcription: %w", &base.ErrNotSupported{Options: []string{"voice or output transcription with text output"}})
	}
	if setup.Audio.Input.Transcription == nil && (inputLanguage != "" || o.InputTranscriptionModel != "") {
		return nil, errors.New("input transcription options require InputTranscription")
	}
	if o.MaxOutputTokens != 0 {
		setup.MaxOutputTokens = MaxOutputTokens{Value: o.MaxOutputTokens}
	}
	if o.Truncation != nil {
		t := *o.Truncation
		setup.Truncation = &t
	}
	if turnDetection != genai.RealtimeTurnManual {
		setup.Audio.Input.TurnDetection = &TurnDetection{Type: TurnServerVAD, CreateResponse: true, InterruptResponse: true}
	}
	if setup.Audio.Input.Transcription != nil {
		if o.InputTranscriptionModel == "" {
			return nil, errors.New("InputTranscription requires an explicit OpenAI transcription model")
		}
		lang, err := realtime.PrimaryLanguage("OpenAI", inputLanguage)
		if err != nil {
			return nil, err
		}
		setup.Audio.Input.Transcription.Model = o.InputTranscriptionModel
		setup.Audio.Input.Transcription.Language = lang
	}
	rs, err := ConnectRealtime(ctx, hc, u.String(), o.PingInterval, o.PingTimeout, setup)
	if err != nil {
		return nil, err
	}
	return rs, nil
}
