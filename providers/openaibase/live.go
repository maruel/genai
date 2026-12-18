// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenAI GPT-Live full-duplex sessions over /v1/live/sessions.

package openaibase

import (
	"cmp"
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"net/http"
	"reflect"
	"slices"
	"sync/atomic"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
)

// PCM16 rates a Live WebSocket accepts.
const (
	liveRate    = 24000
	liveLowRate = 16000
)

// ConnectLiveSession opens an OpenAI GPT-Live session, such as gpt-live-1.2,
// with an explicit model and HTTP authentication transport. GPT-Live models
// reject /v1/realtime; they use this full-duplex protocol instead. It sends
// session.start and waits for session.started. No model-list request occurs.
//
// The session reports [genai.RealtimeTurnDuplex]: stream audio at playback
// speed without Commit, silence included, and the model decides when to speak.
// The session timeline advances only as input audio arrives: text sent while
// no audio streams stays pending and can fail with a
// context_injection_incomplete error event. Output audio streams continuously,
// silence included. Input and output share
// one mono PCM16 rate: 24 kHz by default, or 16 kHz when
// [genai.RealtimeOptionAudio] requests it for InputFormat, OutputFormat or both.
// The model always streams input and output transcript deltas, so the
// InputTranscription and OutputTranscription flags are accepted and change
// nothing. Output is audio only.
//
// Rejected with [base.ErrNotSupported] before dialing: [genai.RealtimeOptionTools]
// (delegation is not implemented), [genai.RealtimeTurnManual],
// [genai.RealtimeTurnServer], [genai.RealtimeOptionTranscription], text output
// [genai.Modalities], InputLanguage, OutputLanguage, a non-empty
// [genai.EffortLevel], and
// [RealtimeOption] fields other than Endpoint, VoiceID and the keepalive
// durations. State the reply language in the instructions.
//
// A session is a [*LiveSession]. Type assert the interface result to call
// [LiveSession.SendRaw].
//
// Protocol: the live package of github.com/openai/openai-go v4.14.0; see
// dto_live.go.
func ConnectLiveSession(ctx context.Context, hc *http.Client, model string, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	if model == "" {
		return nil, errors.New("OpenAI Live requires an explicit model")
	}
	start := LiveStartMessage{Type: LiveEventSessionStart, Session: LiveSessionConfig{Model: model}}
	o := RealtimeOption{}
	var voice string
	rate := 0
	var unsupported []string
	// TODO: Move the nil, duplicate type and Validate checks of this loop into
	// one helper in internal/realtime and call it from every realtime
	// constructor that copies them: openaibase realtime_session.go and
	// realtime_transcription.go, alibaba, gemini, llamacpp, mistral and moss
	// client.go. Done when no constructor builds its own seen map.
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
			start.Session.Instructions = string(v)
		case *genai.RealtimeOptionAudio:
			voice = v.Voice
			in, out := v.InputFormat.SampleRate, v.OutputFormat.SampleRate
			badIn := in != 0 && in != liveRate && in != liveLowRate
			badOut := out != 0 && out != liveRate && out != liveLowRate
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
		case *RealtimeOption:
			o = *v
			unsupported = append(unsupported, o.liveUnsupported()...)
		default:
			// TODO: Accept [genai.RealtimeOptionTools] through Responses
			// delegation, the session.start delegation field (openai-go v4.14.0
			// live ResponsesDelegationConfig). Smoke must first qualify duplex
			// tool turns (see its openRealtimeToolSession); then recording the
			// tool probes for gpt-live-1.2 decides it.
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}
	if len(unsupported) != 0 {
		return nil, fmt.Errorf("OpenAI Live: %w", &base.ErrNotSupported{Options: unsupported})
	}
	if voice != "" && o.VoiceID != "" {
		return nil, errors.New("OpenAI Live cannot set both Voice and VoiceID")
	}
	start.Session.Audio.Format = AudioFormat{Type: AudioPCM, Rate: cmp.Or(rate, liveRate)}
	if voice != "" || o.VoiceID != "" {
		start.Session.Audio.Output = &LiveAudioOutput{Voice: Voice{Name: voice, ID: o.VoiceID}}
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
	data, err := json.Marshal(&start, internal.JSONMarshalOptions)
	if err != nil {
		return nil, fmt.Errorf("encode OpenAI Live setup: %w", err)
	}
	ws, err := realtime.Dial(ctx, o.Endpoint, hc, maxMessageBytes, o.PingInterval, o.PingTimeout)
	if err != nil {
		return nil, err
	}
	s := &LiveSession{ws: ws, sendMu: make(chan struct{}, 1)}
	if err := s.setup(ctx, data, &start.Session); err != nil {
		return nil, errors.Join(err, ws.Close())
	}
	return s, nil
}

// LiveSession owns an OpenAI GPT-Live session and its WebSocket connection.
// Use [ConnectLiveSession] to open one.
//
// OpenAI-specific behavior:
//   - Audio appends PCM16 at Info().InputFormat. Commit, and Generate with
//     audio, are [base.ErrNotSupported].
//   - Text with Generate sends session.instructions.append, which prompts the
//     model; Text without Generate sends session.thinking.append, silent
//     context that can shape later speech. Both are general session context
//     limited to 500 tokens. Generate without Text is [base.ErrNotSupported].
//   - Documents, tool results, [genai.RealtimeCancel], [genai.RealtimeTruncate]
//     and [genai.RealtimeUpdate] are [base.ErrNotSupported].
//   - Transcripts are deltas only; Live sends no completed transcript.
//   - error events are recoverable [genai.RealtimeEventError] events carrying
//     the server's code and message.
//   - session.usage.updated, session.closed and info are provider events with
//     their wire payloads; other recognized events, such as append
//     acknowledgments, are [LiveEvent]. Unknown events are skipped.
//   - After session.closed, Receive ends with [io.EOF] and Send fails with
//     [io.EOF].
//   - Close closes the socket without sending session.close, so trailing output
//     and the final usage are lost. To finish gracefully, send
//     {"type":"session.close"} with [LiveSession.SendRaw] and receive until
//     [io.EOF] before calling Close.
type LiveSession struct {
	ws     *realtime.Conn
	info   genai.RealtimeSessionInfo // Immutable after setup.
	sendMu chan struct{}
	// closed is set by Receive once session.closed arrives.
	closed atomic.Bool
}

// Info implements [genai.RealtimeSession].
func (s *LiveSession) Info() genai.RealtimeSessionInfo { return s.info }

// Close implements [io.Closer].
func (s *LiveSession) Close() error { return s.ws.Close() }

// SendRaw writes one complete client message verbatim. It bypasses portable
// validation. Use [LiveSession.Send] for portable commands.
func (s *LiveSession) SendRaw(ctx context.Context, message []byte) error {
	return realtime.WriteRaw(ctx, s.ws, s.sendMu, message)
}

// Send implements [genai.RealtimeSession].
func (s *LiveSession) Send(ctx context.Context, in genai.RealtimeInput) error {
	if in == nil {
		return errors.New("realtime input is nil")
	}
	if err := in.Validate(); err != nil {
		return err
	}
	var msg any
	var opt string
	switch v := in.(type) {
	case genai.RealtimeInputContent:
		switch {
		case v.Commit:
			opt = "RealtimeInputContent.Commit"
		case v.Audio != nil:
			if v.Generate {
				opt = "RealtimeInputContent.Generate"
			}
			msg = &LiveAudioAppendMessage{Type: LiveEventInputAudioAppend, Audio: v.Audio}
		case !v.Doc.IsZero():
			opt = "RealtimeInputContent.Doc"
		case v.ToolResults != nil:
			opt = "RealtimeInputContent.ToolResults"
		case v.Text == "":
			opt = "RealtimeInputContent.Generate"
		case v.Generate:
			msg = &LiveTextAppendMessage{Type: LiveEventInstructionsAppend, Content: v.Text}
		default:
			msg = &LiveTextAppendMessage{Type: LiveEventThinkingAppend, Content: v.Text}
		}
	default:
		opt = internal.TypeName(in)
	}
	if opt != "" {
		return fmt.Errorf("OpenAI Live: %w", &base.ErrNotSupported{Options: []string{opt}})
	}
	if s.closed.Load() {
		return io.EOF
	}
	b, err := json.Marshal(msg, internal.JSONMarshalOptions)
	if err != nil {
		return err
	}
	return realtime.WriteRaw(ctx, s.ws, s.sendMu, b)
}

// Receive implements [genai.RealtimeSession].
func (s *LiveSession) Receive(ctx context.Context) iter.Seq2[genai.RealtimeEvent, error] {
	return func(yield func(genai.RealtimeEvent, error) bool) {
		for {
			if s.closed.Load() {
				yield(genai.RealtimeEvent{}, io.EOF)
				return
			}
			if err := ctx.Err(); err != nil {
				s.ws.Abort(err)
				yield(genai.RealtimeEvent{}, err)
				return
			}
			b, err := s.ws.Read(ctx)
			if err != nil {
				yield(genai.RealtimeEvent{}, err)
				return
			}
			e, ok, err := s.translate(b)
			if err != nil {
				s.ws.Abort(err)
				yield(genai.RealtimeEvent{}, err)
				return
			}
			if ok && !yield(e, nil) {
				return
			}
		}
	}
}

// translate maps one server message. ok is false for skipped messages.
func (s *LiveSession) translate(b []byte) (genai.RealtimeEvent, bool, error) {
	var env LiveEvent
	if err := json.Unmarshal(b, &env); err != nil || env.Type == "" {
		return genai.RealtimeEvent{}, false, errors.New("invalid OpenAI Live event payload")
	}
	e := genai.RealtimeEvent{}
	switch env.Type {
	case LiveEventOutputAudioDelta:
		var m LiveOutputAudioDeltaMessage
		if err := internal.UnmarshalJSON(b, &m); err != nil || len(m.Delta) == 0 || len(m.Delta)%2 != 0 {
			return e, false, errors.New("invalid OpenAI Live PCM audio")
		}
		e.Kind = genai.RealtimeEventContentAudio
		e.Content.Audio = m.Delta
	case LiveEventInputTranscriptDelta, LiveEventOutputTranscriptDelta:
		var m LiveTranscriptDeltaMessage
		if err := internal.UnmarshalJSON(b, &m); err != nil {
			return e, false, fmt.Errorf("invalid OpenAI Live %s: %w", env.Type, err)
		}
		if m.Delta == "" {
			return e, false, nil
		}
		e.Kind = genai.RealtimeEventTranscriptInput
		if m.Type == LiveEventOutputTranscriptDelta {
			e.Kind = genai.RealtimeEventTranscriptOutput
		}
		e.Content.Text = m.Delta
	case LiveEventError:
		var m LiveErrorMessage
		if err := internal.UnmarshalJSON(b, &m); err != nil {
			return e, false, fmt.Errorf("invalid OpenAI Live error: %w", err)
		}
		e.Kind = genai.RealtimeEventError
		e.Error = m.Error.realtime(m.ClientEventID)
	case LiveEventSessionUsageUpdated:
		// TODO: Report usage as [genai.RealtimeEventUsage] once genai.Usage can
		// carry billed session duration: Live reports only cumulative seconds,
		// so the scoreboard shows neither usage nor limits for gpt-live models.
		// Re-record gpt-live-1.2 to confirm the Usage column.
		m := &LiveUsageUpdatedMessage{}
		if err := internal.UnmarshalJSON(b, m); err != nil {
			return e, false, fmt.Errorf("invalid OpenAI Live usage: %w", err)
		}
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = m
	case LiveEventSessionClosed:
		m := &LiveSessionClosedMessage{}
		if err := internal.UnmarshalJSON(b, m); err != nil {
			return e, false, fmt.Errorf("invalid OpenAI Live session closure: %w", err)
		}
		s.closed.Store(true)
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = m
	case LiveEventInfo:
		m := &LiveInfoMessage{}
		if err := internal.UnmarshalJSON(b, m); err != nil {
			return e, false, fmt.Errorf("invalid OpenAI Live info: %w", err)
		}
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = m
	case LiveEventCommentaryAppended, LiveEventDecision, LiveEventDecisionItemCreated, LiveEventDecisionItemDeleted,
		LiveEventDelegationCreated, LiveEventInputAudioAppend, LiveEventInputAudioMuted, LiveEventInputAudioUnmuted,
		LiveEventInstructionsAppended, LiveEventOutputAudioFixturePlayed, LiveEventOutputAudioFixturePlaying,
		LiveEventResponse, LiveEventSessionStarted, LiveEventSessionUpdated, LiveEventThinkingAppended,
		LiveEventTransportAnswered, LiveEventTransportDTMFReceived, LiveEventTransportDTMFSend,
		LiveEventTransportDTMFSent, LiveEventTransportFailed, LiveEventTransportRinging:
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &env
	default:
		return e, false, nil
	}
	return e, true, nil
}

// setup sends session.start and requires session.started with the requested
// audio format and voice. Other events are ignored within a bounded budget.
func (s *LiveSession) setup(ctx context.Context, start []byte, want *LiveSessionConfig) error {
	if err := s.ws.Write(ctx, start); err != nil {
		return err
	}
	for range 32 {
		b, err := s.ws.Read(ctx)
		if err != nil {
			return err
		}
		var env LiveEvent
		if err := json.Unmarshal(b, &env); err != nil {
			return errors.New("invalid OpenAI Live setup payload")
		}
		switch env.Type {
		case LiveEventSessionStarted:
			var m LiveSessionStartedMessage
			if err := internal.UnmarshalJSON(b, &m); err != nil {
				return fmt.Errorf("invalid OpenAI Live session.started: %w", err)
			}
			got := &m.Session
			if got.ID == "" || len(got.ID) > 256 {
				return errors.New("invalid OpenAI Live session identity")
			}
			if got.Audio.Format != (AudioFormat{}) && got.Audio.Format != want.Audio.Format {
				return errors.New("OpenAI Live did not accept the audio format")
			}
			if w := want.Audio.Output; w != nil && got.Audio.Output != nil && got.Audio.Output.Voice != w.Voice {
				return errors.New("OpenAI Live did not accept the voice")
			}
			f := genai.AudioFormat{SampleRate: want.Audio.Format.Rate}
			s.info = genai.RealtimeSessionInfo{
				ID:              got.ID,
				InputFormat:     f,
				OutputFormat:    f,
				InputModalities: []genai.Modality{genai.ModalityAudio, genai.ModalityText},
				TurnDetection:   genai.RealtimeTurnDuplex,
			}
			return nil
		case LiveEventError:
			var m LiveErrorMessage
			if err := internal.UnmarshalJSON(b, &m); err != nil {
				return fmt.Errorf("invalid OpenAI Live error: %w", err)
			}
			return fmt.Errorf("OpenAI Live rejected session.start: %w", m.Error.realtime(m.ClientEventID))
		case LiveEventSessionClosed:
			var m LiveSessionClosedMessage
			if err := internal.UnmarshalJSON(b, &m); err != nil {
				return fmt.Errorf("invalid OpenAI Live session closure: %w", err)
			}
			return fmt.Errorf("OpenAI Live closed the session before it started: %s", m.Reason)
		default:
		}
	}
	return errors.New("OpenAI Live setup exceeded event limit")
}

var _ genai.RealtimeSession = (*LiveSession)(nil)
