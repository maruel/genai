// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenAI GA realtime transcription sessions as genai.RealtimeSession.

package openaibase

import (
	"cmp"
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"
	"iter"
	"net/http"
	"net/url"
	"reflect"
	"slices"
	"sync"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
)

// transcriptionRate is the only GA PCM input rate.
const transcriptionRate = 24000

// connectTranscriptionSession opens a GA transcription session
// (/v1/realtime?intent=transcription) where model is the transcription model,
// such as gpt-live-transcribe. Manual turns (default) transcribe one utterance
// of PCM16 at 24 kHz: Commit commits the input buffer and later audio is
// rejected. With [genai.RealtimeTurnServer] or [RealtimeOption.TurnDetection],
// server VAD segments continuous audio into multiple utterances.
// [genai.RealtimeOptionAudio].InputLanguage is sent as its ISO-639-1 code.
// [RealtimeOption] accepts Endpoint, NoiseReduction, TurnDetection, input
// transcription extras, IncludeLogprobs, and keepalive durations.
//
// Protocol:
// https://developers.openai.com/api/reference/resources/realtime/client-events#session.update
func connectTranscriptionSession(ctx context.Context, hc *http.Client, model string, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	if model == "" {
		return nil, errors.New("OpenAI realtime transcription requires an explicit model")
	}
	tr := Transcription{Model: model}
	o := RealtimeOption{}
	var turnDetection genai.RealtimeTurnDetection
	var unsupported []string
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
		case genai.RealtimeOptionTranscription:
		case *genai.RealtimeOptionAudio:
			if r := v.InputFormat.SampleRate; r != 0 && r != transcriptionRate {
				unsupported = append(unsupported, "RealtimeOptionAudio.InputFormat")
			}
			if v.Voice != "" {
				unsupported = append(unsupported, "RealtimeOptionAudio.Voice")
			}
			if v.OutputFormat != (genai.AudioFormat{}) {
				unsupported = append(unsupported, "RealtimeOptionAudio.OutputFormat")
			}
			if v.OutputTranscription {
				unsupported = append(unsupported, "RealtimeOptionAudio.OutputTranscription")
			}
			if v.OutputLanguage != "" {
				unsupported = append(unsupported, "RealtimeOptionAudio.OutputLanguage")
			}
			lang, err := realtime.PrimaryLanguage("OpenAI", "RealtimeOptionAudio.InputLanguage", v.InputLanguage)
			if err != nil {
				return nil, err
			}
			tr.Language = lang
		case genai.RealtimeTurnDetection:
			turnDetection = v
		case *RealtimeOption:
			o = *v
			if o.InputTranscriptionModel != "" {
				unsupported = append(unsupported, "RealtimeOption.InputTranscriptionModel")
			}
			if o.MaxOutputTokens != 0 {
				unsupported = append(unsupported, "RealtimeOption.MaxOutputTokens")
			}
			if o.Truncation != nil {
				unsupported = append(unsupported, "RealtimeOption.Truncation")
			}
			if o.AudioOutputSpeed != 0 {
				unsupported = append(unsupported, "RealtimeOption.AudioOutputSpeed")
			}
			if o.VoiceID != "" {
				unsupported = append(unsupported, "RealtimeOption.VoiceID")
			}
			if o.Tracing != nil {
				unsupported = append(unsupported, "RealtimeOption.Tracing")
			}
			if o.ParallelToolCalls != nil {
				unsupported = append(unsupported, "RealtimeOption.ParallelToolCalls")
			}
			if o.ImageDetail != "" {
				unsupported = append(unsupported, "RealtimeOption.ImageDetail")
			}
			if o.LiveDelegationModel != "" {
				unsupported = append(unsupported, "RealtimeOption.LiveDelegationModel")
			}
		default:
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}
	if len(unsupported) != 0 {
		return nil, fmt.Errorf("OpenAI realtime transcription: %w", &base.ErrNotSupported{Options: unsupported})
	}
	if turnDetection == genai.RealtimeTurnManual && o.TurnDetection != nil {
		return nil, errors.New("OpenAI realtime transcription cannot combine RealtimeTurnManual with RealtimeOption.TurnDetection")
	}
	langs, err := normalizeLanguages(o.InputTranscriptionLanguages)
	if err != nil {
		return nil, err
	}
	tr.Prompt = o.InputTranscriptionPrompt
	tr.Languages = langs
	tr.Keywords = slices.Clone(o.InputTranscriptionKeywords)
	tr.Delay = o.InputTranscriptionDelay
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
	u.RawQuery = url.Values{"intent": {"transcription"}}.Encode()
	format := AudioFormat{Type: AudioPCM, Rate: transcriptionRate}
	var wantTurn *TurnDetection
	if o.TurnDetection != nil {
		td := *o.TurnDetection
		wantTurn = &td
	} else if turnDetection == genai.RealtimeTurnServer {
		wantTurn = &TurnDetection{Type: TurnServerVAD}
	}
	var wantNoise *NoiseReduction
	audioIn := SessionUpdateAudioInput{
		Format:        format,
		Transcription: base.Nullable[Transcription]{Set: true, Value: &tr},
		TurnDetection: base.Nullable[TurnDetection]{Set: true, Value: wantTurn},
	}
	if o.NoiseReduction != nil {
		nr := *o.NoiseReduction
		wantNoise = &nr
		audioIn.NoiseReduction = base.Nullable[NoiseReduction]{Set: true, Value: wantNoise}
	}
	sessUpd := &SessionUpdate{
		Type:  SessionTranscription,
		Audio: SessionUpdateAudio{Input: audioIn},
	}
	if o.IncludeLogprobs {
		sessUpd.Include = []IncludeKind{IncludeLogprobs}
	}
	update, err := json.Marshal(SessionUpdateMessage{Type: EventSessionUpdate, Session: sessUpd}, internal.JSONMarshalOptions)
	if err != nil {
		return nil, err
	}
	ws, err := realtime.Dial(ctx, u.String(), hc, maxMessageBytes, o.PingInterval, o.PingTimeout)
	if err != nil {
		return nil, err
	}
	s := &transcriptionSession{ws: ws}
	if err := s.setup(ctx, update, format, wantTurn, wantNoise); err != nil {
		return nil, errors.Join(err, ws.Close())
	}
	return s, nil
}

// transcriptionSession recognizes one utterance.
type transcriptionSession struct {
	ws   *realtime.Conn
	info genai.RealtimeSessionInfo
	// pending is receiver-owned and holds the untaken events of one server
	// message, so a consumer that stops early loses none.
	pending []genai.RealtimeEvent

	mu        sync.Mutex
	committed bool
}

// Info implements genai.RealtimeSession.
func (s *transcriptionSession) Info() genai.RealtimeSessionInfo { return s.info }

// Close implements genai.RealtimeSession.
func (s *transcriptionSession) Close() error { return s.ws.Close() }

// Send implements [genai.RealtimeSession]. Manual sessions accept audio until
// Commit; server-VAD sessions accept continuous audio and reject Commit.
func (s *transcriptionSession) Send(ctx context.Context, in genai.RealtimeInput) error {
	if in == nil {
		return errors.New("realtime input is nil")
	}
	if err := in.Validate(); err != nil {
		return err
	}
	v, err := realtime.TranscriptionInput("OpenAI", in)
	if err != nil {
		return err
	}
	if v.Commit && s.info.TurnDetection != genai.RealtimeTurnManual {
		return fmt.Errorf("OpenAI audio commit requires manual turns: %w", &base.ErrNotSupported{Options: []string{"RealtimeInputContent.Commit"}})
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.committed {
		return errors.New("OpenAI transcription already committed its utterance")
	}
	if len(v.Audio) != 0 {
		if err := s.send(ctx, &ClientMessage{Type: EventAudioAppend, Audio: v.Audio}); err != nil {
			return err
		}
	}
	if v.Commit {
		if err := s.send(ctx, &ClientMessage{Type: EventAudioCommit}); err != nil {
			return err
		}
		s.committed = true
	}
	return nil
}

// Receive implements [genai.RealtimeSession]. Deltas become input transcript
// deltas; the completed transcript is final and ends the turn.
func (s *transcriptionSession) Receive(ctx context.Context) iter.Seq2[genai.RealtimeEvent, error] {
	return func(yield func(genai.RealtimeEvent, error) bool) {
		for {
			if len(s.pending) != 0 {
				e := s.pending[0]
				s.pending[0] = genai.RealtimeEvent{}
				s.pending = s.pending[1:]
				if !yield(e, nil) {
					return
				}
				continue
			}
			m, err := s.receive(ctx)
			if err != nil {
				yield(genai.RealtimeEvent{}, err)
				return
			}
			switch m.Type {
			case EventSpeechStarted:
				if s.info.TurnDetection == genai.RealtimeTurnServer {
					s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventInputSpeechStart, ItemID: m.ItemID})
				}
			case EventSpeechStopped:
				if s.info.TurnDetection == genai.RealtimeTurnServer {
					s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventInputSpeechEnd, ItemID: m.ItemID})
				}
			case EventInputTranscriptDelta:
				if m.Delta != "" {
					ev := genai.RealtimeEvent{Kind: genai.RealtimeEventTranscriptInput, ItemID: m.ItemID, ContentIndex: m.ContentIndex, Content: genai.RealtimeContent{Text: m.Delta}}
					if len(m.Logprobs) != 0 {
						ev.ProviderEvent = &InputTranscriptDelta{Logprobs: m.Logprobs}
					}
					s.pending = append(s.pending, ev)
				}
			case EventInputTranscriptDone:
				var meta *InputTranscriptCompleted
				if m.Usage != nil || len(m.Languages) != 0 || len(m.Logprobs) != 0 {
					meta = &InputTranscriptCompleted{Usage: m.Usage, Languages: m.Languages, Logprobs: m.Logprobs}
				}
				if m.Transcript != "" {
					ev := genai.RealtimeEvent{Kind: genai.RealtimeEventTranscriptInput, ItemID: m.ItemID, ContentIndex: m.ContentIndex, Content: genai.RealtimeContent{Text: m.Transcript, Final: true}}
					if meta != nil {
						ev.ProviderEvent = meta
					}
					if m.Usage != nil {
						ev.Usage = &genai.Usage{}
						m.Usage.To(ev.Usage)
						if err := base.ValidateUsage(ev.Usage); err != nil {
							yield(genai.RealtimeEvent{}, err)
							return
						}
					}
					s.pending = append(s.pending, ev)
				} else if meta != nil {
					s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventProvider, ItemID: m.ItemID, ContentIndex: m.ContentIndex, ProviderEvent: meta})
				}
				s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventTurnDone, ItemID: m.ItemID})
			case EventInputTranscriptSegment:
				s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventProvider, ItemID: m.ItemID, ContentIndex: m.ContentIndex, ProviderEvent: m.toTranscriptSegment()})
			case EventDTMFReceived:
				s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventProvider, ProviderEvent: &DTMFEvent{Event: m.Event, ReceivedAt: m.ReceivedAt}})
			case EventTimeoutTriggered:
				s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventProvider, ItemID: m.ItemID, ProviderEvent: m.toInputAudioTimeout()})
			case EventInputTranscriptFailed, EventError:
				e := &genai.RealtimeError{Message: "OpenAI transcription failed"}
				if m.Error != nil {
					e.Code = m.Error.Code
					e.EventID = m.Error.EventID
					e.Message = cmp.Or(m.Error.Message, e.Message)
				}
				s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventError, ItemID: m.ItemID, Error: e})
				if m.Type == EventInputTranscriptFailed {
					s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventTurnDone, ItemID: m.ItemID})
				}
			default:
				// Acknowledgements and item lifecycle carry no new transcript.
			}
		}
	}
}

// setup requires session.created, sends update, and requires session.updated
// with the requested input format and turn detection. Unknown messages are
// ignored within a bounded budget.
func (s *transcriptionSession) setup(ctx context.Context, update []byte, format AudioFormat, wantTurn *TurnDetection, wantNoise *NoiseReduction) error {
	created := false
	for range 32 {
		m, err := s.receive(ctx)
		if err != nil {
			return err
		}
		switch m.Type {
		case EventSessionCreated:
			if created || m.Session == nil || m.Session.ID == "" || len(m.Session.ID) > 256 || m.Session.Type != SessionTranscription {
				return errors.New("invalid OpenAI transcription session creation")
			}
			created = true
			s.info.ID = m.Session.ID
			if err := s.ws.Write(ctx, update); err != nil {
				return err
			}
		case EventSessionUpdated:
			if !created || m.Session == nil || m.Session.Type != SessionTranscription {
				return errors.New("OpenAI transcription setup acknowledgement missing")
			}
			if m.Session.Audio.Input.Format != format {
				return errors.New("OpenAI transcription kept another input format")
			}
			if wantTurn == nil {
				if m.Session.Audio.Input.TurnDetection != nil {
					return errors.New("OpenAI transcription kept another turn detection")
				}
				s.info.TurnDetection = genai.RealtimeTurnManual
			} else {
				if err := wantTurn.accept(m.Session.Audio.Input.TurnDetection); err != nil {
					return err
				}
				s.info.TurnDetection = genai.RealtimeTurnServer
			}
			if wantNoise != nil {
				if err := wantNoise.accept(m.Session.Audio.Input.NoiseReduction); err != nil {
					return err
				}
			}
			s.info.InputFormat = genai.AudioFormat{SampleRate: format.Rate}
			s.info.InputModalities = []genai.Modality{genai.ModalityAudio}
			s.info.Capabilities = genai.RealtimeCapabilities{AudioCommit: s.info.TurnDetection == genai.RealtimeTurnManual, TurnEvents: true}
			return nil
		case EventError:
			e := &genai.RealtimeError{Message: "OpenAI rejected the transcription setup"}
			if m.Error != nil {
				e.Code = m.Error.Code
				e.Message = cmp.Or(m.Error.Message, e.Message)
			}
			return e
		default:
		}
	}
	return errors.New("OpenAI transcription setup exceeded event limit")
}

func (s *transcriptionSession) send(ctx context.Context, m *ClientMessage) error {
	data, err := json.Marshal(m, internal.JSONMarshalOptions)
	if err != nil {
		return err
	}
	return s.ws.Write(ctx, data)
}

// receive reads one server message; invalid JSON terminates the connection.
func (s *transcriptionSession) receive(ctx context.Context) (ServerMessage, error) {
	var m ServerMessage
	data, err := s.ws.Read(ctx)
	if err != nil {
		return m, err
	}
	if err := internal.UnmarshalJSON(data, &m); err != nil {
		s.ws.Abort(err)
		return ServerMessage{}, err
	}
	return m, nil
}

var _ genai.RealtimeSession = (*transcriptionSession)(nil)
