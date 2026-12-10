// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Qwen-Audio-Realtime conversation sessions over WebSocket.

package alibaba

import (
	"context"
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"iter"
	"net/url"
	"reflect"
	"slices"
	"sync"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
)

const (
	realtimeFlash        = "qwen-audio-3.1-realtime-flash"
	realtimeIntlEndpoint = "wss://ap-southeast-1.maas.qwencloudapi.com/api-ws/v1/realtime"
	realtimeCNEndpoint   = "wss://cn-beijing.maas.qwencloudapi.com/api-ws/v1/realtime"
	realtimeInputRate    = 16000
	realtimeOutputRate   = 24000
	maxRealtimeTools     = 128
)

// RealtimeOption configures an Alibaba realtime session.
type RealtimeOption struct {
	// Endpoint replaces the regional WebSocket URL with a trusted endpoint
	// that receives the client's authorization. ConnectRealtime adds the model
	// query parameter.
	Endpoint string
}

// Validate implements [genai.RealtimeOption].
func (o *RealtimeOption) Validate() error {
	if o.Endpoint == "" {
		return nil
	}
	u, err := url.Parse(o.Endpoint)
	if err != nil || (u.Scheme != "ws" && u.Scheme != "wss") || u.Hostname() == "" ||
		u.User != nil || u.ForceQuery || u.RawQuery != "" || u.Fragment != "" {
		return errors.New("alibaba realtime endpoint must be an absolute ws/wss URL without credentials, query, or fragment")
	}
	return nil
}

type realtimeSession struct {
	ws        *realtime.Conn
	info      genai.RealtimeSessionInfo // Immutable after setup.
	toolNames map[string]struct{}       // Immutable after setup.
	sendMu    chan struct{}

	// Receive owns the unconsumed translations of a single server message.
	events []genai.RealtimeEvent

	mu    sync.Mutex
	calls map[string][]genai.ToolCall // Each pending call indexes its complete batch.
}

func (s *realtimeSession) Info() genai.RealtimeSessionInfo { return s.info }

func (s *realtimeSession) Close() error { return s.ws.Close() }

func (s *realtimeSession) Send(ctx context.Context, in genai.RealtimeInput) error {
	if in == nil || (reflect.ValueOf(in).Kind() == reflect.Pointer && reflect.ValueOf(in).IsNil()) {
		return errors.New("realtime input must not be nil")
	}
	if err := in.Validate(); err != nil {
		return err
	}
	select {
	case s.sendMu <- struct{}{}:
		defer func() { <-s.sendMu }()
	case <-ctx.Done():
		return ctx.Err()
	case <-s.ws.Done():
		return s.ws.Err()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	switch v := in.(type) {
	case genai.RealtimeInputContent:
		return s.sendContent(ctx, &v)
	case *genai.RealtimeInputContent:
		return s.sendContent(ctx, v)
	case genai.RealtimeCancel:
		return s.cancelResponse(ctx, v.ResponseID)
	case *genai.RealtimeCancel:
		return s.cancelResponse(ctx, v.ResponseID)
	default:
		return fmt.Errorf("alibaba realtime: %w", &base.ErrNotSupported{Options: []string{internal.TypeName(in)}})
	}
}

func (s *realtimeSession) Receive(ctx context.Context) iter.Seq2[genai.RealtimeEvent, error] {
	return func(yield func(genai.RealtimeEvent, error) bool) {
		for {
			if err := ctx.Err(); err != nil {
				s.ws.Abort(err)
			}
			if err := s.ws.Err(); err != nil {
				yield(genai.RealtimeEvent{}, err)
				return
			}
			if len(s.events) != 0 {
				e := s.events[0]
				s.events[0] = genai.RealtimeEvent{}
				s.events = s.events[1:]
				if !yield(e, nil) {
					return
				}
				continue
			}
			m, err := s.read(ctx)
			if err == nil {
				err = s.translate(&m)
			}
			if err != nil {
				s.ws.Abort(err)
				yield(genai.RealtimeEvent{}, err)
				return
			}
		}
	}
}

func (s *realtimeSession) setup(ctx context.Context, cfg *realtimeConfig) error {
	for range 32 {
		m, err := s.read(ctx)
		if err != nil {
			return err
		}
		switch m.Type {
		case "session.created":
			if m.Session == nil || m.Session.ID == "" || s.info.ID != "" {
				return errors.New("invalid alibaba realtime session creation")
			}
			s.info.ID = m.Session.ID
			if err := s.write(ctx, &realtimeClientMessage{Type: "session.update", Session: cfg}); err != nil {
				return err
			}
		case "session.updated":
			if m.Session == nil || s.info.ID == "" || m.Session.ID != s.info.ID ||
				m.Session.Model != realtimeFlash || len(m.Session.Modalities) != len(cfg.Modalities) ||
				!slices.Contains(m.Session.Modalities, genai.ModalityText) ||
				slices.Contains(m.Session.Modalities, genai.ModalityAudio) != slices.Contains(cfg.Modalities, genai.ModalityAudio) ||
				(m.Session.TurnDetection == nil) != (cfg.TurnDetection == nil) ||
				(cfg.TurnDetection != nil && m.Session.TurnDetection.Type != cfg.TurnDetection.Type) ||
				(cfg.Voice != "" && m.Session.Voice != cfg.Voice) {
				return errors.New("alibaba realtime server did not accept requested session settings")
			}
			return nil
		case "error":
			return m.Error.portable()
		}
	}
	return errors.New("alibaba realtime setup exceeded event limit")
}

func (s *realtimeSession) cancelResponse(ctx context.Context, id string) error {
	if id != "" {
		return fmt.Errorf("alibaba realtime cancels only the active response: %w", &base.ErrNotSupported{Options: []string{"RealtimeCancel.ResponseID"}})
	}
	return s.write(ctx, &realtimeClientMessage{Type: "response.cancel"})
}

func (s *realtimeSession) sendContent(ctx context.Context, v *genai.RealtimeInputContent) error {
	switch {
	case !v.Doc.IsZero():
		return fmt.Errorf("alibaba realtime: %w", &base.ErrNotSupported{Options: []string{"RealtimeInputContent.Doc"}})
	case len(v.ToolResults) != 0:
		return s.sendToolResults(ctx, v.ToolResults)
	case v.Audio != nil || v.Commit:
		commit := v.Commit || v.Generate
		if commit && !s.info.Capabilities.AudioCommit {
			opt := "RealtimeInputContent.Commit"
			if !v.Commit {
				opt = "RealtimeInputContent.Generate"
			}
			return fmt.Errorf("alibaba realtime audio turns require manual turns: %w", &base.ErrNotSupported{Options: []string{opt}})
		}
		if len(v.Audio) != 0 {
			if err := s.write(ctx, &realtimeClientMessage{Type: "input_audio_buffer.append", Audio: v.Audio}); err != nil {
				return err
			}
		}
		if commit {
			if err := s.write(ctx, &realtimeClientMessage{Type: "input_audio_buffer.commit"}); err != nil {
				return err
			}
		}
	case v.Text != "":
		item := realtimeItem{Type: "message", Role: "user", Content: []realtimePart{{Type: "input_text", Text: v.Text}}}
		if err := s.write(ctx, &realtimeClientMessage{Type: "conversation.item.create", Item: &item}); err != nil {
			return err
		}
	}
	if v.Generate {
		return s.write(ctx, &realtimeClientMessage{Type: "response.create"})
	}
	return nil
}

func (s *realtimeSession) sendToolResults(ctx context.Context, results []genai.ToolCallResult) error {
	if !s.info.Capabilities.ToolResults {
		return fmt.Errorf("alibaba realtime: %w", &base.ErrNotSupported{Options: []string{"RealtimeInputContent.ToolResults"}})
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	batch := s.calls[results[0].ID]
	if len(batch) != len(results) {
		return errors.New("alibaba realtime tool results must complete a pending call batch")
	}
	ordered := make([]*genai.ToolCallResult, len(batch))
	for i := range batch {
		j := slices.IndexFunc(results, func(r genai.ToolCallResult) bool { return r.ID == batch[i].ID && r.Name == batch[i].Name })
		if j < 0 {
			return errors.New("alibaba realtime tool result does not match a pending call")
		}
		ordered[i] = &results[j]
	}
	for _, r := range ordered {
		item := realtimeItem{Type: "function_call_output", CallID: r.ID, Output: r.Result}
		if err := s.write(ctx, &realtimeClientMessage{Type: "conversation.item.create", Item: &item}); err != nil {
			return err
		}
	}
	if err := s.write(ctx, &realtimeClientMessage{Type: "response.create"}); err != nil {
		return err
	}
	for i := range batch {
		delete(s.calls, batch[i].ID)
	}
	return nil
}

func (s *realtimeSession) translate(m *realtimeServerMessage) error {
	e := genai.RealtimeEvent{ResponseID: m.ResponseID, ItemID: m.ItemID, ContentIndex: m.ContentIndex}
	var txt *string
	switch m.Type {
	case "input_audio_buffer.speech_started":
		e.Kind = genai.RealtimeEventInputSpeechStart
	case "input_audio_buffer.speech_stopped":
		e.Kind = genai.RealtimeEventInputSpeechEnd
	case "conversation.item.input_audio_transcription.delta":
		if m.Text == nil || m.Stash == nil {
			return errors.New("alibaba realtime interim transcript omitted text or stash")
		}
		e.Kind = genai.RealtimeEventTranscriptInputInterim
		e.Content.Text = *m.Text + *m.Stash
	case "conversation.item.input_audio_transcription.completed":
		e.Kind = genai.RealtimeEventTranscriptInput
		txt, e.Content.Final = m.Transcript, true
	case "response.audio.delta":
		e.Kind = genai.RealtimeEventContentAudio
		if m.Delta == nil {
			return errors.New("alibaba realtime audio event omitted delta")
		}
		b, err := base64.StdEncoding.DecodeString(*m.Delta)
		if err != nil || len(b) == 0 || len(b)%2 != 0 {
			return errors.New("invalid alibaba realtime PCM delta")
		}
		e.Content.Audio = b
	case "response.text.delta", "response.audio_transcript.delta":
		e.Kind = genai.RealtimeEventContentText
		if m.Type == "response.audio_transcript.delta" {
			e.Kind = genai.RealtimeEventTranscriptOutput
		}
		txt = m.Delta
	case "response.text.done":
		e.Kind = genai.RealtimeEventContentText
		txt, e.Content.Final = m.Text, true
	case "response.audio_transcript.done":
		e.Kind = genai.RealtimeEventTranscriptOutput
		txt, e.Content.Final = m.Transcript, true
	case "response.done":
		return s.finishResponse(m.Response)
	case "error", "conversation.item.input_audio_transcription.failed":
		e.Kind = genai.RealtimeEventError
		e.Error = m.Error.portable()
	default:
		return nil
	}
	if m.Type != "error" && (e.ItemID == "" || e.ContentIndex < 0) {
		return errors.New("alibaba realtime event has invalid item correlation")
	}
	if (e.Kind == genai.RealtimeEventContentAudio || e.Kind == genai.RealtimeEventContentText ||
		e.Kind == genai.RealtimeEventTranscriptOutput) && e.ResponseID == "" {
		return errors.New("alibaba realtime event omitted response ID")
	}
	if e.Kind == genai.RealtimeEventContentText || e.Kind == genai.RealtimeEventTranscriptInput || e.Kind == genai.RealtimeEventTranscriptOutput {
		if txt == nil {
			return errors.New("alibaba realtime text event omitted text")
		}
		if *txt == "" {
			return nil
		}
		e.Content.Text = *txt
	}
	s.events = append(s.events, e)
	return nil
}

func (s *realtimeSession) finishResponse(r *realtimeResponse) error {
	if r == nil || r.ID == "" {
		return errors.New("invalid alibaba realtime response completion")
	}
	e := genai.RealtimeEvent{ResponseID: r.ID}
	var calls []genai.ToolCall
	switch r.Status {
	case "completed":
		if r.Output == nil {
			return errors.New("alibaba realtime completed response omitted output")
		}
		var err error
		if calls, err = s.registerCalls(r.Output); err != nil {
			return err
		}
	case "cancelled":
		e.Kind = genai.RealtimeEventInterrupted
		s.events = append(s.events, e)
	case "failed":
		e.Kind = genai.RealtimeEventError
		e.Error = &genai.RealtimeError{Code: r.Status, Message: "Alibaba realtime response failed"}
		s.events = append(s.events, e)
		e.Error = nil
	default:
		return errors.New("unknown alibaba realtime response status")
	}
	if u := r.Usage; u != nil {
		e.Kind = genai.RealtimeEventUsage
		e.Usage = &genai.Usage{InputTokens: u.Input, OutputTokens: u.Output, TotalTokens: u.Total}
		if err := base.ValidateUsage(e.Usage); err != nil {
			return err
		}
		s.events = append(s.events, e)
		e.Usage = nil
	}
	e.Kind = genai.RealtimeEventGenerationDone
	s.events = append(s.events, e)
	if len(calls) != 0 {
		e.Kind = genai.RealtimeEventContentToolCalls
		e.Content.ToolCalls = calls
	} else {
		e.Kind = genai.RealtimeEventTurnDone
	}
	s.events = append(s.events, e)
	return nil
}

func (s *realtimeSession) registerCalls(items []realtimeItem) ([]genai.ToolCall, error) {
	var calls []genai.ToolCall
	for i := range items {
		item := &items[i]
		if item.Type != "function_call" {
			continue
		}
		if _, ok := s.toolNames[item.Name]; !ok || item.CallID == "" || !jsontext.Value(item.Arguments).IsValid() {
			return nil, errors.New("invalid alibaba realtime function call")
		}
		calls = append(calls, genai.ToolCall{ID: item.CallID, Name: item.Name, Arguments: item.Arguments})
	}
	if len(calls) == 0 {
		return nil, nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.calls)+len(calls) > maxRealtimeTools {
		return nil, errors.New("alibaba realtime pending tool call limit exceeded")
	}
	if s.calls == nil {
		s.calls = make(map[string][]genai.ToolCall)
	}
	for i := range calls {
		if _, ok := s.calls[calls[i].ID]; ok {
			return nil, errors.New("duplicate alibaba realtime tool call ID")
		}
		s.calls[calls[i].ID] = calls
	}
	return slices.Clone(calls), nil
}

func (s *realtimeSession) write(ctx context.Context, m *realtimeClientMessage) error {
	data, err := json.Marshal(m)
	if err != nil {
		// Some commands span multiple frames. A failure leaves the peer's state
		// uncertain even when the failing frame was never written.
		s.ws.Abort(err)
		return fmt.Errorf("encode alibaba realtime command: %w", err)
	}
	return s.ws.Write(ctx, data)
}

func (s *realtimeSession) read(ctx context.Context) (realtimeServerMessage, error) {
	var m realtimeServerMessage
	data, err := s.ws.Read(ctx)
	if err != nil {
		return m, err
	}
	// The event projection consumes only fields used by the portable contract.
	// Qwen also sends informational event types and mode-specific metadata.
	if err := json.Unmarshal(data, &m); err != nil || m.Type == "" {
		return m, errors.New("invalid alibaba realtime event")
	}
	if (m.Type == "error" || m.Type == "conversation.item.input_audio_transcription.failed") &&
		(m.Error == nil || m.Error.Message == "" || len(m.Error.Code) > 128 || len(m.Error.EventID) > 256) {
		return m, errors.New("invalid alibaba realtime error payload")
	}
	return m, nil
}
