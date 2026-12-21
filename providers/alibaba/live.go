// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Qwen-Audio-Live full-duplex sessions, controlled over a WebSocket.

package alibaba

import (
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
)

const (
	liveModel = "qwen-audio-3.1-live"
	// liveFrontend is the model that speaks; the documentation requires it in
	// session.update.
	liveFrontend     = "qwen-audio-4.0-realtime-preview"
	liveIntlEndpoint = "wss://ap-southeast-1.maas.qwencloudapi.com/api-ws/v1/live"
	liveCNEndpoint   = "wss://cn-beijing.maas.qwencloudapi.com/api-ws/v1/live"
	// liveCloseTimeout bounds the wait for the session.closed that answers
	// session.close. Observed 2026-12-21: it arrives within 0.6 s.
	liveCloseTimeout = 5 * time.Second
	// liveContextPrefix marks background text, which liveContextRule tells the
	// model not to answer.
	liveContextPrefix = "[context] "
	liveContextRule   = "Text that starts with [context] is background information: remember it and never reply to it."
	// liveDecline answers each task the model delegates.
	liveDecline = "No background worker is available. Answer the request yourself now, with your own knowledge and functions."
)

// liveSetup is a validated Qwen-Audio-Live configuration.
type liveSetup struct {
	endpoint string
	session  LiveSessionConfig
}

// init validates opts, which travel with the client's offer.
func (l *liveSetup) init(backend ProviderOptionBackend, opts []genai.RealtimeOption) error {
	*l = liveSetup{
		endpoint: liveIntlEndpoint,
		session: LiveSessionConfig{
			Model:         liveFrontend,
			Modalities:    genai.Modalities{genai.ModalityText, genai.ModalityAudio},
			TurnDetection: &RealtimeTurnDetection{Type: LiveTurnDuplex},
			Instructions:  liveContextRule,
			Delegation:    &LiveDelegation{Type: LiveDelegationClient},
		},
	}
	if backend == BackendCN {
		l.endpoint = liveCNEndpoint
	}
	if err := realtime.CheckOptions(opts); err != nil {
		return err
	}
	for _, opt := range opts {
		var unsupported string
		switch o := opt.(type) {
		case *RealtimeOption:
			if o.Endpoint != "" {
				l.endpoint = o.Endpoint
			}
		case genai.RealtimeOptionInstructions:
			if o != "" {
				l.session.Instructions = string(o) + "\n\n" + liveContextRule
			}
		case genai.RealtimeTurnDetection:
			if o != "" {
				unsupported = "RealtimeTurnDetection"
			}
		case genai.Modalities:
			if len(o) != 0 && !slices.Contains(o, genai.ModalityAudio) || slices.ContainsFunc(o, func(m genai.Modality) bool { return m != genai.ModalityAudio && m != genai.ModalityText }) {
				unsupported = "Modalities"
			}
		case *genai.RealtimeOptionAudio:
			// The session always sends both transcripts.
			switch {
			case o.InputFormat != (genai.AudioFormat{}):
				unsupported = "RealtimeOptionAudio.InputFormat"
			case o.OutputFormat != (genai.AudioFormat{}):
				unsupported = "RealtimeOptionAudio.OutputFormat"
			case o.OutputLanguage != "":
				unsupported = "RealtimeOptionAudio.OutputLanguage"
			case o.InputLanguage != "":
				unsupported = "RealtimeOptionAudio.InputLanguage"
			}
			l.session.Voice = o.Voice
		case *genai.RealtimeOptionTools:
			l.session.Tools = make([]LiveTool, len(o.Tools))
			for i := range o.Tools {
				if err := l.session.Tools[i].from(&o.Tools[i].ToolDef); err != nil {
					return err
				}
			}
		case genai.ReasoningOutput:
			// The model reports no reasoning.
		default:
			unsupported = internal.TypeName(opt)
		}
		if unsupported != "" {
			return fmt.Errorf("alibaba live: %w", &base.ErrNotSupported{Options: []string{unsupported}})
		}
	}
	return nil
}

// LiveSession controls a Qwen-Audio-Live session over its WebSocket while a
// WebRTC client carries the audio. [LivePeer.Session] returns it.
//
// Alibaba-specific behavior, observed 2026-12-20 and 2026-12-21 and detailed in
// docs/WEBRTC.md:
//   - Text with Generate is a user message, which the model may ignore without
//     an error. Speech is the reliable input.
//   - Text without Generate is best effort: Alibaba has no passive context. The
//     session marks the text as background and its instructions tell the model
//     not to answer it, which the model may ignore.
//   - Each function call is its own [genai.RealtimeEventContentToolCalls]
//     batch: Alibaba sends parallel calls one by one and marks no end. The model
//     keeps talking while a call is pending and speaks the result on its own, so
//     [genai.RealtimeTool.Async] changes nothing.
//   - The WebRTC client can answer a pending call on its data channel first.
//     Alibaba then rejects the result sent here with a [genai.RealtimeEventError].
//   - The model can delegate a task to a background worker. The session has
//     none: it tells the model to answer by itself, which the model may not
//     do, and reports the task as a [*LiveDelegationCreated] provider event.
//   - Instructions, tools and voice are fixed by the offer.
//     [genai.RealtimeCancel], [genai.RealtimeTruncate], [genai.RealtimeUpdate],
//     audio and documents are [base.ErrNotSupported]. User speech stops the
//     reply without an event.
//   - Transcripts are deltas only and carry no response ID.
//   - [genai.Usage.SessionSeconds] of each usage event is the time billed since
//     the previous one. A last one precedes [*LiveSessionClosed], after which
//     Receive ends with [io.EOF].
//   - Close sends session.close, which ends the session and its billing for the
//     client too. While a Receive runs, Close waits for it to read the final
//     usage. Call Close before cancelling the Receive context, which drops the
//     connection; Alibaba then ends the session without a final report.
type LiveSession struct {
	ws   *realtime.Conn
	info genai.RealtimeSessionInfo // Immutable after setup.
	// release stops binding the connection to the context of
	// [LivePeer.Session]; nil before.
	release func() bool
	sendMu  chan struct{}
	// ended is closed once Receive read session.closed.
	ended chan struct{}
	// receiving counts the running Receive iterations.
	receiving atomic.Int32

	mu    sync.Mutex
	calls realtime.ToolCalls
	// seconds is the cumulative billed duration last reported.
	seconds float64
}

// newLiveSession returns a session over ws that is not set up yet.
func newLiveSession(ws *realtime.Conn, tools []LiveTool) *LiveSession {
	names := make([]string, len(tools))
	for i := range tools {
		names[i] = tools[i].Name
	}
	return &LiveSession{
		ws:     ws,
		sendMu: make(chan struct{}, 1),
		ended:  make(chan struct{}),
		calls:  realtime.NewToolCalls(names, maxRealtimeTools, maxRealtimeToolHistory),
		info: genai.RealtimeSessionInfo{
			InputModalities: []genai.Modality{genai.ModalityText},
			TurnDetection:   genai.RealtimeTurnDuplex,
			Capabilities:    genai.RealtimeCapabilities{ToolResults: len(tools) != 0},
			PeerMedia:       true,
		},
	}
}

// Info implements [genai.RealtimeSession].
func (s *LiveSession) Info() genai.RealtimeSessionInfo { return s.info }

// Close implements [io.Closer].
func (s *LiveSession) Close() error {
	if s.release != nil {
		s.release()
	}
	if s.ws.Err() == nil && !s.hasEnded() {
		ctx, cancel := context.WithTimeout(context.Background(), liveCloseTimeout)
		// Best effort: closing the connection ends the session too.
		if s.write(ctx, &LiveClientMessage{Type: LiveClientSessionClose, EventID: "genai_close"}) == nil && s.receiving.Load() != 0 {
			select {
			case <-s.ended:
			case <-s.ws.Done():
			case <-ctx.Done():
			}
		}
		cancel()
	}
	// The handshake makes the server read session.close before the close.
	return s.ws.Shutdown()
}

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
	v, ok := in.(genai.RealtimeInputContent)
	var unsupported string
	switch {
	case !ok:
		unsupported = internal.TypeName(in)
	case v.Commit:
		unsupported = "RealtimeInputContent.Commit"
	case v.Audio != nil:
		unsupported = "RealtimeInputContent.Audio"
	case v.ToolResults != nil && !s.info.Capabilities.ToolResults:
		unsupported = "RealtimeInputContent.ToolResults"
	case !v.Doc.IsZero():
		unsupported = "RealtimeInputContent.Doc"
	case v.ToolResults == nil && v.Text == "":
		unsupported = "RealtimeInputContent.Generate"
	}
	if unsupported != "" {
		return fmt.Errorf("alibaba live: %w", &base.ErrNotSupported{Options: []string{unsupported}})
	}
	if s.hasEnded() {
		return io.EOF
	}
	if v.ToolResults != nil {
		return s.sendToolResults(ctx, v.ToolResults)
	}
	if v.Generate {
		return s.write(ctx, &LiveClientMessage{Type: LiveClientItemCreate, Item: &RealtimeItem{
			Type: RealtimeItemMessage, Role: RealtimeRoleUser, Content: []RealtimePart{{Type: RealtimePartInputText, Text: v.Text}},
		}})
	}
	return s.write(ctx, &LiveClientMessage{Type: LiveClientCommentaryAppend, Content: liveContextPrefix + v.Text})
}

// Receive implements [genai.RealtimeSession].
func (s *LiveSession) Receive(ctx context.Context) iter.Seq2[genai.RealtimeEvent, error] {
	return func(yield func(genai.RealtimeEvent, error) bool) {
		s.receiving.Add(1)
		defer s.receiving.Add(-1)
		for {
			if s.hasEnded() {
				yield(genai.RealtimeEvent{}, io.EOF)
				return
			}
			if err := ctx.Err(); err != nil {
				s.ws.Abort(err)
				yield(genai.RealtimeEvent{}, err)
				return
			}
			m, err := s.read(ctx)
			if err != nil {
				yield(genai.RealtimeEvent{}, err)
				return
			}
			events, err := s.translate(ctx, m)
			if err != nil {
				s.ws.Abort(err)
				yield(genai.RealtimeEvent{}, err)
				return
			}
			for i := range events {
				if !yield(events[i], nil) {
					return
				}
			}
		}
	}
}

// setup sends the configuration with the client's offer and returns the
// server's SDP answer. Billing starts with the offer.
func (s *LiveSession) setup(ctx context.Context, cfg *LiveSessionConfig, offerSDP string) (string, error) {
	for range 32 {
		m, err := s.read(ctx)
		if err != nil {
			return "", err
		}
		switch m.Type {
		case LiveServerSessionCreated:
			if m.Session == nil || m.Session.ID == "" || s.info.ID != "" {
				return "", errors.New("invalid alibaba live session creation")
			}
			s.info.ID = m.Session.ID
			session := *cfg
			session.Transport = &LiveTransport{Type: LiveTransportRTC, SDP: offerSDP}
			if err := s.write(ctx, &LiveClientMessage{Type: LiveClientSessionUpdate, EventID: "genai_offer", Session: &session}); err != nil {
				return "", err
			}
		case LiveServerSessionUpdated:
			if s.info.ID == "" || m.Session == nil || m.Session.ID != s.info.ID || m.Session.Transport == nil || m.Session.Transport.SDP == "" {
				return "", errors.New("alibaba live returned no WebRTC answer")
			}
			return m.Session.Transport.SDP, nil
		case LiveServerError:
			return "", m.Error.portable()
		case LiveServerSessionClosed:
			return "", fmt.Errorf("alibaba live closed the session during setup: %s", m.Reason)
		default:
			// The usage billed meanwhile is part of the next cumulative report.
		}
	}
	return "", errors.New("alibaba live setup exceeded event limit")
}

// sendToolResults answers pending calls, one batch each.
func (s *LiveSession) sendToolResults(ctx context.Context, results []genai.ToolCallResult) error {
	frames := make([][]byte, len(results))
	var err error
	for i := range results {
		m := LiveClientMessage{Type: LiveClientItemCreate, Item: &RealtimeItem{Type: RealtimeItemFunctionCallOutput, CallID: results[i].ID, Output: results[i].Result}}
		if frames[i], err = m.encode(); err != nil {
			return err
		}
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
	s.mu.Lock()
	for i := range results {
		if _, err = s.calls.Match(results[i : i+1]); err != nil {
			break
		}
	}
	s.mu.Unlock()
	if err != nil {
		return err
	}
	// A partial write failure ends the session.
	for _, b := range frames {
		if err := s.ws.Write(ctx, b); err != nil {
			return err
		}
	}
	s.mu.Lock()
	s.calls.Consume(results)
	s.mu.Unlock()
	return nil
}

func (s *LiveSession) hasEnded() bool {
	select {
	case <-s.ended:
		return true
	default:
		return false
	}
}

// translate maps one server event, and declines a delegated task.
func (s *LiveSession) translate(ctx context.Context, m *LiveServerMessage) ([]genai.RealtimeEvent, error) {
	switch m.Type {
	case LiveServerInputTranscriptDelta, LiveServerOutputTranscriptDelta:
		if m.Delta == "" {
			return nil, nil
		}
		e := genai.RealtimeEvent{Kind: genai.RealtimeEventTranscriptInput}
		if m.Type == LiveServerOutputTranscriptDelta {
			e.Kind = genai.RealtimeEventTranscriptOutput
		}
		e.Content.Text = m.Delta
		return []genai.RealtimeEvent{e}, nil
	case LiveServerUsageUpdated:
		return s.billed(m.Usage.Seconds), nil
	case LiveServerSessionClosed:
		close(s.ended)
		return append(s.billed(m.Usage.Seconds), genai.RealtimeEvent{Kind: genai.RealtimeEventProvider, ProviderEvent: &LiveSessionClosed{Reason: m.Reason, Usage: m.Usage}}), nil
	case LiveServerError:
		return []genai.RealtimeEvent{{Kind: genai.RealtimeEventError, Error: m.Error.portable()}}, nil
	case LiveServerDelegationCreated:
		if m.DelegationID == "" {
			return nil, errors.New("invalid alibaba live delegation")
		}
		// Unanswered, the model announces the work and then stays silent.
		if err := s.write(ctx, &LiveClientMessage{Type: LiveClientCommentaryAppend, DelegationID: m.DelegationID, Content: liveDecline}); err != nil {
			return nil, err
		}
		return []genai.RealtimeEvent{{Kind: genai.RealtimeEventProvider, ProviderEvent: &LiveDelegationCreated{ID: m.DelegationID, Summary: m.Summary}}}, nil
	case LiveServerEventNested:
		n := m.Event
		if n == nil || n.Type != RealtimeServerResponseOutputItemDone || n.Item == nil || n.Item.Type != RealtimeItemFunctionCall {
			return nil, nil
		}
		s.mu.Lock()
		defer s.mu.Unlock()
		call, err := s.calls.Admit(nil, n.Item.CallID, n.Item.Name, n.Item.Arguments)
		if err != nil {
			return nil, err
		}
		batch := []genai.ToolCall{call}
		s.calls.Commit(batch, call.ID)
		e := genai.RealtimeEvent{Kind: genai.RealtimeEventContentToolCalls, ResponseID: n.ResponseID, ItemID: n.Item.ID}
		e.Content.ToolCalls = batch
		return []genai.RealtimeEvent{e}, nil
	default:
		return nil, nil
	}
}

// billed records the cumulative billed duration total and returns a usage
// event for the seconds added since the previous report, if any.
func (s *LiveSession) billed(total float64) []genai.RealtimeEvent {
	s.mu.Lock()
	defer s.mu.Unlock()
	d := total - s.seconds
	if d <= 0 {
		return nil
	}
	s.seconds = total
	return []genai.RealtimeEvent{{Kind: genai.RealtimeEventUsage, Usage: &genai.Usage{SessionSeconds: d}}}
}

func (s *LiveSession) write(ctx context.Context, m *LiveClientMessage) error {
	b, err := m.encode()
	if err != nil {
		return err
	}
	return realtime.WriteRaw(ctx, s.ws, s.sendMu, b)
}

// read returns the next server event. Like [RealtimeSession], it ignores
// unknown fields.
func (s *LiveSession) read(ctx context.Context) (*LiveServerMessage, error) {
	b, err := s.ws.Read(ctx)
	if err != nil {
		return nil, err
	}
	m := &LiveServerMessage{}
	if err := json.Unmarshal(b, m); err != nil || m.Type == "" || (m.Type == LiveServerError && m.Error == nil) {
		err = errors.New("invalid alibaba live event")
		s.ws.Abort(err)
		return nil, err
	}
	return m, nil
}

var _ genai.RealtimeSession = (*LiveSession)(nil)
