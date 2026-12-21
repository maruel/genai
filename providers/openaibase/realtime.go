// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenAI GA realtime session engine and correlation.
//
// It uses the protocol described at
// https://developers.openai.com/api/reference/resources/realtime/client-events.
// Provider adapters own authentication and model selection; [ConnectRealtimeSession]
// owns setup and options.

package openaibase

import (
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"iter"
	"math"
	"math/big"
	"net/http"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
)

// RealtimeVoices returns OpenAI's documented built-in realtime voice names.
//
// https://developers.openai.com/api/docs/guides/realtime-conversations#voice-options
func RealtimeVoices() []string {
	return []string{"alloy", "ash", "ballad", "cedar", "coral", "echo", "marin", "sage", "shimmer", "verse"}
}

const maxTools = 1024
const maxToolHistory = 4096

// maxDocBytes bounds one inline document; base64 inflates the bound by one third
// on the wire.
const maxDocBytes = 16 << 20

// maxMessageBytes bounds one inbound OpenAI realtime wire message.
const maxMessageBytes = 16 << 20

// TODO: Plan and implement missing OpenAI Realtime v4.3.0 capabilities (openai-go/realtime/):
//   - Realtime Translations API (/realtime/translations, session kind "translation", drain lifecycle,
//     and POST /realtime/translations/client_secrets).
//   - SIP Calls REST API (POST /realtime/calls/{id}/accept, /refer and /reject).
//   - Conversation item management & out-of-band responses: expose EventItemDelete, EventItemRetrieve,
//     EventAudioClear, EventOutputAudioBufferClear, item_reference, and per-response overrides
//     (conversation: "none") through Session.

// Session owns an OpenAI GA realtime conversation and its WebSocket connection.
//
// It implements the portable session contract for the OpenAI /v1/realtime
// protocol. Provider adapters own the endpoint, authentication, model selection
// and setup; use [ConnectRealtime] instead of constructing a session.
// [RealtimePeer.Session] opens one over the sideband of a WebRTC call; see
// [RealtimePeer] for how it differs.
//
// OpenAI-specific behavior:
//   - Server VAD is the default and automatically generates and interrupts
//     responses. Manual turns send audio chunks, then set Commit to commit
//     without replying or Generate to commit pending audio and request the
//     reply. Text with Generate=false appends context; Generate=true also
//     requests a response. Empty Text with Generate=true requests a response
//     from the current context.
//   - session.update accepts instructions, tools, tool choice, max output
//     tokens, output modalities, turn detection and voice. Voice changes are
//     rejected after the first audio output. Input transcription is setup-only.
//   - Truncate takes the assistant item ID, content index zero and played
//     duration to reconcile unheard audio. It is available only while the
//     output modality is audio. Playback remains application-owned.
//   - Input and output are mono PCM16 at 24 kHz.
//   - Document input is one user message carrying the base64 data URL of the
//     document and the text that follows it, bounded to 16 MiB.
//   - A successful response emits one complete parallel tool batch; cancelled,
//     failed and incomplete responses never authorize tools. Submit every
//     call's ID and name in RealtimeInputContent.ToolResults. Tool results
//     always request the continuation. Function-call argument deltas and
//     completions are informational provider events; execute only the complete
//     batch. Sessions retain at most 1024 pending calls and 4096 historical call
//     IDs.
//   - Cancel stops the current response and suppresses its late audio and
//     transcripts. An explicit ResponseID must match the current observed
//     response; [RealtimePeer] sessions accept more.
//   - Recoverable provider errors are events; malformed recognized events
//     terminate the session. Frames, input transactions and pending events are
//     bounded.
//   - Usage events replace the latest non-cumulative snapshot.
//     rate_limits.updated is a usage event that replaces the latest rate-limit
//     snapshot.
//   - [Session.SendRaw] bypasses portable validation and state tracking.
//
// See [ConnectRealtimeSession] for setup options and the protocol source.
type Session struct {
	ws          *realtime.Conn
	info        genai.RealtimeSessionInfo
	imageDetail ImageDetail
	// pending is receiver-owned and holds only events from one bounded frame.
	pending []genai.RealtimeEvent
	sendMu  chan struct{}
	// peer is the WebRTC call of a sideband session, whose media the client
	// carries; nil otherwise.
	peer *realtimeCalls

	mu            sync.Mutex
	calls         realtime.ToolCalls
	current       string
	suppressed    map[string]struct{}
	cancelNext    bool
	cancelEventID string
	nextID        uint64
	audioOutput   bool
	// buffered lists the responses of a sideband session whose audio OpenAI may
	// not have played to the client yet, in playback order.
	buffered []string
	// interrupted is the last response reported interrupted: a sideband sees
	// both its audio cleared and its cancelled response.done, in either order.
	interrupted string
}

// ConnectRealtime opens an OpenAI-wire session, sends setup and waits for the
// provider acknowledgement. The caller owns endpoint and keepalive selection.
func ConnectRealtime(ctx context.Context, hc *http.Client, endpoint string, pingInterval, pingTimeout time.Duration, setup *SessionConfig) (*Session, error) {
	if setup == nil {
		return nil, errors.New("realtime setup is required")
	}
	data, err := json.Marshal(ClientMessage{Type: EventSessionUpdate, Session: setup}, internal.JSONMarshalOptions)
	if err != nil {
		return nil, fmt.Errorf("encode realtime setup: %w", err)
	}
	ws, err := realtime.Dial(ctx, endpoint, hc, maxMessageBytes, pingInterval, pingTimeout)
	if err != nil {
		return nil, err
	}
	// Setup has no asynchronous user events: require created followed by updated.
	// Unknown provider extensions are ignored within a bounded handshake budget.
	created := false
	info := genai.RealtimeSessionInfo{}
	for range 32 {
		b, e := ws.Read(ctx)
		if e != nil {
			return nil, errors.Join(e, ws.Close())
		}
		var m ServerMessage
		if e := internal.UnmarshalJSON(b, &m); e != nil {
			return nil, errors.Join(fmt.Errorf("invalid realtime setup payload: %w", e), ws.Close())
		}
		switch m.Type {
		case EventSessionCreated:
			if created || m.Session == nil || (m.Session.ID == "" || len(m.Session.ID) > 256) || m.Session.Type != SessionRealtime {
				return nil, errors.Join(errors.New("invalid realtime session creation"), ws.Close())
			}
			created = true
			info.ID = m.Session.ID
			if e := ws.Write(ctx, data); e != nil {
				return nil, errors.Join(e, ws.Close())
			}
		case EventSessionUpdated:
			if !created || m.Session == nil {
				return nil, errors.Join(errors.New("realtime setup acknowledgement missing"), ws.Close())
			}
			if e := acceptSetup(setup, m.Session, &info); e != nil {
				return nil, errors.Join(e, ws.Close())
			}
			return newSession(ws, &info, setup.Tools.Names()), nil
		case EventError:
			re := &genai.RealtimeError{Message: "unknown error"}
			if m.Error != nil {
				re = &genai.RealtimeError{Code: m.Error.Code, EventID: m.Error.EventID, Message: cmp.Or(m.Error.Message, re.Message)}
			}
			return nil, errors.Join(fmt.Errorf("realtime provider rejected setup: %w", re), ws.Close())
		default:
		}
	}
	return nil, errors.Join(errors.New("realtime setup exceeded event limit"), ws.Close())
}

// newSession wraps an accepted OpenAI-wire connection. info must describe the
// negotiated session.
func newSession(ws *realtime.Conn, info *genai.RealtimeSessionInfo, names []string) *Session {
	return &Session{ws: ws, info: *info, sendMu: make(chan struct{}, 1), calls: realtime.NewToolCalls(names, maxTools, maxToolHistory), suppressed: map[string]struct{}{}}
}

// Info implements [genai.RealtimeSession].
func (s *Session) Info() genai.RealtimeSessionInfo { return s.info }

// Close implements [io.Closer].
func (s *Session) Close() error {
	if s.peer == nil {
		return s.ws.Close()
	}
	// The call outlives its sideband.
	return errors.Join(s.peer.End(context.Background(), s.info.ID), s.ws.Close())
}

// SendRaw writes one complete client message verbatim. It bypasses portable
// validation and session state tracking. The caller owns the message and any
// resulting state changes. Use [Session.Send] for portable commands.
func (s *Session) SendRaw(ctx context.Context, message []byte) error {
	return realtime.WriteRaw(ctx, s.ws, s.sendMu, message)
}

// SendMCPApprovalResponse sends an [ItemMcpApprovalResponse] conversation item
// approving or denying an MCP tool invocation identified by approvalRequestID.
func (s *Session) SendMCPApprovalResponse(ctx context.Context, approvalRequestID string, approve bool, reason string) error {
	if approvalRequestID == "" {
		return errors.New("realtime MCP approval request ID is required")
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
	if err := s.ws.Err(); err != nil {
		return err
	}
	b, err := json.Marshal(&ClientMessage{
		Type: EventItemCreate,
		Item: &Item{
			Type:              ItemMcpApprovalResponse,
			ApprovalRequestID: approvalRequestID,
			Approve:           &approve,
			Reason:            reason,
		},
	}, internal.JSONMarshalOptions)
	if err != nil {
		return err
	}
	return s.ws.Write(ctx, b)
}

// Send implements [genai.RealtimeSession].
func (s *Session) Send(ctx context.Context, in genai.RealtimeInput) error {
	if in == nil {
		return errors.New("realtime input is nil")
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
	if err := s.ws.Err(); err != nil {
		return err
	}
	// Document encoding reads and base64-encodes caller data before taking the
	// state lock that event translation shares.
	var content []Content
	if v, ok := in.(genai.RealtimeInputContent); ok && !v.Doc.IsZero() {
		var err error
		if content, err = docContent(&v.Doc, v.Text, s.imageDetail); err != nil {
			return err
		}
	}
	// Serialize state changes with event translation so cancellation and tool
	// consumption become visible before a concurrently received frame is handled.
	s.mu.Lock()
	defer s.mu.Unlock()
	if u, ok := in.(genai.RealtimeUpdate); ok {
		upd, names, err := s.updateLocked(&u)
		if err != nil {
			return err
		}
		data, err := json.Marshal(upd, internal.JSONMarshalOptions)
		if err != nil {
			return fmt.Errorf("encode realtime session update: %w", err)
		}
		if err := s.ws.Write(ctx, data); err != nil {
			return err
		}
		if names != nil {
			s.calls.SetNames(names)
			s.info.Capabilities.ToolResults = len(names) != 0 || s.calls.Pending() != 0
		}
		if u.OutputModalities != nil {
			s.info.Capabilities.Truncate = s.peer == nil && (*u.OutputModalities)[0] == genai.ModalityAudio
		}
		if u.TurnDetection != nil {
			s.info.TurnDetection = *u.TurnDetection
			s.info.Capabilities.AudioCommit = *u.TurnDetection == genai.RealtimeTurnManual
		}
		return nil
	}
	var msgs []ClientMessage
	var results []genai.ToolCallResult
	generate := false
	switch v := in.(type) {
	case genai.RealtimeInputContent:
		switch {
		case v.Audio != nil && s.peer != nil:
			return &base.ErrNotSupported{Options: []string{"RealtimeInputContent.Audio"}}
		case v.Audio != nil || v.Commit:
			if len(v.Audio) != 0 {
				msgs = append(msgs, ClientMessage{Type: EventAudioAppend, Audio: v.Audio})
			}
			if v.Commit && s.info.TurnDetection != genai.RealtimeTurnManual {
				return fmt.Errorf("OpenAI audio commit requires manual turns: %w", &base.ErrNotSupported{Options: []string{"RealtimeInputContent.Commit"}})
			}
			if (v.Commit || (v.Audio != nil && v.Generate)) && s.info.TurnDetection == genai.RealtimeTurnManual {
				if !s.info.Capabilities.AudioCommit {
					return &base.ErrNotSupported{Options: []string{"RealtimeInputContent.Commit"}}
				}
				msgs = append(msgs, ClientMessage{Type: EventAudioCommit})
			}
		case v.ToolResults != nil:
			if !s.info.Capabilities.ToolResults {
				return &base.ErrNotSupported{Options: []string{"RealtimeInputContent.ToolResults"}}
			}
			order, err := s.calls.Match(v.ToolResults)
			if err != nil {
				return err
			}
			msgs = make([]ClientMessage, len(v.ToolResults), len(v.ToolResults)+1)
			for i := range v.ToolResults {
				r := &v.ToolResults[i]
				// Render a complete batch in call order so runtimes that append results
				// without resolving call IDs keep the model's original argument order.
				msgs[order[i]] = ClientMessage{Type: EventItemCreate, Item: &Item{Type: ItemFunctionOutput, CallID: r.ID, Output: r.Result}}
			}
			results = v.ToolResults
		case !v.Doc.IsZero():
			msgs = append(msgs, ClientMessage{Type: EventItemCreate, Item: &Item{Type: ItemMessage, Role: RoleUser, Content: content}})
		default:
			if v.Text != "" {
				msgs = append(msgs, ClientMessage{Type: EventItemCreate, Item: &Item{Type: ItemMessage, Role: RoleUser, Content: []Content{{Type: ContentInputText, Text: v.Text}}}})
			}
		}
		generate = v.Generate
		if v.ToolResults != nil {
			generate = true
		}
	case genai.RealtimeCancel:
		if !s.info.Capabilities.CancelResponse {
			return &base.ErrNotSupported{Options: []string{"RealtimeCancel"}}
		}
		msg := ClientMessage{Type: EventCancel, ResponseID: v.ResponseID}
		if v.ResponseID != "" && v.ResponseID != s.current {
			if !slices.Contains(s.buffered, v.ResponseID) {
				return errors.New("realtime cancel target must be the current observed response, or one whose audio still plays")
			}
			// The target finished generating; dropping the buffer also cuts the
			// response being generated, if any, so stop that one.
			msg.ResponseID = s.current
		}
		if s.current == "" {
			msg.EventID = "genai_cancel_" + strconv.FormatUint(s.nextID, 10)
		}
		msgs = append(msgs, msg)
		if s.peer != nil {
			// Cancelling leaves the audio OpenAI already generated playing.
			msgs = append(msgs, ClientMessage{Type: EventOutputAudioBufferClear})
		}
	case genai.RealtimeTruncate:
		if !s.info.Capabilities.Truncate {
			return &base.ErrNotSupported{Options: []string{"RealtimeTruncate"}}
		}
		if v.ContentIndex != 0 {
			return errors.New("OpenAI audio truncation requires content index zero")
		}
		msgs = append(msgs, ClientMessage{Type: EventTruncate, ItemID: v.ItemID, ContentIndex: &v.ContentIndex, AudioEndMS: &v.AudioEndMS})
	default:
		return &base.ErrNotSupported{Options: []string{internal.TypeName(in)}}
	}
	if generate {
		msgs = append(msgs, ClientMessage{Type: EventCreate})
	}
	// Materialize the complete transaction before the first wire effect. Separate
	// frames remain ordered; a partial write failure is terminal and never retried.
	frames := make([][]byte, len(msgs))
	for i := range msgs {
		b, err := json.Marshal(&msgs[i], internal.JSONMarshalOptions)
		if err != nil {
			return err
		}
		frames[i] = b
	}
	for _, b := range frames {
		if err := s.ws.Write(ctx, b); err != nil {
			return err
		}
	}
	s.calls.Consume(results)
	if _, ok := in.(genai.RealtimeCancel); ok {
		if s.current != "" {
			s.suppressed[s.current] = struct{}{}
		} else {
			s.cancelNext = true
			s.cancelEventID = msgs[0].EventID
			s.nextID++
		}
	}
	return nil
}

// docContent renders one user message carrying the document and the text that
// follows it.
func docContent(d *genai.Doc, text string, detail ImageDetail) ([]Content, error) {
	if d.URL != "" {
		return nil, &base.ErrNotSupported{Options: []string{"Doc.URL"}}
	}
	mimeType, data, err := d.Read(maxDocBytes)
	if err != nil {
		return nil, fmt.Errorf("read document: %w", err)
	}
	content := make([]Content, 1, 2)
	content[0] = Content{Type: ContentInputImage, ImageURL: "data:" + mimeType + ";base64," + base64.StdEncoding.EncodeToString(data), Detail: detail}
	if text != "" {
		content = append(content, Content{Type: ContentInputText, Text: text})
	}
	return content, nil
}

func toolChoiceFromPortable(c genai.ToolCallRequest) ToolChoice {
	switch c {
	case genai.ToolCallAny:
		return ToolChoice{Mode: ToolChoiceAuto}
	case genai.ToolCallNone:
		return ToolChoice{Mode: ToolChoiceNone}
	case genai.ToolCallRequired:
		return ToolChoice{Mode: ToolChoiceRequired}
	default:
		return ToolChoice{}
	}
}

// Receive implements [genai.RealtimeSession].
func (s *Session) Receive(ctx context.Context) iter.Seq2[genai.RealtimeEvent, error] {
	return func(yield func(genai.RealtimeEvent, error) bool) {
		for {
			if err := ctx.Err(); err != nil {
				s.ws.Abort(err)
				yield(genai.RealtimeEvent{}, err)
				return
			}
			if err := s.ws.Err(); err != nil {
				yield(genai.RealtimeEvent{}, err)
				return
			}
			if len(s.pending) != 0 {
				e := s.pending[0]
				s.pending[0] = genai.RealtimeEvent{}
				s.pending = s.pending[1:]
				if !yield(e, nil) {
					return
				}
				continue
			}
			b, err := s.ws.Read(ctx)
			if err != nil {
				yield(genai.RealtimeEvent{}, err)
				return
			}
			var m ServerMessage
			if err := internal.UnmarshalJSON(b, &m); err != nil {
				err = fmt.Errorf("invalid realtime event payload: %w", err)
				s.ws.Abort(err)
				yield(genai.RealtimeEvent{}, err)
				return
			}
			s.mu.Lock()
			err = s.translateLocked(&m)
			s.mu.Unlock()
			if err != nil {
				s.ws.Abort(err)
				yield(genai.RealtimeEvent{}, err)
				return
			}
		}
	}
}

func (s *Session) translateLocked(m *ServerMessage) error {
	e := genai.RealtimeEvent{ResponseID: m.ResponseID, ItemID: m.ItemID, ContentIndex: m.ContentIndex}
	_, suppressed := s.suppressed[m.ResponseID]
	switch m.Type {
	case EventResponseCreated:
		if m.Response == nil || (m.Response.ID == "" || len(m.Response.ID) > 256) {
			return errors.New("invalid realtime response creation")
		}
		if s.current != "" {
			return errors.New("overlapping realtime responses are unsupported")
		}
		s.current = m.Response.ID
		if s.cancelNext {
			s.suppressed[s.current] = struct{}{}
			s.cancelNext = false
			s.cancelEventID = ""
		}
	case EventOutputAudioDelta:
		s.audioOutput = true
		if suppressed || s.peer != nil {
			return nil
		}
		b, err := base64.StdEncoding.DecodeString(m.Delta)
		if err != nil || len(b) == 0 || len(b)%2 != 0 || m.ResponseID == "" || m.ItemID == "" {
			return errors.New("invalid realtime PCM audio")
		}
		e.Kind = genai.RealtimeEventContentAudio
		e.Content.Audio = b
		s.pending = append(s.pending, e)
	case EventOutputTextDelta, EventOutputTextDone, EventOutputTranscriptDelta, EventOutputTranscriptDone, EventInputTranscriptDelta, EventInputTranscriptDone:
		if s.peer != nil && (m.Type == EventOutputTranscriptDelta || m.Type == EventOutputTranscriptDone) && m.ResponseID != s.interrupted && !slices.Contains(s.buffered, m.ResponseID) {
			// The sideband gets no audio delta: the transcript shows that the
			// response has audio.
			s.buffered = append(s.buffered, m.ResponseID)
		}
		if m.Type != EventInputTranscriptDelta && m.Type != EventInputTranscriptDone && m.ResponseID == "" {
			return errors.New("realtime output transcript omitted response identity")
		}
		if suppressed {
			return nil
		}
		switch m.Type { //nolint:exhaustive // The outer switch admits only these six transcript event types.
		case EventOutputTextDelta:
			e.Kind = genai.RealtimeEventContentText
			e.Content.Text = m.Delta
		case EventOutputTextDone:
			e.Kind = genai.RealtimeEventContentText
			e.Content.Text = m.Text
			e.Content.Final = true
		case EventOutputTranscriptDelta:
			e.Kind = genai.RealtimeEventTranscriptOutput
			e.Content.Text = m.Delta
		case EventOutputTranscriptDone:
			e.Kind = genai.RealtimeEventTranscriptOutput
			e.Content.Text = m.Transcript
			e.Content.Final = true
		case EventInputTranscriptDelta:
			e.Kind = genai.RealtimeEventTranscriptInput
			e.Content.Text = m.Delta
			if len(m.Logprobs) != 0 {
				e.ProviderEvent = &InputTranscriptDelta{Logprobs: m.Logprobs}
			}
		case EventInputTranscriptDone:
			e.Kind = genai.RealtimeEventTranscriptInput
			e.Content.Text = m.Transcript
			e.Content.Final = true
			if m.Usage != nil {
				e.Usage = &genai.Usage{}
				m.Usage.To(e.Usage)
				if err := base.ValidateUsage(e.Usage); err != nil {
					return err
				}
			}
			if m.Usage != nil || len(m.Languages) != 0 || len(m.Logprobs) != 0 {
				e.ProviderEvent = &InputTranscriptCompleted{Usage: m.Usage, Languages: m.Languages, Logprobs: m.Logprobs}
			}
		}
		if m.ItemID == "" {
			return errors.New("realtime transcript omitted item identity")
		}
		s.pending = append(s.pending, e)
	case EventSpeechStarted:
		if s.info.TurnDetection != genai.RealtimeTurnServer {
			return nil
		}
		if s.current != "" {
			s.suppressed[s.current] = struct{}{}
		}
		e.Kind = genai.RealtimeEventInputSpeechStart
		s.pending = append(s.pending, e)
	case EventSpeechStopped:
		if s.info.TurnDetection != genai.RealtimeTurnServer {
			return nil
		}
		e.Kind = genai.RealtimeEventInputSpeechEnd
		s.pending = append(s.pending, e)
	case EventRateLimits:
		if len(m.RateLimits) == 0 {
			return errors.New("realtime rate limits event is empty")
		}
		limits := make([]genai.RateLimit, 0, len(m.RateLimits))
		now := time.Now()
		for _, r := range m.RateLimits {
			if r.Limit <= 0 || r.Remaining < 0 || r.ResetSeconds < 0 || math.IsNaN(r.ResetSeconds) || math.IsInf(r.ResetSeconds, 0) {
				return errors.New("invalid realtime rate limit")
			}
			var typ genai.RateLimitType
			switch r.Name {
			case "requests":
				typ = genai.Requests
			case "tokens":
				typ = genai.Tokens
			default:
				return fmt.Errorf("unknown realtime rate limit %q", r.Name)
			}
			limits = append(limits, genai.RateLimit{
				Type:      typ,
				Period:    genai.PerOther,
				Limit:     r.Limit,
				Remaining: r.Remaining,
				Reset:     now.Add(time.Duration(r.ResetSeconds * float64(time.Second))).Round(10 * time.Millisecond),
			})
		}
		e.Kind = genai.RealtimeEventUsage
		e.Usage = &genai.Usage{Limits: limits}
		s.pending = append(s.pending, e)
	case EventResponseDone:
		if m.Response == nil || (m.Response.ID == "" || len(m.Response.ID) > 256) {
			return errors.New("invalid realtime response completion")
		}
		r := m.Response
		e.ResponseID = r.ID
		_, cancelled := s.suppressed[r.ID]
		switch r.Status {
		case StatusCompleted:
			if !cancelled {
				if err := s.toolsLocked(r); err != nil {
					return err
				}
			}
		case StatusCancelled:
			if s.interrupted != r.ID {
				e.Kind = genai.RealtimeEventInterrupted
				s.pending = append(s.pending, e)
			}
			s.interrupted = r.ID
		case StatusFailed, StatusIncomplete:
			e.Kind = genai.RealtimeEventError
			e.Error = &genai.RealtimeError{Code: string(r.Status), Message: "Realtime response did not complete"}
			if d := r.StatusDetails; d != nil && d.Error != nil && d.Error.Message != "" {
				e.Error.Message = d.Error.Message
			}
			s.pending = append(s.pending, e)
			e.Error = nil
		case StatusInProgress:
			return errors.New("realtime response.done has nonterminal status")
		default:
			return errors.New("unknown realtime response completion status")
		}
		if r.Usage != nil {
			u := r.Usage
			if u.InputTokens < 0 || u.OutputTokens < 0 || u.TotalTokens < 0 || u.InputDetails.CachedTokens < 0 || u.OutputDetails.ReasoningTokens < 0 {
				return errors.New("invalid realtime usage")
			}
			e.Kind = genai.RealtimeEventUsage
			e.Usage = &genai.Usage{}
			u.To(e.Usage)
			if err := base.ValidateUsage(e.Usage); err != nil {
				return err
			}
			s.pending = append(s.pending, e)
			e.Usage = nil
		}
		e.Kind = genai.RealtimeEventGenerationDone
		s.pending = append(s.pending, e)
		hasTools := false
		for i := range r.Output {
			if r.Output[i].Type == ItemFunctionCall {
				hasTools = true
				break
			}
		}
		if r.Status != StatusCompleted || cancelled || !hasTools {
			e.Kind = genai.RealtimeEventTurnDone
			s.pending = append(s.pending, e)
		}
		if s.current == r.ID {
			s.current = ""
		}
		delete(s.suppressed, r.ID)
	case EventFunctionCallArgsDelta:
		if suppressed {
			return nil
		}
		if m.ResponseID == "" || m.ItemID == "" {
			return errors.New("invalid realtime function call arguments delta")
		}
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &FunctionCallArgsDelta{ResponseID: m.ResponseID, ItemID: m.ItemID, OutputIndex: m.OutputIndex, Delta: m.Delta}
		s.pending = append(s.pending, e)
	case EventFunctionCallArgsDone:
		if suppressed {
			return nil
		}
		if m.ResponseID == "" || m.CallID == "" || m.Name == "" || len(m.CallID) > 256 {
			return errors.New("invalid realtime function call arguments completion")
		}
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &FunctionCallArgsDone{ResponseID: m.ResponseID, ItemID: m.ItemID, OutputIndex: m.OutputIndex, CallID: m.CallID, Name: m.Name, Arguments: m.Arguments}
		s.pending = append(s.pending, e)
	case EventInputTranscriptSegment:
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = m.toTranscriptSegment()
		s.pending = append(s.pending, e)
	case EventDTMFReceived:
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &DTMFEvent{Event: m.Event, ReceivedAt: m.ReceivedAt}
		s.pending = append(s.pending, e)
	case EventTimeoutTriggered:
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = m.toInputAudioTimeout()
		s.pending = append(s.pending, e)
	case EventOutputAudioBufferStarted, EventOutputAudioBufferStopped, EventOutputAudioBufferCleared:
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &OutputAudioBufferEvent{Type: m.Type, ResponseID: m.ResponseID}
		s.pending = append(s.pending, e)
		if s.peer == nil {
			return nil
		}
		s.playbackLocked(m)
	case EventMcpListToolsInProgress, EventMcpListToolsCompleted, EventMcpListToolsFailed:
		if m.ItemID == "" {
			return errors.New("invalid realtime MCP list tools event")
		}
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &MCPListToolsEvent{Type: m.Type, ItemID: m.ItemID}
		s.pending = append(s.pending, e)
	case EventMcpCallArgsDelta:
		if suppressed {
			return nil
		}
		if m.ResponseID == "" || m.ItemID == "" {
			return errors.New("invalid realtime MCP call arguments delta")
		}
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &MCPCallEvent{
			Type:        m.Type,
			ResponseID:  m.ResponseID,
			ItemID:      m.ItemID,
			OutputIndex: m.OutputIndex,
			Delta:       m.Delta,
			Obfuscation: m.Obfuscation,
		}
		s.pending = append(s.pending, e)
	case EventMcpCallArgsDone:
		if suppressed {
			return nil
		}
		if m.ResponseID == "" || m.ItemID == "" {
			return errors.New("invalid realtime MCP call arguments completion")
		}
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &MCPCallEvent{
			Type:        m.Type,
			ResponseID:  m.ResponseID,
			ItemID:      m.ItemID,
			OutputIndex: m.OutputIndex,
			Arguments:   m.Arguments,
		}
		s.pending = append(s.pending, e)
	case EventMcpCallInProgress, EventMcpCallCompleted, EventMcpCallFailed:
		if m.ItemID == "" {
			return errors.New("invalid realtime MCP call event")
		}
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &MCPCallEvent{
			Type:        m.Type,
			ItemID:      m.ItemID,
			OutputIndex: m.OutputIndex,
		}
		s.pending = append(s.pending, e)
	case EventItemAdded, EventItemDone:
		if m.Item == nil || m.Item.Type != ItemMcpApprovalRequest {
			return nil
		}
		if m.Item.ID == "" || m.Item.ServerLabel == "" || m.Item.Name == "" {
			return errors.New("invalid realtime MCP approval request")
		}
		e.ItemID = m.Item.ID
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &MCPApprovalRequestEvent{
			Type:              m.Type,
			ApprovalRequestID: m.Item.ID,
			ServerLabel:       m.Item.ServerLabel,
			Name:              m.Item.Name,
			Arguments:         m.Item.Arguments,
		}
		s.pending = append(s.pending, e)
	case EventError, EventInputTranscriptFailed:
		if m.Error == nil {
			return errors.New("realtime error event omitted error")
		}
		if len(m.Error.Code) > 128 || len(m.Error.EventID) > 256 {
			return errors.New("realtime error correlation exceeds limit")
		}
		if s.cancelEventID != "" && m.Error.EventID == s.cancelEventID {
			s.cancelNext = false
			s.cancelEventID = ""
			if s.peer != nil && m.Error.Code == "response_cancel_not_active" {
				// The cancel only had to clear audio that was still playing.
				return nil
			}
		}
		e.Kind = genai.RealtimeEventError
		e.Error = &genai.RealtimeError{Code: m.Error.Code, EventID: m.Error.EventID, Message: cmp.Or(m.Error.Message, "Realtime provider rejected an operation")}
		s.pending = append(s.pending, e)
	default:
		// Unknown events do not authorize execution. Only response.done commits a
		// complete tool batch.
	}
	return nil
}

// playbackLocked applies an output_audio_buffer event of a sideband session,
// which names the response whose audio is playing: the ones before it played in
// full.
func (s *Session) playbackLocked(m *ServerMessage) {
	if i := slices.Index(s.buffered, m.ResponseID); i >= 0 {
		s.buffered = s.buffered[i+1:]
	} else if m.Type == EventOutputAudioBufferStarted {
		s.buffered = nil
	}
	switch m.Type {
	case EventOutputAudioBufferStarted:
		s.audioOutput = true
		s.buffered = append([]string{m.ResponseID}, s.buffered...)
	case EventOutputAudioBufferCleared:
		// OpenAI dropped the rest of the audio that was playing and all the audio
		// queued behind it. A response may have finished generating, or its
		// response.done may follow.
		reported := s.interrupted
		for _, id := range append([]string{m.ResponseID}, s.buffered...) {
			if id != reported {
				s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventInterrupted, ResponseID: id})
			}
			s.interrupted = id
		}
		s.buffered = nil
	default:
	}
}

func (s *Session) toolsLocked(r *Response) error {
	calls := make([]genai.ToolCall, 0)
	for i := range r.Output {
		v := &r.Output[i]
		if v.Type != ItemFunctionCall {
			continue
		}
		c, err := s.calls.Admit(calls, v.CallID, v.Name, v.Arguments)
		if err != nil {
			return err
		}
		calls = append(calls, c)
	}
	if len(calls) != 0 {
		s.calls.Commit(calls, r.ID)
		s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventContentToolCalls, ResponseID: r.ID, Content: genai.RealtimeContent{ToolCalls: calls}})
	}
	return nil
}

func acceptSetup(want, got *SessionConfig, info *genai.RealtimeSessionInfo) error {
	if got.ID != info.ID || got.Type != SessionRealtime {
		return errors.New("realtime acknowledgement changed session identity")
	}
	if got.Audio.Input.Format != want.Audio.Input.Format || got.Audio.Output.Format != want.Audio.Output.Format {
		return errors.New("realtime provider did not accept PCM24 audio formats")
	}
	if len(got.OutputModalities) != 1 || got.OutputModalities[0] != want.OutputModalities[0] {
		return errors.New("realtime provider did not accept output modality")
	}
	if want.Audio.Input.TurnDetection == nil {
		if got.Audio.Input.TurnDetection != nil {
			return errors.New("realtime provider did not disable turn detection")
		}
	} else if err := want.Audio.Input.TurnDetection.accept(got.Audio.Input.TurnDetection); err != nil {
		return err
	}
	if want.Audio.Input.NoiseReduction != nil {
		if err := want.Audio.Input.NoiseReduction.accept(got.Audio.Input.NoiseReduction); err != nil {
			return err
		}
	}
	if (want.Audio.Input.Transcription == nil) != (got.Audio.Input.Transcription == nil) {
		return errors.New("realtime provider did not accept transcription enablement")
	}
	if w := want.Audio.Input.Transcription; w != nil {
		g := got.Audio.Input.Transcription
		if g.Model != w.Model || g.Language != w.Language || (w.Prompt != "" && g.Prompt != w.Prompt) || (w.Delay != "" && g.Delay != w.Delay) || (len(w.Languages) != 0 && !slices.Equal(g.Languages, w.Languages)) || (len(w.Keywords) != 0 && !slices.Equal(g.Keywords, w.Keywords)) {
			return errors.New("realtime provider did not accept input transcription")
		}
	}
	if want.MaxOutputTokens != (MaxOutputTokens{}) && want.MaxOutputTokens != got.MaxOutputTokens {
		return errors.New("realtime provider did not accept output token limit")
	}
	if w := want.Truncation; w != nil {
		g := got.Truncation
		if g == nil || g.Strategy != w.Strategy || g.Ratio != w.Ratio || (w.PostInstructionsTokens != 0 && g.PostInstructionsTokens != w.PostInstructionsTokens) {
			return errors.New("realtime provider did not accept truncation")
		}
	}
	if want.Reasoning != nil && (got.Reasoning == nil || got.Reasoning.Effort != want.Reasoning.Effort) {
		return errors.New("realtime provider did not accept reasoning effort")
	}
	if want.Audio.Output.Voice != (Voice{}) && want.Audio.Output.Voice != got.Audio.Output.Voice {
		return errors.New("realtime provider did not accept voice")
	}
	if want.Audio.Output.Speed != nil && (got.Audio.Output.Speed == nil || *got.Audio.Output.Speed != *want.Audio.Output.Speed) {
		return errors.New("realtime provider did not accept audio output speed")
	}
	if want.ParallelToolCalls != nil && got.ParallelToolCalls != nil && *got.ParallelToolCalls != *want.ParallelToolCalls {
		return errors.New("realtime provider did not accept parallel tool calls")
	}
	if got.Instructions != want.Instructions {
		return errors.New("realtime provider did not accept instructions")
	}
	if err := acceptTools(want.Tools, got.Tools); err != nil {
		return err
	}
	*info = want.info(info.ID)
	return nil
}

func acceptTools(want, got []Tool) error {
	if len(got) != len(want) {
		return errors.New("realtime provider did not accept tool declarations")
	}
	for i := range want {
		if got[i].Type != want[i].Type {
			return errors.New("realtime provider did not accept tools")
		}
		switch want[i].Type {
		case ToolFunction:
			if got[i].Name != want[i].Name || got[i].Description != want[i].Description {
				return errors.New("realtime provider did not accept tools")
			}
			a, err := parseSchema(got[i].Parameters)
			if err != nil {
				return errors.New("realtime provider acknowledged invalid tool schema")
			}
			b, err := parseSchema(want[i].Parameters)
			if err != nil || !reflect.DeepEqual(a, b) {
				return errors.New("realtime provider did not accept tool schemas")
			}
		case ToolMCP:
			if got[i].ServerLabel != want[i].ServerLabel || got[i].ServerURL != want[i].ServerURL || got[i].ConnectorID != want[i].ConnectorID {
				return errors.New("realtime provider did not accept MCP tools")
			}
		default:
			return errors.New("realtime provider did not accept tools")
		}
	}
	return nil
}

// decimalNumber is a canonical decimal value, independent of JSON spelling.
// Keeping its exponent as text avoids expanding a short number like 1e999999999.
type decimalNumber struct {
	negative    bool
	coefficient string
	exponent    string
}

func parseSchema(b []byte) (any, error) {
	var v any
	if err := json.Unmarshal(b, &v, internal.RawNumbers); err != nil {
		return nil, err
	}
	return normalizeSchema(v)
}

func normalizeSchema(v any) (any, error) {
	switch x := v.(type) {
	case jsontext.Value:
		s := string(x)
		negative := strings.HasPrefix(s, "-")
		s = strings.TrimPrefix(s, "-")
		exp := "0"
		if i := strings.IndexAny(s, "eE"); i >= 0 {
			s, exp = s[:i], s[i+1:]
		}
		integer, fraction, _ := strings.Cut(s, ".")
		coefficient := strings.TrimLeft(integer+fraction, "0")
		trimmed := strings.TrimRight(coefficient, "0")
		if trimmed == "" {
			return decimalNumber{}, nil
		}
		var exponent big.Int
		if _, ok := exponent.SetString(exp, 10); !ok {
			return nil, errors.New("invalid JSON number exponent")
		}
		shift := len(coefficient) - len(trimmed) - len(fraction)
		exponent.Add(&exponent, big.NewInt(int64(shift)))
		return decimalNumber{negative: negative, coefficient: trimmed, exponent: exponent.String()}, nil
	case []any:
		for i := range x {
			n, err := normalizeSchema(x[i])
			if err != nil {
				return nil, err
			}
			x[i] = n
		}
	case map[string]any:
		for k, v := range x {
			n, err := normalizeSchema(v)
			if err != nil {
				return nil, err
			}
			x[k] = n
		}
	default:
	}
	return v, nil
}

func (s *Session) updateLocked(u *genai.RealtimeUpdate) (*SessionUpdateMessage, []string, error) {
	var options []string
	c := &s.info.Capabilities.Update
	if u.Instructions != nil && !c.Instructions {
		options = append(options, "RealtimeUpdate.Instructions")
	}
	if u.Tools != nil && !c.Tools {
		options = append(options, "RealtimeUpdate.Tools")
	}
	if u.ToolChoice != nil {
		if *u.ToolChoice == genai.ToolCallRequired {
			if !c.ToolChoiceRequired {
				options = append(options, "RealtimeUpdate.ToolChoice")
			}
		} else if !c.ToolChoice {
			options = append(options, "RealtimeUpdate.ToolChoice")
		}
	}
	if u.MaxOutputTokens != nil && !c.MaxOutputTokens {
		options = append(options, "RealtimeUpdate.MaxOutputTokens")
	}
	if u.OutputModalities != nil && !c.OutputModalities {
		options = append(options, "RealtimeUpdate.OutputModalities")
	}
	if u.TurnDetection != nil && !c.TurnDetection {
		options = append(options, "RealtimeUpdate.TurnDetection")
	}
	if u.Voice != nil && !c.VoiceBeforeOutput {
		options = append(options, "RealtimeUpdate.Voice")
	}
	if len(options) != 0 {
		return nil, nil, &base.ErrNotSupported{Options: options}
	}
	upd := &SessionUpdate{}
	var names []string
	if u.Instructions != nil {
		upd.Instructions = u.Instructions
	}
	if u.Tools != nil {
		var tools ToolList
		if err := tools.Init(*u.Tools); err != nil {
			return nil, nil, err
		}
		upd.Tools = tools
		names = tools.Names()
	}
	if u.ToolChoice != nil {
		upd.ToolChoice = toolChoiceFromPortable(*u.ToolChoice)
	}
	if u.MaxOutputTokens != nil {
		upd.MaxOutputTokens = MaxOutputTokens{Value: *u.MaxOutputTokens}
	}
	if u.OutputModalities != nil {
		if len(*u.OutputModalities) != 1 {
			return nil, nil, errors.New("OpenAI realtime accepts one output modality")
		}
		upd.OutputModalities = Modalities(*u.OutputModalities)
	}
	if u.TurnDetection != nil {
		upd.Audio.Input.TurnDetection.Set = true
		if *u.TurnDetection == genai.RealtimeTurnServer {
			upd.Audio.Input.TurnDetection.Value = defaultServerVAD()
		}
	}
	if u.Voice != nil {
		if s.audioOutput {
			return nil, nil, errors.New("OpenAI realtime voice cannot change after audio output")
		}
		upd.Audio.Output.Voice = &Voice{Name: *u.Voice}
	}
	return &SessionUpdateMessage{Type: EventSessionUpdate, Session: upd}, names, nil
}
