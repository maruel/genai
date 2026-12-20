// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenAI GPT-Live full-duplex sessions over /v1/live/sessions.

package openairesponses

import (
	"cmp"
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
	"github.com/maruel/genai/providers/openaibase"
)

// Bounds on tool correlation state and on one inbound wire message.
const (
	maxTools        = 1024
	maxToolHistory  = 4096
	maxMessageBytes = 16 << 20
)

// PCM16 rates a Live WebSocket accepts.
const (
	liveRate    = 24000
	liveLowRate = 16000
)

// liveTextAppendBytes bounds the content of one session.instructions.append or
// session.thinking.append. OpenAI's tokenizers are byte-level BPE, where every
// token covers at least one byte, so 500 bytes stay within 500 tokens.
//
// The live package of openai-go v4.14.0 documents these text limits and
// enforces none; it does not split text:
//   - session.start instructions: 16,384 client-supplied tokens, immutable
//     after startup.
//   - session.start input: at most 128 text messages and a rendered-token
//     limit, 8,192 by default.
//   - session.instructions.append, session.thinking.append and
//     session.commentary.append content: 500 tokens each.
//
// Splitting text across appends is this package's choice.
//
// TODO: Raise the bound toward 500 tokens with an estimate that cannot exceed
// the limit, such as an o200k_base token count. Measured on gpt-live-1.2 with
// 13 KB of English task context, 3.6 bytes per token: 1,700-byte appends
// (about 478 tokens) were accepted and acknowledged by 16.6 s, against 22.3 s
// for 500-byte appends. A byte-ratio estimate is unsafe: 1,700 bytes of CJK
// text is about 566 tokens. Done when appends of dense and sparse text both
// stay accepted and 13 KB of English context is acknowledged sooner.
const liveTextAppendBytes = 500

// liveKeepaliveTick paces the silence a [LiveSession] streams while the caller
// sends no audio.
const liveKeepaliveTick = 100 * time.Millisecond

// maxLiveKeepaliveTicks bounds the silence one keepalive catches up after a
// stall.
const maxLiveKeepaliveTicks = 5

// LiveKeepaliveEventID is the event_id of the silent
// session.input_audio.append commands a [LiveSession] sends while the caller
// sends no audio, so recorders can tell them from caller audio.
const LiveKeepaliveEventID = "keepalive"

// isLiveModel reports whether model is a GPT-Live conversation model, which
// /v1/realtime rejects. Transcription models such as gpt-live-transcribe stay
// on /v1/realtime.
func isLiveModel(model string) bool {
	return strings.HasPrefix(model, "gpt-live-") && !strings.Contains(model, "transcribe")
}

// unsupportedLiveOptions names the [openaibase.RealtimeOption] fields Live cannot
// honor.
func unsupportedLiveOptions(o *openaibase.RealtimeOption) []string {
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

// liveSetup is a validated GPT-Live configuration.
type liveSetup struct {
	session LiveSessionConfig
	// opt holds the provider option with defaults applied.
	opt openaibase.RealtimeOption
	// names are the declared tool names; tools reports any.
	names []string
	tools bool
}

// liveToolInstructions appends the backend capabilities to the Live
// instructions. GPT-Live does not see the backend tools; per
// https://developers.openai.com/api/docs/guides/live-prompting it decides
// what to hand off from the capabilities its instructions list.
func liveToolInstructions(instructions string, tools []genai.RealtimeTool) string {
	var b strings.Builder
	if instructions != "" {
		b.WriteString(instructions)
		b.WriteString("\n\n")
	}
	b.WriteString("Backend tools:\n")
	for i := range tools {
		b.WriteString("- ")
		b.WriteString(tools[i].Name)
		b.WriteString(": ")
		b.WriteString(tools[i].Description)
		b.WriteString("\n")
	}
	b.WriteString("Delegate to the backend when the user asks for anything these tools provide.\nDelegate to the backend before giving an answer that depends on backend work. Do not guess the result while waiting.")
	return b.String()
}

// LiveSession owns an OpenAI GPT-Live session and its WebSocket connection.
// [Client.ConnectRealtime] opens one for a GPT-Live model. [LivePeer.Session]
// opens one over the sideband of a WebRTC session; see [LivePeer] for how it
// differs.
//
// OpenAI-specific behavior:
//   - Audio appends PCM16 at Info().InputFormat. Commit, and Generate with
//     audio, are [base.ErrNotSupported].
//   - Text with Generate sends session.instructions.append, which prompts the
//     model; Text without Generate sends session.thinking.append, silent
//     context that can shape later speech. Both are general session context
//     limited to 500 tokens per command, so longer Text is split into
//     consecutive commands of at most 500 bytes, preferably at whitespace;
//     with Generate, only the last is session.instructions.append. Generate
//     without Text is [base.ErrNotSupported]. Observed 2026-12-18 on
//     gpt-live-1.2: 13 KB of context, 3,655 o200k tokens, was acknowledged
//     over 22 s of streamed audio as 28 appends of 500 bytes, and over 17 s
//     as 9 appends of 1,700 bytes, before the reply started.
//   - The backend's function calls arrive as one
//     [genai.RealtimeEventContentToolCalls] batch per completed backend
//     response; ResponseID is that response. A failed or incomplete response
//     never authorizes its calls and is a [genai.RealtimeEventError], as is a
//     backend error event. Other backend events are [*ResponseEventMessage]
//     provider events: the Live model, not the backend, speaks to the user.
//   - ToolResults must answer one complete batch. Each result is a
//     response.item.create, followed by response.create to resume the backend.
//     The Live model keeps talking while calls are pending and nothing cancels
//     them, so [genai.RealtimeTool.Async] and [genai.RealtimeTool.ReadOnly]
//     change nothing and [genai.RealtimeEventToolCallsCancelled] never occurs.
//     Sessions retain at most 1024 pending calls and 4096 historical call IDs.
//   - Documents, [genai.RealtimeCancel], [genai.RealtimeTruncate] and
//     [genai.RealtimeUpdate] are [base.ErrNotSupported].
//   - Transcripts are deltas only; Live sends no completed transcript.
//   - error events are recoverable [genai.RealtimeEventError] events carrying
//     the server's code and message.
//   - session.usage.updated is a [genai.RealtimeEventUsage] whose
//     SessionSeconds is the billed duration since the previous one; Live
//     reports no tokens. session.closed is preceded by a usage event for the
//     seconds billed after the last update, when there are any.
//   - session.closed and info are provider events with their wire payloads;
//     the session.closed Usage is the session total. Other recognized events,
//     such as append acknowledgments, are [LiveEvent]. Unknown events are
//     skipped.
//   - After session.closed, Receive ends with [io.EOF] and Send fails with
//     [io.EOF].
//   - Close sends session.close, which ends the session and its billing. While
//     a Receive is running, Close waits up to the ping timeout for it to read
//     the session.closed that answers; Receive then yields the usage billed
//     since the last update and session.closed. Close then
//     performs the WebSocket close handshake, which discards later messages.
//     Cancelling the Receive context closes the connection first, so Close
//     then sends nothing: call Close before cancelling it.
type LiveSession struct {
	ws          *realtime.Conn
	info        genai.RealtimeSessionInfo // Immutable after setup.
	pingTimeout time.Duration
	wg          sync.WaitGroup
	sendMu      chan struct{}
	// lastAudio is the last input audio write, owned under sendMu.
	lastAudio time.Time
	// closed is set by Receive once session.closed arrives; ended is closed
	// then.
	closed atomic.Bool
	ended  chan struct{}
	// receiving counts the running Receive iterations.
	receiving atomic.Int32

	// peer marks a sideband session, whose media the WebRTC client carries.
	peer bool
	// seen holds the recent event IDs of a sideband, which replays the
	// events of the 3 s before it attached. Owned by the Receive goroutine.
	seen *eventIDs

	mu sync.Mutex
	// batches holds the open batch of each delegation until its backend
	// response ends. calls bounds them together.
	batches map[string][]genai.ToolCall
	calls   realtime.ToolCalls
	// seconds is the cumulative billed duration last reported.
	seconds float64
}

// newLiveSession returns a session over ws whose backend may call the tools
// in names.
func newLiveSession(ws *realtime.Conn, pingTimeout time.Duration, names []string) *LiveSession {
	return &LiveSession{ws: ws, pingTimeout: pingTimeout, sendMu: make(chan struct{}, 1), ended: make(chan struct{}), batches: map[string][]genai.ToolCall{}, calls: realtime.NewToolCalls(names, maxTools, maxToolHistory)}
}

// Info implements [genai.RealtimeSession].
func (s *LiveSession) Info() genai.RealtimeSessionInfo { return s.info }

// Close implements [io.Closer].
func (s *LiveSession) Close() error {
	if s.ws.Err() == nil && !s.closed.Load() {
		ctx, cancel := context.WithTimeout(context.Background(), s.pingTimeout)
		// Best effort: the server may already be gone, and the session ends anyway.
		if s.ws.Write(ctx, []byte(`{"type":"`+string(LiveEventSessionClose)+`"}`)) == nil && s.receiving.Load() != 0 {
			select {
			case <-s.ended:
			case <-s.ws.Done():
			case <-ctx.Done():
			}
		}
		cancel()
	}
	// The handshake makes the server read session.close before the close.
	err := s.ws.Shutdown()
	s.wg.Wait()
	return err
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
	var msgs []any
	var opt string
	if v, ok := in.(genai.RealtimeInputContent); ok && v.ToolResults != nil {
		return s.sendToolResults(ctx, v.ToolResults)
	}
	switch v := in.(type) {
	case genai.RealtimeInputContent:
		switch {
		case v.Commit:
			opt = "RealtimeInputContent.Commit"
		case v.Audio != nil && s.peer:
			opt = "RealtimeInputContent.Audio"
		case v.Audio != nil:
			if v.Generate {
				opt = "RealtimeInputContent.Generate"
			}
			msgs = append(msgs, &LiveAudioAppendMessage{Type: LiveEventInputAudioAppend, Audio: v.Audio})
		case !v.Doc.IsZero():
			opt = "RealtimeInputContent.Doc"
		case v.Text == "":
			opt = "RealtimeInputContent.Generate"
		default:
			for text := v.Text; text != ""; {
				n := liveTextCut(text)
				t := LiveEventThinkingAppend
				if v.Generate && n == len(text) {
					t = LiveEventInstructionsAppend
				}
				msgs = append(msgs, &LiveTextAppendMessage{Type: t, Content: text[:n]})
				text = text[n:]
			}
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
	frames := make([][]byte, len(msgs))
	for i, m := range msgs {
		b, err := json.Marshal(m, internal.JSONMarshalOptions)
		if err != nil {
			return err
		}
		frames[i] = b
	}
	// Split text goes out uninterrupted. A partial write failure is terminal.
	select {
	case s.sendMu <- struct{}{}:
		defer func() { <-s.sendMu }()
	case <-ctx.Done():
		return ctx.Err()
	case <-s.ws.Done():
		return s.ws.Err()
	}
	for _, b := range frames {
		if err := s.ws.Write(ctx, b); err != nil {
			return err
		}
	}
	if v, ok := in.(genai.RealtimeInputContent); ok && v.Audio != nil {
		s.lastAudio = time.Now()
	}
	return nil
}

// liveTextCut returns the length of the first text append of text: at most
// liveTextAppendBytes on a UTF-8 boundary, after the last whitespace of its
// second half when there is one.
func liveTextCut(text string) int {
	if len(text) <= liveTextAppendBytes {
		return len(text)
	}
	n := liveTextAppendBytes
	for !utf8.RuneStart(text[n]) {
		n--
	}
	if i := strings.LastIndexAny(text[liveTextAppendBytes/2:n], " \n\t"); i != -1 {
		return liveTextAppendBytes/2 + i + 1
	}
	return n
}

// Receive implements [genai.RealtimeSession].
func (s *LiveSession) Receive(ctx context.Context) iter.Seq2[genai.RealtimeEvent, error] {
	return func(yield func(genai.RealtimeEvent, error) bool) {
		s.receiving.Add(1)
		defer s.receiving.Add(-1)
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
			if m, closed := e.ProviderEvent.(*LiveSessionClosedMessage); closed {
				if d := s.billed(m.Usage.Seconds); d > 0 && !yield(genai.RealtimeEvent{Kind: genai.RealtimeEventUsage, Usage: &genai.Usage{SessionSeconds: d}}, nil) {
					return
				}
			}
			if ok && !yield(e, nil) {
				return
			}
		}
	}
}

// billed records the cumulative billed duration total and returns the
// seconds added since the previous report.
func (s *LiveSession) billed(total float64) float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	d := max(total-s.seconds, 0)
	s.seconds = max(s.seconds, total)
	return d
}

// keepalive streams silence while the caller sends no audio, until the
// connection ends or the server closes the session. A keepalive write failure
// terminates the connection.
func (s *LiveSession) keepalive(ctx context.Context, frame []byte) {
	t := time.NewTicker(liveKeepaliveTick)
	defer t.Stop()
	for {
		select {
		case <-s.ws.Done():
			return
		case <-t.C:
		}
		if s.closed.Load() {
			return
		}
		select {
		case s.sendMu <- struct{}{}:
		default:
			// The caller is sending.
			continue
		}
		gap := time.Since(s.lastAudio)
		var err error
		if gap >= liveKeepaliveTick*3/2 {
			wctx, cancel := context.WithTimeout(ctx, s.pingTimeout)
			for range min(int(gap/liveKeepaliveTick), maxLiveKeepaliveTicks) {
				if err = s.ws.Write(wctx, frame); err != nil {
					break
				}
			}
			cancel()
			s.lastAudio = time.Now()
		}
		<-s.sendMu
		if err != nil {
			return
		}
	}
}

// sendToolResults answers one complete batch, then resumes the backend.
func (s *LiveSession) sendToolResults(ctx context.Context, results []genai.ToolCallResult) error {
	if !s.info.Capabilities.ToolResults {
		return fmt.Errorf("OpenAI Live: %w", &base.ErrNotSupported{Options: []string{"RealtimeInputContent.ToolResults"}})
	}
	if s.closed.Load() {
		return io.EOF
	}
	select {
	case s.sendMu <- struct{}{}:
		defer func() { <-s.sendMu }()
	case <-ctx.Done():
		return ctx.Err()
	case <-s.ws.Done():
		return s.ws.Err()
	}
	s.mu.Lock()
	order, err := s.calls.Match(results)
	s.mu.Unlock()
	if err != nil {
		return err
	}
	frames := make([][]byte, len(results)+1)
	for i := range results {
		r := &results[i]
		// Send the results in call order.
		m := LiveResponseItemCreateMessage{Type: LiveEventResponseItemCreate, Item: LiveFunctionCallOutput{Type: openaibase.ItemFunctionOutput, CallID: r.ID, Output: r.Result}}
		b, err := json.Marshal(&m, internal.JSONMarshalOptions)
		if err != nil {
			return err
		}
		frames[order[i]] = b
	}
	b, err := json.Marshal(&LiveResponseCreateMessage{Type: LiveEventResponseCreate}, internal.JSONMarshalOptions)
	if err != nil {
		return err
	}
	frames[len(results)] = b
	// A partial write failure is terminal and never retried.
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

// translate maps one server message. ok is false for skipped messages.
func (s *LiveSession) translate(b []byte) (genai.RealtimeEvent, bool, error) {
	var env liveEnvelope
	if err := json.Unmarshal(b, &env); err != nil || env.Type == "" {
		return genai.RealtimeEvent{}, false, errors.New("invalid OpenAI Live event payload")
	}
	if s.seen != nil && env.EventID != "" && !s.seen.add(env.EventID) {
		return genai.RealtimeEvent{}, false, nil
	}
	e := genai.RealtimeEvent{}
	switch env.Type {
	case LiveEventOutputAudioDelta, LiveEventInputAudioAppend:
		if s.peer {
			// The sideband reflects the WebRTC audio, without event IDs.
			return e, false, nil
		}
		if env.Type == LiveEventInputAudioAppend {
			e.Kind = genai.RealtimeEventProvider
			e.ProviderEvent = &LiveEvent{Type: env.Type, ClientEventID: env.ClientEventID}
			break
		}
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
		m := &LiveUsageUpdatedMessage{}
		if err := internal.UnmarshalJSON(b, m); err != nil {
			return e, false, fmt.Errorf("invalid OpenAI Live usage: %w", err)
		}
		e.Kind = genai.RealtimeEventUsage
		e.Usage = &genai.Usage{SessionSeconds: s.billed(m.Usage.Seconds)}
	case LiveEventSessionClosed:
		m := &LiveSessionClosedMessage{}
		if err := internal.UnmarshalJSON(b, m); err != nil {
			return e, false, fmt.Errorf("invalid OpenAI Live session closure: %w", err)
		}
		if s.closed.CompareAndSwap(false, true) {
			close(s.ended)
		}
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = m
	case LiveEventInfo:
		m := &LiveInfoMessage{}
		if err := internal.UnmarshalJSON(b, m); err != nil {
			return e, false, fmt.Errorf("invalid OpenAI Live info: %w", err)
		}
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = m
	case LiveEventResponse:
		m := &LiveResponseEventMessage{}
		if err := internal.UnmarshalJSON(b, m); err != nil {
			return e, false, fmt.Errorf("invalid OpenAI Live response event: %w", err)
		}
		return s.translateResponse(m)
	case LiveEventCommentaryAppended, LiveEventDecision, LiveEventDecisionItemCreated, LiveEventDecisionItemDeleted,
		LiveEventDelegationCreated, LiveEventInputAudioMuted, LiveEventInputAudioUnmuted,
		LiveEventInstructionsAppended, LiveEventOutputAudioFixturePlayed, LiveEventOutputAudioFixturePlaying,
		LiveEventSessionPaused, LiveEventSessionResumed, LiveEventSessionStarted, LiveEventSessionUpdated,
		LiveEventThinkingAppended, LiveEventTransportAnswered, LiveEventTransportDTMFReceived,
		LiveEventTransportDTMFSend, LiveEventTransportDTMFSent, LiveEventTransportFailed, LiveEventTransportRinging:
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &LiveEvent{Type: env.Type, ClientEventID: env.ClientEventID}
	default:
		return e, false, nil
	}
	return e, true, nil
}

// translateResponse maps a nested backend event. Function calls accumulate per
// delegation and are emitted as one batch when the backend response completes.
func (s *LiveSession) translateResponse(m *LiveResponseEventMessage) (genai.RealtimeEvent, bool, error) {
	e := genai.RealtimeEvent{Kind: genai.RealtimeEventProvider, ProviderEvent: m}
	var n ResponseStreamChunkResponse
	if err := internal.UnmarshalJSON(m.Event, &n); err != nil {
		return e, false, fmt.Errorf("decode OpenAI Live nested response event: %w", err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	switch n.Type {
	case ResponseOutputItemDone:
		if n.Item.Type != MessageFunctionCall {
			break
		}
		batch := s.batches[m.DelegationID]
		c, err := s.calls.Admit(batch, n.Item.CallID, n.Item.Name, n.Item.Arguments.Text)
		if err != nil {
			return e, false, err
		}
		s.batches[m.DelegationID] = append(batch, c)
	case ResponseCompleted:
		calls := s.batches[m.DelegationID]
		delete(s.batches, m.DelegationID)
		if len(calls) == 0 {
			break
		}
		if n.Response.ID == "" || len(n.Response.ID) > 256 {
			return e, false, errors.New("invalid OpenAI Live nested response")
		}
		s.calls.Commit(calls, n.Response.ID)
		return genai.RealtimeEvent{Kind: genai.RealtimeEventContentToolCalls, ResponseID: n.Response.ID, Content: genai.RealtimeContent{ToolCalls: calls}}, true, nil
	case ResponseFailed, ResponseIncomplete:
		s.calls.Discard(s.batches[m.DelegationID])
		delete(s.batches, m.DelegationID)
		re := &genai.RealtimeError{Code: string(n.Type), Message: "OpenAI Live backend response did not complete"}
		if f := n.Response.Error; f.Code != "" || f.Message != "" {
			re.Code, re.Message = f.Code, f.Message
		}
		return genai.RealtimeEvent{Kind: genai.RealtimeEventError, ResponseID: n.Response.ID, Error: re}, true, nil
	case ResponseError:
		s.calls.Discard(s.batches[m.DelegationID])
		delete(s.batches, m.DelegationID)
		return genai.RealtimeEvent{Kind: genai.RealtimeEventError, Error: &genai.RealtimeError{Code: cmp.Or(n.ErrorVal.Code, n.Code), Message: n.ErrorVal.Message}}, true, nil
	default:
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
			if got.Audio.Format != (openaibase.AudioFormat{}) && got.Audio.Format != want.Audio.Format {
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

// liveEnvelope holds the fields every Live server event shares.
type liveEnvelope struct {
	Type          LiveEventType `json:"type"`
	EventID       string        `json:"event_id"`
	ClientEventID string        `json:"client_event_id"`
}

// eventIDs remembers the most recent event IDs, up to its capacity.
type eventIDs struct {
	ring []string
	next int
	set  map[string]struct{}
}

func newEventIDs(n int) *eventIDs {
	return &eventIDs{ring: make([]string, n), set: make(map[string]struct{}, n)}
}

// add records id and reports whether it was new.
func (e *eventIDs) add(id string) bool {
	if _, ok := e.set[id]; ok {
		return false
	}
	delete(e.set, e.ring[e.next])
	e.ring[e.next] = id
	e.set[id] = struct{}{}
	e.next = (e.next + 1) % len(e.ring)
	return true
}

var _ genai.RealtimeSession = (*LiveSession)(nil)
