// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Gemini Live Interactions sessions for full-duplex models.

package gemini

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"iter"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
)

// liveInteractionsEndpoint is the Live Interactions WebSocket URL.
const liveInteractionsEndpoint = "wss://generativelanguage.googleapis.com/v1beta/interactions/live"

// liveInteractionInputRate is the PCM16 rate of duplex input audio, the
// default of [LiveInteractionAudioConfig].InputStream.
const liveInteractionInputRate = 16000

// keepaliveTick paces the silence a [LiveInteractionSession] streams while the
// caller sends no audio. Google recommends 100 to 500 ms chunks:
// https://aistudio.google.com/docs/live-api/duplex
const keepaliveTick = 100 * time.Millisecond

// maxKeepaliveTicks bounds the silence one keepalive catches up after a stall.
const maxKeepaliveTicks = 5

// maxOpenTranscripts bounds the transcripts started and not yet stopped.
const maxOpenTranscripts = 64

// isLiveInteractionModel reports whether model is served only through Live
// Interactions. BidiGenerateContent closes with status 1007 for these models.
func isLiveInteractionModel(model string) bool {
	return strings.HasPrefix(strings.TrimPrefix(model, "models/"), "gemini-live-duplex")
}

// LiveInteractionSession is the concrete session [Client.ConnectRealtime]
// returns for a full-duplex model such as gemini-live-duplex-1. It implements
// the portable session contract over Live Interactions:
// https://aistudio.google.com/docs/live-api/live-interactions
//
// Provider-specific behavior, per https://aistudio.google.com/docs/live-api/duplex
// unless marked as observed:
//   - Input is PCM16 at 16 kHz and output is PCM16 at 24 kHz. The model rejects
//     text. A Doc holding an image is sent as one video frame: stream video as
//     successive frames. Observed 2026-12-18: video files are rejected, and the
//     model answers a frame only when the conversation asks about it. Generate
//     is advisory for frames as for audio.
//   - The model expects input audio without gaps, and paces its output on it.
//     Observed 2026-12-18: output stalled when input stopped. The session sends
//     100 ms of silence each 100 ms while the caller sends no audio for longer
//     than 150 ms, so a caller may send speech only.
//   - Output audio is continuous: silence follows speech.
//   - The session reports [genai.RealtimeTurnDuplex] with
//     [genai.RealtimeCapabilities.TurnEvents]: the model decides when to speak,
//     and the interaction status marks turn ends. Commit, cancellation,
//     truncation and runtime updates are unsupported.
//   - A turn starts at status in_progress or at a model transcript, whichever
//     comes first. Its end, at status idle or requires_action, emits
//     GenerationDone then TurnDone. Its
//     response ID is adapter-local and covers output audio, output transcripts
//     and tool calls; silence between turns has none.
//   - Input and output transcripts always arrive. Interim transcript deltas are
//     dropped; committed deltas are followed by the full text with Final set.
//   - All tool calls are non-blocking whatever [genai.RealtimeTool.Async] is:
//     the turn ends at requires_action and the result starts a new one.
//   - Usage arrives as cumulative snapshots that may omit counters. Each usage
//     event carries the growth since the previous one, without a response ID.
//     Observed 2026-12-21: every counter restarts when the interaction gets a
//     new connection; snapshots come about every 15 s, at some turn changes, and
//     after interaction.disconnect or interaction.complete. The usage since the
//     last snapshot of a connection dropped without either is never reported.
//   - The interaction outlives its connection. With
//     [RealtimeOption].SessionResumption, the session first emits a
//     [*Resumption] whose Handle is the interaction ID, and Close detaches with
//     interaction.disconnect. [Client.ConnectRealtime] with that ResumeHandle
//     attaches a new session with interaction.connect; creation options are
//     fixed by then and ignored, except that tools enable ToolResults. Pass
//     calls still awaiting a result in ResumeToolCalls. Observed 2026-12-18:
//     a store=false interaction kept its context and accepted a pending call's
//     result across a reconnection. A resumed connection continues audio and
//     transcripts already started, without restating a transcript's source,
//     and the model may answer a pending call with the status staying idle. The
//     session treats a continued transcript as model output that starts a
//     response: observed 2026-12-18, the answer to a call issued before the
//     reconnection continued the model transcript of that call. How long a
//     detached interaction stays resumable is undocumented.
//   - interaction.requires_reconnection is a [*GoAway] provider event, after
//     which the server closes the connection. The session does not reconnect.
//   - Close sends interaction.complete, which ends the interaction and its
//     billing. While a Receive is running, Close waits up to the ping timeout
//     for it to yield the usage of the interaction.completed that answers. A
//     resumable session detaches instead; call
//     [LiveInteractionSession.Complete] before Close to end it.
//   - After interaction.completed or interaction.cancelled, Receive ends with
//     [io.EOF].
//
// [LivePeer.Session] returns one that runs over a relayed WebRTC data channel
// instead; [LivePeer] lists the differences.
type LiveInteractionSession struct {
	conn        realtime.Transport
	info        genai.RealtimeSessionInfo
	pingTimeout time.Duration
	wg          sync.WaitGroup

	receivers realtime.Receivers

	// Receiver-owned state, bounded by the frame limit and maxOpenTranscripts.
	pending []genai.RealtimeEvent
	// finished reports that the interaction ended.
	finished       bool
	transcripts    map[string]*liveTranscript
	responseID     string
	nextResponseID uint64
	// usage is the highest snapshot of the current connection seen per counter.
	usage genai.Usage

	sendMu chan struct{}
	// lastAudio is the last input audio write, owned under sendMu.
	lastAudio time.Time

	toolMu sync.Mutex
	// tools maps pending call IDs to their function name.
	tools map[string]string

	// resumable makes Close detach instead of completing the interaction.
	resumable bool
	// resumed means a connection may join the interaction mid-stream: it
	// started on an earlier connection, or the session is a peer's, whose media
	// may reconnect.
	resumed bool
	// completed records that Complete sent interaction.complete.
	completed atomic.Bool
}

// Info implements [genai.RealtimeSession].
func (s *LiveInteractionSession) Info() genai.RealtimeSessionInfo { return s.info }

// Close implements [io.Closer]. It first completes the interaction and waits
// for a running Receive to yield its final usage, or sends
// interaction.disconnect for a resumable session that Complete did not end. A
// connection that already failed skips it. It then performs the WebSocket close
// handshake, which waits up to 5 seconds for the server's close, or stops using
// a peer's relay.
func (s *LiveInteractionSession) Close() error {
	if s.conn.Err() == nil {
		ctx, cancel := context.WithTimeout(context.Background(), s.pingTimeout)
		// Best effort: the server may already be gone, and the session ends anyway.
		switch {
		case s.completed.Load() || !s.resumable && s.Complete(ctx) == nil:
			s.receivers.Wait(ctx)
		case s.resumable:
			_ = s.conn.Write(ctx, []byte(`{"event_type":"`+string(LiveInteractionDisconnect)+`"}`))
		}
		cancel()
	}
	// The handshake makes the server read the event above before the close.
	err := s.conn.Shutdown()
	s.wg.Wait()
	return err
}

// Complete ends the interaction and its billing. The server answers with the
// final usage; call Close afterwards. A resumable session needs it, since its
// Close only detaches.
func (s *LiveInteractionSession) Complete(ctx context.Context) error {
	if err := realtime.WriteRaw(ctx, s.conn, s.sendMu, []byte(`{"event_type":"`+string(LiveInteractionComplete)+`"}`)); err != nil {
		return err
	}
	s.completed.Store(true)
	return nil
}

// SendRaw writes one complete client event verbatim. It bypasses portable
// validation and session state tracking. The caller owns the event and any
// resulting state changes. Use [LiveInteractionSession.Send] for portable
// commands.
func (s *LiveInteractionSession) SendRaw(ctx context.Context, message []byte) error {
	return realtime.WriteRaw(ctx, s.conn, s.sendMu, message)
}

// Send implements [genai.RealtimeSession].
func (s *LiveInteractionSession) Send(ctx context.Context, in genai.RealtimeInput) error {
	if in == nil {
		return errors.New("realtime input is nil")
	}
	if err := in.Validate(); err != nil {
		return err
	}
	v, ok := in.(genai.RealtimeInputContent)
	if !ok {
		return &base.ErrNotSupported{Options: []string{internal.TypeName(in)}}
	}
	var frames [][]byte
	switch {
	case v.Commit:
		return &base.ErrNotSupported{Options: []string{"RealtimeInputContent.Commit"}}
	case v.Audio != nil && s.info.PeerMedia:
		return &base.ErrNotSupported{Options: []string{"RealtimeInputContent.Audio"}}
	case v.Audio != nil:
		// Server turn detection replies on its own; Generate is advisory.
		data, err := json.Marshal(&LiveInteractionClientEvent{EventType: LiveInteractionAudioAppend, Data: v.Audio}, internal.JSONMarshalOptions)
		if err != nil {
			return fmt.Errorf("encode Gemini Live interaction audio: %w", err)
		}
		frames = [][]byte{data}
	case v.ToolResults != nil:
		if !s.info.Capabilities.ToolResults {
			return &base.ErrNotSupported{Options: []string{"RealtimeInputContent.ToolResults"}}
		}
	case !v.Doc.IsZero():
		if v.Text != "" {
			return &base.ErrNotSupported{Options: []string{"RealtimeInputContent.Text"}}
		}
		blob, err := inlineDoc(&v.Doc, maxDocBytes)
		if err != nil {
			return err
		}
		if !strings.HasPrefix(blob.MIMEType, "image/") {
			return &base.ErrNotSupported{Options: []string{"RealtimeInputContent.Doc " + blob.MIMEType}}
		}
		data, err := json.Marshal(&LiveInteractionClientEvent{EventType: LiveInteractionVideoAppend, Data: blob.Data, MIMEType: blob.MIMEType}, internal.JSONMarshalOptions)
		if err != nil {
			return fmt.Errorf("encode Gemini Live interaction frame: %w", err)
		}
		frames = [][]byte{data}
	default:
		return &base.ErrNotSupported{Options: []string{"RealtimeInputContent.Text"}}
	}
	select {
	case s.sendMu <- struct{}{}:
		defer func() { <-s.sendMu }()
	case <-ctx.Done():
		return ctx.Err()
	case <-s.conn.Done():
		return s.conn.Err()
	}
	if err := s.conn.Err(); err != nil {
		return err
	}
	if v.ToolResults != nil {
		// A result batch is validated atomically against the pending calls.
		s.toolMu.Lock()
		defer s.toolMu.Unlock()
		frames = make([][]byte, len(v.ToolResults))
		for i := range v.ToolResults {
			r := &v.ToolResults[i]
			if name, ok := s.tools[r.ID]; !ok || name != r.Name {
				return errors.New("gemini live interaction tool result does not match a pending call")
			}
			result := jsontext.Value(r.Result)
			var obj map[string]jsontext.Value
			if json.Unmarshal(result, &obj) != nil || obj == nil {
				// The result is a JSON object or a string; keep other text verbatim.
				var err error
				if result, err = json.Marshal(r.Result); err != nil {
					return err
				}
			}
			data, err := json.Marshal(&LiveInteractionClientEvent{EventType: LiveInteractionFunctionResult, CallID: r.ID, Name: r.Name, Result: result}, internal.JSONMarshalOptions)
			if err != nil {
				return fmt.Errorf("encode Gemini Live interaction tool result: %w", err)
			}
			frames[i] = data
		}
	}
	for _, b := range frames {
		if err := s.conn.Write(ctx, b); err != nil {
			return err
		}
	}
	if v.Audio != nil {
		s.lastAudio = time.Now()
	}
	for i := range v.ToolResults {
		delete(s.tools, v.ToolResults[i].ID)
	}
	return nil
}

// Receive implements [genai.RealtimeSession].
func (s *LiveInteractionSession) Receive(ctx context.Context) iter.Seq2[genai.RealtimeEvent, error] {
	return func(yield func(genai.RealtimeEvent, error) bool) {
		defer s.receivers.Start()()
		for {
			if err := ctx.Err(); err != nil {
				s.conn.Abort(err)
				yield(genai.RealtimeEvent{}, s.conn.Err())
				return
			}
			// The server may drop the connection after the last events.
			if len(s.pending) != 0 {
				e := s.pending[0]
				s.pending[0] = genai.RealtimeEvent{}
				s.pending = s.pending[1:]
				if !yield(e, nil) {
					return
				}
				continue
			}
			if s.finished {
				// A relay outlives the interaction.
				if err := s.conn.Shutdown(); err != nil {
					yield(genai.RealtimeEvent{}, err)
					return
				}
			}
			data, err := s.conn.Read(ctx)
			if err != nil {
				yield(genai.RealtimeEvent{}, err)
				return
			}
			if err := s.translate(data); err != nil {
				s.pending = nil
				s.conn.Abort(err)
				yield(genai.RealtimeEvent{}, err)
				return
			}
		}
	}
}

// keepalive streams silence while the caller sends no audio, until Complete or
// the connection ends. A keepalive write failure terminates the connection.
func (s *LiveInteractionSession) keepalive(ctx context.Context, frame []byte) {
	t := time.NewTicker(keepaliveTick)
	defer t.Stop()
	for {
		select {
		case <-s.conn.Done():
			return
		case <-t.C:
			if s.completed.Load() {
				return
			}
		}
		select {
		case s.sendMu <- struct{}{}:
		default:
			// The caller is sending.
			continue
		}
		gap := time.Since(s.lastAudio)
		var err error
		if gap >= keepaliveTick*3/2 {
			wctx, cancel := context.WithTimeout(ctx, s.pingTimeout)
			for range min(int(gap/keepaliveTick), maxKeepaliveTicks) {
				if err = s.conn.Write(wctx, frame); err != nil {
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

// translate queues the events of one server frame, a single event or a batch.
func (s *LiveInteractionSession) translate(data []byte) error {
	// Only event_type is read here; event decodes each recognized event strictly.
	var f LiveInteractionFrame
	if err := json.Unmarshal(data, &f); err != nil {
		return fmt.Errorf("decode Gemini Live interaction server frame: %w", err)
	}
	if f.EventType != "" {
		return s.event(f.EventType, data)
	}
	if len(f.Events) == 0 {
		return errors.New("gemini live interaction server frame has no event type")
	}
	for _, raw := range f.Events {
		var h LiveInteractionFrame
		if err := json.Unmarshal(raw, &h); err != nil || h.EventType == "" {
			return errors.New("gemini live interaction batched event has no event type")
		}
		if err := s.event(h.EventType, raw); err != nil {
			return err
		}
	}
	return nil
}

// event queues the portable events of one server event of type typ.
func (s *LiveInteractionSession) event(typ LiveInteractionEventType, raw []byte) error {
	switch typ {
	case LiveInteractionCompleted, LiveInteractionCancelled:
		var e LiveInteractionEnded
		if err := internal.UnmarshalJSON(raw, &e); err != nil {
			return fmt.Errorf("decode Gemini Live interaction %s: %w", typ, err)
		}
		s.finished = true
		return s.addUsage(e.Usage)
	case LiveInteractionStepStart, LiveInteractionStepDelta, LiveInteractionStepStop, LiveInteractionMediaActive, LiveInteractionMediaStandby:
		// Duplex sessions may emit empty or echoed step events; output audio and
		// transcripts carry the conversation.
		return nil
	case LiveInteractionAudioStart, LiveInteractionAudioDelta, LiveInteractionAudioStop,
		LiveInteractionConnected, LiveInteractionCreated, LiveInteractionErrorEvent,
		LiveInteractionFunctionCall, LiveInteractionInterrupted, LiveInteractionReconnectionRequired,
		LiveInteractionStatusUpdate, LiveInteractionTranscriptDelta, LiveInteractionTranscriptStart,
		LiveInteractionTranscriptStop:
	default:
		return nil
	}
	var e LiveInteractionEvent
	if err := internal.UnmarshalJSON(raw, &e); err != nil {
		return fmt.Errorf("decode Gemini Live interaction %s: %w", typ, err)
	}
	if err := e.Validate(); err != nil {
		return err
	}
	switch typ {
	case LiveInteractionErrorEvent:
		return &genai.RealtimeError{Code: e.Error.Code, Message: cmp.Or(e.Error.Message, "gemini live interaction provider error")}
	case LiveInteractionStatusUpdate:
		if err := s.addUsage(e.Usage); err != nil {
			return err
		}
		switch e.Status {
		case InteractionInProgress:
			s.startResponse()
		case InteractionIdle, InteractionRequiresAction:
			if s.responseID != "" {
				s.queue(&genai.RealtimeEvent{Kind: genai.RealtimeEventGenerationDone})
				s.queue(&genai.RealtimeEvent{Kind: genai.RealtimeEventTurnDone})
				s.responseID = ""
			}
		case InteractionFailed:
			return errors.New("gemini live interaction failed")
		default:
		}
	case LiveInteractionConnected:
		s.usage = genai.Usage{}
	case LiveInteractionFunctionCall:
		args := e.Arguments
		if len(args) == 0 {
			args = jsontext.Value(`{}`)
		}
		var obj map[string]jsontext.Value
		if json.Unmarshal(args, &obj) != nil || obj == nil {
			return errors.New("gemini live interaction returned invalid tool call arguments")
		}
		s.toolMu.Lock()
		_, exists := s.tools[e.CallID]
		full := len(s.tools) >= maxPendingTools
		if !exists && !full {
			s.tools[e.CallID] = e.Name
		}
		s.toolMu.Unlock()
		if exists {
			return errors.New("gemini live interaction reused a pending tool ID")
		}
		if full {
			return errors.New("gemini live interaction exceeded pending tool call limit")
		}
		s.queue(&genai.RealtimeEvent{Kind: genai.RealtimeEventContentToolCalls, Content: genai.RealtimeContent{ToolCalls: []genai.ToolCall{{ID: e.CallID, Name: e.Name, Arguments: string(args)}}}})
	case LiveInteractionAudioStart:
		if e.MIMEType != "audio/pcm;rate="+strconv.Itoa(liveOutputRate) {
			return errors.New("gemini live interaction returned audio other than 24 kHz PCM16")
		}
	case LiveInteractionAudioDelta:
		s.queue(&genai.RealtimeEvent{Kind: genai.RealtimeEventContentAudio, Content: genai.RealtimeContent{Audio: e.Data}})
	case LiveInteractionTranscriptStart:
		if _, ok := s.transcripts[e.TranscriptID]; ok || len(s.transcripts) >= maxOpenTranscripts {
			return errors.New("gemini live interaction transcript is duplicated or exceeds the open limit")
		}
		s.transcripts[e.TranscriptID] = &liveTranscript{source: e.Source}
		if e.Source == LiveTranscriptModel {
			// Observed 2026-12-18: after a resumption, the model spoke with the
			// status staying idle.
			s.startResponse()
		}
	case LiveInteractionTranscriptDelta:
		t := s.transcripts[e.TranscriptID]
		if t == nil {
			if !s.resumed || len(s.transcripts) >= maxOpenTranscripts {
				return errors.New("gemini live interaction transcript delta precedes its start")
			}
			t = &liveTranscript{source: LiveTranscriptModel}
			s.transcripts[e.TranscriptID] = t
			s.startResponse()
		}
		if e.TranscriptionType == LiveTranscriptionInterim {
			return nil
		}
		if t.text.Len()+len(e.Text) > maxMessageBytes {
			return errors.New("gemini live interaction transcript exceeds size limit")
		}
		t.text.WriteString(e.Text)
		s.queue(&genai.RealtimeEvent{Kind: t.kind(), Content: genai.RealtimeContent{Text: e.Text}})
	case LiveInteractionTranscriptStop:
		t := s.transcripts[e.TranscriptID]
		if t == nil {
			if s.resumed {
				return nil
			}
			return errors.New("gemini live interaction transcript stop precedes its start")
		}
		delete(s.transcripts, e.TranscriptID)
		if t.text.Len() != 0 {
			s.queue(&genai.RealtimeEvent{Kind: t.kind(), Content: genai.RealtimeContent{Text: t.text.String(), Final: true}})
		}
	case LiveInteractionInterrupted:
		s.queue(&genai.RealtimeEvent{Kind: genai.RealtimeEventInterrupted})
	case LiveInteractionReconnectionRequired:
		if s.info.PeerMedia {
			s.queue(&genai.RealtimeEvent{Kind: genai.RealtimeEventPeerRenegotiate})
		} else {
			s.queue(&genai.RealtimeEvent{Kind: genai.RealtimeEventProvider, ProviderEvent: &GoAway{}})
		}
	default:
	}
	return nil
}

// queue appends e, correlating response output with the running turn.
func (s *LiveInteractionSession) queue(e *genai.RealtimeEvent) {
	switch e.Kind {
	case genai.RealtimeEventContentAudio, genai.RealtimeEventContentToolCalls, genai.RealtimeEventTranscriptOutput,
		genai.RealtimeEventGenerationDone, genai.RealtimeEventTurnDone, genai.RealtimeEventInterrupted:
		e.ResponseID = s.responseID
	default:
	}
	s.pending = append(s.pending, *e)
}

// startResponse opens a response unless one is active.
func (s *LiveInteractionSession) startResponse() {
	if s.responseID == "" {
		s.nextResponseID++
		s.responseID = "genai-gemini-response-" + strconv.FormatUint(s.nextResponseID, 10)
	}
}

// addUsage queues the growth of the cumulative snapshot u. A counter that a
// snapshot omits or reports lower keeps its previous value.
func (s *LiveInteractionSession) addUsage(u *InteractionUsage) error {
	if u == nil {
		return nil
	}
	var cur genai.Usage
	u.To(&cur)
	var d genai.Usage
	grow := func(prev *int64, now int64) int64 {
		if now <= *prev {
			return 0
		}
		g := now - *prev
		*prev = now
		return g
	}
	d.InputTokens = grow(&s.usage.InputTokens, cur.InputTokens)
	d.InputCachedTokens = grow(&s.usage.InputCachedTokens, cur.InputCachedTokens)
	d.ReasoningTokens = grow(&s.usage.ReasoningTokens, cur.ReasoningTokens)
	d.OutputTokens = grow(&s.usage.OutputTokens, cur.OutputTokens)
	d.TotalTokens = grow(&s.usage.TotalTokens, cur.TotalTokens)
	if cur.SessionSeconds > s.usage.SessionSeconds {
		d.SessionSeconds = cur.SessionSeconds - s.usage.SessionSeconds
		s.usage.SessionSeconds = cur.SessionSeconds
	}
	if d.InputTokens == 0 && d.InputCachedTokens == 0 && d.ReasoningTokens == 0 && d.OutputTokens == 0 && d.TotalTokens == 0 && d.SessionSeconds == 0 {
		return nil
	}
	if err := base.ValidateUsage(&d); err != nil {
		return err
	}
	s.queue(&genai.RealtimeEvent{Kind: genai.RealtimeEventUsage, Usage: &d})
	return nil
}

// liveTranscript accumulates the final text of one transcript stream.
type liveTranscript struct {
	source LiveTranscriptSource
	text   strings.Builder
}

func (t *liveTranscript) kind() genai.RealtimeEventKind {
	if t.source == LiveTranscriptUser {
		return genai.RealtimeEventTranscriptInput
	}
	return genai.RealtimeEventTranscriptOutput
}

var _ genai.RealtimeSession = (*LiveInteractionSession)(nil)
