// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// MOSS-Live full-duplex conversation sessions over a WebSocket or a WebRTC client's relayed data channels.

package moss

import (
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"iter"
	"maps"
	"net/url"
	"reflect"
	"slices"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
)

const (
	realtimeEndpoint = "wss://api.mosi.cn/v1/realtime"
	// realtimeInputRate is the default upstream format: mono PCM16LE at 16 kHz
	// without a header, sent in binary frames without the tagged-v1 prefix.
	realtimeInputRate = 16000
	// defaultOutputRate is the downstream PCM16 rate requested unless
	// RealtimeOptionAudio.OutputFormat overrides it. The server's own default
	// is 48 kHz; 24 kHz halves the downstream bandwidth and matches other
	// realtime providers.
	defaultOutputRate = 24000
	maxMessageBytes   = 4 << 20
	// maxInstructions is the session.instructions limit in Unicode characters.
	maxInstructions = 16000
	// maxItemText is the conversation.item.create message limit in Unicode characters.
	maxItemText = 8000
	maxTools    = 128
	// maxCalls bounds the tool call IDs a session remembers to drop the
	// duplicates that response.done repeats. It matches the server's 2,000 item limit.
	maxCalls = 2000
	// maxChunks bounds the audio contexts awaiting their binary frame, as the
	// official browser demo does.
	maxChunks = 256
	// maxStopped bounds the interrupted runs remembered to drop their late audio.
	maxStopped = 16
	// closeTimeout bounds the wait for the session.closed that answers the end of
	// a session. Observed 2026-12-20: it arrives within 0.7 s.
	closeTimeout = 5 * time.Second
	// generateInstructions requests a reply through response.create, which
	// requires a speech text, instructions or tool call IDs; it has no plain
	// "respond" form.
	generateInstructions = "Respond to the latest message in the conversation."
)

// RealtimeOption configures a MOSS-Live session.
type RealtimeOption struct {
	// Endpoint replaces wss://api.mosi.cn/v1/realtime with a trusted endpoint
	// that receives the client's authorization. ConnectRealtime adds the model
	// query parameter. PrepareRealtimePeer uses the http or https form, under
	// which it appends /rtc.
	Endpoint string
}

// Validate implements [genai.RealtimeOption].
func (o *RealtimeOption) Validate() error {
	if o.Endpoint != "" {
		u, err := url.Parse(o.Endpoint)
		if err != nil || (u.Scheme != "ws" && u.Scheme != "wss") || u.Hostname() == "" ||
			u.User != nil || u.ForceQuery || u.RawQuery != "" || u.Fragment != "" {
			return errors.New("moss realtime endpoint must be an absolute ws/wss URL without credentials, query, or fragment")
		}
	}
	return nil
}

// stoppedRun is a run whose audio stopped. ended reports that
// response.interrupted ended it.
type stoppedRun struct {
	run   string
	ended bool
}

// realtimeConfig is the validated setup of a session.
type realtimeConfig struct {
	endpoint     string
	voice        string
	instructions *string
	tools        *[]Tool
	toolModes    map[string]ExecutionMode
	outputRate   int
	reply        base.Nullable[ReplyLanguage]
}

// info describes a session over a WebSocket.
func (c *realtimeConfig) info() genai.RealtimeSessionInfo {
	return genai.RealtimeSessionInfo{
		InputFormat:     genai.AudioFormat{SampleRate: realtimeInputRate},
		OutputFormat:    genai.AudioFormat{SampleRate: c.outputRate},
		InputModalities: []genai.Modality{genai.ModalityAudio, genai.ModalityText},
		TurnDetection:   genai.RealtimeTurnServer,
		Capabilities: genai.RealtimeCapabilities{
			CancelResponse: true,
			ToolResults:    true,
			TurnEvents:     true,
			Update:         genai.RealtimeUpdateCapabilities{Instructions: true, Tools: true},
		},
	}
}

// RealtimeSession is the concrete MOSS-Live session returned by
// [Client.ConnectRealtime] and [RealtimePeer.Session].
//
// It implements the portable session contract over the MOSS-Live WebSocket or
// over the data channels a WebRTC client relays.
//
//   - Commands and events are JSON text messages. Over a WebSocket, audio
//     travels in binary frames; over WebRTC, the session carries none.
//   - [RealtimeSession.SendRaw] bypasses portable validation and state tracking.
//
// See [Client.ConnectRealtime] for setup options and the protocol source.
type RealtimeSession struct {
	conn   realtime.Transport
	ws     *realtime.Conn            // conn when it is a WebSocket, which also carries audio.
	rtc    *rtcCalls                 // Ends the provider session over WebRTC, or nil.
	limit  *time.Timer               // Ends a session over WebRTC past MOSS's limit, or nil.
	play   *playback                 // The client's playback over WebRTC, or nil.
	info   genai.RealtimeSessionInfo // Immutable after setup.
	sendMu chan struct{}

	// Receive owns these fields.
	events []genai.RealtimeEvent
	chunks []string // Run IDs of audio contexts awaiting their binary frame.
	// stopped lists recent runs whose audio stopped, oldest first, bounded by
	// maxStopped; their remaining audio is dropped. An interrupted run never
	// receives response.ended, so entries leave by eviction.
	stopped []stoppedRun
	outRun  string // Run of outText.
	outText string // Output transcript delivered for outRun.
	// finished reports that MOSS closed the session.
	finished  bool
	receivers realtime.Receivers

	mu        sync.Mutex
	toolModes map[string]ExecutionMode    // Declared tool name → mode, never empty.
	calls     map[string][]genai.ToolCall // Each pending call indexes its complete batch.
	seen      map[string]struct{}         // Every call ID emitted, to drop repeats.
	// callRuns maps an unanswered sync call ID to the run that issued it; the
	// run's turn waits for its result. Background calls never hold a turn.
	callRuns  map[string]string
	answered  map[string][]string // Call ID of a written result → its batch, until the server creates every item.
	created   map[string]struct{} // Answered call IDs whose item the server created.
	cancelled map[string]string   // Cancelled pending call ID → tool name, bounded by seen.
}

// Info implements [genai.RealtimeSession].
func (s *RealtimeSession) Info() genai.RealtimeSessionInfo { return s.info }

// Close implements [io.Closer]. It asks MOSS to end the session, for the client
// too over WebRTC. While a Receive is running, Close then waits up to 5 seconds
// for it to yield the final usage.
func (s *RealtimeSession) Close() error {
	var err error
	if s.rtc != nil {
		s.limit.Stop()
		err = s.rtc.End(context.Background(), s.info.ID)
	}
	if err == nil && s.conn.Err() == nil {
		ctx, cancel := context.WithTimeout(context.Background(), closeTimeout)
		// Best effort: closing the WebSocket ends the session too.
		if s.rtc != nil || s.SendRaw(ctx, []byte(`{"action":"`+string(ClientSessionClose)+`"}`)) == nil {
			s.receivers.Wait(ctx)
		}
		cancel()
	}
	return errors.Join(err, s.conn.Shutdown())
}

// SendRaw writes one complete client message verbatim. It bypasses portable
// validation and session state tracking. The caller owns the message and any
// resulting state changes. Use [RealtimeSession.Send] for portable commands.
//
// The message is one JSON text frame, or one text message on the control data
// channel. Send audio, which MOSS-Live takes as binary PCM frames, through
// [RealtimeSession.Send].
func (s *RealtimeSession) SendRaw(ctx context.Context, message []byte) error {
	return realtime.WriteRaw(ctx, s.conn, s.sendMu, message)
}

// Send implements [genai.RealtimeSession].
func (s *RealtimeSession) Send(ctx context.Context, in genai.RealtimeInput) error {
	if in == nil || (reflect.ValueOf(in).Kind() == reflect.Pointer && reflect.ValueOf(in).IsNil()) {
		return errors.New("realtime input must not be nil")
	}
	if err := in.Validate(); err != nil {
		return err
	}
	if s.play != nil {
		// Playback never waits for a command that holds sendMu.
		switch v := in.(type) {
		case genai.RealtimePlayback:
			return s.play.report(ctx, &v)
		case *genai.RealtimePlayback:
			return s.play.report(ctx, v)
		default:
		}
	}
	if err := s.lock(ctx); err != nil {
		return err
	}
	defer func() { <-s.sendMu }()
	switch v := in.(type) {
	case genai.RealtimeInputContent:
		return s.sendContent(ctx, &v)
	case *genai.RealtimeInputContent:
		return s.sendContent(ctx, v)
	case genai.RealtimeCancel:
		return s.write(ctx, &ClientMessage{Action: ClientResponseCancel, RunID: v.ResponseID})
	case *genai.RealtimeCancel:
		return s.write(ctx, &ClientMessage{Action: ClientResponseCancel, RunID: v.ResponseID})
	case genai.RealtimeUpdate:
		return s.update(ctx, &v)
	case *genai.RealtimeUpdate:
		return s.update(ctx, v)
	default:
		return fmt.Errorf("moss realtime: %w", &base.ErrNotSupported{Options: []string{internal.TypeName(in)}})
	}
}

// Receive implements [genai.RealtimeSession].
func (s *RealtimeSession) Receive(ctx context.Context) iter.Seq2[genai.RealtimeEvent, error] {
	return func(yield func(genai.RealtimeEvent, error) bool) {
		defer s.receivers.Start()()
		for {
			if err := ctx.Err(); err != nil {
				s.conn.Abort(err)
			}
			if err := s.conn.Err(); err != nil {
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
			if s.finished {
				// The relay outlives the session.
				if err := s.conn.Shutdown(); err != nil {
					yield(genai.RealtimeEvent{}, err)
					return
				}
				continue
			}
			bin, data, err := s.read(ctx)
			if err == nil {
				if bin {
					err = s.audio(data)
				} else {
					err = s.translate(ctx, data)
				}
			}
			if err != nil {
				s.conn.Abort(err)
				yield(genai.RealtimeEvent{}, err)
				return
			}
		}
	}
}

var _ genai.RealtimeSession = (*RealtimeSession)(nil)

// read returns the next message for the session. It handles the playback
// markers of a WebRTC connection itself.
func (s *RealtimeSession) read(ctx context.Context) (binary bool, data []byte, err error) {
	if s.play == nil {
		return s.ws.ReadMessage(ctx)
	}
	for {
		m, err := s.play.relay.ReadMessage(ctx)
		if err != nil {
			return false, nil, err
		}
		if m.Label == channelControl {
			return false, m.Data, nil
		}
		if err := s.play.marker(ctx, m.Data); err != nil {
			return false, nil, err
		}
	}
}

// setup attaches a new WebSocket session, then applies each setting and waits
// for its acknowledgement, as the protocol requires before audio.
//
// TODO: Resume a session on a new connection. MOSS ends each connection after
// 60 minutes, warning with session.closing (reconnect=true), and documents
// resuming by sending attach_session with the saved session_id on a new
// connection, then configuring media again
// (https://platform.moss.cn/en/docs/reference/moss-live, "Reconnect"). Expose
// the session ID as a resume handle in RealtimeOption, as gemini.RealtimeOption
// does, then let Go Mode's realtime bridge (voicegateway/voicertc/provider.go
// resume) use it. A WebRTC session needs a resume grant and a new offer too:
// see "Resume" in docs/WEBRTC.md.
func (s *RealtimeSession) setup(ctx context.Context, cfg *realtimeConfig) error {
	if err := s.write(ctx, &AttachSession{Action: ClientAttachSession}); err != nil {
		return err
	}
	m, err := s.await(ctx, ServerSessionAttached)
	if err != nil {
		return err
	}
	s.info.ID = m.Data.SessionID
	if err := s.configure(ctx, &m, cfg); err != nil {
		return err
	}
	// Server playback acknowledges each chunk at realtime speed. The caller
	// owns playback and genai reports no playback position.
	out := MediaAudio{Format: AudioPCM16, SampleRate: cfg.outputRate}
	if err := s.write(ctx, &ClientMessage{Action: ClientMediaConfigure, Output: &out, Playback: PlaybackServer}); err != nil {
		return err
	}
	if m, err = s.await(ctx, ServerMediaConfigured); err != nil {
		return err
	}
	if msg, err := m.Data.stringError(); err != nil {
		return err
	} else if msg != "" {
		return fmt.Errorf("moss realtime rejected the media settings: %q", msg)
	}
	o, i := m.Data.OutputAudio, m.Data.InputAudio
	if o == nil || o.Format != out.Format || o.SampleRate != out.SampleRate || m.Data.Playback != PlaybackServer ||
		i == nil || i.Format != AudioPCM16 || i.SampleRate != realtimeInputRate {
		return errors.New("moss realtime server did not accept the requested media settings")
	}
	enabled := true
	return s.write(ctx, &ClientMessage{Action: ClientMicState, Enabled: &enabled})
}

// configure applies cfg to a connection that attached acknowledged.
func (s *RealtimeSession) configure(ctx context.Context, attached *ServerMessage, cfg *realtimeConfig) error {
	if attached.Data.SessionID == "" || attached.Data.SessionID != s.info.ID {
		return errors.New("moss realtime session_attached has no matching session ID")
	}
	if cfg.voice != "" {
		if err := s.write(ctx, &ClientMessage{Action: ClientChangeVoice, VoiceName: cfg.voice}); err != nil {
			return err
		}
		m, err := s.await(ctx, ServerVoiceChanged)
		if err != nil {
			return err
		}
		if m.Data.Name != cfg.voice {
			return errors.New("moss realtime server did not accept the requested voice")
		}
	}
	// MOSS takes WebRTC audio only after a session.update, even an empty one.
	if s.rtc == nil && cfg.instructions == nil && cfg.tools == nil && !cfg.reply.Set {
		return nil
	}
	if err := s.write(ctx, &ClientMessage{Action: ClientSessionUpdate, Session: &SessionConfig{Instructions: cfg.instructions, Tools: cfg.tools, ReplyLanguage: cfg.reply}}); err != nil {
		return err
	}
	m, err := s.await(ctx, ServerSessionUpdated)
	if err != nil {
		return err
	}
	if msg, err := m.Data.stringError(); err != nil {
		return err
	} else if msg != "" {
		return fmt.Errorf("moss realtime rejected the session settings: %q", msg)
	}
	return nil
}

// setupPeer opens the session over the data channels of its WebRTC client,
// which writes the first two messages once the channels open.
func (s *RealtimeSession) setupPeer(ctx context.Context, cfg *realtimeConfig) error {
	if err := s.play.send(ctx, channelRTC, &PlaybackMessage{Action: PlaybackTiming, Data: PlaybackData{Enabled: true}}); err != nil {
		return err
	}
	if err := s.write(ctx, &AttachSession{Action: ClientAttachSession, SessionID: &s.info.ID}); err != nil {
		return err
	}
	m, err := s.await(ctx, ServerSessionAttached)
	if err != nil {
		return err
	}
	return s.configure(ctx, &m, cfg)
}

// await reads until the acknowledgement action. It skips unrelated events and
// fails on an error event.
func (s *RealtimeSession) await(ctx context.Context, action ServerAction) (ServerMessage, error) {
	for range 32 {
		bin, data, err := s.read(ctx)
		if err != nil {
			return ServerMessage{}, err
		}
		if bin {
			return ServerMessage{}, errors.New("moss realtime sent audio during setup")
		}
		m, err := decode(data)
		if err != nil {
			return m, err
		}
		switch m.Action {
		case action:
			return m, nil
		case ServerError:
			e, err := m.Data.rejection()
			if err != nil {
				return m, err
			}
			return m, e
		case ServerSessionClosed:
			// The relay outlives the session.
			return m, errors.New("moss realtime session closed during setup")
		default:
			// Unrelated events carry nothing setup needs.
		}
	}
	return ServerMessage{}, fmt.Errorf("moss realtime did not send %s", action)
}

func (s *RealtimeSession) update(ctx context.Context, u *genai.RealtimeUpdate) error {
	var unsupported []string
	if u.ToolChoice != nil {
		unsupported = append(unsupported, "RealtimeUpdate.ToolChoice")
	}
	if u.MaxOutputTokens != nil {
		unsupported = append(unsupported, "RealtimeUpdate.MaxOutputTokens")
	}
	if u.OutputModalities != nil {
		unsupported = append(unsupported, "RealtimeUpdate.OutputModalities")
	}
	if u.TurnDetection != nil {
		unsupported = append(unsupported, "RealtimeUpdate.TurnDetection")
	}
	if u.Voice != nil {
		unsupported = append(unsupported, "RealtimeUpdate.Voice")
	}
	if len(unsupported) != 0 {
		return fmt.Errorf("moss realtime: %w", &base.ErrNotSupported{Options: unsupported})
	}
	cfg := SessionConfig{Instructions: u.Instructions}
	if cfg.Instructions != nil && utf8.RuneCountInString(*cfg.Instructions) > maxInstructions {
		return fmt.Errorf("moss realtime instructions exceed %d characters", maxInstructions)
	}
	var modes map[string]ExecutionMode
	if u.Tools != nil {
		tools, err := toTools(*u.Tools)
		if err != nil {
			return err
		}
		cfg.Tools = &tools
		modes = toolModes(tools)
	}
	if err := s.write(ctx, &ClientMessage{Action: ClientSessionUpdate, Session: &cfg}); err != nil {
		return err
	}
	if u.Tools != nil {
		s.mu.Lock()
		s.toolModes = modes
		s.mu.Unlock()
	}
	return nil
}

func (s *RealtimeSession) sendContent(ctx context.Context, v *genai.RealtimeInputContent) error {
	switch {
	case !v.Doc.IsZero():
		return fmt.Errorf("moss realtime: %w", &base.ErrNotSupported{Options: []string{"RealtimeInputContent.Doc"}})
	case len(v.ToolResults) != 0:
		return s.sendToolResults(ctx, v.ToolResults)
	case v.Commit:
		return fmt.Errorf("moss realtime detects turns on the server: %w", &base.ErrNotSupported{Options: []string{"RealtimeInputContent.Commit"}})
	case v.Audio != nil && s.ws == nil:
		return fmt.Errorf("moss realtime: the WebRTC client sends the audio: %w", &base.ErrNotSupported{Options: []string{"RealtimeInputContent.Audio"}})
	case v.Audio != nil:
		// The server detects turns and replies on its own; Generate is ignored.
		return s.ws.WriteBinary(ctx, v.Audio)
	}
	if v.Text != "" {
		if utf8.RuneCountInString(v.Text) > maxItemText {
			return fmt.Errorf("moss realtime text exceeds %d characters", maxItemText)
		}
		item := ConversationItem{Type: ItemMessage, Role: RoleUser, Content: v.Text}
		if err := s.write(ctx, &ClientMessage{Action: ClientConversationItemCreate, Item: &item}); err != nil {
			return err
		}
	}
	if v.Generate {
		return s.write(ctx, &ClientMessage{Action: ClientResponseCreate, Response: &ResponseRequest{Instructions: generateInstructions}})
	}
	return nil
}

// sendToolResults writes one output item per call. Receive requests the
// continuation once the server created every item of the batch.
//
// MOSS answers a result for a cancelled call with error invalid_tool_result,
// after the session already reported the cancellation. Such a batch is rejected
// locally instead, with every other result in it still pending.
func (s *RealtimeSession) sendToolResults(ctx context.Context, results []genai.ToolCallResult) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	var cancelled []string
	for i := range results {
		if name, ok := s.cancelled[results[i].ID]; ok && name == results[i].Name {
			cancelled = append(cancelled, results[i].ID)
		}
	}
	if len(cancelled) != 0 {
		for i := range results {
			if !slices.Contains(cancelled, results[i].ID) && !slices.ContainsFunc(s.calls[results[i].ID], func(c genai.ToolCall) bool { return c.ID == results[i].ID && c.Name == results[i].Name }) {
				return errors.New("moss realtime tool result does not match a pending call")
			}
		}
		return &genai.RealtimeToolCallCancelledError{ToolCallIDs: cancelled}
	}
	batch := s.calls[results[0].ID]
	if len(batch) != len(results) {
		return errors.New("moss realtime tool results must complete a pending call batch")
	}
	ordered := make([]*genai.ToolCallResult, len(batch))
	ids := make([]string, len(batch))
	for i := range batch {
		j := slices.IndexFunc(results, func(r genai.ToolCallResult) bool { return r.ID == batch[i].ID && r.Name == batch[i].Name })
		if j < 0 {
			return errors.New("moss realtime tool result does not match a pending call")
		}
		ordered[i] = &results[j]
		ids[i] = batch[i].ID
	}
	for _, r := range ordered {
		item := ConversationItem{Type: ItemFunctionCallOutput, CallID: r.ID, Output: r.Result}
		if err := s.write(ctx, &ClientMessage{Action: ClientConversationItemCreate, Item: &item}); err != nil {
			return err
		}
	}
	if s.answered == nil {
		s.answered = make(map[string][]string)
	}
	for _, id := range ids {
		delete(s.calls, id)
		delete(s.callRuns, id)
		s.answered[id] = ids
	}
	return nil
}

// continueTools requests the reply after the server created the output item
// of callID, once every item of its batch exists.
func (s *RealtimeSession) continueTools(ctx context.Context, callID string) error {
	s.mu.Lock()
	batch, ok := s.answered[callID]
	if ok {
		if s.created == nil {
			s.created = make(map[string]struct{})
		}
		s.created[callID] = struct{}{}
		for _, id := range batch {
			if _, ok = s.created[id]; !ok {
				break
			}
		}
		if ok {
			for _, id := range batch {
				delete(s.answered, id)
				delete(s.created, id)
			}
		}
	}
	s.mu.Unlock()
	if !ok {
		return nil
	}
	if err := s.lock(ctx); err != nil {
		return err
	}
	defer func() { <-s.sendMu }()
	return s.write(ctx, &ClientMessage{Action: ClientResponseCreate, Response: &ResponseRequest{CallIDs: batch}})
}

// audio translates one binary frame: PCM for the oldest pending audio context.
func (s *RealtimeSession) audio(data []byte) error {
	if len(s.chunks) == 0 {
		return errors.New("moss realtime sent audio without a context")
	}
	run := s.chunks[0]
	s.chunks = s.chunks[1:]
	if s.stoppedRun(run) != nil {
		return nil
	}
	if len(data) == 0 || len(data)%2 != 0 {
		return errors.New("invalid moss realtime PCM chunk")
	}
	s.events = append(s.events, genai.RealtimeEvent{Kind: genai.RealtimeEventContentAudio, ResponseID: run, Content: genai.RealtimeContent{Audio: data}})
	return nil
}

func (s *RealtimeSession) translate(ctx context.Context, data []byte) error {
	m, err := decode(data)
	if err != nil {
		return err
	}
	d := &m.Data
	e := genai.RealtimeEvent{ResponseID: d.RunID}
	switch m.Action {
	case ServerInputSpeechStarted:
		e.Kind = genai.RealtimeEventInputSpeechStart
	case ServerInputSpeechStopped:
		e.Kind = genai.RealtimeEventInputSpeechEnd
	case ServerInputTranscriptUpdated:
		if d.Text == nil {
			return errors.New("moss realtime transcript omitted text")
		}
		e.Kind = genai.RealtimeEventTranscriptInputInterim
		e.Content.Text = *d.Text
	case ServerInputTranscriptDone:
		if d.Text == nil {
			return errors.New("moss realtime transcript omitted text")
		}
		if *d.Text == "" {
			return nil
		}
		e.Kind = genai.RealtimeEventTranscriptInput
		e.Content.Text = *d.Text
		e.Content.Final = true
	case ServerInputTranscriptRevised:
		if d.Text == nil {
			return errors.New("moss realtime transcript omitted text")
		}
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &InputTranscriptRevised{Turn: d.Turn, Text: *d.Text, Previous: d.Previous}
	case ServerOutputTranscriptUpdated, ServerOutputTranscriptDone:
		return s.outputTranscript(m.Action == ServerOutputTranscriptDone, d)
	case ServerResponseAudioContext:
		if s.ws == nil {
			// The audio went to the WebRTC client.
			return nil
		}
		if d.RunID == "" {
			return errors.New("moss realtime audio context omitted its run ID")
		}
		if len(s.chunks) == maxChunks {
			return errors.New("moss realtime audio context queue is full")
		}
		s.chunks = append(s.chunks, d.RunID)
		return nil
	case ServerResponseAudioStop, ServerResponseInterrupted:
		if s.play != nil {
			// Settle before anything that can wait.
			if m.Action == ServerResponseAudioStop {
				if err := s.play.stop(ctx, d.RunID, d.TurnID); err != nil {
					return err
				}
			} else {
				s.play.end(d.RunID, d.TurnID)
			}
		}
		return s.interrupt(m.Action == ServerResponseInterrupted, d)
	case ServerResponseEnded:
		if s.play != nil {
			s.play.end(d.RunID, d.TurnID)
		}
		return s.endRun(d)
	case ServerResponseFunctionCallArgumentsDone:
		mode := d.ExecutionMode
		if mode == "" {
			mode = ExecutionSync
		}
		calls, err := s.registerCalls(d.ResponseID, mode, []FunctionCall{{Type: ItemFunctionCall, CallID: d.CallID, Name: d.Name, Arguments: d.Arguments}})
		if err != nil || len(calls) == 0 {
			return err
		}
		e.Kind = genai.RealtimeEventContentToolCalls
		e.Content.ToolCalls = calls
	case ServerResponseFunctionCallCancelRequested:
		// MOSS sends it after a revision or a cancellation of an async task,
		// and documents it for a timeout; a revision then issues a new call.
		if d.CallID == "" {
			return errors.New("moss realtime cancel_requested omitted its call ID")
		}
		if !s.cancelCall(d.CallID) {
			return nil
		}
		e.Kind = genai.RealtimeEventToolCallsCancelled
		e.Content.ToolCallIDs = []string{d.CallID}
	case ServerResponseDone:
		if d.Response == nil {
			return errors.New("moss realtime response.done omitted the response")
		}
		calls, err := s.registerCalls(d.Response.ID, ExecutionSync, d.Response.Output)
		if err != nil || len(calls) == 0 {
			return err
		}
		e.Kind = genai.RealtimeEventContentToolCalls
		e.Content.ToolCalls = calls
	case ServerConversationItemCreated:
		if d.Item == nil {
			return errors.New("moss realtime conversation.item.created omitted the item")
		}
		if d.Item.Type == ItemFunctionCallOutput {
			return s.continueTools(ctx, d.Item.CallID)
		}
		return nil
	case ServerSessionUpdated:
		// Setup consumed its own acknowledgement; this one answers an update.
		msg, err := d.stringError()
		if err != nil || msg == "" {
			return err
		}
		e.Kind = genai.RealtimeEventError
		e.Error = &genai.RealtimeError{Code: "session_update_rejected", Message: msg}
	case ServerError:
		rej, err := d.rejection()
		if err != nil {
			return err
		}
		e.Kind = genai.RealtimeEventError
		e.Error = rej
	case ServerSessionPaused:
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &SessionPaused{Reason: PauseReason(d.Reason)}
	case ServerSessionResumed:
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &SessionResumed{Reason: ResumeReason(d.Reason), PausedMS: d.PausedMS}
	case ServerSessionClosing:
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &SessionClosing{Reason: d.Reason, Reconnect: d.Reconnect}
	case ServerSessionClosed:
		if d.Usage == nil {
			return errors.New("moss realtime session.closed omitted usage")
		}
		if ms := d.Usage.AudioDurationMS; ms > 0 {
			s.events = append(s.events, genai.RealtimeEvent{Kind: genai.RealtimeEventUsage, Usage: &genai.Usage{SessionSeconds: float64(ms) / 1000}})
		}
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &SessionClosed{Usage: *d.Usage}
		s.finished = true
	default:
		// Informational events such as response.audio.started, input.completed
		// and pong carry nothing the portable contract uses.
		return nil
	}
	s.events = append(s.events, e)
	return nil
}

// outputTranscript converts the run's cumulative transcript into deltas. A
// revision that is not an extension waits for the final text.
func (s *RealtimeSession) outputTranscript(done bool, d *ServerData) error {
	if d.Text == nil || d.RunID == "" {
		return errors.New("moss realtime output transcript omitted text or run ID")
	}
	if d.RunID != s.outRun {
		s.outRun = d.RunID
		s.outText = ""
	}
	text := *d.Text
	e := genai.RealtimeEvent{Kind: genai.RealtimeEventTranscriptOutput, ResponseID: d.RunID}
	switch {
	case done:
		s.outRun = ""
		s.outText = ""
		if text == "" {
			return nil
		}
		e.Content.Text = text
		e.Content.Final = true
	case len(text) > len(s.outText) && text[:len(s.outText)] == s.outText:
		e.Content.Text = text[len(s.outText):]
		s.outText = text
	default:
		return nil
	}
	s.events = append(s.events, e)
	return nil
}

// interrupt stops a run's audio. response.audio.stop and
// response.interrupted both stop playback; the first one interrupts the run.
// response.interrupted ends the run: MOSS sends no response.ended after it, as
// recorded in testdata after a response.cancel.
func (s *RealtimeSession) interrupt(ended bool, d *ServerData) error {
	if d.RunID == "" {
		return errors.New("moss realtime interruption omitted its run ID")
	}
	r := s.stoppedRun(d.RunID)
	if r == nil {
		if len(s.stopped) == maxStopped {
			s.stopped = slices.Delete(s.stopped, 0, 1)
		}
		s.stopped = append(s.stopped, stoppedRun{run: d.RunID})
		r = &s.stopped[len(s.stopped)-1]
		s.events = append(s.events, genai.RealtimeEvent{Kind: genai.RealtimeEventInterrupted, ResponseID: d.RunID, ItemID: d.ItemID})
	}
	if ended && !r.ended {
		r.ended = true
		s.events = append(s.events,
			genai.RealtimeEvent{Kind: genai.RealtimeEventGenerationDone, ResponseID: d.RunID},
			genai.RealtimeEvent{Kind: genai.RealtimeEventTurnDone, ResponseID: d.RunID})
	}
	return nil
}

func (s *RealtimeSession) stoppedRun(run string) *stoppedRun {
	for i := range s.stopped {
		if s.stopped[i].run == run {
			return &s.stopped[i]
		}
	}
	return nil
}

// endRun completes a run. MOSS continues a run after its sync tool results
// under the same run ID and ends it once. A run that ends with unanswered sync
// calls ends generation only; the turn continues after the results. A run
// that issued a background call ends its turn: as observed live, the result
// starts a new run once response.create names it.
func (s *RealtimeSession) endRun(d *ServerData) error {
	if d.RunID == "" {
		return errors.New("moss realtime response.ended omitted its run ID")
	}
	if r := s.stoppedRun(d.RunID); r != nil && r.ended {
		return nil
	}
	e := genai.RealtimeEvent{ResponseID: d.RunID}
	st := ResponseStatus(d.Status)
	switch st {
	case StatusCompleted, StatusAborted:
	case StatusFailed:
		e.Kind = genai.RealtimeEventError
		e.Error = &genai.RealtimeError{Code: d.Status, Message: "MOSS realtime response failed"}
		s.events = append(s.events, e)
		e.Error = nil
	default:
		return fmt.Errorf("unknown moss realtime response status %q", d.Status)
	}
	e.Kind = genai.RealtimeEventGenerationDone
	s.events = append(s.events, e)
	s.mu.Lock()
	pending := slices.Contains(slices.Collect(maps.Values(s.callRuns)), d.RunID)
	s.mu.Unlock()
	if !pending || st != StatusCompleted {
		e.Kind = genai.RealtimeEventTurnDone
		s.events = append(s.events, e)
	}
	return nil
}

// registerCalls validates new calls of run, which must be declared with mode,
// and records them as one pending batch. response.done repeats calls already
// announced; those are dropped.
func (s *RealtimeSession) registerCalls(run string, mode ExecutionMode, items []FunctionCall) ([]genai.ToolCall, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var calls []genai.ToolCall
	for i := range items {
		c := &items[i]
		if c.Type != ItemFunctionCall {
			continue
		}
		if c.CallID == "" {
			return nil, errors.New("moss realtime function call omitted its call ID")
		}
		if _, ok := s.seen[c.CallID]; ok {
			continue
		}
		if m, ok := s.toolModes[c.Name]; !ok || m != mode || !jsontext.Value(c.Arguments).IsValid() {
			return nil, errors.New("invalid moss realtime function call")
		}
		if slices.ContainsFunc(calls, func(t genai.ToolCall) bool { return t.ID == c.CallID }) {
			return nil, errors.New("duplicate moss realtime tool call ID")
		}
		calls = append(calls, genai.ToolCall{ID: c.CallID, Name: c.Name, Arguments: c.Arguments})
	}
	if len(calls) == 0 {
		return nil, nil
	}
	if len(s.seen)+len(calls) > maxCalls {
		return nil, errors.New("moss realtime tool call limit exceeded")
	}
	if s.seen == nil {
		s.seen = make(map[string]struct{})
		s.calls = make(map[string][]genai.ToolCall)
		s.callRuns = make(map[string]string)
	}
	for i := range calls {
		s.seen[calls[i].ID] = struct{}{}
		s.calls[calls[i].ID] = calls
		if mode == ExecutionSync {
			s.callRuns[calls[i].ID] = run
		}
	}
	return slices.Clone(calls), nil
}

// cancelCall drops the pending call id from its batch and remembers it so that
// a late result fails with [genai.RealtimeToolCallCancelledError]. It reports
// whether the session issued the call.
func (s *RealtimeSession) cancelCall(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.seen[id]; !ok {
		return false
	}
	batch, ok := s.calls[id]
	if !ok {
		return true
	}
	i := slices.IndexFunc(batch, func(c genai.ToolCall) bool { return c.ID == id })
	rest := slices.Delete(slices.Clone(batch), i, i+1)
	for j := range rest {
		s.calls[rest[j].ID] = rest
	}
	if s.cancelled == nil {
		s.cancelled = make(map[string]string)
	}
	s.cancelled[id] = batch[i].Name
	delete(s.calls, id)
	delete(s.callRuns, id)
	return true
}

func (s *RealtimeSession) lock(ctx context.Context) error {
	select {
	case s.sendMu <- struct{}{}:
	case <-ctx.Done():
		return ctx.Err()
	case <-s.conn.Done():
		return s.conn.Err()
	}
	if err := ctx.Err(); err != nil {
		<-s.sendMu
		return err
	}
	return nil
}

func (s *RealtimeSession) write(ctx context.Context, m any) error {
	data, err := json.Marshal(m)
	if err != nil {
		// Some commands span multiple frames. A failure leaves the peer's state
		// uncertain even when the failing frame was never written.
		s.conn.Abort(err)
		return fmt.Errorf("encode moss realtime command: %w", err)
	}
	return s.conn.Write(ctx, data)
}

func decode(data []byte) (ServerMessage, error) {
	var m ServerMessage
	// ServerMessage decodes every documented field; the session reads only
	// those it uses. Unknown fields are ignored, but a documented field whose
	// JSON does not match its Go type fails the whole event.
	if err := json.Unmarshal(data, &m); err != nil || m.Action == "" {
		return m, errors.New("invalid moss realtime event")
	}
	return m, nil
}

func toTools(defs []genai.RealtimeTool) ([]Tool, error) {
	if len(defs) > maxTools {
		return nil, fmt.Errorf("moss realtime accepts at most %d tools", maxTools)
	}
	tools := make([]Tool, len(defs))
	for i := range defs {
		if err := tools[i].from(&defs[i]); err != nil {
			return nil, err
		}
	}
	return tools, nil
}

// toolModes maps each declared tool name to its execution mode, with
// [ExecutionSync] for the server default.
func toolModes(tools []Tool) map[string]ExecutionMode {
	modes := make(map[string]ExecutionMode, len(tools))
	for i := range tools {
		m := tools[i].ExecutionMode
		if m == "" {
			m = ExecutionSync
		}
		modes[tools[i].Name] = m
	}
	return modes
}
