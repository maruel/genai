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
	"net/http"
	"reflect"
	"slices"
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

// ConnectLiveSession opens an OpenAI GPT-Live session, such as gpt-live-1.2,
// with an explicit model and HTTP authentication transport. GPT-Live models
// reject /v1/realtime; they use this full-duplex protocol instead. It sends
// session.start and waits for session.started. No model-list request occurs.
//
// The session reports [genai.RealtimeTurnDuplex]: stream audio at playback
// speed without Commit, and the model decides when to speak.
// It does not report [genai.RealtimeCapabilities.TurnEvents]: it emits no
// GenerationDone or TurnDone, so the caller infers turn ends.
// The session timeline advances only as input audio arrives: text sent while
// no audio streams stays pending and can fail with a
// context_injection_incomplete error event. The session therefore streams
// 100 ms of silence each 100 ms while the caller sends no audio for longer
// than 150 ms, so a caller may send speech only. Output audio streams
// continuously, silence included. Input and output share
// one mono PCM16 rate: 24 kHz by default, or 16 kHz when
// [genai.RealtimeOptionAudio] requests it for InputFormat, OutputFormat or both.
// The model always streams input and output transcript deltas, so the
// InputTranscription and OutputTranscription flags are accepted and change
// nothing. Output is audio only.
//
// GPT-Live cannot call tools itself. [genai.RealtimeOptionTools] enables
// Responses delegation: the Live model hands tasks to a backend Responses
// model, [RealtimeOption.LiveDelegationModel] or gpt-6-luna by default, which
// calls the function tools. Backend usage is billed separately. GPT-Live does
// not see the backend tools, so a "Backend tools" section listing each tool's
// name and description, and when to delegate, is appended to the
// instructions.
// [RealtimeOption.ParallelToolCalls] applies to the backend.
//
// Rejected with [base.ErrNotSupported] before dialing: [genai.RealtimeTurnManual],
// [genai.RealtimeTurnServer], [genai.RealtimeOptionTranscription], text output
// [genai.Modalities], InputLanguage, OutputLanguage, a non-empty
// [genai.EffortLevel], and [RealtimeOption] fields other than Endpoint,
// VoiceID, LiveDelegationModel, ParallelToolCalls and the keepalive durations.
// State the reply language in the instructions.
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
	o := openaibase.RealtimeOption{}
	var voice string
	var tools []genai.RealtimeTool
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
		case *genai.RealtimeOptionTools:
			tools = v.Tools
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
		case *openaibase.RealtimeOption:
			o = *v
			unsupported = append(unsupported, unsupportedLiveOptions(&o)...)
		default:
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}
	if len(unsupported) != 0 {
		return nil, fmt.Errorf("OpenAI Live: %w", &base.ErrNotSupported{Options: unsupported})
	}
	if voice != "" && o.VoiceID != "" {
		return nil, errors.New("OpenAI Live cannot set both openaibase.Voice and VoiceID")
	}
	var names []string
	if len(tools) != 0 {
		// gpt-6-luna is the default backend recommended by
		// https://developers.openai.com/api/docs/guides/live-delegation
		r := &LiveResponsesDelegation{Model: cmp.Or(o.LiveDelegationModel, "gpt-6-luna"), ParallelToolCalls: o.ParallelToolCalls}
		if err := r.Tools.Init(tools); err != nil {
			return nil, err
		}
		names = r.Tools.Names()
		start.Session.Delegation = &LiveDelegation{Type: LiveDelegationResponses, Responses: r}
		start.Session.Instructions = liveToolInstructions(start.Session.Instructions, tools)
	} else if o.LiveDelegationModel != "" || o.ParallelToolCalls != nil {
		return nil, errors.New("OpenAI Live LiveDelegationModel and ParallelToolCalls require RealtimeOptionTools")
	}
	start.Session.Audio.Format = openaibase.AudioFormat{Type: openaibase.AudioPCM, Rate: cmp.Or(rate, liveRate)}
	if voice != "" || o.VoiceID != "" {
		start.Session.Audio.Output = &LiveAudioOutput{Voice: openaibase.Voice{Name: voice, ID: o.VoiceID}}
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
	s := &LiveSession{ws: ws, pingTimeout: o.PingTimeout, sendMu: make(chan struct{}, 1), ended: make(chan struct{}), batches: map[string][]genai.ToolCall{}, calls: realtime.NewToolCalls(names, maxTools, maxToolHistory)}
	if err := s.setup(ctx, data, &start.Session); err != nil {
		return nil, errors.Join(err, ws.Close())
	}
	s.info.Capabilities.ToolResults = len(tools) != 0
	keepalive, err := json.Marshal(&LiveAudioAppendMessage{Type: LiveEventInputAudioAppend, Audio: make([]byte, s.info.InputFormat.SampleRate*2*int(liveKeepaliveTick)/int(time.Second)), EventID: LiveKeepaliveEventID}, internal.JSONMarshalOptions)
	if err != nil {
		return nil, errors.Join(fmt.Errorf("encode OpenAI Live keepalive: %w", err), ws.Close())
	}
	s.lastAudio = time.Now()
	// The keepalive lives as long as the connection, past the setup context.
	life := context.WithoutCancel(ctx)
	s.wg.Go(func() { s.keepalive(life, keepalive) })
	return s, nil
}

// unsupportedOptions names the [openaibase.RealtimeOption] fields Live cannot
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
// Use [ConnectLiveSession] to open one.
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

	mu sync.Mutex
	// batches holds the open batch of each delegation until its backend
	// response ends. calls bounds them together.
	batches map[string][]genai.ToolCall
	calls   realtime.ToolCalls
	// seconds is the cumulative billed duration last reported.
	seconds float64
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
		LiveEventDelegationCreated, LiveEventInputAudioAppend, LiveEventInputAudioMuted, LiveEventInputAudioUnmuted,
		LiveEventInstructionsAppended, LiveEventOutputAudioFixturePlayed, LiveEventOutputAudioFixturePlaying,
		LiveEventSessionStarted, LiveEventSessionUpdated, LiveEventThinkingAppended,
		LiveEventTransportAnswered, LiveEventTransportDTMFReceived, LiveEventTransportDTMFSend,
		LiveEventTransportDTMFSent, LiveEventTransportFailed, LiveEventTransportRinging:
		e.Kind = genai.RealtimeEventProvider
		e.ProviderEvent = &env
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

var _ genai.RealtimeSession = (*LiveSession)(nil)
