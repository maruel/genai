// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Stateful realtime conversation contracts independent of provider transports.
//
// [Provider.ConnectRealtime] opens a bidirectional [RealtimeSession] alongside
// the request-oriented API. The session owns provider conversation state. The
// application owns capture, playback, voice activity detection, tool execution,
// and reconnection.
//
// The server prepares a [RealtimePeer] with the API key, hands its
// [RealtimePeerPlan] to a remote client such as a browser or a mobile app, and
// exchanges the client's SDP offer for the provider's answer. Audio then flows
// between the client and the provider over RTP; the server never sees it. The
// server controls the conversation through a media-less [RealtimeSession] over
// the provider's server control connection, or over data channels that the
// client relays through a [RealtimeRelay] when the provider has none.

package genai

import (
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"slices"
	"strings"

	"golang.org/x/text/language"
)

// RealtimeSession is one provider-owned conversation and its transport.
//
// One goroutine receives events while other goroutines may call Send. Concurrent
// sends are serialized; callers must order dependent commands themselves. Close
// may run concurrently and wakes blocked Send and Receive calls. Call it once.
// The session does not reconnect, replay, execute tools, detect voice activity,
// or resample.
type RealtimeSession interface {
	io.Closer
	// Info returns immutable native formats, accepted input kinds, configured
	// features, and accepted operations after setup. The result must satisfy
	// [RealtimeSessionInfo.Validate].
	Info() RealtimeSessionInfo
	// Send applies one complete command to the session and writes it to the
	// provider. It rejects invalid, unsupported, and out-of-order commands before
	// the first wire write. It serializes concurrent calls, translates the command
	// into the provider's wire messages, and updates local correlation only after
	// every frame is written. Input buffers are borrowed until Send returns and are
	// not retained. A successful return means written, not accepted by the
	// provider. A write failure may leave a partial transaction and terminates the
	// session; do not retry it.
	Send(ctx context.Context, input RealtimeInput) error
	// Receive returns the events as they arrive from the server. Slow consumers
	// apply backpressure; providers must bound frame sizes and any pending events
	// rather than queue indefinitely. Unknown wire events may be skipped or returned
	// as [RealtimeEventProvider] events; malformed recognized events are errors. Yielded
	// content must satisfy [RealtimeContent.Validate]. The sequence stops after the
	// first error, including [io.EOF] for normal peer closure. Breaking out stops
	// receiving without closing the session. Canceling ctx terminates the transport.
	Receive(ctx context.Context) iter.Seq2[RealtimeEvent, error]
}

// RealtimeOption configures a realtime session.
//
// Portable options are [RealtimeOptionInstructions], [RealtimeOptionAudio],
// [RealtimeOptionTools], [RealtimeTurnDetection], and [Modalities]. [Modalities] selects
// output modalities and accepts only [ModalityAudio] and [ModalityText]; empty
// uses the provider's default output mode. Input is per command: audio, a
// document, text, or tool results.
//
// A provider may define its own option type for settings that have no portable
// meaning. A provider rejects options it cannot honor rather than ignoring them.
//
//nolint:iface // Separate option categories are distinct public contracts.
type RealtimeOption interface {
	Validate() error
}

// AudioFormat describes raw mono PCM16LE at SampleRate Hz. genai never
// resamples; callers convert at the capture and playback boundaries or request
// another input rate with [RealtimeOptionAudio.InputFormat].
type AudioFormat struct {
	SampleRate int
}

// Validate checks that SampleRate is positive.
func (f *AudioFormat) Validate() error {
	if f.SampleRate <= 0 {
		return errors.New("sample rate must be positive")
	}
	return nil
}

// RealtimeTurnDetection selects who decides when the model speaks: the caller,
// provider voice activity detection, or a full-duplex model itself. Whether a
// session marks the end of each turn with events is a separate fact,
// [RealtimeCapabilities.TurnEvents].
//
// As an option it requests [RealtimeTurnManual] or [RealtimeTurnServer].
// [RealtimeSessionInfo.TurnDetection] reports the accepted mode, which may also
// be [RealtimeTurnDuplex].
type RealtimeTurnDetection string

// Validate implements [RealtimeOption]. It rejects [RealtimeTurnDuplex], which
// a session reports but a caller cannot request.
func (o RealtimeTurnDetection) Validate() error {
	switch o {
	case "", RealtimeTurnManual, RealtimeTurnServer:
		return nil
	case RealtimeTurnDuplex:
		return errors.New("duplex turn detection is reported by a full-duplex model, not requested")
	default:
		return fmt.Errorf("unknown turn detection %q", o)
	}
}

// [RealtimeTurnDetection] values. Empty selects the provider's documented default.
const (
	// RealtimeTurnManual turns end when the caller commits audio or requests a
	// response.
	RealtimeTurnManual RealtimeTurnDetection = "manual"
	// RealtimeTurnServer turns end when provider voice activity detection
	// detects the end of user speech.
	RealtimeTurnServer RealtimeTurnDetection = "server"
	// RealtimeTurnDuplex means the model listens and speaks at the same time
	// and decides on its own when to speak. Only
	// [RealtimeSessionInfo.TurnDetection] reports it: a session of a
	// full-duplex model reports it when the caller requests the default turn
	// mode, and its provider rejects a requested [RealtimeTurnManual] or
	// [RealtimeTurnServer].
	//
	// The caller streams [RealtimeInputContent.Audio] at playback speed without
	// Commit, silence included between utterances: a model may advance only as
	// input audio arrives, so a prompt sent while no audio streams can stay
	// unanswered. Capabilities.AudioCommit is false. Text with Generate prompts
	// the model to speak, when the session accepts text. Output may arrive at
	// any time, and output audio may stream silence while the model does not
	// speak. The session emits no [RealtimeEventInputSpeechStart] or
	// [RealtimeEventInputSpeechEnd]. It emits [RealtimeEventGenerationDone] and
	// [RealtimeEventTurnDone] only when it reports
	// [RealtimeCapabilities.TurnEvents]; otherwise a caller that needs a turn
	// boundary infers it, for example from a period without text or output
	// transcript.
	RealtimeTurnDuplex RealtimeTurnDetection = "duplex"
)

// RealtimeOptionInstructions supplies session instructions.
type RealtimeOptionInstructions string

// Validate implements [RealtimeOption].
func (RealtimeOptionInstructions) Validate() error { return nil }

// RealtimeOptionAudio requests voice selection, the input and output audio
// formats and audio transcripts. Transcription is opt-in and independent of generated text
// output. A false transcription field requests no transcription but does not
// promise that the provider sends no transcript events; callers must handle
// them either way.
type RealtimeOptionAudio struct {
	Voice string
	// InputLanguage is the BCP 47 tag of the language spoken in input audio,
	// for input transcription and transcription sessions. Empty lets the model
	// detect it. The provider passes it to the model's native setting, which
	// may force the language or only bias recognition. A provider without one
	// returns base.ErrNotSupported.
	InputLanguage string
	// OutputLanguage is the BCP 47 tag of the language the model replies in,
	// for conversation sessions. Empty lets the model choose, usually the
	// user's language. The provider passes it to the model's native setting,
	// which may force the language or only bias it; each provider's
	// ConnectRealtime documents which. A provider without one returns
	// base.ErrNotSupported, so callers that also name the language in the
	// instructions can retry without it.
	OutputLanguage string
	// InputFormat requests the format of [RealtimeInputContent.Audio]; the
	// provider resamples it to the model rate. Zero keeps the provider's native
	// format. A provider that cannot accept the rate returns
	// base.ErrNotSupported. [RealtimeSessionInfo.InputFormat] reports the
	// accepted format.
	InputFormat AudioFormat
	// OutputFormat requests the format of generated audio,
	// [RealtimeEventContentAudio]. Zero keeps the provider's native format. A
	// provider that cannot produce the rate returns base.ErrNotSupported before
	// it connects. [RealtimeSessionInfo.OutputFormat] reports the actual format.
	OutputFormat        AudioFormat
	InputTranscription  bool
	OutputTranscription bool
}

// Validate implements [RealtimeOption].
func (o *RealtimeOptionAudio) Validate() error {
	if o.InputFormat != (AudioFormat{}) {
		if err := o.InputFormat.Validate(); err != nil {
			return fmt.Errorf("input format: %w", err)
		}
	}
	if o.OutputFormat != (AudioFormat{}) {
		if err := o.OutputFormat.Validate(); err != nil {
			return fmt.Errorf("output format: %w", err)
		}
	}
	if o.InputLanguage != "" {
		if _, err := language.Parse(o.InputLanguage); err != nil {
			return fmt.Errorf("input language %q: %w", o.InputLanguage, err)
		}
	}
	if o.OutputLanguage != "" {
		if _, err := language.Parse(o.OutputLanguage); err != nil {
			return fmt.Errorf("output language %q: %w", o.OutputLanguage, err)
		}
	}
	return nil
}

// RealtimeOptionTranscription opens a transcription session instead of a
// conversation: it transcribes user audio and never generates a response. It
// accepts only [RealtimeInputContent] with Audio or Commit, and emits input
// transcript, error and TurnDone events.
//
// Commit ends the utterance: the session emits its complete transcript as a
// final [RealtimeEventTranscriptInput], then [RealtimeEventTurnDone]. Each provider
// documents whether the session accepts another utterance afterwards.
//
// [RealtimeOptionAudio] may select InputFormat and InputLanguage. Providers
// reject a voice, an output language, an output format, output transcription,
// instructions, tools, output modalities and server turn detection.
type RealtimeOptionTranscription struct{}

// Validate implements [RealtimeOption].
func (RealtimeOptionTranscription) Validate() error { return nil }

// RealtimeOptionTools declares session tools. The application owns their execution.
type RealtimeOptionTools struct {
	Tools []RealtimeTool
}

// Validate implements [RealtimeOption].
func (o *RealtimeOptionTools) Validate() error {
	return validateRealtimeTools(o.Tools)
}

// RealtimeTool declares one session tool and hints about how a provider runs
// its calls.
type RealtimeTool struct {
	ToolDef

	// ReadOnly hints that the tool does not change state, like the MCP
	// readOnlyHint annotation. A provider may rerun a read-only call or reuse an
	// earlier result. The zero value means the tool may have side effects.
	ReadOnly bool
	// Async requests that a call not block the response. The model may keep
	// speaking and end the turn before the result arrives; the result batch then
	// starts a new response. The provider may cancel a pending call with
	// [RealtimeEventToolCallsCancelled], and a model may call the tool again
	// with revised arguments. It is a hint: a provider without non-blocking
	// execution, or without it for this combination of fields, ignores it and
	// the turn waits for the result, and some models never block on a call. The
	// zero value requests a synchronous call.
	Async bool
}

// Validate checks the definition and that the tool has a callback or an object
// input schema.
func (t *RealtimeTool) Validate() error {
	if err := t.ToolDef.Validate(); err != nil {
		return err
	}
	if t.Callback == nil && len(t.InputSchemaOverride) == 0 {
		return fmt.Errorf("tool %q requires a callback or input schema", t.Name)
	}
	schema, err := t.GetInputSchema()
	if err != nil {
		return fmt.Errorf("tool %q schema: %w", t.Name, err)
	}
	var object map[string]jsontext.Value
	if err := json.Unmarshal(schema, &object); err != nil || object == nil {
		return fmt.Errorf("tool %q requires an object input schema", t.Name)
	}
	return nil
}

func validateRealtimeTools(tools []RealtimeTool) error {
	for i := range tools {
		if err := tools[i].Validate(); err != nil {
			return fmt.Errorf("tool %d: %w", i, err)
		}
		for j := range i {
			if tools[j].Name == tools[i].Name {
				return fmt.Errorf("duplicate tool name %q", tools[i].Name)
			}
		}
	}
	return nil
}

// RealtimeCapabilities describes the operations this configured session
// accepts and the turn events it emits. A false operation field means the
// provider rejects that command with base.ErrNotSupported. Configured features
// are reported by [RealtimeSessionInfo], not here.
//
// AudioCommit reports that [RealtimeInputContent.Commit] commits manual-turn audio.
// ToolResults reports that the session accepts tool result batches.
type RealtimeCapabilities struct {
	AudioCommit    bool
	CancelResponse bool
	// PlaybackReports reports that the provider paces and cuts its speech by
	// what the remote client played. Such a [RealtimeSessionInfo.PeerMedia]
	// session needs a [RealtimePlayback] every 100 ms while the client receives
	// audio; without them, the provider goes silent and ends its reply.
	PlaybackReports bool
	ToolResults     bool
	Truncate        bool
	// TurnEvents reports that the session ends each turn with
	// [RealtimeEventTurnDone], preceded by [RealtimeEventGenerationDone] for
	// each response the turn generated. Every [RealtimeTurnManual] and
	// [RealtimeTurnServer] session reports it; a [RealtimeTurnDuplex] session
	// may not, and its caller then infers turn ends.
	TurnEvents bool
	Update     RealtimeUpdateCapabilities
}

// RealtimeUpdateCapabilities describes the session settings this configured
// session accepts at runtime. ToolChoice covers auto and none; required has its
// own field because some providers can clear tools but cannot force a call.
// VoiceBeforeOutput rejects a voice change after the session produced audio.
type RealtimeUpdateCapabilities struct {
	Instructions       bool
	Tools              bool
	ToolChoice         bool
	ToolChoiceRequired bool
	MaxOutputTokens    bool
	OutputModalities   bool
	TurnDetection      bool
	VoiceBeforeOutput  bool
}

// RealtimeSessionInfo contains the accepted session identity, audio formats,
// accepted input kinds, turn mode, and capabilities. IDs are provider-supplied
// when available; an empty ID means none was supplied.
type RealtimeSessionInfo struct {
	ID string
	// InputFormat is the accepted format of audio input: the requested
	// [RealtimeOptionAudio.InputFormat] or the provider's native format.
	InputFormat AudioFormat
	// OutputFormat is the native format of generated audio. It is zero when the
	// session generates no audio, for a model without audio generation.
	OutputFormat AudioFormat
	// InputModalities lists the payload kinds the session encodes: [ModalityAudio],
	// [ModalityImage], and [ModalityText]. It states what the transport accepts.
	InputModalities []Modality
	// TurnDetection is the accepted turn mode: manual, server, or
	// [RealtimeTurnDuplex] for a full-duplex model.
	TurnDetection RealtimeTurnDetection
	Capabilities  RealtimeCapabilities
	// PeerMedia reports that a remote WebRTC client, not this session, exchanges
	// the conversation's audio with the provider, as in a session from
	// [RealtimePeer.Session]. The session sends and emits no audio:
	// [RealtimeSessionInfo.InputFormat] and [RealtimeSessionInfo.OutputFormat]
	// are zero, [RealtimeSessionInfo.InputModalities] omits [ModalityAudio], and
	// [RealtimeSession.Send] rejects [RealtimeInputContent.Audio] and
	// [RealtimeInputContent.Commit] with [github.com/maruel/genai/base.ErrNotSupported].
	PeerMedia bool
}

// Validate checks the invariants every [RealtimeSession.Info] must satisfy:
// valid formats, or none and no audio input with PeerMedia, at least one
// distinct supported input kind, an accepted turn mode,
// [RealtimeCapabilities.TurnEvents] for a [RealtimeTurnManual] or
// [RealtimeTurnServer] session, and no [RealtimeCapabilities.AudioCommit] for a
// [RealtimeTurnDuplex] or PeerMedia session.
func (i *RealtimeSessionInfo) Validate() error {
	if i.PeerMedia {
		if i.InputFormat != (AudioFormat{}) || i.OutputFormat != (AudioFormat{}) {
			return errors.New("peer media: the session reports an audio format")
		}
		if slices.Contains(i.InputModalities, ModalityAudio) {
			return errors.New("peer media: the session accepts audio input")
		}
		if i.Capabilities.AudioCommit {
			return errors.New("peer media: the session reports AudioCommit")
		}
	} else if err := i.InputFormat.Validate(); err != nil {
		return fmt.Errorf("input format: %w", err)
	}
	if i.OutputFormat != (AudioFormat{}) {
		if err := i.OutputFormat.Validate(); err != nil {
			return fmt.Errorf("output format: %w", err)
		}
	}
	if len(i.InputModalities) == 0 {
		return errors.New("input modalities: session states no accepted input")
	}
	for j, m := range i.InputModalities {
		switch m {
		case ModalityAudio, ModalityImage, ModalityText:
		default:
			return fmt.Errorf("input modalities: unsupported %q", m)
		}
		if slices.Contains(i.InputModalities[:j], m) {
			return fmt.Errorf("input modalities: duplicate %q", m)
		}
	}
	switch i.TurnDetection {
	case RealtimeTurnManual, RealtimeTurnServer:
		if !i.Capabilities.TurnEvents {
			return fmt.Errorf("capabilities: a %s session does not report TurnEvents", i.TurnDetection)
		}
		return nil
	case RealtimeTurnDuplex:
		if i.Capabilities.AudioCommit {
			return errors.New("capabilities: a duplex session reports AudioCommit")
		}
		return nil
	}
	return fmt.Errorf("turn detection: must be %q, %q or %q, got %q", RealtimeTurnManual, RealtimeTurnServer, RealtimeTurnDuplex, i.TurnDetection)
}

// RealtimeInput is one command sent to [RealtimeSession]. Only the types in this
// package implement it.
type RealtimeInput interface {
	realtimeInput()
	Validate() error
}

// RealtimeToolCallCancelledError means a tool result batch matched one or more
// calls the provider cancelled, as reported by
// [RealtimeEventToolCallsCancelled]. A result can race that event. The batch was
// rejected locally without wire effects. Callers may discard the listed calls
// and retry the remaining results.
type RealtimeToolCallCancelledError struct {
	// ToolCallIDs are the cancelled calls matched in the rejected batch.
	ToolCallIDs []string
}

// Error implements error.
func (e *RealtimeToolCallCancelledError) Error() string {
	return "realtime tool result batch contains cancelled calls: " + strings.Join(e.ToolCallIDs, ", ")
}

// RealtimeInputContent sends one content command. Audio is selected by Audio or
// Commit; otherwise one of Doc or ToolResults is set, and Text may accompany Doc
// as one turn. The zero value is invalid.
//
// Audio appends PCM at Info().InputFormat to the buffered user audio. Commit
// commits the buffer and may close the provider audio stream; an empty Commit
// commits audio sent earlier. Generate requests a reply and commits nonempty
// audio first when needed. Commit and Generate may be combined: Commit
// finalizes buffered audio, then Generate requests the response. With server
// turn detection, the provider may ignore Generate and reply on its own. A
// [RealtimeTurnDuplex] session takes audio at playback speed without Commit or
// Generate, and the model replies when it decides to.
//
// Doc adds a user turn carrying the document. Text, when set, follows it in the
// same turn and Generate requests the response. Each provider bounds the document
// size. A model that turns the document down reports a [RealtimeEventError] for the
// command.
//
// Text adds a user text turn, or follows the document when Doc is set.
// Generate=false adds passive context; Generate=true submits the turn and
// requests a response. An empty Text with Generate=true requests a response
// from the current context. Providers without an explicit generation command may
// ignore it.
//
// ToolResults answers completed calls. Send complete batches to preserve
// parallel call order. Tool results always request a response; Generate is
// ignored for this payload. Results of blocking calls continue the turn that
// issued them. Results of non-blocking calls, see [RealtimeTool.Async], may
// arrive after that turn's [RealtimeEventTurnDone]; they start a new response,
// which ends with its own TurnDone. Results for cancelled calls fail with
// [RealtimeToolCallCancelledError].
type RealtimeInputContent struct {
	// Audio appends PCM at Info().InputFormat. It may be empty only with Commit.
	Audio []byte
	// Doc adds a user turn carrying the document. Text may follow it.
	Doc Doc
	// Text adds a user text turn. It may be empty only with Generate.
	Text string
	// ToolResults answers completed calls. It always requests a response, which
	// starts a new one for background calls whose turn already ended.
	ToolResults []ToolCallResult
	// Commit commits buffered audio. Alone it does not request a reply; with
	// Generate it commits before requesting one.
	Commit bool
	// Generate requests a response. It commits nonempty audio first.
	Generate bool
}

// Validate checks that one payload is set and that its flags are valid.
func (i RealtimeInputContent) Validate() error { //nolint:gocritic // hugeParam: value receiver keeps the command a valid RealtimeInput, including non-addressable literals.
	switch {
	case i.Audio != nil || i.Commit:
		if i.Text != "" || !i.Doc.IsZero() || i.ToolResults != nil {
			return errors.New("realtime input content sets more than one payload")
		}
		if len(i.Audio)%2 != 0 {
			return errors.New("audio must contain complete PCM16 samples")
		}
		if len(i.Audio) == 0 && !i.Commit {
			return errors.New("audio requires samples unless Commit")
		}
	case i.ToolResults != nil:
		if i.Text != "" || !i.Doc.IsZero() {
			return errors.New("realtime input content sets more than one payload")
		}
		if len(i.ToolResults) == 0 {
			return errors.New("tool results are required")
		}
		for j := range i.ToolResults {
			r := &i.ToolResults[j]
			if err := r.Validate(); err != nil {
				return fmt.Errorf("tool result %d: %w", j, err)
			}
			if r.ID == "" || r.Name == "" {
				return errors.New("realtime tool results require both ID and Name")
			}
			for k := range j {
				if i.ToolResults[k].ID == r.ID {
					return fmt.Errorf("duplicate tool result ID %q", r.ID)
				}
			}
		}
	case !i.Doc.IsZero():
		if err := i.Doc.Validate(); err != nil {
			return fmt.Errorf("doc: %w", err)
		}
	default:
		if i.Text == "" && !i.Generate {
			return errors.New("realtime input content requires audio, a document, text, or tool results")
		}
	}
	return nil
}

func (RealtimeInputContent) realtimeInput() {}

// RealtimeCancel stops generation, optionally targeting ResponseID. It does not
// remove conversation history or queued playback, except that a
// [RealtimeSessionInfo.PeerMedia] session also drops the reply's audio that the
// provider buffers for the client, with the history the client then never hears,
// where the provider can.
type RealtimeCancel struct {
	ResponseID string
}

// Validate implements [RealtimeInput].
func (RealtimeCancel) Validate() error { return nil }

func (RealtimeCancel) realtimeInput() {}

// RealtimeTruncate reconciles unheard output audio in ItemID at ContentIndex and
// AudioEndMS. It requires Capabilities.Truncate and does not stop generation.
type RealtimeTruncate struct {
	ItemID       string
	ContentIndex int
	AudioEndMS   int64
}

// Validate checks the truncation target.
func (i RealtimeTruncate) Validate() error {
	if i.ItemID == "" || i.ContentIndex < 0 || i.AudioEndMS < 0 {
		return errors.New("truncate requires ItemID and nonnegative ContentIndex and AudioEndMS")
	}
	return nil
}

func (RealtimeTruncate) realtimeInput() {}

// RealtimePlayback reports the audio that the remote client of a
// [RealtimeSessionInfo.PeerMedia] session played. It requires
// Capabilities.PlaybackReports.
//
// The fields are the cumulative RTCInboundRtpStreamStats counters of the
// provider's audio track, in samples at 48 kHz
// (https://www.w3.org/TR/webrtc-stats/#inboundrtpstats-dict*). They count audio
// that the client received and muted as played.
//
// [RealtimeSession.Send] delivers a report without waiting for other inputs in
// progress.
type RealtimePlayback struct {
	JitterBufferEmittedCount       int64
	RemovedSamplesForAcceleration  int64
	InsertedSamplesForDeceleration int64
	ConcealedSamples               int64
	TotalSamplesReceived           int64
}

// Validate rejects negative counters.
func (i RealtimePlayback) Validate() error {
	if min(i.JitterBufferEmittedCount, i.RemovedSamplesForAcceleration, i.InsertedSamplesForDeceleration, i.ConcealedSamples, i.TotalSamplesReceived) < 0 {
		return errors.New("playback counters must be nonnegative")
	}
	return nil
}

func (RealtimePlayback) realtimeInput() {}

// RealtimeUpdate changes live session settings. A nil field is unchanged.
// Tools replaces every declaration and may be an empty list to clear them.
// Instructions may be empty to clear them. MaxOutputTokens must be positive.
// TurnDetection selects manual or server turns; no session switches to or from
// [RealtimeTurnDuplex]. Voice changes only before output audio on providers
// that report VoiceBeforeOutput.
type RealtimeUpdate struct {
	Instructions     *string
	Tools            *[]RealtimeTool
	ToolChoice       *ToolCallRequest
	MaxOutputTokens  *int64
	OutputModalities *Modalities
	TurnDetection    *RealtimeTurnDetection
	Voice            *string
}

// Validate rejects empty, malformed, or ambiguous updates.
func (u RealtimeUpdate) Validate() error {
	if u.Instructions == nil && u.Tools == nil && u.ToolChoice == nil && u.MaxOutputTokens == nil && u.OutputModalities == nil && u.TurnDetection == nil && u.Voice == nil {
		return errors.New("realtime update requires at least one setting")
	}
	if u.Tools != nil {
		if err := validateRealtimeTools(*u.Tools); err != nil {
			return err
		}
	}
	if u.ToolChoice != nil {
		switch *u.ToolChoice {
		case ToolCallAny, ToolCallNone, ToolCallRequired:
		default:
			return fmt.Errorf("unknown realtime tool choice %d", *u.ToolChoice)
		}
	}
	if u.MaxOutputTokens != nil && *u.MaxOutputTokens <= 0 {
		return errors.New("max output tokens must be positive")
	}
	if u.TurnDetection != nil {
		if *u.TurnDetection == "" {
			return errors.New("turn detection must not be empty")
		}
		if err := u.TurnDetection.Validate(); err != nil {
			return err
		}
	}
	if u.OutputModalities != nil {
		if len(*u.OutputModalities) == 0 {
			return errors.New("output modalities must not be empty")
		}
		for i, m := range *u.OutputModalities {
			if m != ModalityAudio && m != ModalityText {
				return fmt.Errorf("unsupported realtime output modality %q", m)
			}
			if slices.Contains((*u.OutputModalities)[:i], m) {
				return fmt.Errorf("duplicate output modality %q", m)
			}
		}
	}
	return nil
}

func (RealtimeUpdate) realtimeInput() {}

// RealtimeEventKind identifies an event emitted by a session.
type RealtimeEventKind string

// [RealtimeEventKind] values. Each kind defines the [RealtimeEvent] fields that
// apply to it.
const (
	// RealtimeEventContentAudio carries one chunk of generated PCM audio at
	// Info().OutputFormat. Chunks may split words and utterances arbitrarily.
	RealtimeEventContentAudio RealtimeEventKind = "audio"
	// RealtimeEventContentText carries generated text. Content.Text is a delta unless
	// Final is true, in which case it replaces the accumulated deltas.
	RealtimeEventContentText RealtimeEventKind = "text"
	// RealtimeEventContentReasoning carries reasoning text that the provider
	// separates from the answer. Content.Reasoning is a delta.
	RealtimeEventContentReasoning RealtimeEventKind = "reasoning"
	// RealtimeEventContentToolCalls carries complete function calls from one response.
	// Arguments are validated JSON, and IDs are unique and nonempty. The caller
	// executes the calls and sends the results in [RealtimeInputContent.ToolResults].
	// A turn with blocking calls cannot complete until it receives their
	// results. A non-blocking call, see [RealtimeTool.Async], does not hold the
	// turn: GenerationDone and TurnDone may follow before its result, and the
	// result batch starts a new response.
	RealtimeEventContentToolCalls RealtimeEventKind = "tool_calls"
	// RealtimeEventToolCallsCancelled reports that the provider cancelled
	// pending calls, listed in Content.ToolCallIDs. Stop executing them and do
	// not send their results; a result for one of them fails with
	// [RealtimeToolCallCancelledError]. A call that already ran cannot be
	// recalled; undo its effects when possible. A provider that revises a call's
	// arguments cancels the call and issues a new one with its own ID. The event
	// does not end the turn.
	RealtimeEventToolCallsCancelled RealtimeEventKind = "tool_calls_cancelled"
	// RealtimeEventError reports a recoverable provider error. The session
	// remains usable.
	RealtimeEventError RealtimeEventKind = "error"
	// RealtimeEventGenerationDone reports that the provider ended generation for
	// one response. Playback may continue, and a response that only calls tools
	// also emits it. It does not end the turn. An interrupted response also emits
	// it before TurnDone. Only a session that reports
	// [RealtimeCapabilities.TurnEvents] emits it.
	RealtimeEventGenerationDone RealtimeEventKind = "generation_done"
	// RealtimeEventInputSpeechEnd reports that provider voice activity detection
	// stopped detecting user speech. It occurs only with server turn detection;
	// manual turns disable provider VAD. ItemID may identify the user item. The
	// provider may separately commit audio or start a response when configured;
	// this event guarantees neither.
	RealtimeEventInputSpeechEnd RealtimeEventKind = "input_speech_end"
	// RealtimeEventInputSpeechStart reports that provider voice activity detection
	// detected user speech. It occurs only with server turn detection; manual
	// turns disable provider VAD. ItemID may identify the user item that speech
	// will create. It does not guarantee that a turn produces a response.
	RealtimeEventInputSpeechStart RealtimeEventKind = "input_speech_start"
	// RealtimeEventInterrupted reports that the provider stopped the active
	// response before normal completion. Stop and discard queued playback. The
	// session remains usable.
	//
	// A [RealtimeSessionInfo.PeerMedia] session also emits it when the provider
	// drops audio that it buffers for the client, once for each response with
	// dropped audio. Such a response may have completed generation: the event
	// then follows its GenerationDone, and its TurnDone if any, and neither
	// repeats.
	RealtimeEventInterrupted RealtimeEventKind = "interrupted"
	// RealtimeEventPeerRenegotiate reports that the provider is about to end
	// the media connection of a [RealtimeSessionInfo.PeerMedia] session. Have
	// the remote client build a new peer connection from [RealtimePeer.Plan]
	// and pass its offer to [RealtimePeer.Answer]. The session continues.
	RealtimeEventPeerRenegotiate RealtimeEventKind = "peer_renegotiate"
	// RealtimeEventProvider carries an event with no portable kind. ProviderEvent
	// holds the concrete provider type. Callers must ignore provider event types
	// they do not handle.
	RealtimeEventProvider RealtimeEventKind = "provider"
	// RealtimeEventTranscriptInput carries a transcription of user audio.
	// Content.Text is a delta unless Final is true, in which case it replaces the
	// accumulated deltas. Transcription is independent of model output and may
	// arrive out of order with respect to response events.
	RealtimeEventTranscriptInput RealtimeEventKind = "input_transcript"
	// RealtimeEventTranscriptInputInterim carries the provider's revisable
	// hypothesis for user speech that [RealtimeEventTranscriptInput] has not yet
	// delivered. Content.Text replaces the previous interim text and may be
	// empty; Final is never set. The next [RealtimeEventTranscriptInput] supersedes
	// it. Providers that only stream append-only input deltas never emit it.
	RealtimeEventTranscriptInputInterim RealtimeEventKind = "input_transcript_interim"
	// RealtimeEventTranscriptOutput carries a transcription of generated audio.
	// Content.Text is a delta unless Final is true, in which case it replaces the
	// accumulated deltas. It is not generated text output; [RealtimeEventContentText]
	// carries that.
	RealtimeEventTranscriptOutput RealtimeEventKind = "output_transcript"
	// RealtimeEventTurnDone reports that the provider completed the current turn.
	// No more output follows for the current input unless the caller submits tool
	// results. It also follows an interrupted, cancelled, or failed response. The
	// session remains open. Only a session that reports
	// [RealtimeCapabilities.TurnEvents] emits it.
	RealtimeEventTurnDone RealtimeEventKind = "turn_done"
	// RealtimeEventUsage reports token usage for one response and may include a
	// rate-limit snapshot. It is not cumulative; sum the token fields across
	// events for session totals. When [Usage.Limits] is set, it replaces the
	// previous limits.
	RealtimeEventUsage RealtimeEventKind = "usage"
)

// RealtimeProviderEvent is a provider-specific event payload. Providers define
// the concrete types and document the event names they represent. Providers use
// it when no portable event kind applies; callers ignore event kinds they do not
// handle.
type RealtimeProviderEvent interface {
	// RealtimeEventName returns the provider's wire event name.
	RealtimeEventName() string
}

// RealtimeContent is the payload of a [RealtimeEvent]. The zero value means the
// event carries no content. At most one of Audio, Text, Reasoning, ToolCalls,
// or ToolCallIDs is set. Final is valid only with Text.
type RealtimeContent struct {
	// Audio is owned PCM at Info().OutputFormat for Audio events.
	Audio []byte
	// Text is a delta for Text and transcript events. When Final is true, Text
	// is the complete text and replaces accumulated deltas.
	Text string
	// Reasoning is a delta for Reasoning events.
	Reasoning string
	// Final marks Text as complete for Text and transcript events.
	Final bool
	// ToolCalls contains complete calls with validated JSON arguments and unique
	// nonempty IDs for ToolCalls events. Providers that omit call IDs must assign
	// session-unique IDs and preserve the original provider correlation internally.
	ToolCalls []ToolCall
	// ToolCallIDs lists the cancelled calls for ToolCallsCancelled events.
	ToolCallIDs []string
}

// Validate rejects multiple payload fields or Final without Text.
func (c *RealtimeContent) Validate() error {
	n := 0
	if len(c.Audio) != 0 {
		n++
	}
	if c.Text != "" {
		n++
	}
	if c.Reasoning != "" {
		n++
	}
	if len(c.ToolCalls) != 0 {
		n++
	}
	if len(c.ToolCallIDs) != 0 {
		n++
	}
	if n > 1 {
		return errors.New("realtime content sets more than one of Audio, Text, Reasoning, ToolCalls, or ToolCallIDs")
	}
	if c.Final && c.Text == "" {
		return errors.New("realtime content Final requires Text")
	}
	return nil
}

// RealtimeEvent is one normalized event. Kind identifies the event; Content
// carries its payload. Provider-specific events use [RealtimeEventProvider].
// Empty IDs mean unspecified. Adapters may assign session-local response
// identities when documented provider boundaries make correlation unambiguous.
type RealtimeEvent struct {
	// Kind identifies the event. GenerationDone means output generation ended,
	// not playback ended. TurnDone means the provider completed its turn, which
	// need not mean session idleness. Interrupted signals the caller to stop
	// playback.
	Kind RealtimeEventKind
	// ResponseID identifies the response within this session. It may be a provider
	// identity or an adapter-assigned identity based on provider turn boundaries.
	ResponseID string
	// ItemID identifies the conversation item when the provider supplies it.
	ItemID string
	// ContentIndex identifies the content part within ItemID.
	ContentIndex int
	// Content is the event payload. Its zero value means the event carries no
	// content.
	Content RealtimeContent
	// Usage is a non-cumulative snapshot for one response. Each Usage event
	// describes its own response; sum them to compute session usage. ResponseID
	// identifies the response when its ownership is known. Limits, when present,
	// replaces the previous rate-limit snapshot. A final
	// [RealtimeEventTranscriptInput] carries the usage of a separately billed
	// transcription model instead, when the provider reports it; add it to the
	// session usage too.
	Usage *Usage
	// Error carries a recoverable provider error for Error events. The session
	// remains usable. Terminal failures are returned by Receive instead.
	Error *RealtimeError
	// ProviderEvent is provider-specific information for this event. It is nil
	// when the provider supplies none. For [RealtimeEventProvider], it is the
	// complete payload.
	ProviderEvent RealtimeProviderEvent
}

// RealtimeError is an error reported by the provider. [RealtimeEventError] carries
// a recoverable one; setup and transport failures are returned directly.
type RealtimeError struct {
	// Code is the provider error code when reported.
	Code string
	// Message is the provider's description of the failure, or a fixed summary
	// when it reports none.
	Message string
	// EventID identifies the rejected client event when reported.
	EventID string
}

// Error implements error.
func (e *RealtimeError) Error() string {
	if e.Code == "" {
		return e.Message
	}
	return e.Code + ": " + e.Message
}

// RealtimePeer is the server half of one provider session whose media a remote
// WebRTC client carries.
//
// Call [RealtimePeer.Answer] with the client's offer, then
// [RealtimePeer.Session] to control the conversation. Methods may be called
// from different goroutines.
type RealtimePeer interface {
	// Close releases the provider-side state the peer owns. Before
	// [RealtimePeer.Session] returns, it ends the provider session when
	// [RealtimePeer.Answer] started one and the provider can end it. Once
	// [RealtimePeer.Session] returned a session, that session owns the provider
	// session and [RealtimePeer.Close] only releases the peer; keep the peer
	// open while the session runs to renegotiate. Call it once.
	io.Closer
	// Plan returns what the remote client needs before it creates an offer.
	// It may request credentials from the provider, which then serve one
	// connection and expire within minutes. Such a provider returns
	// [github.com/maruel/genai/base.ErrNotSupported] for a second plan.
	Plan(ctx context.Context) (RealtimePeerPlan, error)
	// Answer exchanges the remote client's SDP offer for the provider's SDP
	// answer. The offer must contain the gathered ICE candidates: no provider
	// supports trickle ICE. The first call starts the provider session.
	//
	// A later call renegotiates: the client builds a new peer connection from
	// [RealtimePeer.Plan] and the provider moves the media to it, while the
	// conversation and the session from [RealtimePeer.Session] continue. Do it
	// when the session emits [RealtimeEventPeerRenegotiate] or the client lost
	// its connection. A provider that cannot renegotiate returns
	// [github.com/maruel/genai/base.ErrNotSupported].
	Answer(ctx context.Context, offerSDP string) (answerSDP string, err error)
	// Session opens the media-less control session after the first
	// [RealtimePeer.Answer]. Its [RealtimeSessionInfo.PeerMedia] is true. relay
	// carries the data channels that [RealtimePeerPlan] marks
	// [RealtimeDataChannel.Relay]; pass nil when it marks none. The session
	// uses relay until it ends; the caller owns relay. Call it once.
	Session(ctx context.Context, relay RealtimeRelay) (RealtimeSession, error)
}

// RealtimePeerPlan describes the peer connection the remote client creates.
// The client adds its microphone track, creates the listed data channels,
// gathers ICE candidates, then sends its offer.
type RealtimePeerPlan struct {
	// ICEServers lists the ICE servers the provider requires. When empty, the
	// client uses its default ones. They may hold credentials: pass them to
	// the client only, and never log them.
	ICEServers []RealtimeICEServer
	// RelayOnly restricts the client to the candidates of its TURN servers, the
	// "relay" iceTransportPolicy: the provider accepts no other.
	RelayOnly bool
	// DataChannels lists the data channels the client creates.
	DataChannels []RealtimeDataChannel
}

// RealtimeICEServer is one RTCIceServer.
type RealtimeICEServer struct {
	// URLs lists stun:, stuns:, turn: or turns: URLs.
	URLs []string
	// Username and Credential authenticate to a TURN server. Both are secret.
	Username   string
	Credential string
}

// RealtimeDataChannel describes one data channel the client creates. The zero
// delivery fields select the WebRTC defaults: ordered and reliable.
type RealtimeDataChannel struct {
	// Label is the channel label.
	Label string
	// NegotiatedID, when not nil, makes the client create the channel as
	// negotiated by the application with this stream ID: the provider creates
	// its end by itself and no in-band message opens it.
	NegotiatedID *uint16
	// Unordered lets messages arrive out of order.
	Unordered bool
	// MaxRetransmits, when not nil, bounds the retransmissions of a message,
	// after which it is lost.
	MaxRetransmits *uint16
	// Relay makes the client relay the channel through the server's
	// [RealtimeRelay]: it forwards each message it receives on a channel with
	// this label, including one the provider opens with the same label, and
	// writes each relayed message as text on the channel it created. Without
	// it, the client neither reads nor writes the channel.
	Relay bool
}

// RealtimeRelay carries the messages of relayed data channels between the
// server and the remote client, typically over the client's control
// connection. The server implements it. Its methods may be called
// concurrently.
//
// Relayed messages keep their order in each direction. The relay outlives a
// renegotiation: the client holds the messages it is sent while no channel
// with their label is open and writes them once the new one opens.
type RealtimeRelay interface {
	// Send delivers msg to the client, which writes it on its channel labelled
	// msg.Label. An error ends the session.
	Send(ctx context.Context, msg RealtimeRelayMessage) error
	// Read returns the next message the client received on a relayed channel.
	// It returns when ctx is done. An error ends the session. The
	// implementation bounds the message size, since a remote client sends it;
	// a provider's SDP answer advertises its own data channel maximum.
	Read(ctx context.Context) (RealtimeRelayMessage, error)
}

// RealtimeRelayMessage is one data channel message.
type RealtimeRelayMessage struct {
	// Label is the label of the channel that carries the message.
	Label string
	// Data is the message payload, text or binary as received. The client
	// writes it as text.
	Data []byte
}
