// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for MOSS-Live realtime session setup and conversation events.
//
// Source: https://platform.moss.cn/en/docs/reference/moss-live (WSS /v1/realtime), read
// 2026-12-14 for moss-live-1.1-2026-12-03; enum values re-read 2026-12-16. Field lists were cross-checked against
// examples/browser-demo/runtime/public-fields.json and web/js/public-session.js of the
// official npm package @mossai/mosslive@0.1.0 (published 2026-11-05).

package moss

import (
	"cmp"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"regexp"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
)

// ClientAction is the action of a client frame.
type ClientAction string

// Client actions.
const (
	ClientAttachSession             ClientAction = "attach_session"
	ClientChangeVoice               ClientAction = "change_voice"
	ClientClientContextUpdate       ClientAction = "client_context.update"
	ClientConversationItemCreate    ClientAction = "conversation.item.create"
	ClientConversationItemDelete    ClientAction = "conversation.item.delete"
	ClientConversationItemRetrieve  ClientAction = "conversation.item.retrieve"
	ClientMediaConfigure            ClientAction = "media.configure"
	ClientMediaMode                 ClientAction = "media.mode"
	ClientMediaOutputConfigure      ClientAction = "media.output.configure"
	ClientMicState                  ClientAction = "mic_state"
	ClientPing                      ClientAction = "ping"
	ClientPlaybackChunkCompleted    ClientAction = "playback.chunk.completed"
	ClientPlaybackCompleted         ClientAction = "playback.completed"
	ClientPlaybackStopped           ClientAction = "playback.stopped"
	ClientResponseCancel            ClientAction = "response.cancel"
	ClientResponseCreate            ClientAction = "response.create"
	ClientSessionClose              ClientAction = "session.close"
	ClientSessionCommentaryAppend   ClientAction = "session.commentary.append"
	ClientSessionDelegationCancel   ClientAction = "session.delegation.cancel"
	ClientSessionDelegationList     ClientAction = "session.delegation.list"
	ClientSessionDelegationSubmit   ClientAction = "session.delegation.submit"
	ClientSessionFilesAttach        ClientAction = "session.files.attach"
	ClientSessionInstructionsAppend ClientAction = "session.instructions.append"
	ClientSessionThinkingAppend     ClientAction = "session.thinking.append"
	ClientSessionToolTaskCancel     ClientAction = "session.tool_task.cancel"
	ClientSessionToolTaskRevise     ClientAction = "session.tool_task.revise"
	ClientSessionUpdate             ClientAction = "session.update"
	ClientVideoState                ClientAction = "video.state"
	ClientVideoStreamFocus          ClientAction = "video.stream_focus"
)

// ServerAction is the action of a server frame.
type ServerAction string

// Server actions.
const (
	ServerClientContextUpdated                ServerAction = "client_context.updated"
	ServerConversationItemCreated             ServerAction = "conversation.item.created"
	ServerConversationItemDeleted             ServerAction = "conversation.item.deleted"
	ServerConversationItemRetrieved           ServerAction = "conversation.item.retrieved"
	ServerError                               ServerAction = "error"
	ServerInputCompleted                      ServerAction = "input.completed"
	ServerInputSpeechStarted                  ServerAction = "input.speech.started"
	ServerInputSpeechStopped                  ServerAction = "input.speech.stopped"
	ServerInputTranscriptDone                 ServerAction = "input.transcript.done"
	ServerInputTranscriptRevised              ServerAction = "input.transcript.revised"
	ServerInputTranscriptUpdated              ServerAction = "input.transcript.updated"
	ServerMediaConfigured                     ServerAction = "media.configured"
	ServerMediaOutputConfigured               ServerAction = "media.output.configured"
	ServerOutputTranscriptDone                ServerAction = "output.transcript.done"
	ServerOutputTranscriptUpdated             ServerAction = "output.transcript.updated"
	ServerPong                                ServerAction = "pong"
	ServerResponseAudioContext                ServerAction = "response.audio.context"
	ServerResponseAudioDone                   ServerAction = "response.audio.done"
	ServerResponseAudioStarted                ServerAction = "response.audio.started"
	ServerResponseAudioStop                   ServerAction = "response.audio.stop"
	ServerResponseCancelled                   ServerAction = "response.cancelled"
	ServerResponseCreated                     ServerAction = "response.created"
	ServerResponseDone                        ServerAction = "response.done"
	ServerResponseEnded                       ServerAction = "response.ended"
	ServerResponseFunctionCallArgumentsDone   ServerAction = "response.function_call_arguments.done"
	ServerResponseFunctionCallCancelRequested ServerAction = "response.function_call.cancel_requested"
	ServerResponseInterrupted                 ServerAction = "response.interrupted"
	ServerSessionAttached                     ServerAction = "session_attached"
	ServerSessionClosed                       ServerAction = "session.closed"
	ServerSessionClosing                      ServerAction = "session.closing"
	ServerSessionCommentaryAppended           ServerAction = "session.commentary.appended"
	ServerSessionDelegationCancelled          ServerAction = "session.delegation.cancelled"
	ServerSessionDelegationCreated            ServerAction = "session.delegation.created"
	ServerSessionDelegationListed             ServerAction = "session.delegation.listed"
	ServerSessionDelegationSubmitted          ServerAction = "session.delegation.submitted"
	ServerSessionDelegationUpdated            ServerAction = "session.delegation.updated"
	ServerSessionFilesAttached                ServerAction = "session.files.attached"
	ServerSessionInstructionsAppended         ServerAction = "session.instructions.appended"
	ServerSessionPaused                       ServerAction = "session.paused"
	ServerSessionResumed                      ServerAction = "session.resumed"
	ServerSessionThinkingAppended             ServerAction = "session.thinking.appended"
	ServerSessionToolTaskUpdated              ServerAction = "session.tool_task.updated"
	ServerSessionUpdated                      ServerAction = "session.updated"
	ServerVoiceChanged                        ServerAction = "voice_changed"
)

// ExecutionMode selects how a tool call blocks the model's turn.
type ExecutionMode string

// Execution modes.
const (
	// ExecutionAsyncEffect is a background tool with side effects: the model
	// says the action is under way and ends the turn before the result.
	ExecutionAsyncEffect ExecutionMode = "async_effect"
	// ExecutionAsyncQuery is a background read-only tool: the model says the
	// task is queued and ends the turn before the result.
	ExecutionAsyncQuery ExecutionMode = "async_query"
	// ExecutionSync makes the turn wait for the result. It is the server
	// default.
	ExecutionSync ExecutionMode = "sync"
)

// ToolType is the type of a tool declaration.
type ToolType string

// Tool types.
const (
	ToolFunction ToolType = "function"
)

// AudioFormat is the encoding of media audio.
type AudioFormat string

// Audio formats.
const (
	// AudioMP3 is constant-bitrate mono MP3, downstream only.
	AudioMP3 AudioFormat = "mp3"
	// AudioOpus is a table of Opus packets per binary frame.
	AudioOpus AudioFormat = "opus"
	// AudioPCM16 is mono PCM16LE. It is the default.
	AudioPCM16 AudioFormat = "pcm16"
)

// Playback selects who acknowledges audio playback.
type Playback string

// Playback acknowledgement modes.
const (
	// PlaybackClient makes the client send playback.* acknowledgements. It is
	// the default.
	PlaybackClient Playback = "client"
	// PlaybackServer makes the server acknowledge playback at realtime speed.
	PlaybackServer Playback = "server"
)

// ItemType is the type of a conversation item.
type ItemType string

// Conversation item types.
const (
	ItemFunctionCall       ItemType = "function_call"
	ItemFunctionCallOutput ItemType = "function_call_output"
	ItemMessage            ItemType = "message"
)

// Role is the author of a message item.
type Role string

// Message roles.
const (
	RoleAssistant Role = "assistant"
	RoleUser      Role = "user"
)

// ResponseStatus is the outcome of response.ended.
type ResponseStatus string

// Response statuses.
const (
	// StatusAborted reports a reply withdrawn or merged before it was spoken.
	StatusAborted   ResponseStatus = "aborted"
	StatusCompleted ResponseStatus = "completed"
	StatusFailed    ResponseStatus = "failed"
)

// MemoryScope selects how long the assistant's memory lasts.
type MemoryScope string

// Memory scopes.
const (
	// MemoryScopeSession gives each session its own memory. It is the default.
	MemoryScopeSession MemoryScope = "session"
	// MemoryScopeUser shares long-term memory across the sessions of a user.
	MemoryScopeUser MemoryScope = "user"
)

// DelegationMode selects who runs delegated background tasks.
type DelegationMode string

// Delegation modes.
const (
	// DelegationModeClient makes the caller's own executor run tasks.
	DelegationModeClient DelegationMode = "client"
	// DelegationModeNone disables delegation. It is the default.
	DelegationModeNone DelegationMode = "none"
	// DelegationModeServer runs tasks in the platform-hosted sandbox.
	DelegationModeServer DelegationMode = "server"
)

// DelegationStatus is the state of a delegated task.
type DelegationStatus string

// Delegated task states.
const (
	DelegationStatusAccepted  DelegationStatus = "accepted"
	DelegationStatusCancelled DelegationStatus = "cancelled"
	DelegationStatusFailed    DelegationStatus = "failed"
	DelegationStatusRunning   DelegationStatus = "running"
	DelegationStatusSucceeded DelegationStatus = "succeeded"
)

// DelegationEventType is the latest counted activity of a delegated task.
type DelegationEventType string

// Delegated task activity types.
const (
	DelegationEventData     DelegationEventType = "data"
	DelegationEventFile     DelegationEventType = "file"
	DelegationEventOutput   DelegationEventType = "output"
	DelegationEventResearch DelegationEventType = "research"
)

// Admission is the receipt of session.delegation.submit.
type Admission string

// Admission results. Duplicate, supplement and cancel link the submission to
// an existing task.
const (
	AdmissionAdmit      Admission = "ADMIT"
	AdmissionCancel     Admission = "CANCEL"
	AdmissionDuplicate  Admission = "DUPLICATE"
	AdmissionReject     Admission = "REJECT"
	AdmissionSupplement Admission = "SUPPLEMENT"
)

// ScenarioPreset sets how actively the model joins in.
type ScenarioPreset string

// Scenario presets.
const (
	// PresetCautious suits in-car use or meetings.
	PresetCautious ScenarioPreset = "cautious"
	// PresetEager suits exhibition halls.
	PresetEager ScenarioPreset = "eager"
	// PresetNormal suits everyday conversation. It is the default.
	PresetNormal ScenarioPreset = "normal"
)

// WakeType selects how a session leaves standby.
type WakeType string

// Wake policy types.
const (
	// WakeNone does not wait for the user to speak first.
	WakeNone WakeType = "none"
	// WakeSpeech pauses visual analysis and wakes on speech. It is the
	// default.
	WakeSpeech WakeType = "speech"
	// WakeSpeechAndVision also wakes when a visual rule matches.
	WakeSpeechAndVision WakeType = "speech_and_vision"
)

// MediaProfile is a media.configure preset.
type MediaProfile string

// Media profiles.
const (
	// ProfileCustom is reported when fields were set individually.
	ProfileCustom MediaProfile = "custom"
	// ProfileLow is the low bitrate preset.
	ProfileLow MediaProfile = "low"
	// ProfileStandard is the default preset.
	ProfileStandard MediaProfile = "standard"
)

// AudioFraming is the framing of negotiated media audio.
type AudioFraming string

// Audio framings.
const (
	FramingMLD1       AudioFraming = "mld1"
	FramingMPEGFrames AudioFraming = "mpeg-frames"
	FramingS16LE      AudioFraming = "s16le"
)

// ResponseKind is the kind of a reply.
type ResponseKind string

// Reply kinds.
const (
	// KindBackchannel is a short acknowledging response.
	KindBackchannel ResponseKind = "backchannel"
	// KindSpeech is a normal voice reply.
	KindSpeech ResponseKind = "speech"
)

// InputOutcome tells whether the model answers an utterance.
type InputOutcome string

// Input outcomes.
const (
	OutcomeNoResponse InputOutcome = "no_response"
	OutcomeResponse   InputOutcome = "response"
)

// VideoCodec is a video stream codec.
type VideoCodec string

// Video codecs.
const (
	CodecH264 VideoCodec = "h264"
	CodecVP8  VideoCodec = "vp8"
	CodecVP9  VideoCodec = "vp9"
)

// PauseReason tells why a session entered standby.
type PauseReason string

// Standby reasons.
const (
	// PauseIdleTimeout reports that idle_timeout_s passed without interaction.
	PauseIdleTimeout PauseReason = "idle_timeout"
	// PauseWaitForSpeech reports that the session waits for the first voice
	// interaction.
	PauseWaitForSpeech PauseReason = "wait_for_speech"
)

// ResumeReason tells why a session left standby.
type ResumeReason string

// Wake reasons.
const (
	// ResumeClient reports an application action.
	ResumeClient ResumeReason = "client"
	// ResumeDisabled reports that standby was turned off.
	ResumeDisabled ResumeReason = "disabled"
	// ResumeOutput reports a wake triggered by output.
	ResumeOutput ResumeReason = "output"
	// ResumeReply reports a wake triggered by a reply.
	ResumeReply ResumeReason = "reply"
	// ResumeSpeech reports a wake by voice.
	ResumeSpeech ResumeReason = "speech"
)

// DelegationPurpose is why a delegated task runs.
type DelegationPurpose string

// [DelegationPurpose] values.
const (
	// PurposeReasoning makes the current reply wait for the result first.
	PurposeReasoning DelegationPurpose = "reasoning"
	// PurposeTask runs the task in the background.
	PurposeTask DelegationPurpose = "task"
)

// ReplyLanguage is the language of the model's replies.
type ReplyLanguage string

// Validate rejects a value the server does not list, such as zh-CN, which
// fails the whole session.update. Empty is valid and means [ReplyAuto].
func (l ReplyLanguage) Validate() error {
	switch l {
	case "", ReplyAuto, ReplyChinese, ReplyEnglish, ReplyFrench, ReplyGerman, ReplyGreek, ReplyIndonesian, ReplyItalian,
		ReplyJapanese, ReplyKorean, ReplyMalay, ReplyPortuguese, ReplyRussian, ReplySpanish, ReplyTurkish:
		return nil
	default:
		return fmt.Errorf("moss reply language %q is not supported", string(l))
	}
}

// Reply languages.
const (
	// ReplyAuto follows the user's language, as null or an empty string do.
	ReplyAuto       ReplyLanguage = "auto"
	ReplyChinese    ReplyLanguage = "zh"
	ReplyEnglish    ReplyLanguage = "en"
	ReplyFrench     ReplyLanguage = "fr"
	ReplyGerman     ReplyLanguage = "de"
	ReplyGreek      ReplyLanguage = "el"
	ReplyIndonesian ReplyLanguage = "id"
	ReplyItalian    ReplyLanguage = "it"
	ReplyJapanese   ReplyLanguage = "ja"
	ReplyKorean     ReplyLanguage = "ko"
	ReplyMalay      ReplyLanguage = "ms"
	ReplyPortuguese ReplyLanguage = "pt"
	ReplyRussian    ReplyLanguage = "ru"
	ReplySpanish    ReplyLanguage = "es"
	ReplyTurkish    ReplyLanguage = "tr"
)

// ClientMessage is one JSON text frame sent to the server. Action selects the
// fields that apply. It covers the actions the session sends; build other
// actions for [RealtimeSession.SendRaw].
type ClientMessage struct {
	Action ClientAction `json:"action"`
	// EventID identifies a response.create, so that response.cancel can name it.
	EventID   string            `json:"event_id,omitzero"`
	VoiceName string            `json:"voice_name,omitzero"`
	Enabled   *bool             `json:"enabled,omitzero"`
	Session   *SessionConfig    `json:"session,omitzero"`
	Profile   MediaProfile      `json:"profile,omitzero"`
	Output    *MediaAudio       `json:"output_audio,omitzero"`
	Input     *MediaAudio       `json:"input_audio,omitzero"`
	Video     *MediaVideo       `json:"video,omitzero"`
	Playback  Playback          `json:"playback,omitzero"`
	Item      *ConversationItem `json:"item,omitzero"`
	Response  *ResponseRequest  `json:"response,omitzero"`
	RunID     string            `json:"run_id,omitzero"`
}

// AttachSession is the first frame. session_id must be present and null to
// start a new session, which [ClientMessage] cannot express with omitzero.
type AttachSession struct {
	Action      ClientAction      `json:"action"`
	SessionID   *string           `json:"session_id"`
	MemoryScope MemoryScope       `json:"memory_scope,omitzero"`
	Delegation  *DelegationConfig `json:"delegation,omitzero"`
}

// DelegationConfig selects background task delegation in attach_session.
type DelegationConfig struct {
	Type DelegationMode `json:"type"`
}

// SessionConfig is the session.update payload. Only changed fields are sent;
// an absent field keeps its value.
//
// The [base.Nullable] fields send null to reset their setting.
type SessionConfig struct {
	// Persona null restores the default persona.
	Persona      base.Nullable[Persona] `json:"persona,omitzero"`
	Instructions *string                `json:"instructions,omitzero"`
	Tools        *[]Tool                `json:"tools,omitzero"`
	// Scenario is null, a description string, or a [Scenario] object.
	Scenario jsontext.Value `json:"scenario,omitzero"`
	// IdleTimeoutS is 5 to 60 seconds; null or 0 disables standby.
	IdleTimeoutS base.Nullable[float64] `json:"idle_timeout_s,omitzero"`
	// WakePolicy null restores the default.
	WakePolicy base.Nullable[WakePolicy] `json:"wake_policy,omitzero"`
	// ReplyLanguage null or empty follows the user's language.
	ReplyLanguage base.Nullable[ReplyLanguage] `json:"reply_language,omitzero"`
}

// Persona sets the assistant's identity.
type Persona struct {
	Name    string   `json:"name,omitzero"`
	Aliases []string `json:"aliases,omitzero"`
	Prompt  string   `json:"prompt,omitzero"`
}

// Scenario sets when the model joins in.
type Scenario struct {
	Preset      ScenarioPreset `json:"preset,omitzero"`
	Description string         `json:"description,omitzero"`
}

// WakePolicy is the standby wake setting of session.update and session.paused.
type WakePolicy struct {
	Type         WakeType `json:"type"`
	VADThreshold *float64 `json:"vad_threshold,omitzero"`
}

// Tool declares a function the model may call.
type Tool struct {
	Type        ToolType       `json:"type"`
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  jsontext.Value `json:"parameters,omitzero"`
	// ExecutionMode is empty for sync, the server default,
	// [ExecutionAsyncEffect] or [ExecutionAsyncQuery].
	ExecutionMode ExecutionMode `json:"execution_mode,omitzero"`
	// ReadOnly must be true for async_query and false for async_effect. On a
	// sync tool it marks a read-only query, which the server runs again after
	// new user input or a write and reuses within a turn for the same
	// arguments.
	ReadOnly bool `json:"read_only,omitzero"`
}

func (t *Tool) from(d *genai.RealtimeTool) error {
	if !toolName.MatchString(d.Name) {
		return fmt.Errorf("moss realtime tool name %q must start with a letter or underscore, contain only letters, digits and underscores, and have at most 64 characters", d.Name)
	}
	schema, err := d.GetInputSchema()
	if err != nil {
		return fmt.Errorf("moss realtime tool %q schema: %w", d.Name, err)
	}
	t.Type = ToolFunction
	t.Name = d.Name
	t.Description = d.Description
	t.Parameters = schema
	t.ReadOnly = d.ReadOnly
	if d.Async {
		t.ExecutionMode = ExecutionAsyncEffect
		if d.ReadOnly {
			t.ExecutionMode = ExecutionAsyncQuery
		}
	}
	return nil
}

var toolName = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]{0,63}$`)

// MediaAudio is media.configure's output_audio and input_audio.
type MediaAudio struct {
	Format     AudioFormat `json:"format"`
	SampleRate int         `json:"sample_rate,omitzero"`
	// Bitrate is in bit/s, for opus and mp3.
	Bitrate int `json:"bitrate,omitzero"`
}

// MediaAudioInfo is media.configured's negotiated input_audio and
// output_audio.
type MediaAudioInfo struct {
	Format     AudioFormat  `json:"format,omitzero"`
	SampleRate int          `json:"sample_rate,omitzero"`
	Channels   int          `json:"channels,omitzero"`
	Bitrate    int          `json:"bitrate,omitzero"`
	FrameMS    int          `json:"frame_ms,omitzero"` // opus only.
	Framing    AudioFraming `json:"framing,omitzero"`
}

// MediaAvailable lists the media settings the server supports.
type MediaAvailable struct {
	InputAudio  []AudioFormat  `json:"input_audio,omitzero"`
	OutputAudio []AudioFormat  `json:"output_audio,omitzero"`
	Profiles    []MediaProfile `json:"profiles,omitzero"`
	VideoCodecs []VideoCodec   `json:"video_codecs,omitzero"`
}

// MediaVideo is the video of media.configure and media.configured. The outer
// fields configure server-side frame extraction.
type MediaVideo struct {
	Stream       *VideoStream   `json:"stream,omitzero"`
	MaxLongSide  int            `json:"max_long_side,omitzero"`
	JPEGQuality  float64        `json:"jpeg_quality,omitzero"`
	IntervalMS   int            `json:"interval_ms,omitzero"`
	ScreenStream jsontext.Value `json:"screen_stream,omitzero"`
}

// VideoStream is the encoded video stream. The client sends Codecs in order of
// preference; the server returns the selected Codec.
type VideoStream struct {
	Codecs             []VideoCodec `json:"codecs,omitzero"`
	Codec              VideoCodec   `json:"codec,omitzero"`
	FPS                int          `json:"fps,omitzero"`
	BitrateKbps        int          `json:"bitrate_kbps,omitzero"`
	KeyframeIntervalMS int          `json:"keyframe_interval_ms,omitzero"`
	MaxLongSide        int          `json:"max_long_side,omitzero"`
}

// ConversationItem is conversation.item.create's item: a user message or a
// function_call_output. Content and Output are the text forms; send a content
// array of input_text and input_image parts, or a JSON output value, with
// [RealtimeSession.SendRaw].
type ConversationItem struct {
	ID      string   `json:"id,omitzero"`
	Type    ItemType `json:"type"`
	Role    Role     `json:"role,omitzero"`
	Content string   `json:"content,omitzero"`
	CallID  string   `json:"call_id,omitzero"`
	Output  string   `json:"output,omitzero"`
}

// ResponseRequest sets exactly one of CallIDs, Speech or Instructions.
type ResponseRequest struct {
	CallIDs []string `json:"call_ids,omitzero"`
	// Speech is read out exactly as written.
	Speech       string `json:"speech,omitzero"`
	Instructions string `json:"instructions,omitzero"`
	// Interrupt makes a Speech or Instructions reply interrupt the current
	// speech instead of waiting for it.
	Interrupt bool `json:"interrupt,omitzero"`
}

// ServerMessage is one JSON text frame from the server. Action selects the
// fields of Data that apply.
type ServerMessage struct {
	Action ServerAction `json:"action"`
	Data   ServerData   `json:"data"`
}

// ServerData holds the data fields of every server event documented for
// realtime conversations. Action selects those that apply. Fields whose type
// differs by event hold raw JSON.
type ServerData struct {
	// Type repeats the action on some events.
	Type        ServerAction `json:"type,omitzero"`
	SessionID   string       `json:"session_id,omitzero"`
	MemoryScope MemoryScope  `json:"memory_scope,omitzero"`
	// Delegation is a [DelegationMode] string on session_attached, the mode in
	// effect, and a delegation object on session.delegation.created.
	Delegation jsontext.Value `json:"delegation,omitzero"`
	// Error is a string on session.updated, media.configured and
	// client_context.updated, where empty means success, and an [ErrorDetail]
	// object on error events.
	Error         jsontext.Value `json:"error,omitzero"`
	ClientEventID string         `json:"client_event_id,omitzero"`
	EventID       string         `json:"event_id,omitzero"`

	Name          string          `json:"name,omitzero"`
	Tools         []string        `json:"tools,omitzero"`
	ReplyLanguage ReplyLanguage   `json:"reply_language,omitzero"`
	Accepted      bool            `json:"accepted,omitzero"`
	Profile       MediaProfile    `json:"profile,omitzero"`
	Available     *MediaAvailable `json:"available,omitzero"`
	InputAudio    *MediaAudioInfo `json:"input_audio,omitzero"`
	OutputAudio   *MediaAudioInfo `json:"output_audio,omitzero"`
	Video         *MediaVideo     `json:"video,omitzero"`
	Playback      Playback        `json:"playback,omitzero"`
	// Speed, VolumeDB and DeliveryLeadMS are media.output.configured's.
	Speed          float64 `json:"speed,omitzero"`
	VolumeDB       float64 `json:"volume_db,omitzero"`
	DeliveryLeadMS float64 `json:"delivery_lead_ms,omitzero"`

	Text       *string      `json:"text,omitzero"`
	StableText string       `json:"stable_text,omitzero"`
	Previous   string       `json:"previous,omitzero"`
	Turn       string       `json:"turn,omitzero"`
	Outcome    InputOutcome `json:"outcome,omitzero"`
	RunID      string       `json:"run_id,omitzero"`
	TurnID     string       `json:"turn_id,omitzero"`
	Kind       ResponseKind `json:"kind,omitzero"`
	ChunkID    string       `json:"chunk_id,omitzero"`
	DurationMS float64      `json:"duration_ms,omitzero"`
	// Status holds a [ResponseStatus] on response.ended and a
	// [DelegationStatus] on session.delegation.updated. It stays a string
	// because one Go field cannot take both types, and the two sets overlap on
	// failed with different meanings.
	Status string `json:"status,omitzero"`
	// Reason stays a string because each event gives it a different meaning:
	// a [PauseReason] on session.paused, a [ResumeReason] on session.resumed,
	// and free-form close, stop, cancellation or delegation reasons elsewhere.
	Reason   string `json:"reason,omitzero"`
	ItemID   string `json:"item_id,omitzero"`
	Replaced bool   `json:"replaced,omitzero"`

	ResponseID  string `json:"response_id,omitzero"` // The run ID.
	OutputIndex int    `json:"output_index,omitzero"`
	CallID      string `json:"call_id,omitzero"`
	Arguments   string `json:"arguments,omitzero"`
	// ExecutionMode, TaskID, Revision and ArgumentsSHA256 are set on async
	// function calls, absent on sync ones.
	ExecutionMode   ExecutionMode `json:"execution_mode,omitzero"`
	TaskID          string        `json:"task_id,omitzero"`
	Revision        int           `json:"revision,omitzero"`
	ArgumentsSHA256 string        `json:"arguments_sha256,omitzero"`
	// State is the task state on session.tool_task.updated.
	State    string        `json:"state,omitzero"`
	Response *ResponseDone `json:"response,omitzero"`
	Item     *ServerItem   `json:"item,omitzero"`

	Code         jsontext.Value `json:"code,omitzero"` // A string or a number.
	Reconnect    bool           `json:"reconnect,omitzero"`
	IdleTimeoutS float64        `json:"idle_timeout_s,omitzero"`
	WakePolicy   *WakePolicy    `json:"wake_policy,omitzero"`
	PausedMS     int64          `json:"paused_ms,omitzero"`
	Usage        *SessionUsage  `json:"usage,omitzero"`

	ClientTimestamp     float64 `json:"client_timestamp,omitzero"`
	ServerRecvTimestamp int64   `json:"server_recv_timestamp,omitzero"`

	// Delegation events.
	DelegationID string              `json:"delegation_id,omitzero"`
	Admission    Admission           `json:"admission,omitzero"`
	OffsetMS     int64               `json:"offset_ms,omitzero"`
	Objective    string              `json:"objective,omitzero"`
	Context      []DelegationContext `json:"context,omitzero"`
	OwnerTurnID  string              `json:"owner_turn_id,omitzero"`
	Purpose      DelegationPurpose   `json:"purpose,omitzero"`
	TimeoutMS    int64               `json:"timeout_ms,omitzero"`
	EventType    DelegationEventType `json:"event_type,omitzero"`
	Heartbeat    bool                `json:"heartbeat,omitzero"`
	Message      string              `json:"message,omitzero"`
	Metrics      *DelegationMetrics  `json:"metrics,omitzero"`
	Progress     float64             `json:"progress,omitzero"`
	Result       string              `json:"result,omitzero"`
	Sequence     float64             `json:"sequence,omitzero"`
	Files        []DelegationFile    `json:"files,omitzero"`
	// Tasks has the data of session.delegation.updated for each task, on
	// session.delegation.listed.
	Tasks []ServerData `json:"tasks,omitzero"`
}

// stringError decodes the string error of session.updated and
// media.configured. Empty means success.
func (d *ServerData) stringError() (string, error) {
	if len(d.Error) == 0 || string(d.Error) == "null" {
		return "", nil
	}
	var s string
	if err := json.Unmarshal(d.Error, &s); err != nil {
		return "", errors.New("invalid moss realtime acknowledgement error")
	}
	return s, nil
}

// ResponseDone is response.done's response.
type ResponseDone struct {
	ID string `json:"id"` // The run ID.
	// Status is completed; the page calls it the current value, not a closed
	// set.
	Status string         `json:"status,omitzero"`
	Output []FunctionCall `json:"output"`
}

// FunctionCall is one function call of [ResponseDone.Output].
type FunctionCall struct {
	Type        ItemType `json:"type"`
	CallID      string   `json:"call_id"`
	ItemID      string   `json:"item_id,omitzero"`
	Name        string   `json:"name"`
	Arguments   string   `json:"arguments"`
	OutputIndex int      `json:"output_index,omitzero"`
	// Status is completed; the page calls it the current value, not a closed
	// set.
	Status string `json:"status,omitzero"`
}

// ErrorDetail is the object error of an error event.
type ErrorDetail struct {
	Code          string `json:"code"`
	Message       string `json:"message"`
	ClientEventID string `json:"client_event_id"`
}

// rejection decodes the object error of an error event.
func (d *ServerData) rejection() (*genai.RealtimeError, error) {
	var de ErrorDetail
	if err := json.Unmarshal(d.Error, &de); err != nil || de.Code == "" || len(de.Code) > 128 || len(de.ClientEventID) > 256 {
		return nil, errors.New("invalid moss realtime error payload")
	}
	return &genai.RealtimeError{Code: de.Code, Message: cmp.Or(de.Message, "MOSS realtime rejected an operation"), EventID: de.ClientEventID}, nil
}

// DelegationFile is an attached or generated file.
type DelegationFile struct {
	FileID string `json:"file_id,omitzero"`
	Name   string `json:"name,omitzero"`
	Bytes  int64  `json:"bytes,omitzero"`
}

// ServerItem is the item of conversation.item.created and
// conversation.item.retrieved.
type ServerItem struct {
	ID     string   `json:"id,omitzero"`
	Type   ItemType `json:"type,omitzero"`
	Role   Role     `json:"role,omitzero"`
	CallID string   `json:"call_id,omitzero"`
	// Content is a string or an array of content parts.
	Content jsontext.Value `json:"content,omitzero"`
	// Status is the completion state; incomplete for an interrupted reply.
	Status string `json:"status,omitzero"`
}

// DelegationContext is one conversation excerpt of
// session.delegation.created.
type DelegationContext struct {
	Role    Role   `json:"role,omitzero"`
	Content string `json:"content,omitzero"`
}

// DelegationMetrics is the cumulative count snapshot of a delegated task.
type DelegationMetrics struct {
	SitesSearched  float64 `json:"sites_searched,omitzero"`
	PagesRead      float64 `json:"pages_read,omitzero"`
	FilesOpened    float64 `json:"files_opened,omitzero"`
	FilesGenerated float64 `json:"files_generated,omitzero"`
	RowsWritten    float64 `json:"rows_written,omitzero"`
	TablesCreated  float64 `json:"tables_created,omitzero"`
}

// SessionUsage is the billing receipt of session.closed for one connection.
type SessionUsage struct {
	// AudioDurationMS is the active voice time. Observed 2026-12-21 over WebRTC:
	// it equals the time from session_attached to session.closed within 10 ms,
	// silence included.
	AudioDurationMS int64 `json:"audio_duration_ms"`
	VideoDurationMS int64 `json:"video_duration_ms"`
	WebSearchCount  int64 `json:"web_search_count"`
}

// SessionPaused reports that the session entered standby; the connection stays
// open.
type SessionPaused struct {
	Reason PauseReason
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*SessionPaused) RealtimeEventName() string { return string(ServerSessionPaused) }

// SessionResumed reports that the session left standby after PausedMS.
type SessionResumed struct {
	Reason   ResumeReason
	PausedMS int64
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*SessionResumed) RealtimeEventName() string { return string(ServerSessionResumed) }

// SessionClosing warns that the server is about to end the connection, for
// example at the 60 minutes connection limit. Reconnect reports whether the
// session can resume on a new connection.
type SessionClosing struct {
	Reason    string
	Reconnect bool
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*SessionClosing) RealtimeEventName() string { return string(ServerSessionClosing) }

// SessionClosed is the final receipt with the connection's billed usage.
type SessionClosed struct {
	Usage SessionUsage
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*SessionClosed) RealtimeEventName() string { return string(ServerSessionClosed) }

// InputTranscriptRevised replaces the final transcript of user turn Turn,
// already delivered as a final [genai.RealtimeEventTranscriptInput], with Text.
type InputTranscriptRevised struct {
	Turn     string
	Text     string
	Previous string
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*InputTranscriptRevised) RealtimeEventName() string {
	return string(ServerInputTranscriptRevised)
}

// Data channels of a WebRTC session, whose stream IDs are their order here.
const (
	// channelControl carries [ClientMessage] and [ServerMessage].
	channelControl = "control"
	// channelRTC carries [PlaybackMarker], and [PlaybackMessage] that must
	// arrive.
	channelRTC = "rtc-ctl"
	// channelTelemetry carries [PlaybackMessage] positions, each of which
	// replaces the previous one.
	channelTelemetry = "telemetry"
)

// rtcProtocolVersion is the WebRTC signaling version genai implements.
const rtcProtocolVersion = "moss-live-rtc-v1"

// RTCGrantRequest is the body of POST /v1/realtime/rtc/grants.
//
// Source of the RTC types: https://platform.moss.cn/docs/reference/moss-live-webrtc,
// see docs/WEBRTC.md.
type RTCGrantRequest struct {
	Model string `json:"model"`
}

// RTCGrant lets one peer connection make one offer. Its credentials are
// secret.
type RTCGrant struct {
	ConnectCredential string `json:"connect_credential"`
	// ExpiresIn is the life of ConnectCredential in seconds.
	ExpiresIn        int64            `json:"expires_in"`
	RTCConfiguration RTCConfiguration `json:"rtc_configuration"`
	Protocol         RTCProtocol      `json:"protocol"`
}

// RTCConfiguration is the peer connection's W3C RTCConfiguration.
type RTCConfiguration struct {
	ICEServers         []RTCICEServer     `json:"iceServers"`
	ICETransportPolicy ICETransportPolicy `json:"iceTransportPolicy"`
	BundlePolicy       string             `json:"bundlePolicy"`
}

// ICETransportPolicy is a W3C RTCIceTransportPolicy.
type ICETransportPolicy string

// ICETransportRelay allows TURN relay candidates only.
const ICETransportRelay ICETransportPolicy = "relay"

// RTCICEServer is a W3C RTCIceServer.
type RTCICEServer struct {
	URLs       []string `json:"urls"`
	Username   string   `json:"username,omitzero"`
	Credential string   `json:"credential,omitzero"`
}

// RTCProtocol describes the transport of an [RTCGrant].
type RTCProtocol struct {
	Version              string `json:"version"`
	Audio                string `json:"audio"`
	DataChannelProfile   string `json:"data_channel_profile"`
	TrickleICE           bool   `json:"trickle_ice"`
	MaxConnectionSeconds int64  `json:"max_connection_seconds"`
}

// RTCOffer is the body of POST /v1/realtime/rtc/offers.
type RTCOffer struct {
	Type            string `json:"type"` // offer
	SDP             string `json:"sdp"`
	ProtocolVersion string `json:"protocol_version"`
}

// RTCAnswer is MOSS's answer to an [RTCOffer].
type RTCAnswer struct {
	Type      string `json:"type"` // answer
	SDP       string `json:"sdp"`
	SessionID string `json:"session_id"`
	// ControlCredential closes the session. It is secret.
	ControlCredential    string `json:"control_credential"`
	MaxConnectionSeconds int64  `json:"max_connection_seconds"`
	// ResumeWindowSeconds bounds a resume, which genai does not implement.
	ResumeWindowSeconds int64 `json:"resume_window_seconds"`
}

// RTCErrorResponse is the body of a failed RTC request.
type RTCErrorResponse struct {
	Error RTCErrorDetail `json:"error"`
}

// RTCErrorDetail says why MOSS refused an RTC request.
type RTCErrorDetail struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	Type    string `json:"type"`
}

// PlaybackAction is the action of a message on the rtc-ctl or telemetry
// channel. MOSS documents neither format; these come from its browser SDK.
type PlaybackAction string

const (
	// PlaybackTiming is from the client and opens the playback protocol.
	PlaybackTiming PlaybackAction = "rtc.timing"
	// PlaybackPosition is from the client and counts the samples played so far.
	PlaybackPosition PlaybackAction = "rtc.pos"
	// PlaybackSettle is from the client and holds the final count of a run.
	PlaybackSettle PlaybackAction = "rtc.settle"
	// PlaybackScopeStart is from the server and holds the first sample of a run.
	PlaybackScopeStart PlaybackAction = "rtc.scope_start"
	// PlaybackScopeEnd is from the server and holds the end of a run.
	PlaybackScopeEnd PlaybackAction = "rtc.scope_end"
)

// PlaybackKind is how a run's playback ended.
type PlaybackKind string

// Playback ends.
const (
	PlaybackFinished PlaybackKind = "finished"
	PlaybackStopped  PlaybackKind = "stopped"
)

// PlaybackMarker is a server message on rtc-ctl.
type PlaybackMarker struct {
	Action PlaybackAction     `json:"action"`
	Data   PlaybackMarkerData `json:"data"`
}

// PlaybackMarkerData is the payload of a [PlaybackMarker].
type PlaybackMarkerData struct {
	RunID       string `json:"run_id"`
	TurnID      string `json:"turn_id"`
	StartSample *int64 `json:"start_sample"`
	EndSample   *int64 `json:"end_sample"`
}

// PlaybackMessage is a client message on rtc-ctl or telemetry.
type PlaybackMessage struct {
	Action PlaybackAction `json:"action"`
	Data   PlaybackData   `json:"data"`
}

// PlaybackData is the payload of a [PlaybackMessage].
type PlaybackData struct {
	*PlaybackCounters

	// Enabled is set on [PlaybackTiming].
	Enabled bool `json:"enabled,omitzero"`

	RunID  string `json:"run_id,omitzero"`
	TurnID string `json:"turn_id,omitzero"`
	// Scoped and Seq are set on [PlaybackPosition].
	Scoped bool  `json:"scoped,omitzero"`
	Seq    int64 `json:"seq,omitzero"`
	// Kind and Stopped are set on [PlaybackSettle]. ConfirmedOnly replaces the
	// counters when the client reported none.
	Kind          PlaybackKind `json:"kind,omitzero"`
	Stopped       *bool        `json:"stopped,omitzero"`
	ConfirmedOnly bool         `json:"confirmed_only,omitzero"`
}

// PlaybackCounters are the receiver counters of [genai.RealtimePlayback].
type PlaybackCounters struct {
	JitterBufferEmittedCount       int64 `json:"jitterBufferEmittedCount"`
	RemovedSamplesForAcceleration  int64 `json:"removedSamplesForAcceleration"`
	InsertedSamplesForDeceleration int64 `json:"insertedSamplesForDeceleration"`
	ConcealedSamples               int64 `json:"concealedSamples"`
	TotalSamplesReceived           int64 `json:"totalSamplesReceived"`
}

// played returns the sample on the RTP clock that playback reached.
func (c *PlaybackCounters) played() int64 {
	return c.JitterBufferEmittedCount + c.RemovedSamplesForAcceleration - c.InsertedSamplesForDeceleration
}
