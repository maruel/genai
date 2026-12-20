// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenAI Live (/v1/live/sessions) wire types.
//
// The client commands model the fields [Client.ConnectRealtime] sends to a
// GPT-Live model, and the WebRTC session creation request and response of
// [Client.PrepareRealtimePeer]. Server
// events the session maps are modeled completely so strict decoding rejects
// malformed ones; every other server event is recognized by its type only, as
// [LiveEvent]. Fields whose payloads the session does not interpret (client,
// delegation, input and triggers) stay open as raw JSON. A response.event
// envelope is modeled completely; its nested event is a strictly decoded
// [ResponseStreamChunkResponse].
//
// DTOs sourced from github.com/openai/openai-go v4.14.0
// (79c5e0c5305c1cd20ab19eea175683d5f7ccfe31), package live.

package openairesponses

import (
	"encoding/json/jsontext"

	"github.com/maruel/genai"
	"github.com/maruel/genai/providers/openaibase"
)

// LiveEventType identifies an OpenAI Live wire event.
type LiveEventType string

// Live client event types, from live.ClientEventUnionParam.
const (
	LiveEventCommentaryAppend       LiveEventType = "session.commentary.append"
	LiveEventDecisionCreate         LiveEventType = "decision.create"
	LiveEventDecisionItemCreate     LiveEventType = "decision.item.create"
	LiveEventDecisionItemDelete     LiveEventType = "decision.item.delete"
	LiveEventInputAudioAppend       LiveEventType = "session.input_audio.append"
	LiveEventInputAudioMute         LiveEventType = "session.input_audio.mute"
	LiveEventInputAudioUnmute       LiveEventType = "session.input_audio.unmute"
	LiveEventInstructionsAppend     LiveEventType = "session.instructions.append"
	LiveEventOutputAudioFixturePlay LiveEventType = "session.output_audio.fixture.play"
	LiveEventResponseCreate         LiveEventType = "response.create"
	LiveEventResponseItemCreate     LiveEventType = "response.item.create"
	LiveEventSessionClose           LiveEventType = "session.close"
	LiveEventSessionStart           LiveEventType = "session.start"
	LiveEventSessionUpdate          LiveEventType = "session.update"
	LiveEventThinkingAppend         LiveEventType = "session.thinking.append"
)

// Live server event types, from live.ServerEventUnion. A sideband connection
// reflects input audio as [LiveEventInputAudioAppend].
const (
	LiveEventCommentaryAppended        LiveEventType = "session.commentary.appended"
	LiveEventDecision                  LiveEventType = "decision.event"
	LiveEventDecisionItemCreated       LiveEventType = "decision.item.created"
	LiveEventDecisionItemDeleted       LiveEventType = "decision.item.deleted"
	LiveEventDelegationCreated         LiveEventType = "session.delegation.created"
	LiveEventError                     LiveEventType = "error"
	LiveEventInfo                      LiveEventType = "info"
	LiveEventInputAudioMuted           LiveEventType = "session.input_audio.muted"
	LiveEventInputAudioUnmuted         LiveEventType = "session.input_audio.unmuted"
	LiveEventInputTranscriptDelta      LiveEventType = "session.input_transcript.delta"
	LiveEventInstructionsAppended      LiveEventType = "session.instructions.appended"
	LiveEventOutputAudioDelta          LiveEventType = "session.output_audio.delta"
	LiveEventOutputAudioFixturePlayed  LiveEventType = "session.output_audio.fixture.played"
	LiveEventOutputAudioFixturePlaying LiveEventType = "session.output_audio.fixture.playing"
	LiveEventOutputTranscriptDelta     LiveEventType = "session.output_transcript.delta"
	LiveEventResponse                  LiveEventType = "response.event"
	LiveEventSessionClosed             LiveEventType = "session.closed"
	LiveEventSessionStarted            LiveEventType = "session.started"
	LiveEventSessionUpdated            LiveEventType = "session.updated"
	LiveEventSessionUsageUpdated       LiveEventType = "session.usage.updated"
	LiveEventThinkingAppended          LiveEventType = "session.thinking.appended"
	LiveEventTransportAnswered         LiveEventType = "transport.answered"
	LiveEventTransportDTMFReceived     LiveEventType = "transport.dtmf.received"
	LiveEventTransportDTMFSend         LiveEventType = "transport.dtmf.send"
	LiveEventTransportDTMFSent         LiveEventType = "transport.dtmf.sent"
	LiveEventTransportFailed           LiveEventType = "transport.failed"
	LiveEventTransportRinging          LiveEventType = "transport.ringing"
)

// Live server event types only a sideband connection sends, from
// live.ConnectServerEventUnion: a WebRTC session in standby pauses and resumes.
const (
	LiveEventSessionPaused  LiveEventType = "session.paused"
	LiveEventSessionResumed LiveEventType = "session.resumed"
)

// LiveSessionStatus is the status of a Live session snapshot.
type LiveSessionStatus string

// Live session statuses.
const (
	// LiveSessionActive is the only status, including in the final snapshot of
	// session.closed.
	LiveSessionActive LiveSessionStatus = "active"
)

// LiveSpeechEagerness is how readily the model starts speaking during a pause.
type LiveSpeechEagerness string

// Live speech eagerness levels.
const (
	LiveSpeechEagernessHigh   LiveSpeechEagerness = "high"
	LiveSpeechEagernessLow    LiveSpeechEagerness = "low"
	LiveSpeechEagernessMedium LiveSpeechEagerness = "medium"
)

// LiveCloseReason explains why a Live session ended.
type LiveCloseReason string

// Live close reasons.
const (
	LiveCloseConnectionLost LiveCloseReason = "connection_lost"
	LiveCloseContent        LiveCloseReason = "content"
	LiveCloseExpired        LiveCloseReason = "expired"
	LiveCloseRemoteHangup   LiveCloseReason = "remote_hangup"
	LiveCloseRequested      LiveCloseReason = "close_requested"
)

// LiveStartMessage is the session.start command.
type LiveStartMessage struct {
	Type    LiveEventType     `json:"type"`
	Session LiveSessionConfig `json:"session"`
}

// LiveSessionConfig is the startup configuration sent in session.start.
type LiveSessionConfig struct {
	Model string `json:"model"`
	// Instructions are limited to 16,384 tokens; empty uses server defaults.
	Instructions string          `json:"instructions,omitzero"`
	Audio        LiveAudioConfig `json:"audio,omitzero"`
	// Delegation is sent only with tools; omitted, the server applies its
	// default delegation.
	Delegation *LiveDelegation `json:"delegation,omitzero"`
	// Client restricts the WebRTC frontend data channel. It applies only to a
	// WebRTC session and is startup-only.
	Client *LiveClientConfig `json:"client,omitzero"`
}

// LiveClientConfig is the startup configuration of an untrusted WebRTC
// frontend. Sideband connections are unaffected.
type LiveClientConfig struct {
	DataChannel LiveDataChannelConfig `json:"data_channel"`
}

// LiveDataChannelConfig lists the events the WebRTC frontend data channel may
// carry. A nil list keeps the default, every event; an empty non-nil list
// allows none. The SDK's "all" string variant is not modeled.
type LiveDataChannelConfig struct {
	AllowedClientEvents []LiveEventType           `json:"allowed_client_events,omitzero"`
	AllowedServerEvents []LiveServerEventSelector `json:"allowed_server_events,omitzero"`
}

// LiveServerEventSelector selects one server event type for the data channel.
type LiveServerEventSelector struct {
	Type LiveEventType `json:"type"`
	// ResponseEvent is the nested Responses event type; it is required when
	// Type is [LiveEventResponse] and forbidden otherwise.
	ResponseEvent ResponseType `json:"response_event,omitzero"`
}

// LiveTransportType is the transport of a session created by POST
// /v1/live/sessions.
type LiveTransportType string

// LiveTransportWebRTC is the only transport of POST /v1/live/sessions.
const LiveTransportWebRTC LiveTransportType = "webrtc"

// LiveTransport carries the SDP offer in a [LiveCreateRequest] and the answer
// in a [LiveCreateResponse].
type LiveTransport struct {
	Type LiveTransportType `json:"type"`
	SDP  string            `json:"sdp"`
}

// LiveCreateRequest is the POST /v1/live/sessions body, from
// live.LiveNewParams. The request starts the session: neither connection sends
// session.start. Session omits Audio.Format, which the SDP negotiates.
type LiveCreateRequest struct {
	Session   LiveSessionConfig `json:"session"`
	Transport LiveTransport     `json:"transport"`
}

// LiveCreateResponse is the 201 response of POST /v1/live/sessions, from
// live.LiveNewResponse.
type LiveCreateResponse struct {
	Session   LiveCreatedSession `json:"session"`
	Transport LiveTransport      `json:"transport"`
}

// LiveCreatedSession identifies a created session; the sideband attaches by ID.
type LiveCreatedSession struct {
	ID string `json:"id"`
}

// LiveDelegationType selects who handles work the Live model delegates.
type LiveDelegationType string

// Live delegation types. The session sends only [LiveDelegationResponses].
const (
	LiveDelegationClient    LiveDelegationType = "client"
	LiveDelegationDecisions LiveDelegationType = "decisions"
	LiveDelegationResponses LiveDelegationType = "responses"
)

// LiveDelegation selects who handles delegated work. The session sends only
// Responses delegation.
type LiveDelegation struct {
	Type      LiveDelegationType       `json:"type"`
	Responses *LiveResponsesDelegation `json:"responses,omitzero"`
}

// LiveResponsesDelegation configures the backend Responses model, billed
// separately, that runs the tools on behalf of the Live model.
type LiveResponsesDelegation struct {
	// Model is the required backend Responses model.
	Model string `json:"model"`
	// ParallelToolCalls lets the backend request several calls in one response.
	ParallelToolCalls *bool               `json:"parallel_tool_calls,omitzero"`
	Tools             openaibase.ToolList `json:"tools,omitzero"`
}

// LiveAudioConfig is the startup audio configuration. Format and voice are
// immutable after startup.
type LiveAudioConfig struct {
	// Format is [openaibase.AudioPCM] at 16000 or 24000 Hz, or G.711 at 8000 Hz.
	Format openaibase.AudioFormat `json:"format,omitzero"`
	Output *LiveAudioOutput       `json:"output,omitzero"`
}

// LiveAudioOutput selects the output voice. It defaults to marin.
type LiveAudioOutput struct {
	Voice openaibase.Voice `json:"voice,omitzero"`
}

// LiveAudioAppendMessage is the session.input_audio.append command. Audio is
// raw PCM in the startup format, base64-encoded on the wire. It has no
// acknowledgment.
type LiveAudioAppendMessage struct {
	Type  LiveEventType `json:"type"`
	Audio []byte        `json:"audio"`
	// EventID optionally correlates the command with a server error.
	EventID string `json:"event_id,omitzero"`
}

// LiveTextAppendMessage is the session.instructions.append or
// session.thinking.append command. Content is limited to 500 tokens.
type LiveTextAppendMessage struct {
	Type LiveEventType `json:"type"`
	// DelegationID is required and nullable: nil, sent as null, appends general
	// session context.
	DelegationID *string `json:"delegation_id"`
	Content      string  `json:"content"`
}

// LiveResponseItemCreateMessage is the response.item.create command. It
// appends an item to the Responses backend conversation without resuming it.
type LiveResponseItemCreateMessage struct {
	Type LiveEventType          `json:"type"`
	Item LiveFunctionCallOutput `json:"item"`
}

// LiveFunctionCallOutput is a function tool result for the Responses backend.
type LiveFunctionCallOutput struct {
	// Type is always [openaibase.ItemFunctionOutput].
	Type   openaibase.ItemType `json:"type"`
	CallID string              `json:"call_id"`
	Output string              `json:"output"`
}

// LiveResponseCreateMessage is the response.create command. It resumes the
// Responses backend once every pending call has a result.
type LiveResponseCreateMessage struct {
	Type LiveEventType `json:"type"`
}

// LiveSessionResource is the resolved session configuration and
// server-assigned metadata.
type LiveSessionResource struct {
	ID               string            `json:"id"`
	ExpiresAt        int64             `json:"expires_at"`
	Model            string            `json:"model"`
	Status           LiveSessionStatus `json:"status"`
	Audio            LiveAudioConfig   `json:"audio"`
	Client           jsontext.Value    `json:"client"`
	Delegation       jsontext.Value    `json:"delegation"`
	Input            jsontext.Value    `json:"input"`
	Instructions     string            `json:"instructions"`
	SafetyIdentifier string            `json:"safety_identifier"`
	// SpeechEagerness is absent from the openai-go v4.14.0 SessionResource
	// struct, which keeps it only in JSON.ExtraFields; session.started sends it.
	SpeechEagerness LiveSpeechEagerness `json:"speech_eagerness"`
	Store           bool                `json:"store"`
	Triggers        jsontext.Value      `json:"triggers"`
}

// LiveSessionStartedMessage is the session.started event.
type LiveSessionStartedMessage struct {
	Type          LiveEventType       `json:"type"`
	EventID       string              `json:"event_id"`
	ClientEventID string              `json:"client_event_id"`
	Session       LiveSessionResource `json:"session"`
}

// LiveOutputAudioDeltaMessage is the session.output_audio.delta event. Delta is
// audio in the startup format; the primary WebSocket omits StartMS and EndMS.
type LiveOutputAudioDeltaMessage struct {
	Type  LiveEventType `json:"type"`
	Delta []byte        `json:"delta"`
	// EventID is absent from the SDK type but present in its own WebSocket test
	// frames (internal/websockettest/translation_test.go).
	EventID string `json:"event_id"`
	StartMS int64  `json:"start_ms"`
	EndMS   int64  `json:"end_ms"`
}

// LiveTranscriptDeltaMessage is the session.input_transcript.delta or
// session.output_transcript.delta event. Live sends no transcript completion.
type LiveTranscriptDeltaMessage struct {
	Type          LiveEventType `json:"type"`
	EventID       string        `json:"event_id"`
	ClientEventID string        `json:"client_event_id"`
	Delta         string        `json:"delta"`
	StartMS       int64         `json:"start_ms"`
	EndMS         int64         `json:"end_ms"`
}

// LiveErrorMessage is the error event.
type LiveErrorMessage struct {
	Type          LiveEventType `json:"type"`
	EventID       string        `json:"event_id"`
	ClientEventID string        `json:"client_event_id"`
	Error         LiveError     `json:"error"`
}

// LiveError describes a Live error and the client command that caused it, when
// known.
type LiveError struct {
	Code          string `json:"code"`
	Message       string `json:"message"`
	Type          string `json:"type"`
	ClientEventID string `json:"client_event_id"`
	Param         string `json:"param"`
}

// realtime converts the error; eventID is the enclosing event's
// client_event_id, used when the error omits its own.
func (e *LiveError) realtime(eventID string) *genai.RealtimeError {
	if e.ClientEventID != "" {
		eventID = e.ClientEventID
	}
	return &genai.RealtimeError{Code: e.Code, Message: e.Message, EventID: eventID}
}

// LiveUsage is cumulative Live audio usage.
type LiveUsage struct {
	// Seconds is the billable duration in whole seconds; ActiveSeconds and
	// PausedSeconds add up to it when present.
	Seconds       float64 `json:"seconds"`
	ActiveSeconds int64   `json:"active_seconds"`
	PausedSeconds int64   `json:"paused_seconds"`
}

// LiveContextWindow is the latest measured context-window usage.
type LiveContextWindow struct {
	// UsageRatio is the active context token count divided by the model
	// context limit.
	UsageRatio float64 `json:"usage_ratio"`
}

// LiveUsageUpdatedMessage is the session.usage.updated event. Usage is
// cumulative for the session.
type LiveUsageUpdatedMessage struct {
	Type          LiveEventType      `json:"type"`
	EventID       string             `json:"event_id"`
	ClientEventID string             `json:"client_event_id"`
	Usage         LiveUsage          `json:"usage"`
	ContextWindow *LiveContextWindow `json:"context_window"`
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*LiveUsageUpdatedMessage) RealtimeEventName() string {
	return string(LiveEventSessionUsageUpdated)
}

// LiveSessionClosedMessage is the session.closed event, with the final
// cumulative usage.
type LiveSessionClosedMessage struct {
	Type          LiveEventType       `json:"type"`
	EventID       string              `json:"event_id"`
	ClientEventID string              `json:"client_event_id"`
	Reason        LiveCloseReason     `json:"reason"`
	Session       LiveSessionResource `json:"session"`
	Usage         LiveUsage           `json:"usage"`
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*LiveSessionClosedMessage) RealtimeEventName() string {
	return string(LiveEventSessionClosed)
}

// LiveResponseEventMessage is the response.event envelope around a nested
// Responses streaming event of the delegated backend.
type LiveResponseEventMessage struct {
	Type          LiveEventType `json:"type"`
	EventID       string        `json:"event_id"`
	ClientEventID string        `json:"client_event_id"`
	// DelegationID may be empty when the event has no delegation.
	DelegationID string         `json:"delegation_id"`
	Event        jsontext.Value `json:"event"`
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*LiveResponseEventMessage) RealtimeEventName() string {
	return string(LiveEventResponse)
}

// LiveInfoMessage is the info event, a session notice.
type LiveInfoMessage struct {
	Type          LiveEventType `json:"type"`
	EventID       string        `json:"event_id"`
	ClientEventID string        `json:"client_event_id"`
	Code          string        `json:"code"`
	Message       string        `json:"message"`
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*LiveInfoMessage) RealtimeEventName() string {
	return string(LiveEventInfo)
}

// LiveEvent is a recognized Live server event the session does not interpret,
// such as an append acknowledgment. ClientEventID correlates it with a client
// command when the server supplies one.
type LiveEvent struct {
	Type          LiveEventType `json:"type"`
	ClientEventID string        `json:"client_event_id"`
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (e *LiveEvent) RealtimeEventName() string {
	return string(e.Type)
}
