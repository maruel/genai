// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for Gemini Live Interactions, the WebSocket transport of gemini-live-duplex-1.
//
// Guide: https://aistudio.google.com/docs/live-api/live-interactions
//
// Source: https://github.com/googleapis/python-genai tag v3.12.0, commit
// fbf8b6b61fd370863164474307e48c71bcbc0962, google/genai/_interactions_websocket.py
// and google/genai/_gaos/types/interactions; cross-checked against
// https://github.com/googleapis/js-genai tag v3.12.0, commit
// 07312814319c71ab8cdafabbd571242c280c2b04, src/gaos/models/interactions.
// github.com/googleapis/go-genai v1.85.0 has no Live Interactions client.
// WebRTC signaling follows js-genai src/_interactions_webrtc.ts at the same
// commit and was observed live; see docs/WEBRTC.md.
//
// This subset covers what a duplex conversation uses: creation over the
// WebSocket or REST, WebRTC signaling, connect, disconnect and completion,
// audio and video-frame input, function calls and results, output audio and
// transcripts, status, usage and requires_reconnection. Text input, config
// updates and step payloads are not modeled.

package gemini

import (
	"encoding/json/jsontext"
	"errors"
)

// LiveInteractionClientEventType identifies a client event.
type LiveInteractionClientEventType string

// [LiveInteractionClientEventType] values.
const (
	LiveInteractionAudioAppend    LiveInteractionClientEventType = "input.audio.append"
	LiveInteractionComplete       LiveInteractionClientEventType = "interaction.complete"
	LiveInteractionConnect        LiveInteractionClientEventType = "interaction.connect"
	LiveInteractionCreate         LiveInteractionClientEventType = "interaction.create"
	LiveInteractionDisconnect     LiveInteractionClientEventType = "interaction.disconnect"
	LiveInteractionFunctionResult LiveInteractionClientEventType = "function_result"
	LiveInteractionVideoAppend    LiveInteractionClientEventType = "input.video.append"
)

// LiveInteractionClientEvent is one client event. EventType selects the fields
// that apply:
//   - [LiveInteractionCreate]: Config.
//   - [LiveInteractionAudioAppend]: Data, PCM16 in the format
//     [LiveInteractionAudioConfig].InputStream declares.
//   - [LiveInteractionVideoAppend]: Data and MIMEType, one video frame. Observed
//     2026-12-18: gemini-live-duplex-1 accepts image/jpeg, image/png and
//     image/webp and rejects other types, such as video/mp4.
//   - [LiveInteractionFunctionResult]: CallID, Name, IsError and Result, a JSON
//     object or a JSON string.
//   - [LiveInteractionConnect]: ID, the interaction to attach to.
//   - [LiveInteractionComplete] and [LiveInteractionDisconnect]: no field.
//     Disconnect detaches the connection and keeps the interaction.
type LiveInteractionClientEvent struct {
	EventType LiveInteractionClientEventType `json:"event_type"`
	Config    LiveInteractionConfig          `json:",embed"`
	ID        string                         `json:"id,omitzero"`
	Data      []byte                         `json:"data,omitzero"`
	MIMEType  string                         `json:"mime_type,omitzero"`
	CallID    string                         `json:"call_id,omitzero"`
	Name      string                         `json:"name,omitzero"`
	IsError   bool                           `json:"is_error,omitzero"`
	Result    jsontext.Value                 `json:"result,omitzero"`
}

// LiveInteractionConfig configures a new live interaction, in the
// [LiveInteractionCreate] event or the body of POST /v1beta/interactions.
// Live sessions require Store false.
type LiveInteractionConfig struct {
	Model             string                           `json:"model,omitzero"`
	Store             *bool                            `json:"store,omitzero"`
	SystemInstruction string                           `json:"system_instruction,omitzero"`
	Tools             []LiveInteractionTool            `json:"tools,omitzero"`
	GenerationConfig  *LiveInteractionGenerationConfig `json:"generation_config,omitzero"`
}

// LiveInteraction is the response of POST /v1beta/interactions for a live
// model. Observed 2026-12-19 for gemini-live-duplex-1:
// {"id":"v1_...","model":"gemini-live-duplex-1","object":"interaction","status":"idle"}.
type LiveInteraction struct {
	ID     string           `json:"id"`
	Model  string           `json:"model,omitzero"`
	Object string           `json:"object,omitzero"`
	Status InteractionState `json:"status,omitzero"`
}

// LiveInteractionWebRTCRequest is the body of
// POST /v1beta/interactions/{id}:webrtc, which attaches a WebRTC client to the
// interaction. OfferSDP holds the gathered ICE candidates.
type LiveInteractionWebRTCRequest struct {
	OfferSDP string `json:"offer_sdp"`
}

// LiveInteractionWebRTCResponse is the response of
// POST /v1beta/interactions/{id}:webrtc.
type LiveInteractionWebRTCResponse struct {
	AnswerSDP string `json:"answer_sdp"`
}

// LiveInteractionTool declares one function. Type is always "function".
type LiveInteractionTool struct {
	Type        string         `json:"type"`
	Name        string         `json:"name"`
	Description string         `json:"description,omitzero"`
	Parameters  jsontext.Value `json:"parameters,omitzero"`
}

// LiveInteractionGenerationConfig configures thinking, the voice and the audio
// stream of a live interaction.
type LiveInteractionGenerationConfig struct {
	ThinkingLevel ThinkingLevel                `json:"thinking_level,omitzero"`
	SpeechConfig  *LiveInteractionSpeechConfig `json:"speech_config,omitzero"`
	AudioConfig   *LiveInteractionAudioConfig  `json:"audio_config,omitzero"`
}

// LiveInteractionSpeechConfig selects the voice. The server echoes this object
// form even when a request uses the bare speaker list.
type LiveInteractionSpeechConfig struct {
	Speakers []InteractionSpeechConfig `json:"speakers,omitzero"`
}

// LiveInteractionAudioConfig configures input audio. InputStream is a MIME type
// such as "audio/pcm;rate=16000", the default.
type LiveInteractionAudioConfig struct {
	InputStream string `json:"input_stream,omitzero"`
}

// LiveInteractionEventType identifies a server event.
type LiveInteractionEventType string

// [LiveInteractionEventType] values.
const (
	LiveInteractionAudioStart           LiveInteractionEventType = "output.audio.start"
	LiveInteractionAudioDelta           LiveInteractionEventType = "output.audio.append"
	LiveInteractionAudioStop            LiveInteractionEventType = "output.audio.stop"
	LiveInteractionCancelled            LiveInteractionEventType = "interaction.cancelled"
	LiveInteractionCompleted            LiveInteractionEventType = "interaction.completed"
	LiveInteractionConnected            LiveInteractionEventType = "interaction.connected"
	LiveInteractionCreated              LiveInteractionEventType = "interaction.created"
	LiveInteractionErrorEvent           LiveInteractionEventType = "error"
	LiveInteractionFunctionCall         LiveInteractionEventType = "function_call"
	LiveInteractionInterrupted          LiveInteractionEventType = "output.interrupted"
	LiveInteractionReconnectionRequired LiveInteractionEventType = "interaction.requires_reconnection"
	LiveInteractionStatusUpdate         LiveInteractionEventType = "interaction.status_update"
	LiveInteractionTranscriptDelta      LiveInteractionEventType = "output.transcript.delta"
	LiveInteractionTranscriptStart      LiveInteractionEventType = "output.transcript.start"
	LiveInteractionTranscriptStop       LiveInteractionEventType = "output.transcript.stop"
	LiveInteractionMediaActive          LiveInteractionEventType = "media.active"
	LiveInteractionMediaStandby         LiveInteractionEventType = "media.standby"
	LiveInteractionStepStart            LiveInteractionEventType = "step.start"
	LiveInteractionStepDelta            LiveInteractionEventType = "step.delta"
	LiveInteractionStepStop             LiveInteractionEventType = "step.stop"
)

// LiveInteractionFrame is one server frame: a single event, or a batch in
// Events. Only EventType is decoded here; [LiveInteractionEvent] or
// [LiveInteractionEnded] decodes a recognized event strictly.
type LiveInteractionFrame struct {
	EventType LiveInteractionEventType `json:"event_type"`
	Events    []jsontext.Value         `json:"events"`
}

// LiveInteractionEvent is a recognized non-terminal server event. EventType
// selects the fields that apply. The session skips step and media events
// before decoding them.
type LiveInteractionEvent struct {
	EventType         LiveInteractionEventType `json:"event_type"`
	EventID           string                   `json:"event_id,omitzero"`
	InteractionID     string                   `json:"interaction_id,omitzero"`
	Status            InteractionState         `json:"status,omitzero"`
	ContinuationToken string                   `json:"continuation_token,omitzero"`
	Usage             *InteractionUsage        `json:"usage,omitzero"`
	Error             *InteractionError        `json:"error,omitzero"`
	CallID            string                   `json:"call_id,omitzero"`
	Name              string                   `json:"name,omitzero"`
	Arguments         jsontext.Value           `json:"arguments,omitzero"`
	MIMEType          string                   `json:"mime_type,omitzero"`
	StreamID          string                   `json:"stream_id,omitzero"`
	Data              []byte                   `json:"data,omitzero"`
	TranscriptID      string                   `json:"transcript_id,omitzero"`
	Source            LiveTranscriptSource     `json:"source,omitzero"`
	Text              string                   `json:"text,omitzero"`
	TranscriptionType LiveTranscriptionType    `json:"transcription_type,omitzero"`
}

// Validate checks the fields the session relies on for recognized events.
func (e *LiveInteractionEvent) Validate() error {
	switch e.EventType {
	case LiveInteractionFunctionCall:
		if e.CallID == "" || e.Name == "" {
			return errors.New("gemini live interaction function call needs a call ID and a name")
		}
	case LiveInteractionTranscriptStart:
		if e.TranscriptID == "" || (e.Source != LiveTranscriptModel && e.Source != LiveTranscriptUser) {
			return errors.New("gemini live interaction transcript needs an ID and a known source")
		}
	case LiveInteractionTranscriptDelta, LiveInteractionTranscriptStop:
		if e.TranscriptID == "" {
			return errors.New("gemini live interaction transcript event needs an ID")
		}
	case LiveInteractionAudioDelta:
		if len(e.Data) == 0 || len(e.Data)%2 != 0 {
			return errors.New("gemini live interaction returned invalid PCM16 audio")
		}
	case LiveInteractionErrorEvent:
		if e.Error == nil {
			return errors.New("gemini live interaction error event has no error")
		}
	default:
	}
	return nil
}

// LiveInteractionEnded is [LiveInteractionCompleted] or
// [LiveInteractionCancelled]. Usage is cumulative for the interaction. Status
// is a google.rpc.Status, unlike the state string of a status update.
type LiveInteractionEnded struct {
	EventType LiveInteractionEventType `json:"event_type"`
	Created   string                   `json:"created,omitzero"`
	Updated   string                   `json:"updated,omitzero"`
	Status    *InteractionStepError    `json:"status,omitzero"`
	Usage     *InteractionUsage        `json:"usage,omitzero"`
}

// LiveTranscriptSource identifies whose speech a transcript covers.
type LiveTranscriptSource string

// [LiveTranscriptSource] values.
const (
	LiveTranscriptModel LiveTranscriptSource = "model"
	LiveTranscriptUser  LiveTranscriptSource = "user"
)

// LiveTranscriptionType tells a committed transcript delta from a revisable one.
type LiveTranscriptionType string

// [LiveTranscriptionType] values.
const (
	LiveTranscriptionFinal   LiveTranscriptionType = "final"
	LiveTranscriptionInterim LiveTranscriptionType = "interim"
)
