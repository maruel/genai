// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for Qwen-Audio-Live session setup and conversation events.
//
// Sources: https://www.alibabacloud.com/help/en/model-studio/qwen-audio-live-client-events
// and https://www.alibabacloud.com/help/en/model-studio/qwen-audio-live-server-events.

package alibaba

import (
	"encoding/json/v2"
	"fmt"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal"
)

// LiveClientEvent is the type of a Qwen-Audio-Live client event.
type LiveClientEvent string

// Client event types that [LiveSession] sends.
const (
	LiveClientCommentaryAppend LiveClientEvent = "session.commentary.append"
	LiveClientItemCreate       LiveClientEvent = "session.item.create"
	LiveClientSessionClose     LiveClientEvent = "session.close"
	LiveClientSessionUpdate    LiveClientEvent = "session.update"
)

// LiveServerEvent is the type of a Qwen-Audio-Live server event.
type LiveServerEvent string

// Server event types.
const (
	LiveServerCommentaryAppended    LiveServerEvent = "session.commentary.appended"
	LiveServerDelegationCreated     LiveServerEvent = "session.delegation.created"
	LiveServerError                 LiveServerEvent = "error"
	LiveServerEventNested           LiveServerEvent = "session.event"
	LiveServerInputTranscriptDelta  LiveServerEvent = "session.input_transcript.delta"
	LiveServerOutputTranscriptDelta LiveServerEvent = "session.output_transcript.delta"
	LiveServerResponseEvent         LiveServerEvent = "response.event"
	LiveServerSessionClosed         LiveServerEvent = "session.closed"
	LiveServerSessionCreated        LiveServerEvent = "session.created"
	LiveServerSessionUpdated        LiveServerEvent = "session.updated"
	LiveServerUsageUpdated          LiveServerEvent = "session.usage.updated"
)

// LiveTransportType is the media transport of a session.
type LiveTransportType string

// LiveTransportRTC carries the audio over WebRTC.
const LiveTransportRTC LiveTransportType = "rtc"

// LiveTurnDuplex is the turn detection of a full-duplex session.
const LiveTurnDuplex RealtimeTurnDetectionType = "duplex"

// LiveDelegationType selects who runs the tasks the model delegates.
type LiveDelegationType string

// LiveDelegationClient hands delegated tasks to the control connection.
const LiveDelegationClient LiveDelegationType = "client"

// LiveClientMessage is one client event.
type LiveClientMessage struct {
	Type LiveClientEvent `json:"type"`
	// EventID is required on session.update and session.close.
	EventID string `json:"event_id,omitzero"`
	// Session is set on session.update.
	Session *LiveSessionConfig `json:"session,omitzero"`
	// Item is set on session.item.create.
	Item *RealtimeItem `json:"item,omitzero"`
	// DelegationID names the task a session.commentary.append answers. Without
	// it, Content is user text.
	DelegationID string `json:"delegation_id,omitzero"`
	Content      string `json:"content,omitzero"`
}

func (m *LiveClientMessage) encode() ([]byte, error) {
	b, err := json.Marshal(m, internal.JSONMarshalOptions)
	if err != nil {
		return nil, fmt.Errorf("encode alibaba live command: %w", err)
	}
	return b, nil
}

// LiveSessionConfig is the session of session.update, session.created,
// session.updated and session.closed.
type LiveSessionConfig struct {
	// ID is set by the server.
	ID            string                 `json:"id,omitzero"`
	Model         string                 `json:"model,omitzero"`
	Modalities    genai.Modalities       `json:"modalities,omitzero"`
	TurnDetection *RealtimeTurnDetection `json:"turn_detection,omitzero"`
	Instructions  string                 `json:"instructions,omitzero"`
	Voice         string                 `json:"voice,omitzero"`
	Delegation    *LiveDelegation        `json:"delegation,omitzero"`
	Tools         []LiveTool             `json:"tools,omitzero"`
	Transport     *LiveTransport         `json:"transport,omitzero"`
}

// LiveDelegation configures delegated tasks.
type LiveDelegation struct {
	Type LiveDelegationType `json:"type"`
}

// LiveTransport carries an SDP offer in session.update and its answer in
// session.updated.
type LiveTransport struct {
	Type LiveTransportType `json:"type"`
	SDP  string            `json:"sdp"`
}

// LiveTool declares a function the model calls. Unlike [Tool], it is flat.
type LiveTool struct {
	Type        string           `json:"type"` // "function"
	Name        string           `json:"name"`
	Description string           `json:"description,omitzero"`
	Parameters  genai.JSONSchema `json:"parameters,omitzero"`
}

func (t *LiveTool) from(d *genai.ToolDef) error {
	t.Type = "function"
	t.Name = d.Name
	t.Description = d.Description
	var err error
	t.Parameters, err = d.GetInputSchema()
	return err
}

// LiveServerMessage is one server event.
type LiveServerMessage struct {
	Type    LiveServerEvent    `json:"type"`
	EventID string             `json:"event_id"`
	Session *LiveSessionConfig `json:"session"`
	// Delta is set on the transcript events.
	Delta string `json:"delta"`
	// Usage is set on session.usage.updated and session.closed.
	Usage LiveUsage `json:"usage"`
	// Reason is set on session.closed.
	Reason string `json:"reason"`
	// Event is set on session.event.
	Event *LiveNestedEvent `json:"event"`
	// DelegationID and Summary are set on session.delegation.created.
	DelegationID string         `json:"delegation_id"`
	Summary      string         `json:"summary"`
	Error        *RealtimeError `json:"error"`
}

// LiveUsage is the billed duration of a session since its offer.
type LiveUsage struct {
	Seconds float64 `json:"seconds"`
}

// LiveNestedEvent is the model's own event inside session.event.
type LiveNestedEvent struct {
	Type       RealtimeServerEvent `json:"type"`
	ResponseID string              `json:"response_id"`
	Item       *RealtimeItem       `json:"item"`
}

// LiveDelegationCreated is the provider event of a task the model delegated,
// which the session declined.
type LiveDelegationCreated struct {
	// ID is the task ID.
	ID string
	// Summary is the model's description of the task.
	Summary string
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*LiveDelegationCreated) RealtimeEventName() string { return string(LiveServerDelegationCreated) }

// LiveSessionClosed is the provider event of session.closed.
type LiveSessionClosed struct {
	// Reason is close_requested or the server's reason.
	Reason string
	// Usage is the session total.
	Usage LiveUsage
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*LiveSessionClosed) RealtimeEventName() string { return string(LiveServerSessionClosed) }
