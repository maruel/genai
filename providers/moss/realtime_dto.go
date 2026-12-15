// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for MOSS-Live realtime session setup and conversation events.
//
// Source: https://platform.moss.cn/en/docs/reference/moss-live (WSS /v1/realtime), read
// 2026-12-14 for moss-live-1.1-2026-12-03. Field lists were cross-checked against
// examples/browser-demo/runtime/public-fields.json and web/js/public-session.js of the
// official npm package @mossai/mosslive@0.1.0 (published 2026-11-05).

package moss

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"regexp"

	"github.com/maruel/genai"
)

// clientMessage is one JSON text frame sent to the server. Action selects the
// fields that apply.
type clientMessage struct {
	Action    string            `json:"action"`
	SessionID *string           `json:"session_id,omitzero"` // attach_session: null starts a session.
	VoiceName string            `json:"voice_name,omitzero"`
	Enabled   *bool             `json:"enabled,omitzero"`
	Session   *sessionConfig    `json:"session,omitzero"`
	Output    *mediaAudio       `json:"output_audio,omitzero"`
	Playback  string            `json:"playback,omitzero"`
	Item      *conversationItem `json:"item,omitzero"`
	Response  *responseRequest  `json:"response,omitzero"`
	RunID     string            `json:"run_id,omitzero"`
}

// attachSession is the first frame. session_id must be present and null to
// start a new session, which clientMessage cannot express with omitzero.
type attachSession struct {
	Action    string  `json:"action"`
	SessionID *string `json:"session_id"`
}

// sessionConfig is the session.update payload. Only changed fields are sent;
// an absent field keeps its value.
type sessionConfig struct {
	Instructions *string `json:"instructions,omitzero"`
	Tools        *[]tool `json:"tools,omitzero"`
}

type tool struct {
	Type        string         `json:"type"`
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  jsontext.Value `json:"parameters,omitzero"`
	// ExecutionMode is empty for sync, the server default, or execModeQuery.
	ExecutionMode string `json:"execution_mode,omitzero"`
	// ReadOnly must be true for async_query.
	ReadOnly bool `json:"read_only,omitzero"`
}

func (t *tool) from(d *genai.RealtimeTool) error {
	if !toolName.MatchString(d.Name) {
		return fmt.Errorf("moss realtime tool name %q must start with a letter or underscore, contain only letters, digits and underscores, and have at most 64 characters", d.Name)
	}
	if d.Description == "" {
		return fmt.Errorf("moss realtime tool %q requires a description", d.Name)
	}
	schema, err := d.GetInputSchema()
	if err != nil {
		return fmt.Errorf("moss realtime tool %q schema: %w", d.Name, err)
	}
	t.Type = "function"
	t.Name = d.Name
	t.Description = d.Description
	t.Parameters = schema
	if d.Mode == genai.RealtimeToolBackground {
		t.ExecutionMode = execModeQuery
		t.ReadOnly = true
	}
	return nil
}

// execModeQuery is the execution_mode of a background read-only tool: the
// model says the task is queued and ends the turn before the result. The
// session does not declare async_effect tools, which the model never called
// in live sessions (see AGENTS.md).
const execModeQuery = "async_query"

var toolName = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]{0,63}$`)

// mediaAudio is media.configure's output_audio and media.configured's
// input_audio and output_audio.
type mediaAudio struct {
	Format     string `json:"format"`
	SampleRate int    `json:"sample_rate,omitzero"`
}

type conversationItem struct {
	Type    string `json:"type"`
	Role    string `json:"role,omitzero"`
	Content string `json:"content,omitzero"`
	CallID  string `json:"call_id,omitzero"`
	Output  string `json:"output,omitzero"`
}

// responseRequest sets exactly one of CallIDs or Instructions.
type responseRequest struct {
	CallIDs      []string `json:"call_ids,omitzero"`
	Instructions string   `json:"instructions,omitzero"`
}

// serverMessage is one JSON text frame from the server. Data holds the fields
// of every event the session decodes; Action selects those that apply.
type serverMessage struct {
	Action string     `json:"action"`
	Data   serverData `json:"data"`
}

type serverData struct {
	SessionID string `json:"session_id"`
	// Error is a string on session.updated and media.configured, where empty
	// means success, and an object on error events.
	Error       jsontext.Value `json:"error"`
	Name        string         `json:"name"`
	Tools       []string       `json:"tools"`
	InputAudio  *mediaAudio    `json:"input_audio"`
	OutputAudio *mediaAudio    `json:"output_audio"`
	Playback    string         `json:"playback"`

	Text     *string `json:"text"`
	Previous string  `json:"previous"`
	Turn     string  `json:"turn"`
	RunID    string  `json:"run_id"`
	TurnID   string  `json:"turn_id"`
	ChunkID  string  `json:"chunk_id"`
	Status   string  `json:"status"`
	Reason   string  `json:"reason"`
	ItemID   string  `json:"item_id"`

	ResponseID string `json:"response_id"` // The run ID.
	CallID     string `json:"call_id"`
	Arguments  string `json:"arguments"`
	// ExecutionMode is set on async function calls, absent on sync ones.
	ExecutionMode string            `json:"execution_mode"`
	Response      *responseDone     `json:"response"`
	Item          *conversationItem `json:"item"`

	Code      jsontext.Value `json:"code"`
	Reconnect bool           `json:"reconnect"`
	PausedMS  int64          `json:"paused_ms"`
	Usage     *SessionUsage  `json:"usage"`
}

// stringError decodes the string error of session.updated and
// media.configured. Empty means success.
func (d *serverData) stringError() (string, error) {
	if len(d.Error) == 0 || string(d.Error) == "null" {
		return "", nil
	}
	var s string
	if err := json.Unmarshal(d.Error, &s); err != nil {
		return "", errors.New("invalid moss realtime acknowledgement error")
	}
	return s, nil
}

type responseDone struct {
	ID     string         `json:"id"` // The run ID.
	Output []functionCall `json:"output"`
}

type functionCall struct {
	Type      string `json:"type"`
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type errorDetail struct {
	Code          string `json:"code"`
	Message       string `json:"message"`
	ClientEventID string `json:"client_event_id"`
}

// rejection decodes the object error of an error event.
func (d *serverData) rejection() (*genai.RealtimeError, error) {
	var de errorDetail
	if err := json.Unmarshal(d.Error, &de); err != nil || de.Code == "" || len(de.Code) > 128 || len(de.ClientEventID) > 256 {
		return nil, errors.New("invalid moss realtime error payload")
	}
	return &genai.RealtimeError{Code: de.Code, Message: "MOSS realtime rejected an operation", EventID: de.ClientEventID}, nil
}

// SessionUsage is the billing receipt of session.closed.
type SessionUsage struct {
	AudioDurationMS int64 `json:"audio_duration_ms"`
	VideoDurationMS int64 `json:"video_duration_ms"`
	WebSearchCount  int64 `json:"web_search_count"`
}

// SessionPaused reports that the session entered standby; the connection stays
// open. Reason is "idle_timeout" or "wait_for_speech".
type SessionPaused struct {
	Reason string
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*SessionPaused) RealtimeEventName() string { return "session.paused" }

// SessionResumed reports that the session left standby after PausedMS.
type SessionResumed struct {
	Reason   string
	PausedMS int64
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*SessionResumed) RealtimeEventName() string { return "session.resumed" }

// SessionClosing warns that the server is about to end the connection, for
// example at the 60 minutes connection limit. Reconnect reports whether the
// session can resume on a new connection.
type SessionClosing struct {
	Reason    string
	Reconnect bool
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*SessionClosing) RealtimeEventName() string { return "session.closing" }

// SessionClosed is the final receipt with the connection's billed usage.
type SessionClosed struct {
	Usage SessionUsage
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*SessionClosed) RealtimeEventName() string { return "session.closed" }

// InputTranscriptRevised replaces the final transcript of user turn Turn,
// already delivered as a final [genai.RealtimeEventTranscriptInput], with Text.
type InputTranscriptRevised struct {
	Turn     string
	Text     string
	Previous string
}

// RealtimeEventName implements [genai.RealtimeProviderEvent].
func (*InputTranscriptRevised) RealtimeEventName() string { return "input.transcript.revised" }
