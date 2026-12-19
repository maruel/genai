// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the ACP (Agent Client Protocol) JSON-RPC 2.0 protocol.
//
// Type names follow the upstream ACP SDK definitions:
//
//	@agentclientprotocol/sdk 1.4.0 src/schema/types.gen.ts — wire schema
//	packages/opencode/src/acp/agent.ts — OpenCode session update handling
//
// Pinned releases, the single record of what these types were checked against:
//
//	OpenCode 1.19.5, commit 810c0eba1a7348036f8bdf61e6632d0c36c6876c,
//	  ships @agentclientprotocol/sdk 0.21.0, commit 74372b59f8f56eb30e72f2538df2671a0adb376f.
//	DeepSeek Harness dsh-v0.2.2-rc.3, commit 38a6a5c965aa99ab525161efb7cc5cf1fe62fced,
//	  ships @agentclientprotocol/sdk 1.4.0, commit e6463f444093ed7c5f1cc937c3f32afb5853e906.
//	Antigravity CLI agy 1.5.24 (closed source), checked against its recorded
//	  initialize, authenticate, session/new, session/resume, and session/update records.
//
// Sources: https://github.com/anomalyco/opencode
//          https://github.com/deepseek-ai/deepseek-harness
//          https://github.com/agentclientprotocol/typescript-sdk
// Spec:    https://agentclientprotocol.com

package acp

import (
	"encoding/json/jsontext"
	"encoding/json/v2"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
)

// ============================================================
// Shared types: enums, JSON-RPC envelope, routing probes.
// ============================================================

// Method is a JSON-RPC method string for the ACP protocol.
type Method string

// FromAgent reports whether the agent sends m to the client. Other methods
// flow from the client to the agent.
func (m Method) FromAgent() bool {
	switch m {
	case MethodFSWriteTextFile, MethodSessionUpdate, MethodSessionRequestPermission:
		return true
	default:
		return false
	}
}

// JSON-RPC method constants for the ACP protocol.
const (

	// MethodAuthenticate — Request methods (client → agent).
	MethodAuthenticate           Method = "authenticate"
	MethodInitialize             Method = "initialize"
	MethodSessionClose           Method = "session/close"
	MethodSessionFork            Method = "session/fork"
	MethodSessionList            Method = "session/list"
	MethodSessionNew             Method = "session/new"
	MethodSessionLoad            Method = "session/load"
	MethodSessionPrompt          Method = "session/prompt"
	MethodSessionResume          Method = "session/resume"
	MethodSessionCancel          Method = "session/cancel"
	MethodSessionSetModel        Method = "session/set_model"
	MethodSessionSetMode         Method = "session/set_mode"
	MethodSessionSetConfigOption Method = "session/set_config_option"

	// MethodFSWriteTextFile — Request and notification methods (agent → client).
	MethodFSWriteTextFile          Method = "fs/write_text_file"
	MethodSessionUpdate            Method = "session/update"
	MethodSessionRequestPermission Method = "session/request_permission"
)

// NewParams returns a pointer to a new zero params DTO for the request or
// notification m, or nil when this package does not type m.
// session/set_config_option returns the string-valued form;
// [SetSessionBooleanConfigOptionParams] is the boolean form.
func NewParams(m Method) any {
	switch m {
	case MethodAuthenticate:
		return &AuthenticateParams{}
	case MethodInitialize:
		return &InitializeParams{}
	case MethodSessionClose:
		return &SessionCloseParams{}
	case MethodSessionFork:
		return &SessionForkParams{}
	case MethodSessionList:
		return &SessionListParams{}
	case MethodSessionNew:
		return &SessionNewParams{}
	case MethodSessionLoad:
		return &SessionLoadParams{}
	case MethodSessionPrompt:
		return &SessionPromptParams{}
	case MethodSessionResume:
		return &SessionResumeParams{}
	case MethodSessionCancel:
		return &SessionCancelParams{}
	case MethodSessionSetModel:
		return &SetSessionModelParams{}
	case MethodSessionSetMode:
		return &SetSessionModeParams{}
	case MethodSessionSetConfigOption:
		return &SetSessionConfigOptionParams{}
	case MethodFSWriteTextFile:
		return &WriteTextFileParams{}
	case MethodSessionUpdate:
		return &SessionUpdateParams{}
	case MethodSessionRequestPermission:
		return &PermissionRequestParams{}
	default:
		return nil
	}
}

// NewResult returns a pointer to a new zero result DTO for the request m, or
// nil when m is a notification or this package does not type m.
func NewResult(m Method) any {
	switch m {
	case MethodAuthenticate, MethodSessionClose, MethodSessionSetModel, MethodSessionSetMode:
		return &EmptyResult{}
	case MethodInitialize:
		return &InitializeResult{}
	case MethodSessionFork:
		return &SessionForkResult{}
	case MethodSessionList:
		return &SessionListResult{}
	case MethodSessionNew:
		return &SessionNewResult{}
	case MethodSessionLoad:
		return &SessionLoadResult{}
	case MethodSessionPrompt:
		return &PromptResult{}
	case MethodSessionResume:
		return &SessionResumeResult{}
	case MethodSessionSetConfigOption:
		return &SetSessionConfigOptionResult{}
	case MethodFSWriteTextFile:
		return &WriteTextFileResult{}
	case MethodSessionRequestPermission:
		return &PermissionResponseResult{}
	default:
		return nil
	}
}

// UpdateType is the session update discriminator (sessionUpdate field).
type UpdateType string

// Session update type constants.
const (
	UpdateAgentMessageChunk       UpdateType = "agent_message_chunk"
	UpdateAgentThoughtChunk       UpdateType = "agent_thought_chunk"
	UpdateUserMessageChunk        UpdateType = "user_message_chunk"
	UpdateToolCall                UpdateType = "tool_call"
	UpdateToolCallUpdate          UpdateType = "tool_call_update"
	UpdatePlan                    UpdateType = "plan"
	UpdateUsageUpdate             UpdateType = "usage_update"
	UpdateCurrentModeUpdate       UpdateType = "current_mode_update"
	UpdateSessionInfoUpdate       UpdateType = "session_info_update"
	UpdateAvailableCommandsUpdate UpdateType = "available_commands_update"
	UpdateConfigOptionUpdate      UpdateType = "config_option_update"
)

// NewSessionUpdate returns a pointer to a new zero DTO for the session/update
// variant u, or nil when this package does not type u.
func NewSessionUpdate(u UpdateType) any {
	switch u {
	case UpdateAgentMessageChunk:
		return &AgentMessageChunkUpdate{}
	case UpdateAgentThoughtChunk:
		return &AgentThoughtChunkUpdate{}
	case UpdateUserMessageChunk:
		return &UserMessageChunkUpdate{}
	case UpdateToolCall:
		return &ToolCallUpdate{}
	case UpdateToolCallUpdate:
		return &ToolCallUpdateUpdate{}
	case UpdatePlan:
		return &PlanUpdate{}
	case UpdateUsageUpdate:
		return &UsageUpdateUpdate{}
	case UpdateCurrentModeUpdate:
		return &CurrentModeUpdate{}
	case UpdateSessionInfoUpdate:
		return &SessionInfoUpdate{}
	case UpdateAvailableCommandsUpdate:
		return &AvailableCommandsUpdate{}
	case UpdateConfigOptionUpdate:
		return &ConfigOptionUpdate{}
	default:
		return nil
	}
}

// ToolStatus is the status of a tool call.
type ToolStatus string

// Tool call status constants.
const (
	StatusPending    ToolStatus = "pending"
	StatusInProgress ToolStatus = "in_progress"
	StatusCompleted  ToolStatus = "completed"
	StatusFailed     ToolStatus = "failed"
)

// ToolKind is the kind of tool operation.
type ToolKind string

// Tool call kind constants.
const (
	KindRead       ToolKind = "read"
	KindEdit       ToolKind = "edit"
	KindDelete     ToolKind = "delete"
	KindMove       ToolKind = "move"
	KindSearch     ToolKind = "search"
	KindExecute    ToolKind = "execute"
	KindThink      ToolKind = "think"
	KindFetch      ToolKind = "fetch"
	KindSwitchMode ToolKind = "switch_mode"
	KindOther      ToolKind = "other"
)

// PlanStatus is the status of a plan entry.
type PlanStatus string

// Plan entry status constants.
const (
	PlanStatusPending    PlanStatus = "pending"
	PlanStatusInProgress PlanStatus = "in_progress"
	PlanStatusCompleted  PlanStatus = "completed"
)

// PlanPriority is the relative importance of a plan entry.
type PlanPriority string

// Plan entry priority constants.
const (
	PlanPriorityHigh   PlanPriority = "high"
	PlanPriorityLow    PlanPriority = "low"
	PlanPriorityMedium PlanPriority = "medium"
)

// ContentType is the type discriminator for content blocks and prompt items.
type ContentType string

// Content type constants.
const (
	ContentAudio        ContentType = "audio"
	ContentText         ContentType = "text"
	ContentImage        ContentType = "image"
	ContentResource     ContentType = "resource"
	ContentResourceLink ContentType = "resource_link"
)

// ---------- JSON-RPC envelope ----------

// JSONRPCMessage is the JSON-RPC 2.0 envelope for ACP messages.
type JSONRPCMessage struct {
	JSONRPC string         `json:"jsonrpc"`
	Method  Method         `json:"method,omitzero"`
	ID      jsontext.Value `json:"id,omitzero"`
	Params  jsontext.Value `json:"params,omitzero"`
	Result  jsontext.Value `json:"result,omitzero"`
	Error   *JSONRPCError  `json:"error,omitzero"`
}

// IsResponse reports whether this is a response to a client request.
func (m *JSONRPCMessage) IsResponse() bool { return len(m.ID) != 0 && m.Method == "" }

// IsAgentRequest reports whether the agent expects a response from the client.
func (m *JSONRPCMessage) IsAgentRequest() bool { return len(m.ID) != 0 && m.Method != "" }

// MethodNotFoundData is the JSON-RPC error data for an unsupported agent request.
type MethodNotFoundData struct {
	Method Method `json:"method"`
}

// JSONRPCError is a JSON-RPC 2.0 error object.
type JSONRPCError struct {
	Code    int            `json:"code"`
	Message string         `json:"message"`
	Data    jsontext.Value `json:"data,omitzero"`
}

// ---------- Routing probes ----------

// MessageProbe extracts routing fields from an ACP line to distinguish
// caic-injected JSON (has "type") from JSON-RPC (has "method"/"id").
type MessageProbe struct {
	Type   string         `json:"type,omitzero"`
	Method Method         `json:"method,omitzero"`
	ID     jsontext.Value `json:"id,omitzero"`
}

// ParamsProbe extracts the raw params field from a JSON-RPC message.
type ParamsProbe struct {
	Params jsontext.Value `json:"params,omitzero"`
}

// UpdateProbe extracts the discriminator from a session update.
type UpdateProbe struct {
	SessionUpdate UpdateType `json:"sessionUpdate"`
}

// ============================================================
// Input types: requests sent to the ACP agent (stdin).
// ============================================================

// ---------- JSON-RPC request envelope ----------

// JSONRPCRequest is the envelope for all JSON-RPC 2.0 requests sent to the ACP agent.
type JSONRPCRequest struct {
	JSONRPC string         `json:"jsonrpc"`
	ID      int64          `json:"id,omitzero"`
	Method  Method         `json:"method"`
	Params  jsontext.Value `json:"params,omitzero"`
}

// ---------- Handshake request params ----------

// InitializeParams holds the params for [MethodInitialize].
type InitializeParams struct {
	ProtocolVersion    int                `json:"protocolVersion"`
	ClientCapabilities ClientCapabilities `json:"clientCapabilities"`
	ClientInfo         ClientInfo         `json:"clientInfo"`
	// Meta carries arbitrary ACP extension data.
	Meta jsontext.Value `json:"_meta,omitzero"`
}

// ClientCapabilities holds the client capability flags for the initialize request.
type ClientCapabilities struct {
	Auth              base.Unknown           `json:"auth,omitzero"`
	Elicitation       base.Unknown           `json:"elicitation,omitzero"`
	FS                FileSystemCapabilities `json:"fs,omitzero"`
	Nes               base.Unknown           `json:"nes,omitzero"`
	PositionEncodings []string               `json:"positionEncodings,omitzero"`
	Terminal          bool                   `json:"terminal"`
	Meta              jsontext.Value         `json:"_meta,omitzero"`
}

// FileSystemCapabilities describes the client-side file operations available to the agent.
type FileSystemCapabilities struct {
	ReadTextFile  bool           `json:"readTextFile,omitzero"`
	WriteTextFile bool           `json:"writeTextFile,omitzero"`
	Meta          jsontext.Value `json:"_meta,omitzero"`
}

// ClientInfo identifies the client in the initialize request.
type ClientInfo struct {
	Name    string         `json:"name"`
	Title   string         `json:"title"`
	Version string         `json:"version"`
	Meta    jsontext.Value `json:"_meta,omitzero"`
}

// ---------- Session management request params ----------

// SessionNewParams holds the params for [MethodSessionNew].
type SessionNewParams struct {
	Cwd                   string         `json:"cwd"`
	McpServers            []MCPServer    `json:"mcpServers"`
	AdditionalDirectories []string       `json:"additionalDirectories,omitzero"`
	Meta                  jsontext.Value `json:"_meta,omitzero"`
}

// SessionLoadParams holds the params for [MethodSessionLoad].
type SessionLoadParams struct {
	SessionID             string         `json:"sessionId"`
	Cwd                   string         `json:"cwd"`
	McpServers            []MCPServer    `json:"mcpServers"`
	AdditionalDirectories []string       `json:"additionalDirectories,omitzero"`
	Meta                  jsontext.Value `json:"_meta,omitzero"`
}

// SessionResumeParams holds the params for [MethodSessionResume].
type SessionResumeParams struct {
	SessionID             string         `json:"sessionId"`
	Cwd                   string         `json:"cwd"`
	McpServers            []MCPServer    `json:"mcpServers,omitzero"`
	AdditionalDirectories []string       `json:"additionalDirectories,omitzero"`
	Meta                  jsontext.Value `json:"_meta,omitzero"`
}

// SessionForkParams holds the params for [MethodSessionFork].
type SessionForkParams struct {
	SessionID             string         `json:"sessionId"`
	Cwd                   string         `json:"cwd"`
	McpServers            []MCPServer    `json:"mcpServers,omitzero"`
	AdditionalDirectories []string       `json:"additionalDirectories,omitzero"`
	Meta                  jsontext.Value `json:"_meta,omitzero"`
}

// SessionCloseParams holds the params for [MethodSessionClose].
type SessionCloseParams struct {
	SessionID string         `json:"sessionId"`
	Meta      jsontext.Value `json:"_meta,omitzero"`
}

// SessionCancelParams holds the params for [MethodSessionCancel].
type SessionCancelParams struct {
	SessionID string         `json:"sessionId"`
	Meta      jsontext.Value `json:"_meta,omitzero"`
}

// SessionListParams holds the params for [MethodSessionList].
type SessionListParams struct {
	AdditionalDirectories []string       `json:"additionalDirectories,omitzero"`
	Cursor                string         `json:"cursor,omitzero"`
	Cwd                   string         `json:"cwd,omitzero"`
	Meta                  jsontext.Value `json:"_meta,omitzero"`
}

// MCPServerType identifies the transport of an [MCPServer]. Empty means stdio.
type MCPServerType string

// MCP server transport types.
const (
	MCPServerHTTP MCPServerType = "http"
	MCPServerSSE  MCPServerType = "sse"
)

// MCPServer describes an MCP server to register with the session.
// ACP supports three variants (stdio, http, sse) discriminated by the Type
// field. Only stdio is used by genai (for testing).
type MCPServer struct {
	Type    MCPServerType  `json:"type,omitzero"` // Empty for stdio.
	Name    string         `json:"name"`
	Command string         `json:"command,omitzero"` // Stdio only.
	Args    []string       `json:"args,omitzero"`    // Stdio only.
	Env     []EnvVariable  `json:"env,omitzero"`     // Stdio only.
	URL     string         `json:"url,omitzero"`     // HTTP/SSE only.
	Headers []HTTPHeader   `json:"headers,omitzero"` // HTTP/SSE only.
	Meta    jsontext.Value `json:"_meta,omitzero"`
}

// EnvVariable is a name-value pair for MCP server environment variables.
type EnvVariable struct {
	Name  string         `json:"name"`
	Value string         `json:"value"`
	Meta  jsontext.Value `json:"_meta,omitzero"`
}

// HTTPHeader is a name-value pair for MCP server HTTP headers.
type HTTPHeader struct {
	Name  string         `json:"name"`
	Value string         `json:"value"`
	Meta  jsontext.Value `json:"_meta,omitzero"`
}

// ---------- Prompt request params ----------

// PromptContent is a single item in the [MethodSessionPrompt] content array.
// This is a flat union discriminated by Type:
//
//   - [ContentText]:         Text
//   - [ContentImage]:        Data (base64), MimeType
//   - [ContentAudio]:        Data (base64), MimeType
//   - [ContentResource]:     Resource (embedded resource)
//   - [ContentResourceLink]: URI, Name, MimeType, Title, Description, Size
//
// The ACP agent converts these blocks in its content layer.
type PromptContent struct {
	Type        ContentType    `json:"type"`
	Text        string         `json:"text,omitzero"`
	Data        string         `json:"data,omitzero"`     // Base64 media data.
	MimeType    string         `json:"mimeType,omitzero"` // e.g. "image/png".
	URI         string         `json:"uri,omitzero"`
	Name        string         `json:"name,omitzero"`
	Title       string         `json:"title,omitzero"`
	Description string         `json:"description,omitzero"`
	Size        *int64         `json:"size,omitzero"`     // Resource-link size in bytes.
	Resource    base.Unknown   `json:"resource,omitzero"` // Embedded resource object.
	Meta        jsontext.Value `json:"_meta,omitzero"`
}

// MarshalJSON preserves the required image data and MIME type fields for URI-only images.
//
//nolint:gocritic // A value receiver also preserves required fields for non-addressable image values.
func (p PromptContent) MarshalJSON() ([]byte, error) {
	if p.Type == ContentImage {
		return json.Marshal(imagePromptContentJSON{promptContentJSON: promptContentJSON(p), Data: p.Data, MimeType: p.MimeType}, internal.JSONMarshalOptions)
	}
	return json.Marshal(promptContentJSON(p), internal.JSONMarshalOptions)
}

// SessionPromptParams holds the params for [MethodSessionPrompt].
type SessionPromptParams struct {
	SessionID string          `json:"sessionId"`
	Prompt    []PromptContent `json:"prompt"`
	MessageID string          `json:"messageId,omitzero"`
	Meta      jsontext.Value  `json:"_meta,omitzero"`
}

// ---------- Session configuration ----------

// SetSessionModelParams holds the params for [MethodSessionSetModel].
type SetSessionModelParams struct {
	SessionID string         `json:"sessionId"`
	ModelID   string         `json:"modelId"`
	Meta      jsontext.Value `json:"_meta,omitzero"`
}

// SetSessionModeParams holds the params for [MethodSessionSetMode].
type SetSessionModeParams struct {
	SessionID string         `json:"sessionId"`
	ModeID    string         `json:"modeId"`
	Meta      jsontext.Value `json:"_meta,omitzero"`
}

// AuthMethodID identifies an agent-advertised authentication method.
type AuthMethodID string

// AuthenticateParams holds the params for [MethodAuthenticate].
type AuthenticateParams struct {
	MethodID AuthMethodID   `json:"methodId"`
	Meta     jsontext.Value `json:"_meta,omitzero"`
}

// WriteTextFileParams holds the params for [MethodFSWriteTextFile]. The client
// rejects this method because it does not advertise filesystem capabilities.
type WriteTextFileParams struct {
	SessionID string         `json:"sessionId"`
	Path      string         `json:"path"`
	Content   string         `json:"content"`
	Meta      jsontext.Value `json:"_meta,omitzero"`
}

// ConfigOptionID identifies an ACP session configuration option.
type ConfigOptionID string

// ConfigOptionModel is the standard ACP model selector ID.
const ConfigOptionModel ConfigOptionID = "model"

// ConfigOptionCategory groups ACP session configuration options for clients.
type ConfigOptionCategory string

// Session configuration option categories.
const (
	ConfigOptionCategoryModel        ConfigOptionCategory = "model"
	ConfigOptionCategoryThoughtLevel ConfigOptionCategory = "thought_level"
	ConfigOptionCategoryMode         ConfigOptionCategory = "mode"
)

// ConfigOptionType is the ACP configuration-option control type.
type ConfigOptionType string

// Session configuration option control types.
const (
	ConfigOptionTypeBoolean ConfigOptionType = "boolean"
	ConfigOptionTypeSelect  ConfigOptionType = "select"
)

// SetSessionConfigOptionParams holds the params for [MethodSessionSetConfigOption].
type SetSessionConfigOptionParams struct {
	SessionID string         `json:"sessionId"`
	ConfigID  ConfigOptionID `json:"configId"`
	Value     string         `json:"value"`
	Meta      jsontext.Value `json:"_meta,omitzero"`
}

// SetSessionBooleanConfigOptionParams holds a boolean session/set_config_option request.
type SetSessionBooleanConfigOptionParams struct {
	SessionID string           `json:"sessionId"`
	ConfigID  ConfigOptionID   `json:"configId"`
	Type      ConfigOptionType `json:"type"`
	Value     bool             `json:"value"`
	Meta      jsontext.Value   `json:"_meta,omitzero"`
}

// ============================================================
// Output types: notifications and responses received from the ACP agent (stdout).
// ============================================================

// ---------- Session update envelope ----------

// SessionUpdateParams holds the params for [MethodSessionUpdate] notifications.
type SessionUpdateParams struct {
	SessionID string         `json:"sessionId"`
	Update    jsontext.Value `json:"update"`
	Meta      jsontext.Value `json:"_meta,omitzero"`
}

// ---------- Content types ----------

// ContentBlock is a content block in message chunks. This is a flat union:
// fields are populated depending on Type.
//
//   - [ContentText]:         Text, Annotations
//   - [ContentImage]:        Data, MimeType, URI
//   - [ContentAudio]:        Data, MimeType
//   - [ContentResource]:     Resource
//   - [ContentResourceLink]: URI, Name, MimeType, Title, Description, Size
type ContentBlock struct {
	Type        ContentType    `json:"type"`
	Text        string         `json:"text,omitzero"`
	Data        string         `json:"data,omitzero"` // Base64 image data.
	MimeType    string         `json:"mimeType,omitzero"`
	URI         string         `json:"uri,omitzero"`
	Name        string         `json:"name,omitzero"`
	Title       string         `json:"title,omitzero"`
	Description string         `json:"description,omitzero"`
	Size        *int64         `json:"size,omitzero"` // Resource-link size in bytes.
	Resource    base.Unknown   `json:"resource,omitzero"`
	Annotations base.Unknown   `json:"annotations,omitzero"`
	Meta        jsontext.Value `json:"_meta,omitzero"`
}

// ---------- Session update types ----------

// AgentMessageChunkUpdate is a streaming text chunk from the agent.
type AgentMessageChunkUpdate struct {
	SessionUpdate UpdateType     `json:"sessionUpdate"`
	Content       ContentBlock   `json:"content"`
	MessageID     string         `json:"messageId,omitzero"`
	Meta          jsontext.Value `json:"_meta,omitzero"`
}

// AgentThoughtChunkUpdate is a streaming reasoning chunk from the agent.
type AgentThoughtChunkUpdate struct {
	SessionUpdate UpdateType     `json:"sessionUpdate"`
	Content       ContentBlock   `json:"content"`
	MessageID     string         `json:"messageId,omitzero"`
	Meta          jsontext.Value `json:"_meta,omitzero"`
}

// UserMessageChunkUpdate is a replayed user message (during session/load).
type UserMessageChunkUpdate struct {
	SessionUpdate UpdateType     `json:"sessionUpdate"`
	MessageID     string         `json:"messageId,omitzero"`
	Content       ContentBlock   `json:"content"`
	Meta          jsontext.Value `json:"_meta,omitzero"`
}

// ToolCallLocation is a file location associated with a tool call.
type ToolCallLocation struct {
	Path string         `json:"path,omitzero"`
	Line int            `json:"line,omitzero"`
	Meta jsontext.Value `json:"_meta,omitzero"`
}

// ToolCallUpdate is the initial tool call announcement.
type ToolCallUpdate struct {
	SessionUpdate UpdateType `json:"sessionUpdate"`
	ToolCallID    string     `json:"toolCallId"`
	// Name and Args are agy 1.5.9 extensions: its native tool name, and a
	// copy of RawInput.
	Name      string             `json:"name,omitzero"`
	Args      jsontext.Value     `json:"args,omitzero"`
	Title     string             `json:"title,omitzero"`
	Kind      ToolKind           `json:"kind,omitzero"`
	Status    ToolStatus         `json:"status,omitzero"`
	Locations []ToolCallLocation `json:"locations,omitzero"`
	RawInput  jsontext.Value     `json:"rawInput,omitzero"`
	RawOutput jsontext.Value     `json:"rawOutput,omitzero"`
	Content   []ToolCallContent  `json:"content,omitzero"`
	Meta      jsontext.Value     `json:"_meta,omitzero"`
}

// EditInput is the rawInput shape for edit and replace tool calls.
type EditInput struct {
	FilePath  string `json:"filePath"`
	OldString string `json:"oldString"`
	NewString string `json:"newString"`
}

// ToolCallContentType is the discriminator for [ToolCallContent].
type ToolCallContentType string

// Tool call content types.
const (
	ToolCallContentBlock    ToolCallContentType = "content"
	ToolCallContentDiff     ToolCallContentType = "diff"
	ToolCallContentTerminal ToolCallContentType = "terminal"
)

// ToolCallContent is a content entry in a tool call update result. This is a
// flat union discriminated by Type:
//
//   - [ToolCallContentBlock]:    Content (standard content block)
//   - [ToolCallContentDiff]:     Path, OldText, NewText
//   - [ToolCallContentTerminal]: TerminalID
type ToolCallContent struct {
	Type    ToolCallContentType `json:"type"`
	Content ContentBlock        `json:"content,omitzero"`
	// Diff fields.
	Path    string `json:"path,omitzero"`
	OldText string `json:"oldText,omitzero"`
	NewText string `json:"newText,omitzero"`
	// Terminal field.
	TerminalID string         `json:"terminalId,omitzero"`
	Meta       jsontext.Value `json:"_meta,omitzero"`
}

// ToolCallUpdateUpdate is a tool call progress/completion update.
type ToolCallUpdateUpdate struct {
	SessionUpdate UpdateType `json:"sessionUpdate"`
	ToolCallID    string     `json:"toolCallId"`
	// Name and Args are agy 1.5.9 extensions: its native tool name, and a
	// copy of RawInput.
	Name      string             `json:"name,omitzero"`
	Args      jsontext.Value     `json:"args,omitzero"`
	Title     string             `json:"title,omitzero"`
	Kind      ToolKind           `json:"kind,omitzero"`
	Status    ToolStatus         `json:"status,omitzero"`
	Locations []ToolCallLocation `json:"locations,omitzero"`
	RawInput  jsontext.Value     `json:"rawInput,omitzero"`
	RawOutput jsontext.Value     `json:"rawOutput,omitzero"`
	Content   []ToolCallContent  `json:"content,omitzero"`
	Meta      jsontext.Value     `json:"_meta,omitzero"`
}

// PlanEntry is a single entry in a plan update.
type PlanEntry struct {
	Priority PlanPriority   `json:"priority"`
	Status   PlanStatus     `json:"status"`
	Content  string         `json:"content"`
	Meta     jsontext.Value `json:"_meta,omitzero"`
}

// PlanUpdate is a todo/plan update from the agent.
type PlanUpdate struct {
	SessionUpdate UpdateType     `json:"sessionUpdate"`
	Entries       []PlanEntry    `json:"entries"`
	Meta          jsontext.Value `json:"_meta,omitzero"`
}

// UsageCost describes the cost of usage.
type UsageCost struct {
	Amount   float64        `json:"amount"`
	Currency string         `json:"currency"`
	Meta     jsontext.Value `json:"_meta,omitzero"`
}

// UsageUpdateUpdate is a context window / cost update.
type UsageUpdateUpdate struct {
	SessionUpdate UpdateType     `json:"sessionUpdate"`
	Used          int            `json:"used"`
	Size          int            `json:"size"`
	Cost          UsageCost      `json:"cost,omitzero"`
	Meta          jsontext.Value `json:"_meta,omitzero"`
}

// To copies the context window state and cost into out, leaving the token
// counts intact.
func (u *UsageUpdateUpdate) To(out *genai.Usage) {
	out.ContextTokens = int64(u.Used)
	out.ContextWindow = int64(u.Size)
	out.Cost = genai.Cost{Total: u.Cost.Amount, Currency: u.Cost.Currency}
}

// CurrentModeUpdate is a mode change notification.
type CurrentModeUpdate struct {
	SessionUpdate UpdateType     `json:"sessionUpdate"`
	CurrentModeID string         `json:"currentModeId"`
	Meta          jsontext.Value `json:"_meta,omitzero"`
}

// AvailableCommand is a single command in an available_commands_update.
type AvailableCommand struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitzero"`
	Input       jsontext.Value `json:"input,omitzero"`
	Meta        jsontext.Value `json:"_meta,omitzero"`
}

// AvailableCommandsUpdate lists commands available in the current session.
type AvailableCommandsUpdate struct {
	SessionUpdate     UpdateType         `json:"sessionUpdate"`
	AvailableCommands []AvailableCommand `json:"availableCommands"`
	Meta              jsontext.Value     `json:"_meta,omitzero"`
}

// ConfigOptionUpdate reports the complete current session configuration.
type ConfigOptionUpdate struct {
	SessionUpdate UpdateType            `json:"sessionUpdate"`
	ConfigOptions []SessionConfigOption `json:"configOptions"`
	Meta          jsontext.Value        `json:"_meta,omitzero"`
}

// SessionInfoUpdate reports partial session metadata changes.
type SessionInfoUpdate struct {
	SessionUpdate UpdateType     `json:"sessionUpdate"`
	Title         string         `json:"title,omitzero"`
	UpdatedAt     string         `json:"updatedAt,omitzero"`
	Meta          jsontext.Value `json:"_meta,omitzero"`
}

// ---------- Permission request ----------

// PermissionToolCall describes the tool call in a permission request.
type PermissionToolCall struct {
	ToolCallID string `json:"toolCallId"`
	// SessionUpdate, Name, and Args are agy extensions repeating the [UpdateToolCall]
	// envelope fields inside [MethodSessionRequestPermission].
	SessionUpdate UpdateType         `json:"sessionUpdate,omitzero"`
	Name          string             `json:"name,omitzero"`
	Args          jsontext.Value     `json:"args,omitzero"`
	Status        ToolStatus         `json:"status,omitzero"`
	Title         string             `json:"title,omitzero"`
	Kind          ToolKind           `json:"kind,omitzero"`
	RawInput      jsontext.Value     `json:"rawInput,omitzero"`
	Locations     []ToolCallLocation `json:"locations,omitzero"`
	RawOutput     jsontext.Value     `json:"rawOutput,omitzero"`
	Content       []ToolCallContent  `json:"content,omitzero"`
	Meta          jsontext.Value     `json:"_meta,omitzero"`
}

// PermissionOption is a single option in a permission request.
type PermissionOption struct {
	OptionID string               `json:"optionId"`
	Kind     PermissionOptionKind `json:"kind"`
	Name     string               `json:"name"`
	Meta     jsontext.Value       `json:"_meta,omitzero"`
}

// PermissionOptionKind hints at the effect and persistence of a permission option.
type PermissionOptionKind string

// Permission option kinds.
const (
	PermissionAllowAlways  PermissionOptionKind = "allow_always"
	PermissionAllowOnce    PermissionOptionKind = "allow_once"
	PermissionRejectAlways PermissionOptionKind = "reject_always"
	PermissionRejectOnce   PermissionOptionKind = "reject_once"
)

// PermissionRequestParams holds params for [MethodSessionRequestPermission].
type PermissionRequestParams struct {
	SessionID string             `json:"sessionId"`
	ToolCall  PermissionToolCall `json:"toolCall"`
	Options   []PermissionOption `json:"options"`
	Meta      jsontext.Value     `json:"_meta,omitzero"`
}

// ---------- Response types ----------

// InitializeResult is the result of an initialize request.
type InitializeResult struct {
	ProtocolVersion   int               `json:"protocolVersion"`
	AgentCapabilities AgentCapabilities `json:"agentCapabilities,omitzero"`
	AgentInfo         AgentInfo         `json:"agentInfo,omitzero"`
	AuthMethods       []AuthMethod      `json:"authMethods,omitzero"`
	Meta              jsontext.Value    `json:"_meta,omitzero"`
}

// AuthMethod describes an agent-managed authentication choice advertised by the ACP agent.
type AuthMethod struct {
	ID          AuthMethodID   `json:"id"`
	Name        string         `json:"name"`
	Description string         `json:"description,omitzero"`
	Meta        jsontext.Value `json:"_meta,omitzero"`
}

// AgentCapabilities holds the agent's declared capabilities from the initialize response.
type AgentCapabilities struct {
	Auth                AuthCapabilities    `json:"auth,omitzero"`
	LoadSession         bool                `json:"loadSession,omitzero"`
	MCPCapabilities     MCPCapabilities     `json:"mcpCapabilities,omitzero"`
	Nes                 base.Unknown        `json:"nes,omitzero"`
	PositionEncoding    string              `json:"positionEncoding,omitzero"`
	PromptCapabilities  PromptCapabilities  `json:"promptCapabilities,omitzero"`
	Providers           base.Unknown        `json:"providers,omitzero"`
	SessionCapabilities SessionCapabilities `json:"sessionCapabilities,omitzero"`
	// LoadSessionSnake, SessionCapabilitiesSnake and MCPCapabilitiesSnake
	// repeat LoadSession, [SessionCapabilities] and [MCPCapabilities]; agy
	// sends both spellings.
	LoadSessionSnake         bool                `json:"load_session,omitzero"`
	SessionCapabilitiesSnake SessionCapabilities `json:"session_capabilities,omitzero"`
	MCPCapabilitiesSnake     MCPCapabilities     `json:"mcp_capabilities,omitzero"`
	Meta                     jsontext.Value      `json:"_meta,omitzero"`
}

// AuthCapabilities describes optional authentication lifecycle methods supported by the agent.
type AuthCapabilities struct {
	Logout MarkerCapabilities `json:"logout,omitzero"`
	Meta   jsontext.Value     `json:"_meta,omitzero"`
}

// MCPCapabilities describes the optional MCP transports supported by the agent.
type MCPCapabilities struct {
	HTTP bool           `json:"http,omitzero"`
	SSE  bool           `json:"sse,omitzero"`
	Meta jsontext.Value `json:"_meta,omitzero"`
}

// SessionCapabilities describes optional session lifecycle methods supported by the agent.
type SessionCapabilities struct {
	AdditionalDirectories MarkerCapabilities `json:"additionalDirectories,omitzero"`
	Close                 MarkerCapabilities `json:"close,omitzero"`
	Fork                  MarkerCapabilities `json:"fork,omitzero"`
	List                  MarkerCapabilities `json:"list,omitzero"`
	// Load is sent by agy 1.5.9 beside [AgentCapabilities.LoadSession].
	Load   MarkerCapabilities `json:"load,omitzero"`
	Resume MarkerCapabilities `json:"resume,omitzero"`
	Meta   jsontext.Value     `json:"_meta,omitzero"`
}

// MarkerCapabilities advertises support through an otherwise empty capability object.
type MarkerCapabilities struct {
	Meta jsontext.Value `json:"_meta,omitzero"`
}

// PromptCapabilities describes prompt content types the agent supports.
type PromptCapabilities struct {
	Audio           bool           `json:"audio,omitzero"`
	Image           bool           `json:"image,omitzero"`
	EmbeddedContext bool           `json:"embeddedContext,omitzero"`
	Meta            jsontext.Value `json:"_meta,omitzero"`
}

// AgentInfo identifies the agent in the initialize response.
type AgentInfo struct {
	Name    string         `json:"name,omitzero"`
	Title   string         `json:"title,omitzero"`
	Version string         `json:"version,omitzero"`
	Meta    jsontext.Value `json:"_meta,omitzero"`
}

// SessionNewResult is the result of a session/new request.
type SessionNewResult struct {
	SessionID     string                `json:"sessionId"`
	ConfigOptions []SessionConfigOption `json:"configOptions,omitzero"`
	Models        ModelsInfo            `json:"models,omitzero"`
	Modes         ModesInfo             `json:"modes,omitzero"`
	Meta          jsontext.Value        `json:"_meta,omitzero"`
}

// SessionInfo describes one session returned by session/list.
type SessionInfo struct {
	SessionID             string         `json:"sessionId"`
	Cwd                   string         `json:"cwd"`
	Title                 string         `json:"title,omitzero"`
	UpdatedAt             string         `json:"updatedAt,omitzero"`
	AdditionalDirectories []string       `json:"additionalDirectories,omitzero"`
	Meta                  jsontext.Value `json:"_meta,omitzero"`
}

// SessionListResult is returned by session/list.
type SessionListResult struct {
	Sessions   []SessionInfo  `json:"sessions"`
	NextCursor string         `json:"nextCursor,omitzero"`
	Meta       jsontext.Value `json:"_meta,omitzero"`
}

// SessionStateResult is the session state returned by session/load and session/resume.
type SessionStateResult struct {
	ConfigOptions []SessionConfigOption `json:"configOptions,omitzero"`
	Models        ModelsInfo            `json:"models,omitzero"`
	Modes         ModesInfo             `json:"modes,omitzero"`
	Meta          jsontext.Value        `json:"_meta,omitzero"`
}

// SessionLoadResult is returned by session/load.
type SessionLoadResult struct{ SessionStateResult }

// SessionResumeResult is returned by session/resume.
type SessionResumeResult struct {
	// SessionID echoes the resumed session; agy 1.5.9 sends it, dsh omits it.
	SessionID          string `json:"sessionId,omitzero"`
	SessionStateResult        //nolint:embeddedstructfieldcheck // Preserve the JSON field order.
}

// SessionForkResult is returned by session/fork.
type SessionForkResult struct {
	SessionID          string `json:"sessionId"`
	SessionStateResult        //nolint:embeddedstructfieldcheck // Preserve the JSON field order.
}

// EmptyResult is returned by successful ACP methods with no result fields.
type EmptyResult struct {
	Meta jsontext.Value `json:"_meta,omitzero"`
}

// WriteTextFileResult is the empty successful fs/write_text_file response shape.
type WriteTextFileResult struct {
	Meta jsontext.Value `json:"_meta,omitzero"`
}

// SessionConfigOption is a configuration control returned with an ACP session.
type SessionConfigOption struct {
	ID           ConfigOptionID       `json:"id"`
	Name         string               `json:"name"`
	Description  string               `json:"description,omitzero"`
	Category     ConfigOptionCategory `json:"category"`
	Type         ConfigOptionType     `json:"type"`
	CurrentValue jsontext.Value       `json:"currentValue"`
	Options      []ConfigOptionValue  `json:"options,omitzero"`
	Meta         jsontext.Value       `json:"_meta,omitzero"`
}

// ConfigOptionValue is a selectable value or a group of values in a
// [SessionConfigOption]. A group carries Group and a non-empty Options list.
type ConfigOptionValue struct {
	Value       string              `json:"value,omitzero"`
	Name        string              `json:"name"`
	Description string              `json:"description,omitzero"`
	Group       string              `json:"group,omitzero"`
	Options     []ConfigOptionValue `json:"options,omitzero"`
	Meta        jsontext.Value      `json:"_meta,omitzero"`
}

// SetSessionConfigOptionResult is returned by session/set_config_option.
type SetSessionConfigOptionResult struct {
	ConfigOptions []SessionConfigOption `json:"configOptions"`
	Meta          jsontext.Value        `json:"_meta,omitzero"`
}

// ModelsInfo holds the current and available models from a session response.
type ModelsInfo struct {
	CurrentModelID  string         `json:"currentModelId,omitzero"`
	AvailableModels []ModelInfo    `json:"availableModels,omitzero"`
	Meta            jsontext.Value `json:"_meta,omitzero"`
}

// ModelInfo describes a single available model.
type ModelInfo struct {
	ModelID string         `json:"modelId"`
	Name    string         `json:"name,omitzero"`
	Meta    jsontext.Value `json:"_meta,omitzero"`
}

// ModesInfo holds the current and available modes from a session response.
type ModesInfo struct {
	CurrentModeID  string         `json:"currentModeId,omitzero"`
	AvailableModes []ModeInfo     `json:"availableModes,omitzero"`
	Meta           jsontext.Value `json:"_meta,omitzero"`
}

// ModeInfo describes a single available mode.
type ModeInfo struct {
	ID          string         `json:"id"`
	Name        string         `json:"name,omitzero"`
	Description string         `json:"description,omitzero"`
	Meta        jsontext.Value `json:"_meta,omitzero"`
}

// StopReason identifies why the agent stopped processing a prompt turn.
type StopReason string

// Prompt stop reasons.
const (
	StopReasonCancelled       StopReason = "cancelled"
	StopReasonEndTurn         StopReason = "end_turn"
	StopReasonMaxTokens       StopReason = "max_tokens"
	StopReasonMaxTurnRequests StopReason = "max_turn_requests"
	StopReasonRefusal         StopReason = "refusal"
)

// PromptResult is the result of a session/prompt response.
type PromptResult struct {
	StopReason    StopReason     `json:"stopReason"`
	Usage         PromptUsage    `json:"usage,omitzero"`
	UserMessageID string         `json:"userMessageId,omitzero"`
	Meta          jsontext.Value `json:"_meta,omitzero"`
}

// PromptUsage holds the token usage from a session/prompt response.
type PromptUsage struct {
	TotalTokens       int `json:"totalTokens,omitzero"`
	InputTokens       int `json:"inputTokens,omitzero"`
	OutputTokens      int `json:"outputTokens,omitzero"`
	ThoughtTokens     int `json:"thoughtTokens,omitzero"`
	CachedReadTokens  int `json:"cachedReadTokens,omitzero"`
	CachedWriteTokens int `json:"cachedWriteTokens,omitzero"`
}

// To copies the token counts into out, leaving the other fields intact.
//
// ACP's inputTokens excludes cachedReadTokens and cachedWriteTokens. Most ACP
// servers exclude thoughtTokens from outputTokens, while agy includes
// thoughtTokens in outputTokens; totalTokens distinguishes the two.
// [genai.Usage.InputTokens] is the whole prompt and OutputTokens includes the
// reasoning tokens.
func (u *PromptUsage) To(out *genai.Usage) {
	in := u.InputTokens + u.CachedReadTokens + u.CachedWriteTokens
	outTokens := u.OutputTokens + u.ThoughtTokens
	if u.TotalTokens > 0 && u.ThoughtTokens > 0 && in+u.OutputTokens == u.TotalTokens {
		outTokens = u.OutputTokens
	}
	out.InputTokens = int64(in)
	out.InputCachedTokens = int64(u.CachedReadTokens)
	out.InputCacheWriteTokens = int64(u.CachedWriteTokens)
	out.OutputTokens = int64(outTokens)
	out.ReasoningTokens = int64(u.ThoughtTokens)
	out.TotalTokens = int64(u.TotalTokens)
}

// JSONRPCResponse is a JSON-RPC 2.0 response sent back to the agent (e.g. for
// permission requests).
type JSONRPCResponse struct {
	JSONRPC string         `json:"jsonrpc"`
	ID      jsontext.Value `json:"id"`
	Result  jsontext.Value `json:"result,omitzero"`
	Error   JSONRPCError   `json:"error,omitzero"`
}

// PermissionResponseResult is the result sent back for a permission request.
type PermissionResponseResult struct {
	Outcome PermissionOutcome `json:"outcome"`
	Meta    jsontext.Value    `json:"_meta,omitzero"`
}

// PermissionOutcomeType identifies whether a permission was selected or cancelled.
type PermissionOutcomeType string

// Permission outcome types.
const (
	PermissionOutcomeCancelled PermissionOutcomeType = "cancelled"
	PermissionOutcomeSelected  PermissionOutcomeType = "selected"
)

// PermissionOutcome reports either the selected option or cancellation.
type PermissionOutcome struct {
	Outcome  PermissionOutcomeType `json:"outcome"`
	OptionID string                `json:"optionId,omitzero"`
	Meta     jsontext.Value        `json:"_meta,omitzero"`
}

type promptContentJSON PromptContent

type imagePromptContentJSON struct {
	promptContentJSON

	Data     string `json:"data"`
	MimeType string `json:"mimeType"`
}
