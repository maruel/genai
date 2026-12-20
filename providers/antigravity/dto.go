// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the Antigravity CLI stream-json protocol and error diagnostics.
//
// Type and field names mirror the Go types in the agy binary, recovered from
// its runtime type descriptors with internal/extracttypes: package `steps` for
// stdout events and package `printmode` for stdin messages. The JSON tags are
// copied verbatim. These DTOs match agy 1.5.9, including the AGY_ERROR
// diagnostics emitted on stderr by printmode.
//
// Enum values are untyped strings upstream; the constants below hold the
// values observed in output.

package antigravity

import (
	"bytes"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"fmt"

	"github.com/maruel/genai"
	"github.com/maruel/genai/acp"
	"github.com/maruel/genai/base"
)

// Session configuration option IDs exposed by agy ACP.
const (
	ConfigOptionEffort acp.ConfigOptionID = "thought_level"
	ConfigOptionMode   acp.ConfigOptionID = "mode"
)

// AgentError is the structured AGY_ERROR diagnostic emitted on stderr when
// a print-mode turn fails. CodeKind distinguishes HTTP and gRPC error codes.
type AgentError struct {
	ShortError string `json:"short_error"`
	Status     string `json:"status,omitzero"`
	ErrorCode  uint32 `json:"error_code,omitzero"`
	CodeKind   string `json:"code_kind,omitzero"`
	Retryable  bool   `json:"retryable"`
	ErrorID    string `json:"error_id,omitzero"`
	Reason     string `json:"reason,omitzero"`
	// Tasks lists background tasks the failed turn left running.
	Tasks []AbandonedTask `json:"tasks,omitzero"`
}

// Error implements error.
func (e *AgentError) Error() string { return "agy error: " + e.ShortError }

// AbandonedTask is a background task still running when a turn failed.
type AbandonedTask struct {
	ID             string `json:"id,omitzero"`
	Description    string `json:"description,omitzero"`
	ElapsedSeconds int64  `json:"elapsed_seconds,omitzero"`
	LogURI         string `json:"log_uri,omitzero"`
}

// EventType is the `event` discriminator of every stream-json line, on both
// stdin and stdout.
type EventType string

// Event types.
const (
	// EventCommandResult carries the payload of a print-mode command such as `models`.
	EventCommandResult EventType = "command_result"
	// EventInit is the first stdout event of a conversation.
	EventInit EventType = "init"
	// EventResult terminates one turn.
	EventResult EventType = "result"
	// EventStepUpdate reports a trajectory step change.
	EventStepUpdate EventType = "step_update"
	// EventUser is the only accepted stdin event.
	EventUser EventType = "user"
)

// ============================================================
// Input (stdin), from package printmode.
// ============================================================

// StreamInputMessage is one user turn written to stdin.
type StreamInputMessage struct {
	Event   EventType              `json:"event"`
	Message StreamInputUserMessage `json:"message,omitzero"`
}

// StreamInputUserMessage is the message of a [StreamInputMessage].
//
// Upstream, Content is a raw JSON value: either a string or an array of
// [StreamInputContentBlock]. There is no role field.
type StreamInputUserMessage struct {
	Content []StreamInputContentBlock `json:"content,omitzero"`
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom] to accept Content as either a
// plain string or an array of [StreamInputContentBlock].
func (m *StreamInputUserMessage) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	var raw rawStreamInputUserMessage
	if err := json.UnmarshalDecode(dec, &raw); err != nil {
		return err
	}
	if len(raw.Content) == 0 || bytes.Equal(raw.Content, []byte("null")) {
		m.Content = nil
		return nil
	}
	if raw.Content[0] == '"' {
		var s string
		if err := json.Unmarshal(raw.Content, &s); err != nil {
			return err
		}
		m.Content = []StreamInputContentBlock{{Type: "text", Text: s}}
		return nil
	}
	return json.Unmarshal(raw.Content, &m.Content)
}

type rawStreamInputUserMessage struct {
	Content jsontext.Value `json:"content"`
}

// StreamInputContentBlock is one content block. agy 1.5.9 rejects any type
// other than "text".
type StreamInputContentBlock struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

// ============================================================
// Output (stdout), from package steps.
// ============================================================

// StreamEvent is the envelope of every stdout line. Event selects the
// populated payload.
type StreamEvent struct {
	Event          EventType         `json:"event"`
	ConversationID string            `json:"conversation_id,omitzero"`
	Init           InitPayload       `json:"init,omitzero"`
	StepUpdate     StepUpdatePayload `json:"step_update,omitzero"`
	Result         JSONOutput        `json:"result,omitzero"`
	Command        JSONCommand       `json:"command,omitzero"`
}

// InitPayload describes the session configuration.
type InitPayload struct {
	Model            string            `json:"model,omitzero"`
	Cwd              string            `json:"cwd,omitzero"`
	Agent            string            `json:"agent,omitzero"`
	Tools            []string          `json:"tools,omitzero"`
	PermissionMode   string            `json:"permission_mode,omitzero"`
	JSONSchema       jsontext.Value    `json:"json_schema,omitzero"`
	ExpandedCommands []ExpandedCommand `json:"expanded_commands,omitzero"`
}

// ExpandedCommand is a slash command expanded into the prompt.
type ExpandedCommand struct {
	Name string `json:"name"`
	Type string `json:"type"`
}

// StepState is the lifecycle state of a step.
//
// It projects localharness StepUpdate.State without its "STATE_" prefix. The
// proto also declares STATE_WAITING_FOR_USER; agy 1.5.9 has not been observed
// emitting it.
type StepState string

// Step states observed in agy 1.5.9. [StepDone] and [StepError] are terminal: a
// failed tool step goes from [StepActive] to [StepError], with [ToolInfo.Error] set,
// and is never followed by [StepDone].
const (
	StepActive StepState = "ACTIVE"
	StepDone   StepState = "DONE"
	StepError  StepState = "ERROR"
)

// StepType is the step discriminator.
//
// localharness StepUpdate holds one field per action (view_file, run_command,
// finish, error, ...); agy collapses tool actions into [StepTool] with ToolName.
type StepType string

// Step types observed in agy 1.5.9. [StepErrorMessage] precedes a failed
// result and carries no payload.
const (
	StepAgentResponse StepType = "agent_response"
	StepErrorMessage  StepType = "error_message"
	StepFinish        StepType = "finish"
	StepSystemMessage StepType = "system_message"
	StepTool          StepType = "tool"
	StepUserInput     StepType = "user_input"
)

// StepUpdatePayload reports progress on one trajectory step.
//
// An agent_response step emits incremental TextDelta values while ACTIVE.
// Usage is set once, on the DONE update of a model call. agy drops the
// localharness thinking and thinking_delta fields, so thinking text is not
// available; only [JSONUsage.ThinkingTokens] reports it.
type StepUpdatePayload struct {
	ConversationID  string       `json:"conversation_id"`
	StepIndex       int64        `json:"step_index"`
	State           StepState    `json:"state"`
	StepType        StepType     `json:"step_type,omitzero"`
	ToolName        string       `json:"tool_name,omitzero"`
	TextDelta       string       `json:"text_delta,omitzero"`
	DurationSeconds float64      `json:"duration_seconds,omitzero"`
	Usage           JSONUsage    `json:"usage,omitzero"`
	ToolInfo        ToolInfo     `json:"tool_info,omitzero"`
	SubagentInfo    SubagentInfo `json:"subagent_info,omitzero"`
}

// ToolInfo describes a tool call.
type ToolInfo struct {
	Name       string         `json:"name,omitzero"`
	Parameters jsontext.Value `json:"parameters,omitzero"`
	Output     string         `json:"output,omitzero"`
	Error      ToolError      `json:"error,omitzero"`
}

// ToolError is a failed tool call.
type ToolError struct {
	Type    string `json:"type"`
	Message string `json:"message"`
}

// SubagentInfo lists the subagents a step delegated to.
type SubagentInfo struct {
	Subagents []SubagentSpecInfo `json:"subagents"`
}

// SubagentSpecInfo identifies a delegated subagent conversation.
type SubagentSpecInfo struct {
	TypeName       string   `json:"type_name,omitzero"`
	Role           string   `json:"role,omitzero"`
	InitialPrompt  string   `json:"initial_prompt,omitzero"`
	ConversationID string   `json:"conversation_id,omitzero"`
	LogURI         string   `json:"log_uri,omitzero"`
	WorkspaceURIs  []string `json:"workspace_uris,omitzero"`
}

// JSONUsage is the token accounting of a model call or a whole conversation.
//
// It projects localharness UsageMetadata: ThinkingTokens is
// thoughts_token_count and CacheReadTokens is cached_content_token_count.
// OutputTokens includes ThinkingTokens.
type JSONUsage struct {
	InputTokens     int64 `json:"input_tokens"`
	OutputTokens    int64 `json:"output_tokens"`
	ThinkingTokens  int64 `json:"thinking_tokens"`
	CacheReadTokens int64 `json:"cache_read_tokens"`
	TotalTokens     int64 `json:"total_tokens"`
}

// To copies the token counts into out, leaving the other fields intact.
//
// input_tokens and total_tokens exclude cache_read_tokens: recordings show
// cache reads above input_tokens and total_tokens = input + output.
// [genai.Usage.InputTokens] is the whole prompt.
func (u *JSONUsage) To(out *genai.Usage) {
	out.InputTokens = u.InputTokens + u.CacheReadTokens
	out.InputCachedTokens = u.CacheReadTokens
	out.ReasoningTokens = u.ThinkingTokens
	out.OutputTokens = u.OutputTokens
	out.TotalTokens = u.TotalTokens + u.CacheReadTokens
}

// Add accumulates u2 into u.
func (u *JSONUsage) Add(u2 *JSONUsage) {
	u.InputTokens += u2.InputTokens
	u.OutputTokens += u2.OutputTokens
	u.ThinkingTokens += u2.ThinkingTokens
	u.CacheReadTokens += u2.CacheReadTokens
	u.TotalTokens += u2.TotalTokens
}

// ResultStatus is the outcome of a turn.
//
// localharness TrajectoryStateUpdate.StopReason lists the limits that stop a
// trajectory (model calls, tool calls, tokens, quota); how agy reports them in
// a result is unknown.
type ResultStatus string

// Result statuses observed in agy 1.5.9.
const (
	StatusError   ResultStatus = "ERROR"
	StatusSuccess ResultStatus = "SUCCESS"
)

// JSONOutput is the result of one turn or command.
//
// Usage, NumTurns, and DurationSeconds are cumulative over the whole
// conversation, including turns from earlier processes that resumed it.
type JSONOutput struct {
	ConversationID   string             `json:"conversation_id"`
	Status           ResultStatus       `json:"status"`
	Response         string             `json:"response"`
	Error            string             `json:"error,omitzero"`
	DurationSeconds  float64            `json:"duration_seconds"`
	NumTurns         int64              `json:"num_turns"`
	StructuredOutput jsontext.Value     `json:"structured_output,omitzero"`
	JSONSchema       jsontext.Value     `json:"json_schema,omitzero"`
	Usage            JSONUsage          `json:"usage"`
	Command          JSONCommand        `json:"command,omitzero"`
	DeniedActions    []JSONDeniedAction `json:"denied_actions,omitzero"`
	// FinishedReason says why a turn ended early; it is omitted when the turn
	// finished normally.
	FinishedReason FinishedReason `json:"finished_reason,omitzero"`
}

// AsError returns the turn failure, if any.
func (r *JSONOutput) AsError() error {
	switch r.Status {
	case StatusSuccess:
		return nil
	case StatusError:
		return fmt.Errorf("agy error: %s", r.Error)
	default:
		return fmt.Errorf("agy returned status %q: %s", r.Status, r.Error)
	}
}

// FinishedReason is why a turn ended early, as listed in `agy changelog`.
type FinishedReason string

// Finished reasons.
const (
	// FinishedError is any failure other than a timeout or interruption.
	FinishedError FinishedReason = "error"
	// FinishedInterrupted is a canceled run, such as Ctrl+C.
	FinishedInterrupted FinishedReason = "interrupted"
	// FinishedPrintTimeout means --print-timeout expired; the response is partial.
	FinishedPrintTimeout FinishedReason = "print_timeout"
)

// JSONDeniedAction is a tool action that print mode denied.
type JSONDeniedAction struct {
	Action  string `json:"action,omitzero"`
	Display string `json:"display_name"`
}

// JSONCommand is the payload of a print-mode command. Data depends on Name.
type JSONCommand struct {
	Name string         `json:"name"`
	Data jsontext.Value `json:"data,omitzero"`
}

// UsageData is the [JSONCommand.Data] of the `usage` command (upstream printmode.quotaJSON).
// Quota pools share weekly and five-hour limits across their member models.
type UsageData struct {
	Description string       `json:"description,omitzero"`
	Groups      []UsageGroup `json:"groups"`
}

// UsageGroup is a pool of models that share quota buckets.
type UsageGroup struct {
	Name        string        `json:"name"`
	Description string        `json:"description,omitzero"`
	Buckets     []UsageBucket `json:"buckets"`
}

// UsageBucket is a subscription quota window, not token accounting.
type UsageBucket struct {
	ID                string   `json:"id,omitzero"`
	Name              string   `json:"name"`
	Description       string   `json:"description,omitzero"`
	Window            string   `json:"window,omitzero"`
	Disabled          bool     `json:"disabled,omitzero"`
	RemainingFraction *float64 `json:"remaining_fraction,omitzero"`
	RemainingAmount   *int64   `json:"remaining_amount,omitzero"`
	ResetTime         string   `json:"reset_time,omitzero"`
}

// ModelsData is the [JSONCommand.Data] of the `models` command.
type ModelsData struct {
	Models []Model `json:"models"`
}

// Model is one model listed by `agy models` (upstream entrypoints.modelJSON).
//
// The ID encodes the reasoning effort, e.g. "gemini-3.8-flash-low".
type Model struct {
	ID    string `json:"id"`
	Label string `json:"label,omitzero"`
}

// GetID implements [genai.Model].
func (m *Model) GetID() string { return m.ID }

// String implements [genai.Model].
func (m *Model) String() string { return m.Label }

// Context implements [genai.Model]. agy does not report the context window.
func (m *Model) Context() int64 { return 0 }

// Effort is a reasoning effort level, as accepted by `agy --effort`.
type Effort string

// Effort levels.
const (
	EffortLow    Effort = "low"
	EffortMedium Effort = "medium"
	EffortHigh   Effort = "high"
	EffortXHigh  Effort = "xhigh"
	EffortMax    Effort = "max"
)

// ============================================================
// Tool payloads carried in ACP rawInput and rawOutput.
// ============================================================
//
// Argument names mirror the agy 1.5.30 tool argument structs in package tools,
// recovered with internal/extracttypes. Most fields have no JSON tag and keep
// their PascalCase Go name. agy adds ToolSummary to the calls of its own
// tools; recorded search_web and call_mcp_tool calls carry none. Which struct
// serves which tool is inferred from names and fields; recorded calls from agy
// 1.5.9 and 1.5.14 confirm the keys. The search_web and call_mcp_tool structs
// are anonymous; their definitions appear in the binary's generic
// instantiation names (utils.ToJsonSchemaString[go.shape.struct {...}]).

// agy tool names, as in [acp.ToolCallUpdateUpdate.Name].
const (
	ToolCallMCPTool     = "call_mcp_tool"
	ToolEditFile        = "edit_file"
	ToolInvokeSubagent  = "invoke_subagent"
	ToolListResources   = "list_resources"
	ToolManageSubagents = "manage_subagents"
	ToolManageTask      = "manage_task"
	ToolReadFile        = "read_file"
	ToolRunCommand      = "run_command"
	ToolSearchWeb       = "search_web"
	ToolSendMessage     = "send_message"
	ToolUpdateSteps     = "update_steps"
	ToolWriteFile       = "write_file"
)

// NewToolInput returns a pointer to the zero input of the named tool, or nil
// when genai does not type it, such as an MCP server's tool.
func NewToolInput(name string) any {
	switch name {
	case ToolCallMCPTool:
		return &CallMCPToolInput{}
	case ToolEditFile:
		return &EditFileInput{}
	case ToolInvokeSubagent:
		return &InvokeSubagentInput{}
	case ToolListResources:
		return &ListResourcesInput{}
	case ToolManageSubagents:
		return &ManageSubagentsInput{}
	case ToolManageTask:
		return &ManageTaskInput{}
	case ToolReadFile:
		return &ReadFileInput{}
	case ToolRunCommand:
		return &RunCommandInput{}
	case ToolSearchWeb:
		return &SearchWebInput{}
	case ToolSendMessage:
		return &SendMessageInput{}
	case ToolUpdateSteps:
		return &UpdateStepsInput{}
	case ToolWriteFile:
		return &WriteFileInput{}
	default:
		return nil
	}
}

// RunCommandInput is the run_command input. A command still running after
// WaitMsBeforeAsync continues in the background.
type RunCommandInput struct {
	CommandLine       string          `json:"CommandLine"`
	WaitMsBeforeAsync base.DurationMS `json:"WaitMsBeforeAsync,omitzero"`
	// IsDaemon marks a command that is not expected to end.
	IsDaemon bool `json:"IsDaemon,omitzero"`
	// BypassSandbox is advertised only when sandboxing is enabled.
	BypassSandbox bool `json:"BypassSandbox,omitzero"`
	// NotificationTimeout bounds the wait for a background command's end
	// notice. agy sets it; the model does not.
	NotificationTimeout base.DurationS `json:"NotificationTimeoutSeconds,omitzero"`
	ToolSummary         string         `json:"toolSummary,omitzero"`
}

// CallMCPToolInput is the call_mcp_tool input.
type CallMCPToolInput struct {
	ServerName string `json:"ServerName"`
	ToolName   string `json:"ToolName"`
	// Arguments is the MCP tool's own input.
	Arguments jsontext.Value `json:"Arguments"`
}

// SearchWebInput is the search_web input.
type SearchWebInput struct {
	Query string `json:"query"`
	// Domain is a domain the search should prioritize.
	Domain string `json:"domain,omitzero"`
}

// ReadFileInput is the read_file input.
type ReadFileInput struct {
	// Path is absolute.
	Path string `json:"Path"`
	// StartLine and EndLine are 1-based and inclusive.
	StartLine *int64 `json:"StartLine,omitzero"`
	EndLine   *int64 `json:"EndLine,omitzero"`
	// ByteOffset continues a read that the per-read limit truncated.
	ByteOffset *int64 `json:"ByteOffset,omitzero"`
	// The options apply to the matching media file when agy reads multimodal
	// files.
	DocumentOptions    *DocumentOptions    `json:"DocumentOptions,omitzero"`
	SpreadsheetOptions *SpreadsheetOptions `json:"SpreadsheetOptions,omitzero"`
	VideoOptions       *VideoOptions       `json:"VideoOptions,omitzero"`
	AudioOptions       *AudioOptions       `json:"AudioOptions,omitzero"`
	ImageOptions       *ImageOptions       `json:"ImageOptions,omitzero"`
	ToolSummary        string              `json:"toolSummary,omitzero"`
}

// DocumentOptions selects the pages of a page-based document read. Pages are
// 1-based and inclusive.
type DocumentOptions struct {
	StartPage       *int32 `json:"StartPage,omitzero"`
	EndPage         *int32 `json:"EndPage,omitzero"`
	MediaResolution string `json:"MediaResolution,omitzero"`
	// ContentLayers defaults to page_image.
	ContentLayers []string `json:"ContentLayers,omitzero"`
}

// SpreadsheetOptions selects the cells of a spreadsheet read.
type SpreadsheetOptions struct {
	// SheetIndex is 1-based in workbook order.
	SheetIndex *int32 `json:"SheetIndex,omitzero"`
	// VisibleCells is an A1 range, such as "A1:D10".
	VisibleCells    string `json:"VisibleCells,omitzero"`
	MediaResolution string `json:"MediaResolution,omitzero"`
	// ContentLayers defaults to data.
	ContentLayers []string `json:"ContentLayers,omitzero"`
}

// VideoOptions selects the span of a video read.
type VideoOptions struct {
	StartTime       *base.DurationMS `json:"StartTime,omitzero"`
	EndTime         *base.DurationMS `json:"EndTime,omitzero"`
	FPS             *float64         `json:"FPS,omitzero"`
	MediaResolution string           `json:"MediaResolution,omitzero"`
	// ContentLayers defaults to frames and audio.
	ContentLayers []string `json:"ContentLayers,omitzero"`
}

// AudioOptions selects the span of an audio read.
type AudioOptions struct {
	StartTime *base.DurationMS `json:"StartTime,omitzero"`
	EndTime   *base.DurationMS `json:"EndTime,omitzero"`
}

// ImageOptions sets the resolution of an image read.
type ImageOptions struct {
	MediaResolution string `json:"MediaResolution,omitzero"`
}

// WriteFileInput is the write_file input. Overwrite and Append are exclusive.
type WriteFileInput struct {
	Path             string            `json:"Path"`
	Content          string            `json:"Content"`
	Overwrite        bool              `json:"Overwrite,omitzero"`
	Append           bool              `json:"Append,omitzero"`
	ArtifactMetadata *ArtifactMetadata `json:"ArtifactMetadata,omitzero"`
	ToolSummary      string            `json:"toolSummary,omitzero"`
}

// ArtifactMetadata describes a file in agy's artifact directory, such as a
// plan.
type ArtifactMetadata struct {
	Summary    string `json:"Summary"`
	UserFacing bool   `json:"UserFacing"`
	// RequestFeedback offers the user a Proceed button for an executable
	// artifact.
	RequestFeedback bool `json:"RequestFeedback"`
}

// SendMessageInput is the send_message input.
type SendMessageInput struct {
	// Recipient is a conversation ID, or @children in multi-agent mode.
	Recipient   string `json:"Recipient"`
	Message     string `json:"Message"`
	ToolSummary string `json:"toolSummary,omitzero"`
}

// InvokeSubagentInput is the invoke_subagent input. The call completes once
// agy spawned the asynchronous child.
type InvokeSubagentInput struct {
	TypeName string `json:"TypeName"`
	// Role is a 2-5 word job title.
	Role   string `json:"Role"`
	Prompt string `json:"Prompt"`
	// Workspace is inherit (default), branch or share.
	Workspace string `json:"Workspace,omitzero"`
	// Model is "inherit" or a model display name from the session/new
	// availableModels, such as "Gemini Carbon (High)", which agy 1.6.1 let the
	// model choose. Fork, Count and WorkspaceURI are hidden from the tool
	// schema; agy sets them.
	Model        string `json:"Model,omitzero"`
	Fork         bool   `json:"Fork,omitzero"`
	Count        int64  `json:"Count,omitzero"`
	WorkspaceURI string `json:"WorkspaceUri,omitzero"`
	ToolSummary  string `json:"toolSummary,omitzero"`
}

// EditFileInput is the edit_file input. It sets either Target and
// Replacement, or Edits.
type EditFileInput struct {
	Path          string     `json:"Path"`
	Target        string     `json:"Target,omitzero"`
	Replacement   *string    `json:"Replacement,omitzero"`
	AllowMultiple bool       `json:"AllowMultiple,omitzero"`
	Edits         []FileEdit `json:"Edits,omitzero"`
	// ArtifactMetadata is set when the edit changes an artifact file.
	ArtifactMetadata *ArtifactMetadata `json:"ArtifactMetadata,omitzero"`
	ToolSummary      string            `json:"toolSummary,omitzero"`
}

// FileEdit is one replacement in [EditFileInput.Edits]. agy applies the edits in
// order, and applies none if one fails.
type FileEdit struct {
	Target        string `json:"Target"`
	Replacement   string `json:"Replacement"`
	AllowMultiple bool   `json:"AllowMultiple,omitzero"`
}

// ManageSubagentsInput is the manage_subagents input.
type ManageSubagentsInput struct {
	// Action is list, kill, kill_all or list_peers.
	Action string `json:"Action"`
	// ConversationIDs is required for kill.
	ConversationIDs []string `json:"ConversationIds,omitzero"`
	ToolSummary     string   `json:"toolSummary,omitzero"`
}

// ManageTaskInput is the manage_task input.
type ManageTaskInput struct {
	// Action is list, kill, status or send_input.
	Action string `json:"Action"`
	// TaskID is required unless Action is list.
	TaskID string `json:"TaskId,omitzero"`
	// Input is required for send_input.
	Input       string `json:"Input,omitzero"`
	ToolSummary string `json:"toolSummary,omitzero"`
}

// ListResourcesInput is the list_resources input.
type ListResourcesInput struct {
	ServerName  string `json:"ServerName"`
	ToolSummary string `json:"toolSummary,omitzero"`
}

// UpdateStepsInput is the update_steps input. It replaces the whole plan.
type UpdateStepsInput struct {
	Steps       []PlanStep `json:"steps"`
	ToolSummary string     `json:"toolSummary,omitzero"`
}

// PlanStep is one plan item in [UpdateStepsInput].
type PlanStep struct {
	Title  string         `json:"title"`
	Status PlanStepStatus `json:"status"`
}

// PlanStepStatus is the state of a [PlanStep].
type PlanStepStatus string

// [PlanStepStatus] values.
const (
	PlanStepDone       PlanStepStatus = "done"
	PlanStepFailed     PlanStepStatus = "failed"
	PlanStepInProgress PlanStepStatus = "in_progress"
	PlanStepPending    PlanStepStatus = "pending"
	PlanStepSkipped    PlanStepStatus = "skipped"
)

// ToolRawOutput is [acp.ToolCallUpdateUpdate.RawOutput] for a completed call.
// agy sends no rawOutput for a failed call or for invoke_subagent.
type ToolRawOutput struct {
	Output string `json:"output"`
	// ExitCode is set for run_command.
	ExitCode *int64 `json:"exit_code,omitzero"`
}
