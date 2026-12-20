// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenCode ACP session option values, tool inputs, and task-tool metadata.

package opencode

import (
	"encoding/json/jsontext"

	"github.com/maruel/genai/acp"
	"github.com/maruel/genai/base"
)

// Session configuration option IDs exposed by OpenCode.
const (
	ConfigOptionEffort acp.ConfigOptionID = "effort"
	ConfigOptionMode   acp.ConfigOptionID = "mode"
)

// Effort is an OpenCode reasoning-effort value serialized in the ACP effort
// configuration option.
//
// Availability is provider- and model-specific. The provider validates it
// against the effort values returned by the ACP session.
type Effort string

// Reasoning effort levels supported by OpenCode model variants.
const (
	EffortDefault Effort = "default"
	EffortNone    Effort = "none"
	EffortMinimal Effort = "minimal"
	EffortLow     Effort = "low"
	EffortMedium  Effort = "medium"
	EffortHigh    Effort = "high"
	EffortXHigh   Effort = "xhigh"
	EffortMax     Effort = "max"
)

// Mode is an OpenCode session-mode value serialized in the ACP mode
// configuration option.
type Mode string

// Tool payloads carried in ACP rawInput and rawOutput.
//
// Source: https://github.com/anomalyco/opencode v1.18.31
// (014614d35b397775e5d397a490fc72368c894ec2), packages/opencode/src/:
// tool/ for inputs, tool/task.ts for task metadata, tool/tool.ts for truncated
// and outputPath, session/processor.ts for interrupted, and acp/tool.ts for
// rawOutput.

// OpenCode tool names, as in [acp.ToolCallUpdate.Title] for an in-progress call.
const (
	ToolApplyPatch = "apply_patch"
	ToolBash       = "bash"
	ToolEdit       = "edit"
	// ToolExecute runs code mode's script.
	ToolExecute   = "execute"
	ToolGlob      = "glob"
	ToolGrep      = "grep"
	ToolInvalid   = "invalid"
	ToolLSP       = "lsp"
	ToolPlanExit  = "plan_exit"
	ToolQuestion  = "question"
	ToolRead      = "read"
	ToolSkill     = "skill"
	ToolTask      = "task"
	ToolTodoWrite = "todowrite"
	ToolWebFetch  = "webfetch"
	ToolWebSearch = "websearch"
	ToolWrite     = "write"
)

// NewToolInput returns a pointer to the zero input of the named tool, or nil
// when genai does not type it, such as an MCP server's tool.
func NewToolInput(name string) any {
	switch name {
	case ToolApplyPatch:
		return &ApplyPatchToolInput{}
	case ToolBash:
		return &BashToolInput{}
	case ToolEdit:
		return &EditToolInput{}
	case ToolExecute:
		return &ExecuteToolInput{}
	case ToolGlob:
		return &GlobToolInput{}
	case ToolGrep:
		return &GrepToolInput{}
	case ToolInvalid:
		return &InvalidToolInput{}
	case ToolLSP:
		return &LSPToolInput{}
	case ToolPlanExit:
		return &PlanExitToolInput{}
	case ToolQuestion:
		return &QuestionToolInput{}
	case ToolRead:
		return &ReadToolInput{}
	case ToolSkill:
		return &SkillToolInput{}
	case ToolTask:
		return &TaskToolInput{}
	case ToolTodoWrite:
		return &TodoWriteToolInput{}
	case ToolWebFetch:
		return &WebFetchToolInput{}
	case ToolWebSearch:
		return &WebSearchToolInput{}
	case ToolWrite:
		return &WriteToolInput{}
	default:
		return nil
	}
}

// ReadToolInput is the read tool input.
type ReadToolInput struct {
	FilePath string `json:"filePath"`
	// Offset is the 1-indexed first line.
	Offset int64 `json:"offset,omitzero"`
	Limit  int64 `json:"limit,omitzero"`
}

// BashToolInput is the bash tool input. OpenCode keeps this name when the
// shell is pwsh or cmd.
type BashToolInput struct {
	Command string          `json:"command"`
	Timeout base.DurationMS `json:"timeout,omitzero"`
	Workdir string          `json:"workdir,omitzero"`
	// Description labels the call. OpenCode 1.15.10 sends it; v1.18.31 no
	// longer advertises it.
	Description string `json:"description,omitzero"`
	// CWD is the resolved working directory. The ACP bridge adds it to
	// rawInput when the call has no Workdir.
	CWD string `json:"cwd,omitzero"`
}

// TaskToolInput is the task tool input, which delegates to a subagent.
type TaskToolInput struct {
	Description  string `json:"description"`
	Prompt       string `json:"prompt"`
	SubagentType string `json:"subagent_type"`
	// TaskID resumes an earlier task session.
	TaskID  string `json:"task_id,omitzero"`
	Command string `json:"command,omitzero"`
	// Background is advertised only when
	// OPENCODE_EXPERIMENTAL_BACKGROUND_SUBAGENTS is set.
	Background bool `json:"background,omitzero"`

	// Model and ReasoningEffort are not task parameters: OpenCode 1.19.6
	// ignores them and runs the subagent on the parent's model. Models send
	// them when asked to choose the subagent's model, as in "opencode/claude-sonnet-4-5"
	// and "high".
	Model           string `json:"model,omitzero"`
	ReasoningEffort string `json:"reasoning_effort,omitzero"`
}

// ApplyPatchToolInput is the apply_patch tool input.
type ApplyPatchToolInput struct {
	PatchText string `json:"patchText"`
}

// EditToolInput is the edit tool input. Without ReplaceAll, OldString must
// match exactly once.
type EditToolInput struct {
	FilePath   string `json:"filePath"`
	OldString  string `json:"oldString"`
	NewString  string `json:"newString"`
	ReplaceAll bool   `json:"replaceAll,omitzero"`
}

// WriteToolInput is the write tool input.
type WriteToolInput struct {
	Content  string `json:"content"`
	FilePath string `json:"filePath"`
}

// GlobToolInput is the glob tool input.
type GlobToolInput struct {
	Pattern string `json:"pattern"`
	// Path defaults to the session directory.
	Path string `json:"path,omitzero"`
}

// GrepToolInput is the grep tool input. Pattern is a regular expression.
type GrepToolInput struct {
	Pattern string `json:"pattern"`
	// Path defaults to the session directory.
	Path string `json:"path,omitzero"`
	// Include is a file glob, such as "*.js".
	Include string `json:"include,omitzero"`
}

// LSPOperation is an lsp tool operation.
type LSPOperation string

// LSP operations.
const (
	LSPGoToDefinition       LSPOperation = "goToDefinition"
	LSPFindReferences       LSPOperation = "findReferences"
	LSPHover                LSPOperation = "hover"
	LSPDocumentSymbol       LSPOperation = "documentSymbol"
	LSPWorkspaceSymbol      LSPOperation = "workspaceSymbol"
	LSPGoToImplementation   LSPOperation = "goToImplementation"
	LSPPrepareCallHierarchy LSPOperation = "prepareCallHierarchy"
	LSPIncomingCalls        LSPOperation = "incomingCalls"
	LSPOutgoingCalls        LSPOperation = "outgoingCalls"
)

// LSPToolInput is the lsp tool input. Line and Character are 1-based.
type LSPToolInput struct {
	Operation LSPOperation `json:"operation"`
	FilePath  string       `json:"filePath"`
	Line      int64        `json:"line"`
	Character int64        `json:"character"`
	// Query is the workspaceSymbol search.
	Query string `json:"query,omitzero"`
}

// PlanExitToolInput is the plan_exit tool input. It has no members.
type PlanExitToolInput struct{}

// QuestionToolInput is the question tool input.
type QuestionToolInput struct {
	Questions []QuestionPrompt `json:"questions"`
}

// QuestionPrompt is one question of a [QuestionToolInput].
type QuestionPrompt struct {
	Question string `json:"question"`
	// Header is a label of at most 30 characters.
	Header   string           `json:"header"`
	Options  []QuestionOption `json:"options"`
	Multiple bool             `json:"multiple,omitzero"`
}

// QuestionOption is a choice of a [QuestionPrompt].
type QuestionOption struct {
	Label       string `json:"label"`
	Description string `json:"description"`
}

// SkillToolInput is the skill tool input. It loads a skill's instructions.
type SkillToolInput struct {
	Name string `json:"name"`
}

// TodoWriteToolInput is the todowrite tool input. It replaces the todo list.
type TodoWriteToolInput struct {
	Todos []Todo `json:"todos"`
}

// Todo is a [TodoWriteToolInput] item.
type Todo struct {
	Content string `json:"content"`
	// Status is pending, in_progress, completed or cancelled.
	Status string `json:"status"`
	// Priority is high, medium or low.
	Priority string `json:"priority"`
}

// WebFetchToolInput is the webfetch tool input.
type WebFetchToolInput struct {
	URL string `json:"url"`
	// Format is text, markdown (default) or html.
	Format  string         `json:"format,omitzero"`
	Timeout base.DurationS `json:"timeout,omitzero"`
}

// WebSearchToolInput is the websearch tool input.
type WebSearchToolInput struct {
	Query      string `json:"query"`
	NumResults int64  `json:"numResults,omitzero"`
	// Livecrawl is fallback (default) or preferred.
	Livecrawl string `json:"livecrawl,omitzero"`
	// Type is auto, fast or deep.
	Type                 string `json:"type,omitzero"`
	ContextMaxCharacters int64  `json:"contextMaxCharacters,omitzero"`
}

// ExecuteToolInput is the execute tool input of code mode.
type ExecuteToolInput struct {
	Code string `json:"code"`
}

// InvalidToolInput is the input of the invalid tool, which OpenCode
// substitutes for a call it cannot dispatch.
type InvalidToolInput struct {
	Tool  string `json:"tool"`
	Error string `json:"error"`
}

// TaskToolMetadata is [ToolRawOutput.Metadata] for the task tool. A failed
// call keeps the metadata the tool published while it ran.
type TaskToolMetadata struct {
	ParentSessionID string `json:"parentSessionId"`
	// SessionID is the child session. [TaskToolInput.TaskID] resumes it.
	SessionID string `json:"sessionId"`
	// Model is the subagent's configured model, or else the model of the
	// parent's assistant message. The model variant, which selects the
	// reasoning effort, is not reported.
	Model ModelRef `json:"model"`
	// Background reports a call that runs or continues as a background job.
	Background bool `json:"background,omitzero"`
	// JobID is the background job. It equals [TaskToolMetadata.SessionID].
	JobID string `json:"jobId,omitzero"`
	// Truncated reports that OpenCode truncated [ToolRawOutput.Output];
	// [TaskToolMetadata.OutputPath] holds the full output.
	Truncated  bool   `json:"truncated,omitzero"`
	OutputPath string `json:"outputPath,omitzero"`
	// Interrupted reports a call aborted while it ran.
	Interrupted bool `json:"interrupted,omitzero"`
}

// ModelRef identifies a model of a provider.
type ModelRef struct {
	ModelID    string `json:"modelID"`
	ProviderID string `json:"providerID"`
}

// ToolRawOutput is [acp.ToolCallUpdateUpdate.RawOutput] for a completed or
// failed call. A completed call sets Output; a failed call sets Error.
type ToolRawOutput struct {
	Output string `json:"output,omitzero"`
	Error  string `json:"error,omitzero"`
	// Metadata is tool-specific.
	Metadata    jsontext.Value   `json:"metadata,omitzero"`
	Attachments []jsontext.Value `json:"attachments,omitzero"`
}
