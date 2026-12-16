// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenCode ACP session option values.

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
// (014614d35b397775e5d397a490fc72368c894ec2): packages/opencode/src/tool/ for
// inputs, packages/opencode/src/acp/tool.ts for rawOutput.

// OpenCode tool names, as in [acp.ToolCallUpdate.Title] for an in-progress call.
const (
	ToolBash = "bash"
	ToolRead = "read"
	ToolTask = "task"
)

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
