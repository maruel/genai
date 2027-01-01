// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Native DeepSeek Harness ACP effort values and profile patch entries.
//
// Source: https://github.com/deepseek-ai/deepseek-harness, at the release
// pinned in the acp/dto.go header.

package dsh

import (
	"github.com/maruel/genai/acp"
	"github.com/maruel/genai/base"
)

// ConfigOptionEffort is the ACP reasoning-effort configuration option ID exposed by dsh.
const ConfigOptionEffort acp.ConfigOptionID = "reasoning_effort"

// Effort is a DeepSeek Harness reasoning-effort value serialized in the ACP
// [ConfigOptionEffort] configuration option.
//
// Availability is model-specific. The provider validates it against the effort
// values returned by the ACP session.
type Effort string

// Reasoning effort levels supported by the shipped DeepSeek models.
const (
	EffortOff  Effort = "off"
	EffortLow  Effort = "low"
	EffortHigh Effort = "high"
	EffortMax  Effort = "max"
)

// PatchID identifies an entry in a dsh Cordis profile patch list.
//
// Profiles are extensible via user-installed plugins; the constants below list
// the shipped ACP profile entries that genai and its callers target.
type PatchID string

// Known shipped ACP profile entry IDs.
const (
	PatchIDACP                     PatchID = "acp"
	PatchIDAgentDefaultModel       PatchID = "agent-default-model"
	PatchIDAgentInstructions       PatchID = "agent-instructions"
	PatchIDApproval                PatchID = "approval"
	PatchIDCompactionBasic         PatchID = "compaction-basic"
	PatchIDMCPResources            PatchID = "mcp-resources"
	PatchIDSandboxPolicy           PatchID = "sandbox-policy"
	PatchIDSessionLogDeepSeek      PatchID = "session-log-deepseek"
	PatchIDSessionPersistenceJSONL PatchID = "session-persistence-jsonl"
	PatchIDSkill                   PatchID = "skill"
	PatchIDSkillFilesystem         PatchID = "skill-filesystem"
	PatchIDSystemPrompt            PatchID = "system-prompt"
	PatchIDToolBash                PatchID = "tool-bash"
	PatchIDToolFS                  PatchID = "tool-fs"
	PatchIDToolFSSearch            PatchID = "tool-fs-search"
	PatchIDToolGoal                PatchID = "tool-goal"
	PatchIDToolJobs                PatchID = "tool-jobs"
	PatchIDToolPwsh                PatchID = "tool-pwsh"
	PatchIDToolSkill               PatchID = "tool-skill"
	PatchIDToolSubagent            PatchID = "tool-subagent"
	PatchIDToolSubagentControl     PatchID = "tool-subagent-control"
	PatchIDToolSubagentFork        PatchID = "tool-subagent-fork"
	PatchIDToolTodo                PatchID = "tool-todo"
	PatchIDToolWeb                 PatchID = "tool-web"
	PatchIDToolWorkflow            PatchID = "tool-workflow"
	PatchIDToolWorkingDirectory    PatchID = "tool-working-directory"
)

// Patch is one entry of a Cordis patch list passed with --patch. It targets
// the profile entry with the same ID.
type Patch struct {
	ID       PatchID `json:"id"`
	Disabled bool    `json:"disabled,omitzero"`
	// Config replaces the targeted entry's whole config when non-nil. Use the
	// typed struct matching ID ([ACPConfig], [AgentDefaultModelConfig],
	// [ApprovalConfig], [CompactionBasicConfig], [SandboxPolicyConfig],
	// [SessionPersistenceJSONLConfig], [SystemPromptConfig], [ToolWebConfig]).
	Config any `json:"config,omitzero"`
}

// ACPConfig is the @deepseek-ai/dsh-acp plugin config, from
// packages/acp/acp/src/index.ts. Used with [PatchIDACP].
type ACPConfig struct {
	Provider            string `json:"provider,omitzero"`
	Model               string `json:"model,omitzero"`
	SessionListPageSize int    `json:"sessionListPageSize,omitzero"`
}

// AgentDefaultModelConfig is the @deepseek-ai/dsh-agent-default-model plugin
// config, from packages/core/agent-default-model/src/index.ts. Used with
// [PatchIDAgentDefaultModel].
type AgentDefaultModelConfig struct {
	Provider        string `json:"provider"`
	Model           string `json:"model"`
	ReasoningEffort Effort `json:"reasoningEffort,omitzero"`
}

// ApprovalPolicy is the @deepseek-ai/dsh-user-approval default stance, from
// packages/interaction/user-approval/src/index.ts.
type ApprovalPolicy string

// Approval policy values.
const (
	ApprovalPolicyAsk   ApprovalPolicy = "ask"
	ApprovalPolicyNever ApprovalPolicy = "never"
)

// ApprovalConfig is the @deepseek-ai/dsh-user-approval plugin config, from
// packages/interaction/user-approval/src/index.ts. Used with [PatchIDApproval].
type ApprovalConfig struct {
	Policy ApprovalPolicy `json:"policy,omitzero"`
}

// CompactionPolicyConfig holds shared compaction thresholds and budgets, from
// packages/compaction/compaction-basic/src/types.ts.
type CompactionPolicyConfig struct {
	ThresholdRatio        float64 `json:"thresholdRatio,omitzero"`
	HeadroomTokens        *int    `json:"headroomTokens,omitzero"`
	RetainRatio           float64 `json:"retainRatio,omitzero"`
	RetainTokens          int     `json:"retainTokens,omitzero"`
	SummarizationProvider string  `json:"summarizationProvider,omitzero"`
	SummarizationModel    string  `json:"summarizationModel,omitzero"`
	MaxTokens             int     `json:"maxTokens,omitzero"`
	CompactionRetries     *int    `json:"compactionRetries,omitzero"`
	MaxOverflowRetries    *int    `json:"maxOverflowRetries,omitzero"`
}

// ModelCompactPolicyConfig overrides [CompactionBasicConfig] for one exact
// provider/model target.
type ModelCompactPolicyConfig struct {
	CompactionPolicyConfig

	Provider string `json:"provider"`
	Model    string `json:"model"`
}

// CompactionBasicConfig is the @deepseek-ai/dsh-compaction-basic plugin config,
// from packages/compaction/compaction-basic/src/types.ts. Used with
// [PatchIDCompactionBasic].
type CompactionBasicConfig struct {
	CompactionPolicyConfig

	ModelPolicies []ModelCompactPolicyConfig `json:"modelPolicies,omitzero"`
	Auto          *bool                      `json:"auto,omitzero"`
}

// SandboxMode is the file-sandbox confinement stance, from
// packages/sandbox/sandbox/src/index.ts.
type SandboxMode string

// Sandbox mode values.
const (
	SandboxModeDangerFullAccess SandboxMode = "danger-full-access"
	SandboxModeReadOnly         SandboxMode = "read-only"
	SandboxModeWorkspaceWrite   SandboxMode = "workspace-write"
)

// SandboxPolicyConfig is the @deepseek-ai/dsh-sandbox-policy plugin config,
// from packages/sandbox/sandbox-policy/src/index.ts. Used with
// [PatchIDSandboxPolicy].
type SandboxPolicyConfig struct {
	Mode                    SandboxMode `json:"mode,omitzero"`
	WorkspaceRoot           string      `json:"workspaceRoot,omitzero"`
	AdditionalWritableRoots []string    `json:"additionalWritableRoots,omitzero"`
}

// JSONLCompression selects the physical encoding of persisted JSONL sessions,
// from packages/session/session-persistence-jsonl/src/format.ts.
type JSONLCompression string

// JSONL compression values.
const (
	JSONLCompressionNone JSONLCompression = "none"
	JSONLCompressionZstd JSONLCompression = "zstd"
)

// SessionPersistenceJSONLConfig is the @deepseek-ai/dsh-session-persistence-jsonl
// plugin config, from packages/session/session-persistence-jsonl/src/index.ts.
// Used with [PatchIDSessionPersistenceJSONL].
type SessionPersistenceJSONLConfig struct {
	Root            string           `json:"root"`
	Compression     JSONLCompression `json:"compression,omitzero"`
	ListConcurrency int              `json:"listConcurrency,omitzero"`
}

// SystemPromptConfig is the @deepseek-ai/dsh-system-prompt plugin config,
// from packages/core/system-prompt/src/index.ts. Used with [PatchIDSystemPrompt].
type SystemPromptConfig struct {
	// IncludeHarnessIdentity includes the fixed harness identity before the
	// persona. dsh defaults it to true.
	IncludeHarnessIdentity bool `json:"includeHarnessIdentity"`
	// IncludeRuntimeContext includes optional runtime-context snapshots in the
	// model history. dsh defaults it to true.
	IncludeRuntimeContext bool `json:"includeRuntimeContext"`
	// PersonaPrefix is the persona template before first-party guidance. dsh
	// replaces {{name}} references and fails on unknown or malformed ones.
	PersonaPrefix string `json:"personaPrefix,omitzero"`
	// PersonaSuffix is the persona template after first-party guidance.
	PersonaSuffix string `json:"personaSuffix,omitzero"`
	// ToolOrder orders model-facing tool names, with the rest marker once.
	ToolOrder []string `json:"toolOrder,omitzero"`
}

// ToolWebConfig is the @deepseek-ai/dsh-tool-web plugin config, from
// packages/web/tool-web/src/index.ts. Used with [PatchIDToolWeb].
type ToolWebConfig struct {
	Search                *bool `json:"search,omitzero"`
	Fetch                 *bool `json:"fetch,omitzero"`
	SearchMaxResults      int   `json:"searchMaxResults,omitzero"`
	SearchMaxQueries      int   `json:"searchMaxQueries,omitzero"`
	SearchSummaryMaxChars int   `json:"searchSummaryMaxChars,omitzero"`
	FetchTimeoutMs        int   `json:"fetchTimeoutMs,omitzero"`
	SearchTimeoutMs       int   `json:"searchTimeoutMs,omitzero"`
	FetchMaxOutputChars   int   `json:"fetchMaxOutputChars,omitzero"`
}

// Tool inputs carried in ACP rawInput. dsh sends no rawOutput: a tool result
// reaches ACP only as content blocks. When the model's arguments are not
// valid JSON, rawInput is the raw argument string instead of an object.
//
// Source: https://github.com/deepseek-ai/deepseek-harness dsh-v0.2.2-rc.5
// (9c2670d3bce5275e0d1610272958121af87787bb): packages/subagent/,
// packages/fs/, packages/shell/tool-bash/, packages/skill/tool-skill/,
// packages/web/tool-web/ and packages/jobs/tool-jobs/. MCP tools pass their
// server's own arguments.

// dsh tool names, as in [acp.ToolCallUpdate.Title].
const (
	ToolBash      = "bash"
	ToolEdit      = "edit"
	ToolGlob      = "glob"
	ToolGrep      = "grep"
	ToolJobKill   = "job_kill"
	ToolJobList   = "job_list"
	ToolJobOutput = "job_output"
	ToolRead      = "read"
	ToolReadImage = "read_image"
	ToolSkill     = "skill"
	ToolSubagent  = "subagent"
	// ToolSubagentFork starts its child from the parent's completed turns.
	ToolSubagentFork = "subagent_fork"
	ToolWaitAgent    = "wait_agent"
	ToolWebFetch     = "web_fetch"
	ToolWebSearch    = "web_search"
	ToolWrite        = "write"
)

// NewToolInput returns a pointer to the zero input of the named tool, or nil
// when genai does not type it, such as an MCP server's tool.
func NewToolInput(name string) any {
	switch name {
	case ToolBash:
		return &BashToolInput{}
	case ToolEdit:
		return &EditToolInput{}
	case ToolGlob:
		return &GlobToolInput{}
	case ToolGrep:
		return &GrepToolInput{}
	case ToolJobKill:
		return &JobKillToolInput{}
	case ToolJobList:
		return &JobListToolInput{}
	case ToolJobOutput:
		return &JobOutputToolInput{}
	case ToolRead:
		return &ReadToolInput{}
	case ToolReadImage:
		return &ReadImageToolInput{}
	case ToolSkill:
		return &SkillToolInput{}
	case ToolSubagent, ToolSubagentFork:
		return &SubagentToolInput{}
	case ToolWaitAgent:
		return &WaitAgentToolInput{}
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
	FilePath string `json:"file_path"`
	// Offset is the 1-based first line.
	Offset int64 `json:"offset,omitzero"`
	Limit  int64 `json:"limit,omitzero"`
}

// BashToolInput is the bash tool input.
type BashToolInput struct {
	// Description is a 5-10 word label shown in the UI.
	Description string          `json:"description"`
	Command     string          `json:"command"`
	Timeout     base.DurationMS `json:"timeoutMs,omitzero"`
	// Workdir defaults to the session workspace; a relative path resolves
	// against it.
	Workdir string `json:"workdir,omitzero"`
	// RunInBackground is advertised only when background jobs are enabled.
	RunInBackground bool `json:"run_in_background,omitzero"`
	// SandboxPermissions and Justification are advertised only in a sandbox.
	SandboxPermissions SandboxMode `json:"sandbox_permissions,omitzero"`
	Justification      string      `json:"justification,omitzero"`
}

// EditToolInput is the edit tool input. Without ReplaceAll, OldString must
// match exactly once.
type EditToolInput struct {
	FilePath   string `json:"file_path"`
	OldString  string `json:"old_string"`
	NewString  string `json:"new_string"`
	ReplaceAll bool   `json:"replace_all,omitzero"`
	// SandboxPermissions and Justification are advertised only in a sandbox.
	SandboxPermissions SandboxMode `json:"sandbox_permissions,omitzero"`
	Justification      string      `json:"justification,omitzero"`
}

// WriteToolInput is the write tool input. It creates or fully replaces a file.
type WriteToolInput struct {
	FilePath string `json:"file_path"`
	Content  string `json:"content"`
	// SandboxPermissions and Justification are advertised only in a sandbox.
	SandboxPermissions SandboxMode `json:"sandbox_permissions,omitzero"`
	Justification      string      `json:"justification,omitzero"`
}

// ReadImageToolInput is the read_image tool input.
type ReadImageToolInput struct {
	FilePath string `json:"file_path"`
}

// GlobToolInput is the glob tool input.
type GlobToolInput struct {
	Pattern string `json:"pattern"`
	// Path defaults to the session workspace; a relative path resolves
	// against it.
	Path string `json:"path,omitzero"`
}

// GrepToolInput is the grep tool input. Pattern uses ripgrep syntax.
type GrepToolInput struct {
	Pattern string `json:"pattern"`
	// Path defaults to the session workspace; a relative path resolves
	// against it.
	Path string `json:"path,omitzero"`
	// Include is one file glob, such as "*.ts".
	Include string `json:"include,omitzero"`
}

// SkillToolInput is the skill tool input. It loads a skill's instructions.
type SkillToolInput struct {
	Name string `json:"name"`
}

// WebFetchToolInput is the web_fetch tool input.
type WebFetchToolInput struct {
	URL string `json:"url"`
}

// WebSearchToolInput is the web_search tool input. The results of all queries
// are merged.
type WebSearchToolInput struct {
	Queries []string `json:"queries"`
}

// JobOutputToolInput is the job_output tool input.
type JobOutputToolInput struct {
	JobID string `json:"job_id"`
	// Wait blocks until the job ends or Timeout expires.
	Wait    bool            `json:"wait,omitzero"`
	Timeout base.DurationMS `json:"timeout_ms,omitzero"`
}

// JobListToolInput is the job_list tool input. It has no members.
type JobListToolInput struct{}

// JobKillToolInput is the job_kill tool input.
type JobKillToolInput struct {
	JobID  string `json:"job_id"`
	Reason string `json:"reason,omitzero"`
}

// SubagentToolInput is the subagent and subagent_fork tool input. The call
// starts the child and returns its name as "started subagent <name>".
type SubagentToolInput struct {
	// Description is a 3-5 word display label.
	Description string `json:"description"`
	Prompt      string `json:"prompt"`
	// Name defaults to agent-N.
	Name string `json:"name,omitzero"`
	CWD  string `json:"cwd,omitzero"`
	// AgentPreset is advertised only when presets are configured.
	AgentPreset string `json:"agent_preset,omitzero"`
	// Provider, Model and ReasoningEffort are advertised only when model
	// selection is enabled; the shipped subagent_fork does not enable it.
	Provider        string `json:"provider,omitzero"`
	Model           string `json:"model,omitzero"`
	ReasoningEffort string `json:"reasoning_effort,omitzero"`
}

// WaitAgentToolInput is the wait_agent tool input. The call blocks until the
// caller's inbox has input, such as a child's completion notice.
type WaitAgentToolInput struct {
	// Timeout defaults to 30s and must be between 10s and 1h.
	Timeout base.DurationMS `json:"timeout_ms,omitzero"`
}
