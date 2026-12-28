// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the Claude Code NDJSON streaming protocol.

package claudecode

import (
	"bytes"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"slices"
	"strings"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/providers/anthropic"
)

// ============================================================================
// Input types (sent TO the agent via stdin)
// ============================================================================
//
// Claude Code accepts five NDJSON message types on stdin when running with
// --input-format stream-json. The StdinMessage union covers all of them.
// See controlSchemas.ts StdinMessageSchema in the Claude Code source.

// InputType is the top-level "type" discriminator for Claude Code stdin NDJSON.
type InputType string

const (
	// InputUser sends a user turn.
	InputUser InputType = "user"
	// InputControlRequest sends a control request to Claude Code.
	InputControlRequest InputType = "control_request"
	// InputControlResponse responds to a control request from Claude Code.
	InputControlResponse InputType = "control_response"
	// InputKeepAlive is a heartbeat.
	InputKeepAlive InputType = "keep_alive"
	// InputUpdateEnvVars pushes env vars at runtime.
	InputUpdateEnvVars InputType = "update_environment_variables"
)

// NewInputMsg returns a pointer to a new zero DTO for the stdin record type t,
// or nil when this package does not type t.
func NewInputMsg(t InputType) any {
	switch t {
	case InputUser:
		return &InputUserMsg{}
	case InputControlRequest:
		return &InputControlRequestMsg{}
	case InputControlResponse:
		return &InputControlResponseMsg{}
	case InputKeepAlive:
		return &InputKeepAliveMsg{}
	case InputUpdateEnvVars:
		return &InputUpdateEnvVarsMsg{}
	default:
		return nil
	}
}

// ---------- user message ----------

// InputUserMsg sends a user turn to Claude Code (type:"user").
type InputUserMsg struct {
	Type            InputType        `json:"type"` // [InputUser]
	Message         InputUserContent `json:"message"`
	UUID            string           `json:"uuid,omitempty"`
	SessionID       string           `json:"session_id,omitempty"`
	ParentToolUseID string           `json:"parent_tool_use_id,omitempty"`
	IsSynthetic     bool             `json:"isSynthetic,omitzero"`
	ToolUseResult   jsontext.Value   `json:"tool_use_result,omitzero"`
	Priority        string           `json:"priority,omitempty"` // "now", "next", "later"
	Timestamp       string           `json:"timestamp,omitempty"`
	Origin          MessageOrigin    `json:"origin,omitzero"`
	ShouldQuery     *bool            `json:"shouldQuery,omitzero"`
	// ClientComposed sends text without file-mention or slash-command expansion.
	ClientComposed bool                 `json:"client_composed,omitzero"`
	PastedContent  []UserMessageContent `json:"pasted_content,omitempty"`
	InlinePastes   []string             `json:"inline_pastes,omitempty"`
}

// Role is the role of a message body.
type Role string

// Role values.
const (
	RoleAssistant Role = "assistant"
	RoleUser      Role = "user"
)

// InputUserContent is the message body within an [InputUserMsg].
type InputUserContent struct {
	Role    Role                `json:"role"` // [RoleUser]
	Content []InputContentBlock `json:"content"`
}

// InputContentBlock is a single block in the content array sent to Claude Code.
type InputContentBlock struct {
	Type   string           `json:"type"`
	Source anthropic.Source `json:"source,omitzero"`
	Text   string           `json:"text,omitempty"`
}

// ---------- control request ----------

// InputControlRequestMsg sends a control request to Claude Code (type:"control_request").
// The Request field is a JSON object whose "subtype" discriminator determines
// its schema. Use one of the ControlReq* structs below as the Request value.
type InputControlRequestMsg struct {
	Type      InputType      `json:"type"` // [InputControlRequest]
	RequestID string         `json:"request_id"`
	Request   jsontext.Value `json:"request"`
}

// ControlSubtype is the "subtype" discriminator for control requests.
type ControlSubtype string

// [ControlSubtype] values for control request subtypes.
const (
	ControlInitialize          ControlSubtype = "initialize"
	ControlInterrupt           ControlSubtype = "interrupt"
	ControlCanUseTool          ControlSubtype = "can_use_tool"
	ControlSetPermissionMode   ControlSubtype = "set_permission_mode"
	ControlSetModel            ControlSubtype = "set_model"
	ControlSetMaxThinking      ControlSubtype = "set_max_thinking_tokens"
	ControlMcpStatus           ControlSubtype = "mcp_status"
	ControlGetContextUsage     ControlSubtype = "get_context_usage"
	ControlGetSessionCost      ControlSubtype = "get_session_cost"
	ControlListModels          ControlSubtype = "list_models"
	ControlGetUsage            ControlSubtype = "get_usage"
	ControlGetTaskOutput       ControlSubtype = "get_task_output"
	ControlGetBinaryVersion    ControlSubtype = "get_binary_version"
	ControlMcpCall             ControlSubtype = "mcp_call"
	ControlFileSuggestions     ControlSubtype = "file_suggestions"
	ControlHookCallback        ControlSubtype = "hook_callback"
	ControlMcpMessage          ControlSubtype = "mcp_message"
	ControlRewindFiles         ControlSubtype = "rewind_files"
	ControlCancelAsyncMessage  ControlSubtype = "cancel_async_message"
	ControlSeedReadState       ControlSubtype = "seed_read_state"
	ControlMcpSetServers       ControlSubtype = "mcp_set_servers"
	ControlReloadPlugins       ControlSubtype = "reload_plugins"
	ControlReloadSkills        ControlSubtype = "reload_skills"
	ControlReloadOutputStyles  ControlSubtype = "reload_output_styles"
	ControlMcpReconnect        ControlSubtype = "mcp_reconnect"
	ControlMcpReadResource     ControlSubtype = "mcp_read_resource"
	ControlMcpToggle           ControlSubtype = "mcp_toggle"
	ControlStopTask            ControlSubtype = "stop_task"
	ControlBackgroundTasks     ControlSubtype = "background_tasks"
	ControlApplyFlagSettings   ControlSubtype = "apply_flag_settings"
	ControlGetSettings         ControlSubtype = "get_settings"
	ControlGetHooksListing     ControlSubtype = "get_hooks_listing"
	ControlUpdateSettings      ControlSubtype = "update_settings"
	ControlElicitation         ControlSubtype = "elicitation"
	ControlRequestUserDialog   ControlSubtype = "request_user_dialog"
	ControlReadFile            ControlSubtype = "read_file"
	ControlRegisterRepoRoot    ControlSubtype = "register_repo_root"
	ControlRenameSession       ControlSubtype = "rename_session"
	ControlSetColor            ControlSubtype = "set_color"
	ControlListPermissionRules ControlSubtype = "list_permission_rules"
	ControlSetHasSubscribers   ControlSubtype = "set_has_subscribers"
)

// ControlReqInitialize initializes the SDK session.
type ControlReqInitialize struct {
	Subtype                     ControlSubtype                  `json:"subtype"` // [ControlInitialize]
	Hooks                       HooksConfig                     `json:"hooks,omitempty"`
	SDKMcpServers               []string                        `json:"sdkMcpServers,omitempty"`
	SDKMcpServerConfigs         map[string]SDKMCPServerConfig   `json:"sdkMcpServerConfigs,omitempty"`
	SDKMcpServerManifests       map[string]SDKMCPServerManifest `json:"sdkMcpServerManifests,omitempty"`
	SDKMcpServerManifestsOrigin string                          `json:"sdkMcpServerManifestsOrigin,omitempty"`
	JSONSchema                  JSONSchema                      `json:"jsonSchema,omitempty"`
	SystemPrompt                []string                        `json:"systemPrompt,omitempty"`
	AppendSystemPrompt          string                          `json:"appendSystemPrompt,omitempty"`
	Agents                      map[string]AgentDefinition      `json:"agents,omitempty"`
	PromptSuggestions           bool                            `json:"promptSuggestions,omitzero"`
	AgentProgressSummaries      bool                            `json:"agentProgressSummaries,omitzero"`
	SystemPromptSnapshot        bool                            `json:"systemPromptSnapshot,omitzero"`
	PlanModeInstructions        string                          `json:"planModeInstructions,omitempty"`
	ToolAliases                 map[string]string               `json:"toolAliases,omitempty"`
	ExcludeDynamicSections      bool                            `json:"excludeDynamicSections,omitzero"`
	Title                       string                          `json:"title,omitempty"`
	Skills                      []string                        `json:"skills,omitempty"`
	ForwardSubagentText         bool                            `json:"forwardSubagentText,omitzero"`
	SupportedDialogKinds        []string                        `json:"supportedDialogKinds,omitempty"`
	PerTaskStopAffordance       bool                            `json:"perTaskStopAffordance,omitzero"`
	Plugins                     []PluginConfig                  `json:"plugins,omitempty"`
	// AskWhenAutoModeCannotCheck sends calls that auto mode's safety check
	// cannot judge to can_use_tool instead of refusing them.
	AskWhenAutoModeCannotCheck bool `json:"askWhenAutoModeCannotCheck,omitzero"`
	// MCPServers adds MCP servers by name.
	MCPServers map[string]MCPServerConfig `json:"mcpServers,omitempty"`
	// Settings holds flag settings, as in --settings.
	Settings map[string]jsontext.Value `json:"settings,omitempty"`
}

// SDKMCPServerConfig configures an in-process SDK MCP server named in
// [ControlReqInitialize.SDKMcpServers].
type SDKMCPServerConfig struct {
	Timeout base.DurationMS `json:"timeout,omitzero"`
	Tools   []MCPToolPolicy `json:"tools,omitempty"`
}

// SDKMCPServerManifest holds an SDK MCP server's MCP handshake results, so
// Claude Code can list its tools without a round trip.
type SDKMCPServerManifest struct {
	// InitializeResult is the MCP initialize result.
	InitializeResult jsontext.Value `json:"initializeResult"`
	// ToolsListResult is the MCP tools/list result.
	ToolsListResult jsontext.Value `json:"toolsListResult,omitzero"`
}

// MCPServerType selects the transport of an [MCPServerConfig].
type MCPServerType string

// [MCPServerType] values.
const (
	MCPServerClaudeAIProxy MCPServerType = "claudeai-proxy"
	MCPServerHTTP          MCPServerType = "http"
	MCPServerSDK           MCPServerType = "sdk"
	MCPServerSSE           MCPServerType = "sse"
	// MCPServerStdio is also the transport when Type is empty.
	MCPServerStdio MCPServerType = "stdio"
)

// MCPServerConfig configures one MCP server. Type selects the fields that
// apply: Command, Args and Env for stdio; URL and Headers for sse and http;
// URL and ID for claudeai-proxy; Name for sdk.
type MCPServerConfig struct {
	Type    MCPServerType     `json:"type,omitempty"`
	Command string            `json:"command,omitempty"`
	Args    []string          `json:"args,omitempty"`
	Env     map[string]string `json:"env,omitempty"`
	URL     string            `json:"url,omitempty"`
	Headers map[string]string `json:"headers,omitempty"`
	ID      string            `json:"id,omitempty"`
	Name    string            `json:"name,omitempty"`
	Tools   []MCPToolPolicy   `json:"tools,omitempty"`
	// Timeout is the tool-call timeout. Values below 1s are ignored.
	Timeout base.DurationMS `json:"timeout,omitzero"`
	// AlwaysLoad keeps the server's tools out of tool search when true, and
	// defers all of them when false. Unset follows the tool search setting.
	AlwaysLoad *bool `json:"alwaysLoad,omitzero"`
}

// MCPToolPolicy sets the permission of one MCP server tool.
type MCPToolPolicy struct {
	Name             string            `json:"name"`
	PermissionPolicy MCPToolPermission `json:"permission_policy,omitempty"`
	OrgMaxPermission MCPOrgPermission  `json:"org_max_permission,omitempty"`
}

// MCPToolPermission is the permission policy of an MCP tool.
type MCPToolPermission string

// [MCPToolPermission] values.
const (
	MCPToolAlwaysAllow MCPToolPermission = "always_allow"
	MCPToolAlwaysAsk   MCPToolPermission = "always_ask"
	MCPToolAlwaysDeny  MCPToolPermission = "always_deny"
)

// MCPOrgPermission is the most permissive policy the organization allows for
// an MCP tool.
type MCPOrgPermission string

// [MCPOrgPermission] values.
const (
	MCPOrgAllow   MCPOrgPermission = "allow"
	MCPOrgAsk     MCPOrgPermission = "ask"
	MCPOrgBlocked MCPOrgPermission = "blocked"
)

// AgentMCPServerSpec is one MCP server entry of an [AgentDefinition]: a
// configured server's name, or servers defined for the agent alone. It
// marshals as a JSON string or object.
type AgentMCPServerSpec struct {
	Name    string
	Servers map[string]MCPServerConfig
}

// MarshalJSON implements [json.Marshaler].
func (a *AgentMCPServerSpec) MarshalJSON() ([]byte, error) {
	if a.Servers != nil {
		return json.Marshal(a.Servers)
	}
	return json.Marshal(a.Name)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (a *AgentMCPServerSpec) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	*a = AgentMCPServerSpec{}
	if dec.PeekKind() == '"' {
		return json.UnmarshalDecode(dec, &a.Name)
	}
	return json.UnmarshalDecode(dec, &a.Servers)
}

// ControlReqInterrupt interrupts the currently running conversation turn.
type ControlReqInterrupt struct {
	Subtype      ControlSubtype `json:"subtype"` // [ControlInterrupt]
	CancelQueued bool           `json:"cancel_queued,omitzero"`
}

// ControlReqCanUseTool requests permission to use a tool.
type ControlReqCanUseTool struct {
	Subtype   ControlSubtype            `json:"subtype"` // [ControlCanUseTool]
	ToolName  string                    `json:"tool_name"`
	MCPServer *MCPServerProvenance      `json:"mcp_server,omitzero"`
	Input     map[string]jsontext.Value `json:"input"`
	// RequiresUserInteraction is true when the tool needs an interactive user
	// response (e.g. [AskUserQuestion]).
	RequiresUserInteraction bool                         `json:"requires_user_interaction,omitzero"`
	PermissionSuggestions   []PermissionUpdate           `json:"permission_suggestions,omitempty"`
	BlockedPath             string                       `json:"blocked_path,omitempty"`
	DecisionReason          string                       `json:"decision_reason,omitempty"`
	DecisionReasonType      CanUseToolDecisionReasonType `json:"decision_reason_type,omitempty"`
	Title                   string                       `json:"title,omitempty"`
	DisplayName             string                       `json:"display_name,omitempty"`
	ToolUseID               string                       `json:"tool_use_id"`
	AgentID                 string                       `json:"agent_id,omitempty"`
	Description             string                       `json:"description,omitempty"`
	ClassifierApprovable    bool                         `json:"classifier_approvable,omitzero"`
	SuppressAlwaysAllowRule bool                         `json:"suppress_always_allow_rule,omitzero"`
	DefaultToNo             bool                         `json:"default_to_no,omitzero"`
	MatchedAskRule          *MatchedAskRule              `json:"matched_ask_rule,omitzero"`
	// NonBlocking reports that Claude does not wait for the answer.
	NonBlocking bool `json:"non_blocking,omitzero"`
	// AutoModeUnchecked reports that auto mode's safety check did not run;
	// an allow covers this call only.
	AutoModeUnchecked bool `json:"auto_mode_unchecked,omitzero"`
}

// MatchedAskRule is the permissions.ask rule that forced a permission prompt.
// Treat a prompt that carries one as rule-forced, whatever its decision
// reason. Sanitize the values before display.
type MatchedAskRule struct {
	Source      string `json:"source"`
	ToolName    string `json:"tool_name"`
	RuleContent string `json:"rule_content,omitempty"`
}

// MCPServerProvenance names the configured MCP server behind a permission request.
// Source is an open set: unknown sources must never be treated as SDK servers.
type MCPServerProvenance struct {
	Name   string `json:"name"`
	Source string `json:"source"`
	// BuiltIn reports a server that the host app owns.
	BuiltIn bool `json:"built_in,omitzero"`
}

// CanUseToolDecisionReasonType identifies why Claude Code requested tool approval.
type CanUseToolDecisionReasonType string

// Can-use-tool decision reason types.
const (
	CanUseToolDecisionReasonOther             CanUseToolDecisionReasonType = "other"
	CanUseToolDecisionReasonSubcommandResults CanUseToolDecisionReasonType = "subcommandResults"
	CanUseToolDecisionReasonRule              CanUseToolDecisionReasonType = "rule"
	CanUseToolDecisionReasonMode              CanUseToolDecisionReasonType = "mode"
	CanUseToolDecisionReasonPermissionTool    CanUseToolDecisionReasonType = "permissionPromptTool"
	CanUseToolDecisionReasonHook              CanUseToolDecisionReasonType = "hook"
	CanUseToolDecisionReasonAsyncAgent        CanUseToolDecisionReasonType = "asyncAgent"
	CanUseToolDecisionReasonSandboxOverride   CanUseToolDecisionReasonType = "sandboxOverride"
	CanUseToolDecisionReasonWorkingDir        CanUseToolDecisionReasonType = "workingDir"
	CanUseToolDecisionReasonSafetyCheck       CanUseToolDecisionReasonType = "safetyCheck"
	CanUseToolDecisionReasonClassifier        CanUseToolDecisionReasonType = "classifier"
)

// ControlCanUseToolBehavior is the can_use_tool control response behavior.
type ControlCanUseToolBehavior string

// [ControlCanUseToolBehavior] values.
const (
	ControlCanUseToolBehaviorAllow ControlCanUseToolBehavior = "allow"
	ControlCanUseToolBehaviorDeny  ControlCanUseToolBehavior = "deny"
)

// ControlResponsePayload is the can_use_tool permission decision payload.
type ControlResponsePayload struct {
	Behavior           ControlCanUseToolBehavior `json:"behavior"`
	UpdatedInput       jsontext.Value            `json:"updatedInput,omitzero"`        // Required for allow: original or modified tool input.
	UpdatedPermissions []PermissionUpdate        `json:"updatedPermissions,omitempty"` // Optional for allow.
	Message            string                    `json:"message,omitempty"`            // Required for deny.
	Interrupt          bool                      `json:"interrupt,omitzero"`           // Optional for deny.
	ToolUseID          string                    `json:"toolUseID,omitempty"`
}

// ControlReqSetPermissionMode changes the tool permission mode.
type ControlReqSetPermissionMode struct {
	Subtype   ControlSubtype `json:"subtype"` // [ControlSetPermissionMode]
	Mode      PermissionMode `json:"mode"`
	Ultraplan bool           `json:"ultraplan,omitzero"`
}

// ControlReqSetModel switches the model for subsequent turns.
type ControlReqSetModel struct {
	Subtype ControlSubtype `json:"subtype"`         // [ControlSetModel]
	Model   string         `json:"model,omitempty"` // empty = reset to default
}

// ControlReqSetMaxThinkingTokens configures extended thinking token limit.
type ControlReqSetMaxThinkingTokens struct {
	Subtype           ControlSubtype `json:"subtype"`             // [ControlSetMaxThinking]
	MaxThinkingTokens *int           `json:"max_thinking_tokens"` // null resets to the session default.
	ThinkingDisplay   *string        `json:"thinking_display,omitzero"`
}

// ControlReqMcpStatus queries status of all MCP server connections.
type ControlReqMcpStatus struct {
	Subtype   ControlSubtype `json:"subtype"` // [ControlMcpStatus]
	LiveReply bool           `json:"liveReply,omitzero"`
}

// ControlReqGetContextUsage returns a context window usage breakdown.
type ControlReqGetContextUsage struct {
	Subtype ControlSubtype `json:"subtype"` // [ControlGetContextUsage]
	Detail  string         `json:"detail,omitempty"`
}

// ControlReqGetSessionCost requests cumulative session cost.
type ControlReqGetSessionCost struct {
	Subtype ControlSubtype `json:"subtype"`
}

// ControlReqListModels requests available models.
type ControlReqListModels struct {
	Subtype ControlSubtype `json:"subtype"`
}

// ControlReqGetUsage requests subscription usage information.
type ControlReqGetUsage struct {
	Subtype       ControlSubtype `json:"subtype"`
	SkipBehaviors bool           `json:"skip_behaviors,omitzero"`
}

// ControlReqGetBinaryVersion requests the running CLI version.
type ControlReqGetBinaryVersion struct {
	Subtype ControlSubtype `json:"subtype"`
}

// ControlReqMcpCall invokes an MCP tool through Claude Code.
type ControlReqMcpCall struct {
	Subtype           ControlSubtype            `json:"subtype"`
	Tool              string                    `json:"tool"`
	Arguments         map[string]jsontext.Value `json:"arguments,omitempty"`
	ExpiresAt         string                    `json:"expires_at,omitempty"`
	TimeoutMS         base.DurationMS           `json:"timeout_ms,omitzero"`
	InputFiles        []MCPCallInputFile        `json:"input_files,omitempty"`
	OutputFiles       []MCPCallOutputFile       `json:"output_files,omitempty"`
	ResultNotForModel bool                      `json:"result_not_for_model,omitzero"`
	CheckPermissions  bool                      `json:"check_permissions,omitzero"`
	// SoftErrorResult asks for the tool's own error result instead of its text.
	SoftErrorResult bool `json:"soft_error_result,omitzero"`
}

// MCPCallInputFile is a synced-file lane row staged for a [ControlReqMcpCall].
// Arguments reference its path as "{{in:NAME}}".
type MCPCallInputFile struct {
	Name     string `json:"name"`
	LanePath string `json:"lane_path"`
}

// MCPCallOutputFile is a synced-file lane row a [ControlReqMcpCall] writes.
// Arguments reference its path as "{{out:NAME}}".
type MCPCallOutputFile struct {
	Name     string `json:"name"`
	LanePath string `json:"lane_path"`
	// IfMatch is the lane etag the row must still carry for the write to
	// land. Empty writes unconditionally.
	IfMatch string `json:"if_match,omitempty"`
}

// ControlReqFileSuggestions requests file-path completions.
type ControlReqFileSuggestions struct {
	Subtype ControlSubtype `json:"subtype"`
	Query   string         `json:"query"`
}

// ControlReqReadFile requests a bounded file read from the CLI host.
type ControlReqReadFile struct {
	Subtype  ControlSubtype `json:"subtype"`
	Path     string         `json:"path"`
	MaxBytes int            `json:"max_bytes,omitzero"`
	Encoding string         `json:"encoding,omitempty"`
}

// ControlReqRegisterRepoRoot adds a repository root to the session.
type ControlReqRegisterRepoRoot struct {
	Subtype        ControlSubtype `json:"subtype"`
	Directory      string         `json:"directory"`
	ReloadClaudeMD bool           `json:"reload_claude_md,omitzero"`
	ReloadPlugins  bool           `json:"reload_plugins,omitzero"`
	ReloadSkills   bool           `json:"reload_skills,omitzero"`
}

// ControlReqHookCallback delivers a hook callback with its input data.
type ControlReqHookCallback struct {
	Subtype    ControlSubtype    `json:"subtype"` // [ControlHookCallback]
	CallbackID string            `json:"callback_id"`
	Input      HookCallbackInput `json:"input"`
	ToolUseID  string            `json:"tool_use_id,omitempty"`
}

// ControlReqMcpMessage sends a JSON-RPC message to a specific MCP server.
type ControlReqMcpMessage struct {
	Subtype    ControlSubtype `json:"subtype"` // [ControlMcpMessage]
	ServerName string         `json:"server_name"`
	Message    JSONRPCMessage `json:"message"`
}

// ControlReqRewindFiles reverts file changes since a given user message.
type ControlReqRewindFiles struct {
	Subtype       ControlSubtype `json:"subtype"` // [ControlRewindFiles]
	UserMessageID string         `json:"user_message_id"`
	DryRun        bool           `json:"dry_run,omitzero"`
}

// ControlReqCancelAsyncMessage drops a pending async user message from
// the command queue by UUID.
type ControlReqCancelAsyncMessage struct {
	Subtype     ControlSubtype `json:"subtype"` // [ControlCancelAsyncMessage]
	MessageUUID string         `json:"message_uuid"`
}

// ControlReqSeedReadState seeds the readFileState cache with a path+mtime
// entry so Edit validation succeeds after a prior Read was removed from context.
type ControlReqSeedReadState struct {
	Subtype ControlSubtype `json:"subtype"` // [ControlSeedReadState]
	Path    string         `json:"path"`
	Mtime   int64          `json:"mtime"`
}

// ControlReqMcpSetServers replaces the set of dynamically managed MCP servers.
type ControlReqMcpSetServers struct {
	Subtype ControlSubtype             `json:"subtype"` // [ControlMcpSetServers]
	Servers map[string]MCPServerConfig `json:"servers"`
}

// ControlReqReloadPlugins reloads plugins from disk.
type ControlReqReloadPlugins struct {
	Subtype           ControlSubtype `json:"subtype"` // [ControlReloadPlugins]
	HoldOnCacheImpact bool           `json:"hold_on_cache_impact,omitzero"`
	AddPlugins        []PluginConfig `json:"add_plugins,omitempty"`
	// RefuseIfBusy fails the request with error_code reload_plugins_busy
	// instead of reloading under a running turn.
	RefuseIfBusy bool `json:"refuse_if_busy,omitzero"`
}

// PluginConfig identifies a local plugin to load into the session.
type PluginConfig struct {
	Type             string `json:"type"` // "local"
	Path             string `json:"path"`
	SkipMcpDiscovery bool   `json:"skipMcpDiscovery,omitzero"`
}

// ControlReqReloadSkills refreshes skills from disk.
type ControlReqReloadSkills struct {
	Subtype ControlSubtype `json:"subtype"`
}

// ControlReqReloadOutputStyles refreshes output styles from disk.
type ControlReqReloadOutputStyles struct {
	Subtype ControlSubtype `json:"subtype"`
}

// ControlReqMcpReconnect reconnects a disconnected or failed MCP server.
type ControlReqMcpReconnect struct {
	Subtype    ControlSubtype `json:"subtype"` // [ControlMcpReconnect]
	ServerName string         `json:"serverName"`
}

// ControlReqMcpReadResource reads a ui:// resource from a connected MCP server.
// The returned content is untrusted and must be rendered in a sandbox.
type ControlReqMcpReadResource struct {
	Subtype    ControlSubtype `json:"subtype"` // [ControlMcpReadResource]
	ServerName string         `json:"serverName"`
	URI        string         `json:"uri"`
}

// ControlReqMcpToggle enables or disables an MCP server.
type ControlReqMcpToggle struct {
	Subtype    ControlSubtype `json:"subtype"` // [ControlMcpToggle]
	ServerName string         `json:"serverName"`
	Enabled    bool           `json:"enabled"`
}

// ControlReqStopTask stops a running background task.
type ControlReqStopTask struct {
	Subtype ControlSubtype `json:"subtype"` // [ControlStopTask]
	TaskID  string         `json:"task_id"`
}

// ControlReqGetTaskOutput reads the end of a background shell or Monitor task's output.
type ControlReqGetTaskOutput struct {
	Subtype ControlSubtype `json:"subtype"` // [ControlGetTaskOutput]
	TaskID  string         `json:"task_id"`
}

// ControlReqBackgroundTasks moves foreground tasks into the background.
type ControlReqBackgroundTasks struct {
	Subtype   ControlSubtype `json:"subtype"`
	ToolUseID string         `json:"tool_use_id,omitempty"`
}

// ControlReqApplyFlagSettings merges settings into the flag settings layer.
type ControlReqApplyFlagSettings struct {
	Subtype  ControlSubtype            `json:"subtype"` // [ControlApplyFlagSettings]
	Settings map[string]jsontext.Value `json:"settings"`
}

// ControlReqGetSettings returns the effective and per-source settings.
type ControlReqGetSettings struct {
	Subtype ControlSubtype `json:"subtype"` // [ControlGetSettings]
}

// ControlReqGetHooksListing requests the effective hook configuration.
type ControlReqGetHooksListing struct {
	Subtype ControlSubtype `json:"subtype"`
}

// ControlReqUpdateSettings writes and applies local settings.
type ControlReqUpdateSettings struct {
	Subtype  ControlSubtype            `json:"subtype"`
	Source   string                    `json:"source"`
	Settings map[string]jsontext.Value `json:"settings"`
}

// ControlReqElicitation requests the SDK consumer to handle an MCP elicitation.
type ControlReqElicitation struct {
	Subtype         ControlSubtype `json:"subtype"` // [ControlElicitation]
	MCPServerName   string         `json:"mcp_server_name"`
	Message         string         `json:"message"`
	Mode            string         `json:"mode,omitempty"` // "form" or "url"
	URL             string         `json:"url,omitempty"`
	ElicitationID   string         `json:"elicitation_id,omitempty"`
	RequestedSchema JSONSchema     `json:"requested_schema,omitempty"`
	PropertyOrder   []string       `json:"property_order,omitempty"`
	Title           string         `json:"title,omitempty"`
	DisplayName     string         `json:"display_name,omitempty"`
	Description     string         `json:"description,omitempty"`
}

// ControlReqRequestUserDialog asks the host to render a blocking dialog.
type ControlReqRequestUserDialog struct {
	Subtype    ControlSubtype            `json:"subtype"`
	DialogKind string                    `json:"dialog_kind"`
	Payload    map[string]jsontext.Value `json:"payload"`
	ToolUseID  string                    `json:"tool_use_id,omitempty"`
}

// ControlReqRenameSession changes the current session title.
type ControlReqRenameSession struct {
	Subtype   ControlSubtype `json:"subtype"`
	Title     string         `json:"title"`
	Source    string         `json:"source,omitempty"`
	SessionID string         `json:"session_id,omitempty"`
}

// ControlReqSetColor changes the session accent color.
type ControlReqSetColor struct {
	Subtype ControlSubtype `json:"subtype"`
	Color   string         `json:"color"`
}

// ControlReqListPermissionRules requests effective permission rules.
type ControlReqListPermissionRules struct {
	Subtype ControlSubtype `json:"subtype"`
}

// ControlReqSetHasSubscribers tells Claude Code whether anybody watches the
// stream-json output the host relays.
type ControlReqSetHasSubscribers struct {
	Subtype ControlSubtype `json:"subtype"` // [ControlSetHasSubscribers]
	// HasSubscribers is nil when the host does not know, which counts as true.
	HasSubscribers *bool `json:"has_subscribers"`
}

// JSONSchema is an open JSON Schema object.
type JSONSchema map[string]jsontext.Value

// HookEvent identifies a Claude Code hook event.
type HookEvent string

// [HookEvent] values.
const (
	HookPreToolUse           HookEvent = "PreToolUse"
	HookPostToolUse          HookEvent = "PostToolUse"
	HookPostToolUseFail      HookEvent = "PostToolUseFailure"
	HookUserPromptSubmit     HookEvent = "UserPromptSubmit"
	HookStop                 HookEvent = "Stop"
	HookSubagentStop         HookEvent = "SubagentStop"
	HookPreCompact           HookEvent = "PreCompact"
	HookNotification         HookEvent = "Notification"
	HookSubagentStart        HookEvent = "SubagentStart"
	HookPermissionRequest    HookEvent = "PermissionRequest"
	HookPostToolBatch        HookEvent = "PostToolBatch"
	HookUserPromptExpansion  HookEvent = "UserPromptExpansion"
	HookSessionStart         HookEvent = "SessionStart"
	HookSessionEnd           HookEvent = "SessionEnd"
	HookStopFailure          HookEvent = "StopFailure"
	HookPostCompact          HookEvent = "PostCompact"
	HookPreModelSwitch       HookEvent = "PreModelSwitch"
	HookPostModelSwitch      HookEvent = "PostModelSwitch"
	HookPermissionDenied     HookEvent = "PermissionDenied"
	HookSetup                HookEvent = "Setup"
	HookTeammateIdle         HookEvent = "TeammateIdle"
	HookTaskCreated          HookEvent = "TaskCreated"
	HookTaskCompleted        HookEvent = "TaskCompleted"
	HookElicitation          HookEvent = "Elicitation"
	HookElicitationResult    HookEvent = "ElicitationResult"
	HookConfigChange         HookEvent = "ConfigChange"
	HookWorktreeCreate       HookEvent = "WorktreeCreate"
	HookWorktreeRemove       HookEvent = "WorktreeRemove"
	HookInstructionsLoaded   HookEvent = "InstructionsLoaded"
	HookCwdChanged           HookEvent = "CwdChanged"
	HookFileChanged          HookEvent = "FileChanged"
	HookDirectoryAdded       HookEvent = "DirectoryAdded"
	HookMessageDisplay       HookEvent = "MessageDisplay"
	HookInterrupt            HookEvent = "Interrupt"
	HookPreSkillShellCommand HookEvent = "PreSkillShellCommand"
)

// HooksConfig maps hook event names to hook matcher configs.
type HooksConfig map[HookEvent][]HookMatcherConfig

// HookMatcherConfig is one initialized SDK hook matcher.
type HookMatcherConfig struct {
	Matcher         string   `json:"matcher,omitempty"`
	HookCallbackIDs []string `json:"hookCallbackIds,omitempty"`
	Timeout         float64  `json:"timeout,omitzero"`
	// OnFailure is "continue" or "block": what happens when a callback fails.
	OnFailure string `json:"onFailure,omitempty"`
}

// AgentDefinition defines a custom subagent passed in the initialize request.
type AgentDefinition struct {
	Description                      string               `json:"description"`
	Prompt                           string               `json:"prompt"`
	Tools                            []string             `json:"tools,omitempty"`
	DisallowedTools                  []string             `json:"disallowedTools,omitempty"`
	Model                            string               `json:"model,omitempty"`
	MCPServers                       []AgentMCPServerSpec `json:"mcpServers,omitempty"`
	CriticalSystemReminderExperiment string               `json:"criticalSystemReminder_EXPERIMENTAL,omitempty"`
	Skills                           []string             `json:"skills,omitempty"`
	InitialPrompt                    string               `json:"initialPrompt,omitempty"`
	MaxTurns                         int                  `json:"maxTurns,omitzero"`
	AutoCompactWindow                int64                `json:"autoCompactWindow,omitzero"`
	Background                       bool                 `json:"background,omitzero"`
	OmitClaudeMd                     bool                 `json:"omitClaudeMd,omitzero"`
	// Memory is "user", "project" or "local".
	Memory string `json:"memory,omitempty"`
	// Effort is an effort level name or a thinking token budget.
	Effort          jsontext.Value `json:"effort,omitzero"`
	PermissionMode  PermissionMode `json:"permissionMode,omitempty"`
	Observer        string         `json:"observer,omitempty"`
	ObserverMessage string         `json:"observerMessage,omitempty"`
}

// HookJSONOutput is the host's control response payload to a
// [ControlReqHookCallback]. Async defers the result; the other fields then do
// not apply.
type HookJSONOutput struct {
	Async bool `json:"async,omitzero"`
	// AsyncTimeout bounds an Async hook. SDK 0.3.346 does not state its unit.
	AsyncTimeout float64 `json:"asyncTimeout,omitzero"`
	// Continue false stops Claude after the hook; nil keeps going.
	Continue       *bool  `json:"continue,omitzero"`
	SuppressOutput bool   `json:"suppressOutput,omitzero"`
	StopReason     string `json:"stopReason,omitempty"`
	// Decision is "approve" or "block".
	Decision           string              `json:"decision,omitempty"`
	SystemMessage      string              `json:"systemMessage,omitempty"`
	TerminalSequence   string              `json:"terminalSequence,omitempty"`
	Reason             string              `json:"reason,omitempty"`
	HookSpecificOutput *HookSpecificOutput `json:"hookSpecificOutput,omitzero"`
}

// HookSpecificOutput is the event-specific part of a [HookJSONOutput].
// HookEventName selects the fields that apply.
type HookSpecificOutput struct {
	HookEventName HookEvent `json:"hookEventName"`
	// AdditionalContext is added to the model's context.
	AdditionalContext string `json:"additionalContext,omitempty"`
	// PermissionDecision applies to PreToolUse, PreModelSwitch and
	// PreSkillShellCommand.
	PermissionDecision       HookPermissionDecision `json:"permissionDecision,omitempty"`
	PermissionDecisionReason string                 `json:"permissionDecisionReason,omitempty"`
	// UpdatedInput replaces the tool or command input.
	UpdatedInput map[string]jsontext.Value `json:"updatedInput,omitempty"`
	// PostToolUse fields.
	ClassifierContext    string         `json:"classifierContext,omitempty"`
	UpdatedToolOutput    jsontext.Value `json:"updatedToolOutput,omitzero"`
	UpdatedMCPToolOutput jsontext.Value `json:"updatedMCPToolOutput,omitzero"`
	// SessionStart fields; SessionTitle also applies to UserPromptSubmit.
	InitialUserMessage string `json:"initialUserMessage,omitempty"`
	SessionTitle       string `json:"sessionTitle,omitempty"`
	ReloadSkills       bool   `json:"reloadSkills,omitzero"`
	// WatchPaths applies to SessionStart, CwdChanged and FileChanged.
	WatchPaths []string `json:"watchPaths,omitempty"`
	// SuppressOriginalPrompt applies to UserPromptSubmit and
	// UserPromptExpansion.
	SuppressOriginalPrompt bool `json:"suppressOriginalPrompt,omitzero"`
	// Retry applies to PermissionDenied.
	Retry bool `json:"retry,omitzero"`
	// Decision applies to PermissionRequest.
	Decision *HookPermissionRequestDecision `json:"decision,omitzero"`
	// Action and Content apply to Elicitation and ElicitationResult.
	Action  HookElicitationAction     `json:"action,omitempty"`
	Content map[string]jsontext.Value `json:"content,omitempty"`
	// DisplayContent applies to MessageDisplay.
	DisplayContent string `json:"displayContent,omitempty"`
	// WorktreePath applies to WorktreeCreate.
	WorktreePath string `json:"worktreePath,omitempty"`
}

// HookPermissionDecision is a hook's verdict on a tool call.
type HookPermissionDecision string

// [HookPermissionDecision] values.
const (
	HookPermissionAllow HookPermissionDecision = "allow"
	HookPermissionAsk   HookPermissionDecision = "ask"
	HookPermissionDefer HookPermissionDecision = "defer"
	HookPermissionDeny  HookPermissionDecision = "deny"
)

// HookPermissionRequestDecision answers a PermissionRequest hook. Allow sets
// UpdatedInput and UpdatedPermissions; deny sets Message and Interrupt.
type HookPermissionRequestDecision struct {
	Behavior           ControlCanUseToolBehavior `json:"behavior"`
	UpdatedInput       map[string]jsontext.Value `json:"updatedInput,omitempty"`
	UpdatedPermissions []PermissionUpdate        `json:"updatedPermissions,omitempty"`
	Message            string                    `json:"message,omitempty"`
	Interrupt          bool                      `json:"interrupt,omitzero"`
}

// HookElicitationAction answers an MCP elicitation.
type HookElicitationAction string

// [HookElicitationAction] values.
const (
	HookElicitationAccept  HookElicitationAction = "accept"
	HookElicitationCancel  HookElicitationAction = "cancel"
	HookElicitationDecline HookElicitationAction = "decline"
)

// HookCallbackInput carries a hook callback payload from Claude Code.
type HookCallbackInput struct {
	HookEventName         string                    `json:"hook_event_name,omitempty"`
	SessionID             string                    `json:"session_id,omitempty"`
	TranscriptPath        string                    `json:"transcript_path,omitempty"`
	Cwd                   string                    `json:"cwd,omitempty"`
	PermissionMode        string                    `json:"permission_mode,omitempty"`
	AgentID               string                    `json:"agent_id,omitempty"`
	AgentType             string                    `json:"agent_type,omitempty"`
	ToolName              string                    `json:"tool_name,omitempty"`
	ToolInput             map[string]jsontext.Value `json:"tool_input,omitempty"`
	ToolResponse          jsontext.Value            `json:"tool_response,omitzero"`
	ToolUseID             string                    `json:"tool_use_id,omitempty"`
	Error                 string                    `json:"error,omitempty"`
	IsInterrupt           bool                      `json:"is_interrupt,omitzero"`
	Prompt                string                    `json:"prompt,omitempty"`
	StopHookActive        bool                      `json:"stop_hook_active,omitzero"`
	AgentTranscriptPath   string                    `json:"agent_transcript_path,omitempty"`
	Trigger               string                    `json:"trigger,omitempty"`
	CustomInstructions    string                    `json:"custom_instructions,omitempty"`
	Message               string                    `json:"message,omitempty"`
	Title                 string                    `json:"title,omitempty"`
	NotificationType      string                    `json:"notification_type,omitempty"`
	PermissionSuggestions []PermissionUpdate        `json:"permission_suggestions,omitempty"`

	PromptID      string            `json:"prompt_id,omitempty"`
	Effort        HookEffort        `json:"effort,omitzero"`
	Model         string            `json:"model,omitempty"`
	ContextWindow HookContextWindow `json:"context_window,omitzero"`
	// Source and Reason hold per-event enums, e.g. SessionStart's "startup" or
	// "resume".
	Source     string               `json:"source,omitempty"`
	Reason     string               `json:"reason,omitempty"`
	DurationMS base.DurationMS      `json:"duration_ms,omitzero"`
	MCPServer  *MCPServerProvenance `json:"mcp_server,omitzero"`

	// Elicitation and ElicitationResult fields.
	MCPServerName   string                    `json:"mcp_server_name,omitempty"`
	Mode            string                    `json:"mode,omitempty"`
	URL             string                    `json:"url,omitempty"`
	ElicitationID   string                    `json:"elicitation_id,omitempty"`
	RequestedSchema map[string]jsontext.Value `json:"requested_schema,omitempty"`
	Action          string                    `json:"action,omitempty"`
	Content         map[string]jsontext.Value `json:"content,omitempty"`

	// File, directory and worktree event fields.
	Directory       string   `json:"directory,omitempty"`
	Event           string   `json:"event,omitempty"`
	FilePath        string   `json:"file_path,omitempty"`
	Name            string   `json:"name,omitempty"`
	OldCwd          string   `json:"old_cwd,omitempty"`
	NewCwd          string   `json:"new_cwd,omitempty"`
	WorktreePath    string   `json:"worktree_path,omitempty"`
	MemoryType      string   `json:"memory_type,omitempty"`
	LoadReason      string   `json:"load_reason,omitempty"`
	Globs           []string `json:"globs,omitempty"`
	TriggerFilePath string   `json:"trigger_file_path,omitempty"`
	ParentFilePath  string   `json:"parent_file_path,omitempty"`

	// MessageDisplay fields.
	TurnID    string `json:"turn_id,omitempty"`
	MessageID string `json:"message_id,omitempty"`
	Index     int    `json:"index,omitzero"`
	Final     bool   `json:"final,omitzero"`
	Delta     string `json:"delta,omitempty"`

	CompactSummary string `json:"compact_summary,omitempty"`

	// Attachments lists the images and documents sent with a UserPromptSubmit
	// prompt. It omits files that the prompt names by path.
	Attachments []HookPromptAttachment `json:"attachments,omitempty"`

	// PreModelSwitch, PostModelSwitch and SessionStart fields.
	FromModel                string  `json:"from_model,omitempty"`
	ToModel                  string  `json:"to_model,omitempty"`
	RequestedModel           *string `json:"requested_model,omitzero"`
	ContextTokens            int64   `json:"context_tokens,omitzero"`
	PromptCacheWarm          bool    `json:"prompt_cache_warm,omitzero"`
	PromptCacheLikelyExpired bool    `json:"prompt_cache_likely_expired,omitzero"`
	CacheTTL                 string  `json:"cache_ttl,omitempty"`
	EstimatedCacheWriteUSD   float64 `json:"estimated_cache_write_usd,omitzero"`
	Pricing                  string  `json:"pricing,omitempty"`
	SessionTitle             string  `json:"session_title,omitempty"`
	SecondsSinceLastResponse float64 `json:"seconds_since_last_response,omitzero"`

	// Stop, SubagentStop and StopFailure fields.
	ErrorDetails         string               `json:"error_details,omitempty"`
	LastAssistantMessage string               `json:"last_assistant_message,omitempty"`
	BackgroundTasks      []HookBackgroundTask `json:"background_tasks,omitempty"`
	SessionCrons         []HookSessionCron    `json:"session_crons,omitempty"`

	// Task and teammate fields.
	TaskID          string `json:"task_id,omitempty"`
	TaskSubject     string `json:"task_subject,omitempty"`
	TaskDescription string `json:"task_description,omitempty"`
	TeammateName    string `json:"teammate_name,omitempty"`
	TeamName        string `json:"team_name,omitempty"`

	// UserPromptExpansion fields.
	ExpansionType string `json:"expansion_type,omitempty"`
	CommandName   string `json:"command_name,omitempty"`
	CommandArgs   string `json:"command_args,omitempty"`
	CommandSource string `json:"command_source,omitempty"`

	// InvokedBy is "user", "claude" or "other" in PreSkillShellCommand.
	InvokedBy string `json:"invoked_by,omitempty"`
	// Via is "terminal" or "client" in Interrupt.
	Via string `json:"via,omitempty"`

	ToolCalls []HookToolCall `json:"tool_calls,omitempty"`
}

// HookContextWindow is the context window of the hook's model.
type HookContextWindow struct {
	ContextWindowSize int64 `json:"context_window_size"`
}

// IsZero reports whether no context window was supplied.
func (h HookContextWindow) IsZero() bool { return h.ContextWindowSize == 0 }

// HookEffort is the effort level active when a hook fired.
type HookEffort struct {
	Level string `json:"level"`
}

// IsZero reports whether no effort was supplied.
func (h HookEffort) IsZero() bool { return h.Level == "" }

// HookPromptAttachment is an image or document in [HookCallbackInput.Attachments].
type HookPromptAttachment struct {
	Type      string `json:"type"` // "image" or "document".
	MediaType string `json:"media_type,omitempty"`
	// FilePath is a saved copy of an image. It is empty for a document and for
	// an image that Claude Code could not save.
	FilePath string `json:"file_path,omitempty"`
}

// HookBackgroundTask is a background task still running when Stop fired.
type HookBackgroundTask struct {
	ID          string `json:"id"`
	Type        string `json:"type"`
	Status      string `json:"status"`
	Description string `json:"description"`
	Command     string `json:"command,omitempty"`
	AgentType   string `json:"agent_type,omitempty"`
	Server      string `json:"server,omitempty"`
	Tool        string `json:"tool,omitempty"`
	Name        string `json:"name,omitempty"`
}

// HookSessionCron is a session-scheduled prompt listed when Stop fired.
type HookSessionCron struct {
	ID        string `json:"id"`
	Schedule  string `json:"schedule"`
	Recurring bool   `json:"recurring"`
	Prompt    string `json:"prompt"`
}

// HookToolCall is one tool call in a PostToolBatch hook.
type HookToolCall struct {
	ToolName     string         `json:"tool_name"`
	ToolInput    jsontext.Value `json:"tool_input"`
	ToolUseID    string         `json:"tool_use_id"`
	ToolResponse jsontext.Value `json:"tool_response,omitzero"`
}

// PermissionUpdate is a permission update suggestion.
type PermissionUpdate struct {
	Type        PermissionUpdateType        `json:"type"`
	Rules       []PermissionRuleValue       `json:"rules,omitempty"`
	Behavior    PermissionBehavior          `json:"behavior,omitempty"`
	Mode        string                      `json:"mode,omitempty"`
	Directories []string                    `json:"directories,omitempty"`
	Destination PermissionUpdateDestination `json:"destination,omitempty"`
}

// PermissionUpdateType is the permission update variant discriminator.
type PermissionUpdateType string

// [PermissionUpdateType] values.
const (
	PermissionUpdateAddRules          PermissionUpdateType = "addRules"
	PermissionUpdateReplaceRules      PermissionUpdateType = "replaceRules"
	PermissionUpdateRemoveRules       PermissionUpdateType = "removeRules"
	PermissionUpdateSetMode           PermissionUpdateType = "setMode"
	PermissionUpdateAddDirectories    PermissionUpdateType = "addDirectories"
	PermissionUpdateRemoveDirectories PermissionUpdateType = "removeDirectories"
)

// PermissionRuleValue is one permission rule value.
type PermissionRuleValue struct {
	ToolName    string `json:"toolName"`
	RuleContent string `json:"ruleContent,omitempty"`
}

// PermissionBehavior is the behavior assigned to permission rules.
type PermissionBehavior string

// [PermissionBehavior] values.
const (
	PermissionBehaviorAllow PermissionBehavior = "allow"
	PermissionBehaviorDeny  PermissionBehavior = "deny"
	PermissionBehaviorAsk   PermissionBehavior = "ask"
)

// PermissionUpdateDestination is where a permission update should apply.
type PermissionUpdateDestination string

// [PermissionUpdateDestination] values.
const (
	PermissionUpdateUserSettings    PermissionUpdateDestination = "userSettings"
	PermissionUpdateProjectSettings PermissionUpdateDestination = "projectSettings"
	PermissionUpdateLocalSettings   PermissionUpdateDestination = "localSettings"
	PermissionUpdateSession         PermissionUpdateDestination = "session"
	PermissionUpdateCLIArg          PermissionUpdateDestination = "cliArg"
)

// JSONRPCMessage is a JSON-RPC 2.0 MCP envelope.
type JSONRPCMessage struct {
	JSONRPC string         `json:"jsonrpc"`
	ID      jsontext.Value `json:"id,omitzero"`
	Method  string         `json:"method,omitempty"`
	Params  jsontext.Value `json:"params,omitzero"`
	Result  jsontext.Value `json:"result,omitzero"`
	Error   *JSONRPCError  `json:"error,omitzero"`
}

// JSONRPCError is a JSON-RPC 2.0 error object.
type JSONRPCError struct {
	Code    int            `json:"code"`
	Message string         `json:"message"`
	Data    jsontext.Value `json:"data,omitzero"`
}

// ---------- control response ----------

// ControlResponseSubtype is the "subtype" discriminator for control responses.
type ControlResponseSubtype string

// [ControlResponseSubtype] values.
const (
	ControlResponseSuccess ControlResponseSubtype = "success"
	ControlResponseError   ControlResponseSubtype = "error"
)

// InputControlResponseMsg responds to a control request from Claude Code (type:"control_response").
type InputControlResponseMsg struct {
	Type     InputType       `json:"type"` // [InputControlResponse]
	Response ControlResponse `json:"response"`
}

// ControlResponse is the inner response, either success or error.
type ControlResponse struct {
	Subtype                    ControlResponseSubtype    `json:"subtype"` // [ControlResponseSuccess] or [ControlResponseError]
	RequestID                  string                    `json:"request_id"`
	Response                   ControlResponsePayload    `json:"response,omitzero"` // success only
	Error                      string                    `json:"error,omitempty"`   // error only
	PendingPermissionRequests  []OutputControlRequestMsg `json:"pending_permission_requests,omitempty"`
	PendingUserDialogRequests  []OutputControlRequestMsg `json:"pending_user_dialog_requests,omitempty"`
	PendingElicitationRequests []OutputControlRequestMsg `json:"pending_elicitation_requests,omitempty"`
}

// OutputControlResponseMsg is Claude Code's response to a control request the
// host sent (type:"control_response"). Decode Response.Response with the DTO
// [NewControlResponse] returns for the request's subtype.
type OutputControlResponseMsg struct {
	Type     OutputType                `json:"type"` // [OutputControlResponse]
	Response OutputControlResponseBody `json:"response"`
}

// OutputControlResponseBody is the inner response, either success or error.
type OutputControlResponseBody struct {
	Subtype   ControlResponseSubtype `json:"subtype"` // [ControlResponseSuccess] or [ControlResponseError]
	RequestID string                 `json:"request_id"`
	// Response is the success payload; its type depends on the request.
	Response                   jsontext.Value            `json:"response,omitzero"`
	Error                      string                    `json:"error,omitempty"`
	PendingPermissionRequests  []OutputControlRequestMsg `json:"pending_permission_requests,omitempty"`
	PendingUserDialogRequests  []OutputControlRequestMsg `json:"pending_user_dialog_requests,omitempty"`
	PendingElicitationRequests []OutputControlRequestMsg `json:"pending_elicitation_requests,omitempty"`
}

// NewControlResponse returns a pointer to a new zero DTO for the success
// payload of a control request with subtype s, or nil when this package does
// not type it.
func NewControlResponse(s ControlSubtype) any {
	switch s {
	case ControlInitialize:
		return &ControlInitializeResponse{}
	case ControlInterrupt:
		return &ControlInterruptResponse{}
	case ControlSetPermissionMode:
		return &ControlSetPermissionModeResponse{}
	case ControlMcpStatus:
		return &ControlMcpStatusResponse{}
	case ControlGetContextUsage:
		return &ControlGetContextUsageResponse{}
	case ControlGetUsage:
		return &ControlGetUsageResponse{}
	case ControlGetTaskOutput:
		return &ControlGetTaskOutputResponse{}
	case ControlReloadPlugins:
		return &ControlReloadPluginsResponse{}
	case ControlReloadSkills:
		return &ControlReloadSkillsResponse{}
	case ControlReloadOutputStyles:
		return &ControlReloadOutputStylesResponse{}
	case ControlMcpReadResource:
		return &ControlMcpReadResourceResponse{}
	case ControlGetHooksListing:
		return &ControlGetHooksListingResponse{}
	case ControlReadFile:
		return &ControlReadFileResponse{}
	case ControlListPermissionRules:
		return &ControlListPermissionRulesResponse{}
	default:
		return nil
	}
}

// ControlInitializeResponse is the success payload of an initialize request.
type ControlInitializeResponse struct {
	Commands               []CommandWire          `json:"commands"`
	Agents                 []AgentInfo            `json:"agents"`
	OutputStyle            string                 `json:"output_style"`
	AvailableOutputStyles  []string               `json:"available_output_styles"`
	Models                 []ModelInfo            `json:"models"`
	Account                AccountInfo            `json:"account"`
	ResumesDeferredTool    bool                   `json:"resumes_deferred_tool,omitzero"`
	HooksApplied           bool                   `json:"hooks_applied,omitzero"`
	HookOnFailureSupported bool                   `json:"hook_on_failure_supported,omitzero"`
	PluginsApplied         bool                   `json:"plugins_applied,omitzero"`
	SettingsApplied        bool                   `json:"settings_applied,omitzero"`
	MCPServersApplied      bool                   `json:"mcp_servers_applied,omitzero"`
	SDKMcpManifestsParked  map[string]string      `json:"sdk_mcp_manifests_parked,omitempty"`
	Version                string                 `json:"claude_code_version,omitempty"`
	FastModeState          string                 `json:"fast_mode_state,omitempty"`
	FastModeDisabledReason FastModeDisabledReason `json:"fast_mode_disabled_reason,omitempty"`

	// Runtime CLI fields not declared by SDK 0.3.346.
	AnalyticsDisabled               bool                   `json:"analytics_disabled,omitzero"`
	Capabilities                    []string               `json:"capabilities,omitempty"`
	CurrentPermissionMode           PermissionMode         `json:"current_permission_mode,omitempty"`
	FeedbackMode                    InitializeFeedbackMode `json:"feedback_mode,omitzero"`
	HooksWhenUnansweredKept         int                    `json:"hooks_when_unanswered_kept,omitzero"`
	HostWordedAskRules              bool                   `json:"host_worded_ask_rules,omitzero"`
	HostWordedAsks                  bool                   `json:"host_worded_asks,omitzero"`
	IDERCAutoEnableGate             bool                   `json:"ide_rc_auto_enable_gate,omitzero"`
	OtherHookAskOutranksHost        bool                   `json:"other_hook_ask_outranks_host,omitzero"`
	PID                             int                    `json:"pid,omitzero"`
	RemoteControlAutoConnectDefault bool                   `json:"remote_control_auto_connect_default,omitzero"`
	RemoteControlAutoEnable         bool                   `json:"remote_control_auto_enable,omitzero"`
	RemoteControlAutoOnByDefault    bool                   `json:"remote_control_auto_on_by_default,omitzero"`
	RemoteControlAvailable          bool                   `json:"remote_control_available,omitzero"`
	SandboxEnabled                  bool                   `json:"sandbox_enabled,omitzero"`
	// SessionState is an open set; observed states are "idle" and "running".
	SessionState                string                  `json:"session_state,omitempty"`
	StoredLoginOrganizationUUID string                  `json:"stored_login_organization_uuid,omitempty"`
	UserOutputStylesDir         string                  `json:"user_output_styles_dir,omitempty"`
	WorkInFlight                *InitializeWorkInFlight `json:"work_in_flight,omitzero"`
}

// InitializeFeedbackMode is how the CLI collects product feedback. Kind is an
// open set; "post" is observed.
type InitializeFeedbackMode struct {
	Kind string `json:"kind"`
}

// IsZero reports whether no feedback mode was supplied.
func (f InitializeFeedbackMode) IsZero() bool { return f.Kind == "" }

// InitializeWorkInFlight reports the work a revived CLI still owns.
type InitializeWorkInFlight struct {
	BackgroundTasks int `json:"background_tasks"`
	SessionCrons    int `json:"session_crons"`
	// SessionCronList holds the SessionCrons jobs. Runtime CLI field not
	// declared by SDK 0.3.358.
	SessionCronList []HookSessionCron `json:"session_cron_list,omitzero"`
	Busy            bool              `json:"busy"`
}

// AgentInfo is an available subagent.
type AgentInfo struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Model       string `json:"model,omitempty"`
}

// ModelInfo is a model the CLI offers.
type ModelInfo struct {
	Value                    string   `json:"value"`
	ResolvedModel            string   `json:"resolvedModel,omitempty"`
	DisplayName              string   `json:"displayName"`
	Description              string   `json:"description"`
	SupportsEffort           bool     `json:"supportsEffort,omitzero"`
	SupportedEffortLevels    []Effort `json:"supportedEffortLevels,omitempty"`
	SupportsAdaptiveThinking bool     `json:"supportsAdaptiveThinking,omitzero"`
	SupportsFastMode         bool     `json:"supportsFastMode,omitzero"`
	SupportsAutoMode         bool     `json:"supportsAutoMode,omitzero"`
	// Runtime CLI fields not declared by SDK 0.3.346.
	SupportsThinkingOff bool `json:"supportsThinkingOff,omitzero"`
	Overflow            bool `json:"overflow,omitzero"`
}

// AccountInfo describes the signed-in account.
type AccountInfo struct {
	Email            string `json:"email,omitempty"`
	Organization     string `json:"organization,omitempty"`
	SubscriptionType string `json:"subscriptionType,omitempty"`
	TokenSource      string `json:"tokenSource,omitempty"`
	APIKeySource     string `json:"apiKeySource,omitempty"`
	// APIProvider is "firstParty", "bedrock", "vertex", "foundry",
	// "anthropicAws", "anthropicGoogleCloud", "mantle" or "gateway".
	APIProvider string `json:"apiProvider,omitempty"`
}

// ControlInterruptResponse is the success payload of an interrupt request.
type ControlInterruptResponse struct {
	// StillQueued lists the UUIDs of async user messages that survive the
	// interrupt and will run unless cancelled. Ignore unknown UUIDs.
	StillQueued []string `json:"still_queued"`
	// Cancelled lists the UUIDs the interrupt cancelled when the request set
	// cancel_queued.
	Cancelled []string `json:"cancelled,omitempty"`
}

// PermissionMode controls how Claude Code handles tool permission prompts.
type PermissionMode string

// [PermissionMode] values.
const (
	PermissionModeAcceptEdits       PermissionMode = "acceptEdits"
	PermissionModeAuto              PermissionMode = "auto"
	PermissionModeBypassPermissions PermissionMode = "bypassPermissions"
	PermissionModeDefault           PermissionMode = "default"
	PermissionModeDontAsk           PermissionMode = "dontAsk"
	PermissionModePlan              PermissionMode = "plan"
)

// ControlSetPermissionModeResponse is the success payload of a
// set_permission_mode request.
type ControlSetPermissionModeResponse struct {
	// Mode is the mode now in effect, which can differ from the requested
	// one. Hosts other than `claude -p` can leave it empty.
	Mode PermissionMode `json:"mode,omitempty"`
}

// ControlMcpStatusResponse is the success payload of an mcp_status request.
type ControlMcpStatusResponse struct {
	MCPServers []MCPServerStatus `json:"mcpServers"`
}

// MCPConnectionStatus is the connection state of an MCP server.
type MCPConnectionStatus string

// [MCPConnectionStatus] values.
const (
	MCPConnectionConnected MCPConnectionStatus = "connected"
	MCPConnectionDisabled  MCPConnectionStatus = "disabled"
	MCPConnectionFailed    MCPConnectionStatus = "failed"
	MCPConnectionNeedsAuth MCPConnectionStatus = "needs-auth"
	MCPConnectionPending   MCPConnectionStatus = "pending"
)

// MCPServerStatus reports one MCP server connection.
type MCPServerStatus struct {
	Name   string              `json:"name"`
	Status MCPConnectionStatus `json:"status"`
	// ServerInfo is set when connected.
	ServerInfo *MCPServerInfo `json:"serverInfo,omitzero"`
	// Error is set when Status is failed.
	Error string `json:"error,omitempty"`
	// Config is a stdio, sse, http, sdk or claudeai-proxy configuration.
	Config *MCPServerConfig `json:"config,omitzero"`
	// Scope is an open set, such as project, user, local, claudeai or managed.
	Scope string `json:"scope,omitempty"`
	// Source is sdk, plugin or the configuration scope. Key trust on it, not
	// on Name.
	Source string `json:"source,omitempty"`
	// Tools is set when connected.
	Tools []MCPServerTool `json:"tools,omitempty"`
}

// MCPServerInfo is the name and version an MCP server reports.
type MCPServerInfo struct {
	Name    string `json:"name"`
	Version string `json:"version"`
}

// MCPServerTool is a tool an MCP server provides.
type MCPServerTool struct {
	Name        string              `json:"name"`
	Description string              `json:"description,omitempty"`
	Annotations *MCPToolAnnotations `json:"annotations,omitzero"`
	// Meta holds the validated MCP Apps members of the tool's _meta: "ui" and
	// the deprecated "ui/resourceUri".
	Meta map[string]jsontext.Value `json:"_meta,omitempty"`
}

// MCPToolAnnotations are the MCP tool behavior hints. Nil means the server
// gave no hint.
type MCPToolAnnotations struct {
	ReadOnly    *bool `json:"readOnly,omitzero"`
	Destructive *bool `json:"destructive,omitzero"`
	OpenWorld   *bool `json:"openWorld,omitzero"`
}

// ControlGetContextUsageResponse is the success payload of a
// get_context_usage request.
type ControlGetContextUsageResponse struct {
	Categories           []ControlContextCategory   `json:"categories"`
	TotalTokens          int64                      `json:"totalTokens"`
	MaxTokens            int64                      `json:"maxTokens"`
	RawMaxTokens         int64                      `json:"rawMaxTokens"`
	Percentage           float64                    `json:"percentage"`
	GridRows             [][]ControlContextGridCell `json:"gridRows"`
	Model                string                     `json:"model"`
	MemoryFiles          []ContextMemoryFile        `json:"memoryFiles"`
	MCPTools             []ControlContextMCPTool    `json:"mcpTools"`
	MCPInstructions      []ControlContextServer     `json:"mcpInstructions,omitempty"`
	DeferredBuiltinTools []ControlContextBuiltin    `json:"deferredBuiltinTools,omitempty"`
	SystemTools          []ContextNamedTokens       `json:"systemTools,omitempty"`
	SystemPromptSections []ContextNamedTokens       `json:"systemPromptSections,omitempty"`
	Agents               []ControlContextAgent      `json:"agents"`
	SlashCommands        *ControlContextCommands    `json:"slashCommands,omitzero"`
	Skills               *ControlContextSkills      `json:"skills,omitzero"`
	AutoCompactThreshold int64                      `json:"autoCompactThreshold,omitzero"`
	IsAutoCompactEnabled bool                       `json:"isAutoCompactEnabled"`
	MessageBreakdown     *ControlContextMessages    `json:"messageBreakdown,omitzero"`
	// APIUsage is the last API response's usage; nil before the first one.
	APIUsage *ContextAPIUsage `json:"apiUsage"`
}

// ContextCategoryID identifies a context usage row. Treat unknown values as
// absent.
type ContextCategoryID string

// [ContextCategoryID] values.
const (
	ContextCategoryAutocompactBuffer   ContextCategoryID = "autocompact_buffer"
	ContextCategoryCompactBuffer       ContextCategoryID = "compact_buffer"
	ContextCategoryCustomAgents        ContextCategoryID = "custom_agents"
	ContextCategoryFreeSpace           ContextCategoryID = "free_space"
	ContextCategoryMCPInstructions     ContextCategoryID = "mcp_instructions"
	ContextCategoryMCPTools            ContextCategoryID = "mcp_tools"
	ContextCategoryMCPToolsDeferred    ContextCategoryID = "mcp_tools_deferred"
	ContextCategoryMemoryFiles         ContextCategoryID = "memory_files"
	ContextCategoryMessages            ContextCategoryID = "messages"
	ContextCategorySkills              ContextCategoryID = "skills"
	ContextCategorySystemPrompt        ContextCategoryID = "system_prompt"
	ContextCategorySystemTools         ContextCategoryID = "system_tools"
	ContextCategorySystemToolsDeferred ContextCategoryID = "system_tools_deferred"
)

// ContextCategoryKind classifies a context usage row.
type ContextCategoryKind string

// [ContextCategoryKind] values.
const (
	// ContextCategoryKindBuffer is the compaction reserve.
	ContextCategoryKindBuffer ContextCategoryKind = "buffer"
	// ContextCategoryKindDeferred is out-of-window tool schemas.
	ContextCategoryKindDeferred ContextCategoryKind = "deferred"
	// ContextCategoryKindFree is the remaining window.
	ContextCategoryKindFree ContextCategoryKind = "free"
	// ContextCategoryKindUsed is content occupying the window.
	ContextCategoryKindUsed ContextCategoryKind = "used"
)

// ControlContextCategory is one context usage row. Match rows on ID and
// classify them on Kind, never on Name.
type ControlContextCategory struct {
	ID         ContextCategoryID   `json:"id,omitempty"`
	Name       string              `json:"name"`
	Tokens     int64               `json:"tokens"`
	Color      string              `json:"color"`
	IsDeferred bool                `json:"isDeferred,omitzero"`
	Kind       ContextCategoryKind `json:"kind"`
}

// ControlContextGridCell is one square of the /context usage grid.
type ControlContextGridCell struct {
	Color        string  `json:"color"`
	IsFilled     bool    `json:"isFilled"`
	CategoryName string  `json:"categoryName"`
	Tokens       int64   `json:"tokens"`
	Percentage   float64 `json:"percentage"`
	// SquareFullness is the filled fraction of the square.
	SquareFullness float64 `json:"squareFullness"`
}

// ControlContextMCPTool reports schema tokens consumed by one MCP tool.
type ControlContextMCPTool struct {
	Name string `json:"name"`
	// ServerName is normalized.
	ServerName string `json:"serverName"`
	Tokens     int64  `json:"tokens"`
	IsLoaded   bool   `json:"isLoaded,omitzero"`
}

// ControlContextServer reports one MCP server's estimated share of the
// mcp_instructions row.
type ControlContextServer struct {
	// ServerName is as mcp_status reports it, not normalized.
	ServerName string `json:"serverName"`
	Tokens     int64  `json:"tokens"`
}

// ControlContextBuiltin reports schema tokens of one deferred built-in tool.
type ControlContextBuiltin struct {
	Name     string `json:"name"`
	Tokens   int64  `json:"tokens"`
	IsLoaded bool   `json:"isLoaded"`
}

// ContextNamedTokens reports tokens consumed by one named item.
type ContextNamedTokens struct {
	Name   string `json:"name"`
	Tokens int64  `json:"tokens"`
}

// ControlContextAgent reports tokens consumed by one custom agent definition.
type ControlContextAgent struct {
	AgentType string `json:"agentType"`
	Source    string `json:"source"`
	// PluginID is the providing plugin's name and marketplace.
	PluginID string `json:"pluginId,omitempty"`
	// Path is absolute on the machine the CLI runs on.
	Path   string `json:"path,omitempty"`
	Tokens int64  `json:"tokens"`
}

// ControlContextCommands reports tokens consumed by slash command listings.
type ControlContextCommands struct {
	TotalCommands    int64 `json:"totalCommands"`
	IncludedCommands int64 `json:"includedCommands"`
	Tokens           int64 `json:"tokens"`
}

// ControlContextSkills reports tokens consumed by skill listings.
type ControlContextSkills struct {
	TotalSkills      int64                 `json:"totalSkills"`
	IncludedSkills   int64                 `json:"includedSkills"`
	Tokens           int64                 `json:"tokens"`
	SkillFrontmatter []ControlContextSkill `json:"skillFrontmatter"`
}

// ControlContextSkill reports tokens consumed by one skill's frontmatter.
type ControlContextSkill struct {
	Name   string `json:"name"`
	Source string `json:"source"`
	// PluginName is not unique across marketplaces; PluginID is.
	PluginName string `json:"pluginName,omitempty"`
	PluginID   string `json:"pluginId,omitempty"`
	// Path is absolute on the machine the CLI runs on.
	Path   string `json:"path,omitempty"`
	Tokens int64  `json:"tokens"`
}

// ControlContextMessages splits the messages row by content type.
type ControlContextMessages struct {
	ToolCallTokens          int64                     `json:"toolCallTokens"`
	ToolResultTokens        int64                     `json:"toolResultTokens"`
	AttachmentTokens        int64                     `json:"attachmentTokens"`
	AssistantMessageTokens  int64                     `json:"assistantMessageTokens"`
	UserMessageTokens       int64                     `json:"userMessageTokens"`
	RedirectedContextTokens int64                     `json:"redirectedContextTokens"`
	UnattributedTokens      int64                     `json:"unattributedTokens"`
	ToolCallsByType         []ControlContextToolCalls `json:"toolCallsByType"`
	AttachmentsByType       []ContextNamedTokens      `json:"attachmentsByType"`
}

// ControlContextToolCalls reports tokens consumed by one tool's calls and
// results.
type ControlContextToolCalls struct {
	Name         string `json:"name"`
	CallTokens   int64  `json:"callTokens"`
	ResultTokens int64  `json:"resultTokens"`
}

// ContextAPIUsage is the token usage of an API response.
type ContextAPIUsage struct {
	InputTokens              int64 `json:"input_tokens"`
	OutputTokens             int64 `json:"output_tokens"`
	CacheCreationInputTokens int64 `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     int64 `json:"cache_read_input_tokens"`
}

// ControlGetUsageResponse is the success payload of a get_usage request. The
// SDK marks the shape experimental.
type ControlGetUsageResponse struct {
	Session SessionUsageReport `json:"session"`
	// SubscriptionType is "pro", "max", "team" or "enterprise"; nil for API
	// key and third-party provider sessions.
	SubscriptionType *string `json:"subscription_type"`
	// RateLimitsAvailable is false when plan rate limits do not apply;
	// RateLimits is then nil.
	RateLimitsAvailable bool            `json:"rate_limits_available"`
	RateLimits          *PlanRateLimits `json:"rate_limits"`
	// Behaviors is nil for non-subscriber sessions, when the scan fails or
	// when the request set skip_behaviors.
	Behaviors *UsageBehaviors `json:"behaviors"`
}

// PlanRateLimits reports claude.ai plan rate-limit windows.
type PlanRateLimits struct {
	FiveHour          *PlanRateLimitWindow `json:"five_hour,omitzero"`
	SevenDay          *PlanRateLimitWindow `json:"seven_day,omitzero"`
	SevenDayOAuthApps *PlanRateLimitWindow `json:"seven_day_oauth_apps,omitzero"`
	SevenDayOpus      *PlanRateLimitWindow `json:"seven_day_opus,omitzero"`
	SevenDaySonnet    *PlanRateLimitWindow `json:"seven_day_sonnet,omitzero"`
	// ModelScoped lists per-model weekly windows. Nil means unknown; empty
	// means the server listed none.
	ModelScoped []PlanModelRateLimit `json:"model_scoped,omitzero"`
	ExtraUsage  *ExtraUsageReport    `json:"extra_usage,omitzero"`
}

// PlanRateLimitWindow is the utilization of one rate-limit window.
type PlanRateLimitWindow struct {
	// Utilization is the percentage of the window used, 0-100. Use it to
	// tell whether the limit is reached.
	Utilization *float64 `json:"utilization"`
	// UtilizationPrecise is Utilization to one decimal, for display.
	UtilizationPrecise *float64 `json:"utilization_precise,omitzero"`
	// ResetsAt is an ISO 8601 timestamp.
	ResetsAt *string `json:"resets_at"`
}

// PlanModelRateLimit is the weekly rate-limit window of one model bucket.
type PlanModelRateLimit struct {
	// DisplayName is the server's label for the model bucket.
	DisplayName string `json:"display_name"`
	// Utilization is the percentage of the window used, 0-100.
	Utilization        *float64 `json:"utilization"`
	UtilizationPrecise *float64 `json:"utilization_precise,omitzero"`
	// ResetsAt is an ISO 8601 timestamp.
	ResetsAt *string `json:"resets_at"`
}

// UsageBehaviors attributes local usage from a scan of this machine's
// transcripts. It excludes other devices and claude.ai.
type UsageBehaviors struct {
	// Day covers the last 24 hours.
	Day UsageBehaviorWindow `json:"day"`
	// Week covers the last 7 days.
	Week UsageBehaviorWindow `json:"week"`
}

// UsageBehaviorWindow attributes local usage in one time window. Pct values
// are shares of the weighted local usage, 0-100.
type UsageBehaviorWindow struct {
	RequestCount int64 `json:"request_count"`
	SessionCount int64 `json:"session_count"`
	// Behaviors overlap; their percentages do not sum to 100.
	Behaviors []UsageBehavior `json:"behaviors"`
	// Recommendations is ordered by largest share first.
	Recommendations []UsageRecommendation `json:"recommendations,omitempty"`
	// Fix is nil when nothing can be fixed in the answering session.
	Fix        *UsageFix    `json:"fix,omitzero"`
	Agents     []UsageShare `json:"agents"`
	Skills     []UsageShare `json:"skills"`
	Plugins    []UsageShare `json:"plugins"`
	MCPServers []UsageShare `json:"mcp_servers"`
}

// UsageBehaviorKey identifies a usage behavior.
type UsageBehaviorKey string

// [UsageBehaviorKey] values.
const (
	UsageBehaviorAlwaysOnContext  UsageBehaviorKey = "always_on_context"
	UsageBehaviorCacheMiss        UsageBehaviorKey = "cache_miss"
	UsageBehaviorCron             UsageBehaviorKey = "cron"
	UsageBehaviorHighParallel     UsageBehaviorKey = "high_parallel"
	UsageBehaviorLargeToolResults UsageBehaviorKey = "large_tool_results"
	UsageBehaviorLongContext      UsageBehaviorKey = "long_context"
	UsageBehaviorMaxEffort        UsageBehaviorKey = "max_effort"
	UsageBehaviorSubagentHeavy    UsageBehaviorKey = "subagent_heavy"
	UsageBehaviorWorkflow         UsageBehaviorKey = "workflow"
)

// UsageBehavior is the share of local usage that exhibits one behavior.
type UsageBehavior struct {
	Key UsageBehaviorKey `json:"key"`
	Pct float64          `json:"pct"`
	// Count is the number of requests that exhibit the behavior.
	Count int64 `json:"count"`
}

// UsageRecommendation is a change worded for display.
type UsageRecommendation struct {
	// Key is a [UsageBehaviorKey], or "agent", "skill", "plugin" or
	// "mcp_server" for a named source.
	Key string  `json:"key"`
	Pct float64 `json:"pct"`
	// Title says what to do, verb first.
	Title  string `json:"title"`
	Detail string `json:"detail,omitempty"`
}

// UsageFix is what one "fix" action does.
type UsageFix struct {
	// Keys are the recommendations it covers.
	Keys []string `json:"keys"`
	// Messages are user messages to send in order at priority "later".
	Messages []string `json:"messages"`
}

// UsageShare is the share of local usage attributed to one named source.
type UsageShare struct {
	Name string  `json:"name"`
	Pct  float64 `json:"pct"`
}

// ControlGetTaskOutputResponse is the success payload of a get_task_output
// request.
type ControlGetTaskOutputResponse struct {
	// Output is the end of the output, at most 8 KiB, decoded as UTF-8 and
	// with escape sequences intact.
	Output     string `json:"output"`
	TotalBytes int64  `json:"total_bytes"`
	// Truncated is true when Output holds only the end of a longer output.
	Truncated bool `json:"truncated"`
}

// ControlReloadPluginsResponse is the success payload of a reload_plugins
// request.
type ControlReloadPluginsResponse struct {
	Commands   []CommandWire     `json:"commands"`
	Agents     []AgentInfo       `json:"agents"`
	Plugins    []LoadedPlugin    `json:"plugins"`
	MCPServers []MCPServerStatus `json:"mcpServers"`
	ErrorCount int64             `json:"error_count"`
	// Held is set when the request asked to hold on cache impact. True means
	// the reload was not applied and the lists describe the current session.
	Held *bool `json:"held,omitzero"`
	// CacheImpact is set only when Held is true.
	CacheImpact *PluginCacheImpact `json:"cache_impact,omitzero"`
}

// LoadedPlugin is a plugin loaded in the session.
type LoadedPlugin struct {
	Name   string `json:"name"`
	Path   string `json:"path"`
	Source string `json:"source,omitempty"`
	// Version is verbatim from the plugin manifest; validate before trusting.
	Version string `json:"version,omitempty"`
}

// LSPToolChange is how a reload would change the LSP tool. The may- forms
// mean the preview could not see the whole pending plugin set.
type LSPToolChange string

// [LSPToolChange] values.
const (
	LSPToolAdds      LSPToolChange = "adds"
	LSPToolMayAdd    LSPToolChange = "may-add"
	LSPToolMayRemove LSPToolChange = "may-remove"
	LSPToolRemoves   LSPToolChange = "removes"
)

// PluginCacheImpact is what a held plugin reload would change in the tool
// list.
type PluginCacheImpact struct {
	// MCPServersAdded and MCPServersRemoved hold plugin-authored
	// plugin:<plugin>:<server> names; validate before display.
	MCPServersAdded   []string `json:"mcp_servers_added"`
	MCPServersRemoved []string `json:"mcp_servers_removed"`
	// LSPToolChange is nil when the LSP tool is unaffected.
	LSPToolChange *LSPToolChange `json:"lsp_tool_change"`
}

// ControlReloadSkillsResponse is the success payload of a reload_skills
// request.
type ControlReloadSkillsResponse struct {
	Skills []CommandWire `json:"skills"`
}

// ControlReloadOutputStylesResponse is the success payload of a
// reload_output_styles request.
type ControlReloadOutputStylesResponse struct {
	// AvailableOutputStyles lists built-in and custom styles in initialize
	// response order.
	AvailableOutputStyles []string `json:"available_output_styles"`
}

// ControlMcpReadResourceResponse is the MCP resources/read result of an
// mcp_read_resource request. Its content is untrusted.
type ControlMcpReadResourceResponse struct {
	Contents []MCPResourceContent `json:"contents"`
}

// MCPResourceContent is one item of an MCP resource.
type MCPResourceContent struct {
	URI      string `json:"uri"`
	MimeType string `json:"mimeType,omitempty"`
	Text     string `json:"text,omitempty"`
	// Blob is the binary content, base64 on the wire.
	Blob []byte `json:"blob,omitempty"`
	// Meta is the item's _meta less CLI-reserved keys.
	Meta map[string]jsontext.Value `json:"_meta,omitempty"`
}

// ControlGetHooksListingResponse is the success payload of a
// get_hooks_listing request: the hooks the /hooks menu renders, with
// control characters revealed in display strings.
type ControlGetHooksListingResponse struct {
	// Events lists events with at least one hook, in lifecycle order.
	Events []HookListingEvent `json:"events"`
	// Hooks is ordered by event lifecycle, then matcher priority.
	Hooks []HookListingEntry `json:"hooks"`
	// EventCatalog lists every hook event in lifecycle order.
	EventCatalog []HookCatalogEvent `json:"eventCatalog"`
	Policy       HookListingPolicy  `json:"policy"`
	// SafeMode is set only under --safe-mode.
	SafeMode *HookListingSafeMode `json:"safeMode,omitzero"`
	// BareMode is set only under --bare or CLAUDE_CODE_SIMPLE.
	BareMode *HookListingBareMode `json:"bareMode,omitzero"`
	// Errors lists settings files skipped by the merge; their hooks neither
	// run nor appear.
	Errors []SettingsParseError `json:"errors,omitempty"`
}

// HookListingEvent is a hook event with at least one listed hook.
type HookListingEvent struct {
	Name HookEvent `json:"name"`
	// Summary is one line.
	Summary         string `json:"summary"`
	SupportsMatcher bool   `json:"supportsMatcher"`
	HookCount       int64  `json:"hookCount"`
}

// HookListingEntry is one listed hook.
type HookListingEntry struct {
	Event HookEvent `json:"event"`
	// Matcher is empty when the entry has none.
	Matcher string `json:"matcher"`
	// Source is the raw source name, such as userSettings, sessionHook or
	// pluginHook.
	Source      string `json:"source"`
	SourceLabel string `json:"sourceLabel"`
	PluginName  string `json:"pluginName,omitempty"`
	// Type is an open set, such as command, prompt, agent, http or mcp_tool.
	Type string `json:"type"`
	// DisplayText is the one-line row label: StatusMessage when set, else
	// CommandText.
	DisplayText string `json:"displayText"`
	// CommandText is the literal command, prompt or URL that runs.
	CommandText string `json:"commandText"`
	// ContentLabel labels CommandText, such as Command, Prompt or URL.
	ContentLabel     string         `json:"contentLabel"`
	Condition        string         `json:"condition,omitempty"`
	Timeout          base.DurationS `json:"timeout,omitzero"`
	StatusMessage    string         `json:"statusMessage,omitempty"`
	RunsOnce         bool           `json:"runsOnce,omitzero"`
	RunsInBackground bool           `json:"runsInBackground,omitzero"`
	// Disabled is true when the session's mode or policy keeps the hook from
	// running.
	Disabled bool `json:"disabled,omitzero"`
	// Editable is set only on rows from a settings file the session may
	// write.
	Editable *HookListingEditable `json:"editable,omitzero"`
}

// HookListingEditable is a hook entry as stored, without display escaping.
type HookListingEditable struct {
	// Matcher is empty when the entry has none.
	Matcher string                    `json:"matcher"`
	Config  map[string]jsontext.Value `json:"config"`
	// HeadersRedacted is true when HTTP header values are blanked. A replace
	// that sends no headers keeps the stored ones.
	HeadersRedacted bool `json:"headersRedacted,omitzero"`
}

// HookCatalogEvent describes a hook event for an add-hook form.
type HookCatalogEvent struct {
	Name            HookEvent `json:"name"`
	Summary         string    `json:"summary"`
	SupportsMatcher bool      `json:"supportsMatcher"`
}

// HookListingPolicy is the managed hook policy state.
type HookListingPolicy struct {
	// DisabledByPolicy is managed disableAllHooks: nothing runs.
	DisabledByPolicy bool `json:"disabledByPolicy"`
	// ManagedOnly is managed allowManagedHooksOnly: non-managed hooks are
	// blocked and managed hooks are not listed.
	ManagedOnly bool `json:"managedOnly"`
	// PluginOnly is managed strictPluginOnlyCustomization.
	PluginOnly bool `json:"pluginOnly"`
	// AllDisabled is the effective disableAllHooks from any source.
	AllDisabled bool `json:"allDisabled"`
	// PolicyHookCount counts hooks in managed settings.
	PolicyHookCount int64 `json:"policyHookCount"`
	// PolicyUnreadable is true when a managed settings source exists but
	// could not be read; hosts lock hook editing.
	PolicyUnreadable bool `json:"policyUnreadable,omitzero"`
}

// HookListingSafeMode reports hook state under --safe-mode.
type HookListingSafeMode struct {
	ManagedHooksStillApply bool `json:"managedHooksStillApply"`
	// ExitHint says how to leave safe mode.
	ExitHint string `json:"exitHint"`
}

// HookListingBareMode reports hook state under bare mode.
type HookListingBareMode struct {
	// ExitHint says how to leave bare mode.
	ExitHint string `json:"exitHint"`
}

// SettingsParseError is a settings file that failed to parse or validate.
// Claude Code skips the file and its rules.
type SettingsParseError struct {
	File string `json:"file,omitempty"`
	// Path is the dot-notation path to the bad field; empty for whole-file
	// errors.
	Path    string `json:"path"`
	Message string `json:"message"`
}

// ControlReadFileResponse is the success payload of a read_file request.
type ControlReadFileResponse struct {
	Contents  string `json:"contents"`
	AbsPath   string `json:"absPath"`
	Truncated bool   `json:"truncated,omitzero"`
	// Encoding is empty for UTF-8.
	Encoding FileEncoding `json:"encoding,omitempty"`
	// Lossy is set on UTF-8 answers. True means Contents has U+FFFD in place
	// of invalid bytes. Nil means unknown.
	Lossy *bool `json:"lossy,omitzero"`
}

// FileEncoding is the encoding of file contents.
type FileEncoding string

// [FileEncoding] values.
const (
	FileEncodingBase64 FileEncoding = "base64"
	FileEncodingUTF8   FileEncoding = "utf-8"
)

// ControlListPermissionRulesResponse is the success payload of a
// list_permission_rules request.
type ControlListPermissionRulesResponse struct {
	State PermissionRulesState `json:"state"`
}

// PermissionRulesState is the session's live permission rules, as
// /permissions lists them.
type PermissionRulesState struct {
	Rules                []PermissionRuleEntry          `json:"rules"`
	WorkspaceDirectories []PermissionWorkspaceDirectory `json:"workspaceDirectories"`
	OriginalCwd          string                         `json:"originalCwd"`
	// ManagedOnly is true when managed settings pin
	// allowManagedPermissionRulesOnly.
	ManagedOnly bool `json:"managedOnly"`
	// Errors lists skipped settings files; their rules are not listed.
	Errors []SettingsParseError `json:"errors,omitempty"`
	// Withheld is true when the answer was cut because the connection stores
	// its answers.
	Withheld bool `json:"withheld,omitzero"`
}

// PermissionRuleSource is where a permission rule comes from.
type PermissionRuleSource string

// [PermissionRuleSource] values.
const (
	PermissionRuleCLIArg          PermissionRuleSource = "cliArg"
	PermissionRuleCommand         PermissionRuleSource = "command"
	PermissionRuleFlagSettings    PermissionRuleSource = "flagSettings"
	PermissionRuleHostCredential  PermissionRuleSource = "hostCredential"
	PermissionRuleLocalSettings   PermissionRuleSource = "localSettings"
	PermissionRuleMCPMount        PermissionRuleSource = "mcpMount"
	PermissionRuleMCPServerPolicy PermissionRuleSource = "mcpServerPolicy"
	PermissionRulePolicySettings  PermissionRuleSource = "policySettings"
	PermissionRuleProjectSettings PermissionRuleSource = "projectSettings"
	PermissionRuleSession         PermissionRuleSource = "session"
	PermissionRuleToolsNarrowing  PermissionRuleSource = "toolsNarrowing"
	PermissionRuleUserSettings    PermissionRuleSource = "userSettings"
)

// PermissionRuleEditability is where a permission rule lives.
type PermissionRuleEditability string

// [PermissionRuleEditability] values.
const (
	// PermissionRulePersistent is saved in a settings file.
	PermissionRulePersistent PermissionRuleEditability = "persistent"
	// PermissionRuleReadonly is every other source.
	PermissionRuleReadonly PermissionRuleEditability = "readonly"
	// PermissionRuleSessionOnly is in memory for the rest of the session.
	PermissionRuleSessionOnly PermissionRuleEditability = "session"
)

// PermissionRuleEntry is one permission rule with its provenance.
type PermissionRuleEntry struct {
	Behavior PermissionBehavior   `json:"behavior"`
	Source   PermissionRuleSource `json:"source"`
	// Rule is the stored rule verbatim. It can carry invisible or control
	// characters; escape it at display.
	Rule string `json:"rule"`
	// Description is nil where the terminal shows no subtitle.
	Description *PermissionRuleDescription `json:"description,omitzero"`
	Editability PermissionRuleEditability  `json:"editability"`
	// NotInEffect is true for a non-policy rule that managed settings make
	// the session ignore.
	NotInEffect bool `json:"notInEffect,omitzero"`
}

// PermissionRuleDescription is the plain-language reading of a rule. Prefix
// and Suffix are fixed words; Emphasis is rule content to escape and render
// in bold.
type PermissionRuleDescription struct {
	Prefix   string `json:"prefix"`
	Emphasis string `json:"emphasis,omitempty"`
	Suffix   string `json:"suffix,omitempty"`
}

// PermissionWorkspaceDirectory is an additional working directory in the
// permission scope.
type PermissionWorkspaceDirectory struct {
	Path string `json:"path"`
	// Source is a settings source, "cliArg" or "session".
	Source string `json:"source"`
}

// ---------- keep alive / env vars ----------

// InputKeepAliveMsg is a heartbeat (type:"keep_alive").
type InputKeepAliveMsg struct {
	Type InputType `json:"type"` // [InputKeepAlive]
}

// InputUpdateEnvVarsMsg pushes env vars at runtime (type:"update_environment_variables").
type InputUpdateEnvVarsMsg struct {
	Type      InputType         `json:"type"` // [InputUpdateEnvVars]
	Variables map[string]string `json:"variables"`
}

// ---------- slash commands in -p mode ----------
//
// Slash commands can be sent as user message content (e.g. "/compact").
// In -p (print/headless) mode, only a subset is available:
//   - type="prompt" (skills like /review, /commit) — always intercepted
//   - type="local" with supportsNonInteractive=true — listed below
//
// Unrecognized commands (disabled or not in the filtered list) are passed
// through to the model as plain text, which typically fails with
// "Unknown skill: <name>".
//
// Available local commands in -p mode:
//   /compact       — shrink context (clear history, keep summary)
//   /context       — show context window usage breakdown
//   /cost          — show session cost (subscription users only)
//   /advisor       — configure advisor model (when available)
//   /release-notes — view changelog
//   /extra-usage   — extra usage info (subscription users only)
//
// Anthropic-internal only (USER_TYPE=ant):
//   /version       — print running version
//   /files         — list files in context
//   /heapdump      — dump JS heap (hidden)
//
// NOT available in -p mode (supportsNonInteractive=false or local-jsx):
//   /model, /clear, /config, /permissions, /help, /voice, /rewind,
//   /reload-plugins, /vim, /stickers, /install-slack-app, /bridge-kick
//
// For unavailable commands, use control request subtypes instead:
//   /model          → ControlSetModel
//   /reload-plugins → ControlReloadPlugins
//   (no equivalent for /clear — start a new session instead)

// ============================================================================
// Output types (received FROM the agent via stdout)
// ============================================================================

// OutputType is the top-level "type" discriminator for Claude Code stdout NDJSON.
type OutputType string

const (
	// Core message types (SDKMessageSchema).

	// OutputAssistant is a complete assistant turn with content blocks.
	OutputAssistant OutputType = "assistant"
	// OutputUser is an echoed user message (input or tool result).
	OutputUser OutputType = "user"
	// OutputResult is a terminal message with final status and usage.
	OutputResult OutputType = "result"
	// OutputSystem is a system event; dispatch further on [SystemSubtype].
	OutputSystem OutputType = "system"
	// OutputStreamEvent is a partial assistant message (streaming delta).
	OutputStreamEvent OutputType = "stream_event"
	// OutputRateLimitEvent is emitted when rate limit status transitions.
	OutputRateLimitEvent OutputType = "rate_limit_event"
	// OutputToolProgress reports elapsed time for a running tool.
	OutputToolProgress OutputType = "tool_progress"
	// OutputAuthStatus reports authentication state changes.
	OutputAuthStatus OutputType = "auth_status"
	// OutputToolUseSummary summarizes preceding tool calls.
	OutputToolUseSummary OutputType = "tool_use_summary"
	// OutputPromptSuggestion is a predicted next user prompt.
	OutputPromptSuggestion OutputType = "prompt_suggestion"
	// OutputConversationReset announces a replacement conversation ID.
	OutputConversationReset OutputType = "conversation_reset"
	// OutputCommandLifecycle reports the fate of a queued command. The
	// runtime CLI emits it; SDK 0.3.325 does not declare it.
	OutputCommandLifecycle OutputType = "command_lifecycle"
	// OutputActiveGoal reports the /goal Stop hook's verdict on the goal.
	OutputActiveGoal OutputType = "active_goal"

	// Control protocol types.

	// OutputControlRequest is a control request from Claude Code to the host.
	OutputControlRequest OutputType = "control_request"
	// OutputControlResponse is a response to a control request sent by the host.
	OutputControlResponse OutputType = "control_response"
	// OutputControlCancelRequest cancels a pending control request.
	OutputControlCancelRequest OutputType = "control_cancel_request"

	// Misc.

	// OutputKeepAlive is a heartbeat.
	OutputKeepAlive OutputType = "keep_alive"
)

// SystemSubtype is the "subtype" discriminator for type="system" messages.
type SystemSubtype string

const (
	// SystemInit is the first message in a session.
	SystemInit SystemSubtype = "init"
	// SystemTaskStarted signals a background subagent has started.
	SystemTaskStarted SystemSubtype = "task_started"
	// SystemTaskNotification signals a background subagent completed/failed/stopped.
	SystemTaskNotification SystemSubtype = "task_notification"
	// SystemTaskProgress reports progress of a background subagent.
	SystemTaskProgress SystemSubtype = "task_progress"
	// SystemTaskUpdated reports a patch to background subagent state.
	SystemTaskUpdated SystemSubtype = "task_updated"
	// SystemBackgroundTasksChanged reports the full live background task set.
	SystemBackgroundTasksChanged SystemSubtype = "background_tasks_changed"
	// SystemThinkingTokens reports incremental estimated thinking token usage.
	SystemThinkingTokens SystemSubtype = "thinking_tokens"
	// SystemTurnDuration reports per-turn duration, budget, and pending-work counts.
	SystemTurnDuration SystemSubtype = "turn_duration"
	// SystemCompactBoundary marks where context was compacted.
	SystemCompactBoundary SystemSubtype = "compact_boundary"
	// SystemStatus reports idle/running/requires_action transitions.
	SystemStatus SystemSubtype = "status"
	// SystemCommandsChanged reports the full available slash command set.
	SystemCommandsChanged SystemSubtype = "commands_changed"
	// SystemSessionStateChanged mirrors notifySessionStateChanged;
	// authoritative turn-over signal ("idle" fires after result is flushed).
	SystemSessionStateChanged SystemSubtype = "session_state_changed"
	// SystemAPIRetry is emitted when an API request fails with a retryable
	// error and will be retried after a delay.
	SystemAPIRetry SystemSubtype = "api_retry"
	// SystemLocalCommandOutput is output from a local slash command.
	SystemLocalCommandOutput SystemSubtype = "local_command_output"
	// SystemHookStarted signals a hook has started executing.
	SystemHookStarted SystemSubtype = "hook_started"
	// SystemHookProgress reports partial output from a running hook.
	SystemHookProgress SystemSubtype = "hook_progress"
	// SystemHookResponse reports a hook's final result.
	SystemHookResponse SystemSubtype = "hook_response"
	// SystemFilesPersisted reports files uploaded to cloud storage.
	SystemFilesPersisted SystemSubtype = "files_persisted"
	// SystemElicitationComplete signals an MCP URL-mode elicitation is done.
	SystemElicitationComplete SystemSubtype = "elicitation_complete"
	// SystemPostTurnSummary is a background summary emitted after each
	// assistant turn (summarizes_uuid points to the assistant message).
	SystemPostTurnSummary SystemSubtype = "post_turn_summary"
	// SystemModelRefusalFallback reports that Claude Code retried a refused
	// request with a fallback model.
	SystemModelRefusalFallback SystemSubtype = "model_refusal_fallback"
	// SystemModelRefusalNoFallback reports that Claude Code has no further
	// fallback after a model refusal.
	SystemModelRefusalNoFallback SystemSubtype = "model_refusal_no_fallback"
	// SystemVCSStateChanged reports a version-control state change.
	SystemVCSStateChanged SystemSubtype = "vcs_state_changed"
	// SystemControlRequestProgress reports progress for long-running control requests.
	SystemControlRequestProgress SystemSubtype = "control_request_progress"
	// SystemPluginInstall reports headless plugin installation progress.
	SystemPluginInstall SystemSubtype = "plugin_install"
	// SystemWorkerShuttingDown reports graceful worker teardown.
	SystemWorkerShuttingDown SystemSubtype = "worker_shutting_down"
	// SystemNotification is a loop-side text notification.
	SystemNotification SystemSubtype = "notification"
	// SystemMemoryRecall reports memories selected or synthesized for the turn.
	SystemMemoryRecall SystemSubtype = "memory_recall"
	// SystemPermissionDenied reports a tool call denied without a host prompt.
	SystemPermissionDenied SystemSubtype = "permission_denied"
	// SystemMirrorError reports a durable transcript mirror write failure.
	SystemMirrorError SystemSubtype = "mirror_error"
	// SystemInformational reports informational text from the agent loop.
	SystemInformational SystemSubtype = "informational"
	// SystemSessionWritesLost reports transcript or global config writes lost
	// to a full disk or quota.
	SystemSessionWritesLost SystemSubtype = "session_writes_lost"
	// SystemDevIntent reports the kind of app development the session shows.
	// The runtime CLI emits it; SDK 0.3.325 does not declare it.
	SystemDevIntent SystemSubtype = "dev_intent"
	// SystemCodeChangePublished reports a pull request or change the session
	// acted on. The runtime CLI emits it; SDK 0.3.325 does not declare it.
	SystemCodeChangePublished SystemSubtype = "code_change_published"
)

// ---------- envelope probe ----------

// OutputTypeProbe extracts the type discriminator from a Claude Code JSONL record.
type OutputTypeProbe struct {
	Type OutputType `json:"type"`
	// Subtype is untyped because its meaning varies by Type: [SystemSubtype] for
	// system messages, but free-form strings like "success" or "error_max_turns"
	// for result messages.
	Subtype string `json:"subtype"`
}

// NewOutputMsg returns a pointer to a new zero DTO for the stdout record
// that p identifies, or nil when this package does not type it. A system
// subtype with its own DTO gets that DTO; other known subtypes get
// [OutputSystemMsg]. control_response and keep_alive share the shape of their
// input counterparts.
func NewOutputMsg(p *OutputTypeProbe) any {
	switch p.Type {
	case OutputAssistant:
		return &OutputAssistantMsg{}
	case OutputUser:
		return &OutputUserMsg{}
	case OutputResult:
		return &OutputResultMsg{}
	case OutputSystem:
		return newSystemMsg(SystemSubtype(p.Subtype))
	case OutputStreamEvent:
		return &OutputStreamEventMsg{}
	case OutputRateLimitEvent:
		return &OutputRateLimitEventMsg{}
	case OutputToolProgress:
		return &OutputToolProgressMsg{}
	case OutputAuthStatus:
		return &OutputAuthStatusMsg{}
	case OutputToolUseSummary:
		return &OutputToolUseSummaryMsg{}
	case OutputPromptSuggestion:
		return &OutputPromptSuggestionMsg{}
	case OutputConversationReset:
		return &OutputConversationResetMsg{}
	case OutputCommandLifecycle:
		return &OutputCommandLifecycleMsg{}
	case OutputActiveGoal:
		return &OutputActiveGoalMsg{}
	case OutputControlRequest:
		return &OutputControlRequestMsg{}
	case OutputControlResponse:
		return &OutputControlResponseMsg{}
	case OutputControlCancelRequest:
		return &OutputControlCancelRequestMsg{}
	case OutputKeepAlive:
		return &InputKeepAliveMsg{}
	default:
		return nil
	}
}

func newSystemMsg(s SystemSubtype) any {
	switch s {
	case SystemInit:
		return &OutputInitMsg{}
	case SystemVCSStateChanged:
		return &OutputVCSStateChangedMsg{}
	case SystemDevIntent:
		return &OutputDevIntentMsg{}
	case SystemCodeChangePublished:
		return &OutputCodeChangePublishedMsg{}
	case SystemSessionWritesLost:
		return &OutputSessionWritesLostMsg{}
	case SystemSessionStateChanged:
		return &OutputSessionStateChangedMsg{}
	case SystemPostTurnSummary:
		return &OutputPostTurnSummaryMsg{}
	case SystemCommandsChanged:
		return &OutputCommandsChangedMsg{}
	case SystemTurnDuration:
		return &OutputTurnDurationMsg{}
	case SystemLocalCommandOutput:
		return &OutputLocalCommandOutputMsg{}
	case SystemHookStarted:
		return &OutputHookStartedMsg{}
	case SystemHookProgress:
		return &OutputHookProgressMsg{}
	case SystemHookResponse:
		return &OutputHookResponseMsg{}
	case SystemFilesPersisted:
		return &OutputFilesPersistedMsg{}
	case SystemElicitationComplete:
		return &OutputElicitationCompleteMsg{}
	case SystemTaskStarted, SystemTaskNotification, SystemTaskProgress, SystemTaskUpdated,
		SystemBackgroundTasksChanged, SystemThinkingTokens, SystemCompactBoundary, SystemStatus,
		SystemAPIRetry, SystemModelRefusalFallback, SystemModelRefusalNoFallback,
		SystemControlRequestProgress, SystemPluginInstall, SystemWorkerShuttingDown,
		SystemNotification, SystemMemoryRecall, SystemPermissionDenied, SystemMirrorError,
		SystemInformational:
		return &OutputSystemMsg{}
	default:
		return nil
	}
}

// OutputControlRequestMsg is a host control request emitted by Claude Code.
type OutputControlRequestMsg struct {
	Type      OutputType     `json:"type"` // [OutputControlRequest]
	RequestID string         `json:"request_id"`
	Request   jsontext.Value `json:"request"`
}

// DecodeCanUseTool decodes a can_use_tool control request.
func (m *OutputControlRequestMsg) DecodeCanUseTool() (ControlReqCanUseTool, error) {
	var out ControlReqCanUseTool
	if len(m.Request) == 0 {
		return out, errors.New("empty control request")
	}
	if err := json.Unmarshal(m.Request, &out); err != nil {
		return ControlReqCanUseTool{}, err
	}
	return out, nil
}

// ---------- system/init ----------

// OutputInitMsg is the wire representation of a system/init record.
type OutputInitMsg struct {
	Type      OutputType    `json:"type"`
	Subtype   SystemSubtype `json:"subtype"`
	Cwd       string        `json:"cwd"`
	SessionID string        `json:"session_id"`
	Tools     []string      `json:"tools"`
	Model     string        `json:"model"`
	Version   string        `json:"claude_code_version"`
	UUID      string        `json:"uuid"`
	Timestamp string        `json:"timestamp,omitempty"`

	Agents                 []string               `json:"agents,omitempty"`
	APIKeySource           string                 `json:"apiKeySource,omitempty"`
	FastModeState          string                 `json:"fast_mode_state,omitempty"`
	FastModeDisabledReason FastModeDisabledReason `json:"fast_mode_disabled_reason,omitempty"`
	MCPServers             []InitMCPServer        `json:"mcp_servers,omitempty"`
	OutputStyle            string                 `json:"output_style,omitempty"`
	PermissionMode         PermissionMode         `json:"permissionMode,omitempty"`
	Plugins                []InitPlugin           `json:"plugins,omitempty,omitzero"`
	Skills                 []string               `json:"skills,omitempty"`
	SlashCommands          []string               `json:"slash_commands,omitempty"`
	// TerminalSlashCommands is the subset of slash commands available in the
	// terminal UI (e.g. ["doctor", "color"]).
	TerminalSlashCommands []string        `json:"terminal_slash_commands,omitempty"`
	MessagingSocketPath   string          `json:"messaging_socket_path,omitempty"`
	Betas                 []string        `json:"betas,omitempty"`
	PluginErrors          []InitPluginErr `json:"plugin_errors,omitempty,omitzero"`
	PluginWarnings        []InitPluginErr `json:"plugin_warnings,omitempty,omitzero"`
	Capabilities          []string        `json:"capabilities,omitempty"`
	MemoryPaths           InitMemPaths    `json:"memory_paths,omitzero"`
	Effort                string          `json:"effort,omitempty"`

	AnalyticsDisabled       bool `json:"analytics_disabled,omitzero"`
	ProductFeedbackDisabled bool `json:"product_feedback_disabled,omitzero"`

	// AutoModeOffBy names what turned auto mode off, such as
	// "auto_mode_settings". Runtime CLI field not declared by SDK 0.3.346.
	AutoModeOffBy string `json:"auto_mode_off_by,omitempty"`
	// SandboxEnabled reports whether the CLI sandbox is active.
	// Runtime CLI field not declared by SDK 0.3.346.
	SandboxEnabled bool `json:"sandbox_enabled,omitzero"`
	// WrittenAt is when the CLI wrote the record. Runtime CLI field not
	// declared by SDK 0.3.346.
	WrittenAt string `json:"written_at,omitempty"`

	// ServedByAnthropic reports whether model requests go directly to
	// Anthropic's API. Nil means the CLI could not determine the route.
	// Runtime CLI field not declared by SDK 0.3.330.
	ServedByAnthropic *bool `json:"served_by_anthropic,omitzero"`

	// Runtime CLI init metadata not declared by SDK 0.3.287.
	PerTurnEffortActive bool   `json:"per_turn_effort_active,omitzero"`
	ViewMode            string `json:"view_mode,omitempty"`
	// Runtime CLI init metadata not declared by SDK 0.3.325.

	// OriginalCwd anchors file permission checks. Unlike Cwd it does not
	// follow the shell.
	OriginalCwd           string               `json:"original_cwd,omitempty"`
	AdditionalDirectories []string             `json:"additional_directories,omitempty"`
	ScratchpadPath        string               `json:"scratchpad_path,omitempty"`
	SyncedSkillsPath      string               `json:"synced_skills_path,omitempty"`
	PowerShellPath        string               `json:"powershell_path,omitempty"`
	WorkerEpoch           int                  `json:"worker_epoch,omitzero"`
	UltrathinkAvailable   bool                 `json:"ultrathink_available,omitzero"`
	UltrathinkTypedRaises bool                 `json:"ultrathink_typed_raises,omitzero"`
	FlagRestateNoop       bool                 `json:"flag_restate_noop,omitzero"`
	MCPServerErrors       []InitMCPServerError `json:"mcp_server_errors,omitempty"`
	ClientThinking        *InitClientThinking  `json:"client_thinking,omitzero"`
}

// InitMCPServerError is an MCP server configuration error in system/init.
type InitMCPServerError struct {
	Name    string `json:"name"`
	Type    string `json:"type"`
	Message string `json:"message"`
}

// InitClientThinking is the thinking configuration the host requested.
type InitClientThinking struct {
	// MaxThinkingTokens is nil when the host set no budget.
	MaxThinkingTokens *int64 `json:"max_thinking_tokens"`
	// ThinkingDisplay is "summarized", "omitted" or "highlights"; nil keeps
	// the default.
	ThinkingDisplay *string `json:"thinking_display"`
}

// InitMCPServer is an MCP server entry in the system/init message.
type InitMCPServer struct {
	Name   string `json:"name"`
	Status string `json:"status"`
	Source string `json:"source,omitempty"`
}

// InitPlugin is a plugin entry in the system/init message.
type InitPlugin struct {
	Name    string `json:"name"`
	Path    string `json:"path"`
	Source  string `json:"source"`
	Version string `json:"version,omitempty"`
}

// InitPluginErr is a plugin load error in the system/init message.
type InitPluginErr struct {
	Plugin      string          `json:"plugin"`
	Type        string          `json:"type"`
	Message     string          `json:"message"`
	Path        string          `json:"path,omitempty"`
	ManagedLock InitManagedLock `json:"managed_lock,omitzero"`
}

// InitManagedLock identifies the managed setting that pins a plugin.
type InitManagedLock struct {
	PluginEnabled bool   `json:"plugin_enabled"`
	Name          string `json:"name"`
	Marketplace   string `json:"marketplace,omitempty"`
}

// IsZero reports whether no managed lock was supplied.
func (m InitManagedLock) IsZero() bool { return m.Name == "" }

// InitMemPaths holds absolute directory paths for memory stores.
type InitMemPaths struct {
	Auto string `json:"auto,omitempty"`
	Team string `json:"team,omitempty"`
}

// FastModeDisabledReason explains why fast mode is unavailable.
type FastModeDisabledReason string

// Fast mode disabled reasons.
const (
	FastModeDisabledSDKOptInRequired FastModeDisabledReason = "sdk_opt_in_required"
)

// ---------- system (non-init) ----------

// OutputSystemMsg is the wire representation of a non-init system record.
type OutputSystemMsg struct {
	Type      OutputType    `json:"type"`
	Subtype   SystemSubtype `json:"subtype"`
	SessionID string        `json:"session_id"`
	UUID      string        `json:"uuid"`
	Timestamp string        `json:"timestamp,omitempty"`

	// task_started / task_progress / task_notification fields.
	Description  string `json:"description,omitempty"`
	SubagentType string `json:"subagent_type,omitempty"`
	TaskID       string `json:"task_id,omitempty"`
	// RunID distinguishes resumed runs; IDs for one task sort in run order.
	RunID          string            `json:"run_id,omitempty"`
	ParentTaskID   string            `json:"parent_task_id,omitempty"`
	TaskType       string            `json:"task_type,omitempty"`
	ToolUseID      string            `json:"tool_use_id,omitempty"`
	ToolName       string            `json:"tool_name,omitempty"`
	IsBackgrounded bool              `json:"is_backgrounded,omitzero"`
	LastToolName   string            `json:"last_tool_name,omitempty"`
	Status         string            `json:"status,omitempty"`
	UsageExtra     TaskUsageWire     `json:"usage,omitzero"`
	OutputFile     string            `json:"output_file,omitempty"`
	Summary        string            `json:"summary,omitempty"`
	Tasks          []TaskWire        `json:"tasks,omitempty"`
	SpawnDepth     int               `json:"spawn_depth,omitzero"`
	WorkflowName   string            `json:"workflow_name,omitempty"`
	SkipTranscript bool              `json:"skip_transcript,omitzero"`
	Ambient        bool              `json:"ambient,omitzero"`
	ResourceLinks  []MCPResourceLink `json:"resource_links,omitempty"`
	// SummaryIsReport marks a task summary delivered as the subagent's report.
	// Runtime CLI field not declared by SDK 0.3.330.
	SummaryIsReport bool `json:"summary_is_report,omitzero"`
	// OwnedBySubagent reports a task_started task launched by a subagent.
	// Runtime CLI field not declared by SDK 0.3.325.
	OwnedBySubagent bool `json:"owned_by_subagent,omitzero"`
	// Runtime CLI task fields not declared by SDK 0.3.346: a task_notification's
	// run duration and report message UUIDs, and whether a task_started agent
	// accepts SendMessage.
	TaskDuration       base.DurationMS `json:"duration_ms,omitzero"`
	ReportMessageUUIDs []string        `json:"report_message_uuids,omitempty"`
	AcceptsMessages    bool            `json:"accepts_messages,omitzero"`
	// Awaited marks a task the parent turn waits for; WaitingTaskIDs lists
	// them in background_tasks_changed.
	Awaited        bool     `json:"awaited,omitzero"`
	WaitingTaskIDs []string `json:"waiting_task_ids,omitempty"`
	// WakesOnMessage is as in [TaskWire].
	WakesOnMessage bool `json:"wakes_on_message,omitzero"`

	// api_retry fields.
	Attempt     int             `json:"attempt,omitzero"`
	MaxRetries  int             `json:"max_retries,omitzero"`
	RetryDelay  base.DurationMS `json:"retry_delay_ms,omitzero"`
	ErrorStatus int             `json:"error_status,omitzero"`
	Error       jsontext.Value  `json:"error,omitzero"`

	// Patch carries task completion state.
	Patch PatchWire `json:"patch,omitzero"`

	// model_refusal_fallback / model_refusal_no_fallback fields.
	Trigger                string   `json:"trigger,omitempty"`
	Direction              string   `json:"direction,omitempty"`
	OriginalModel          string   `json:"original_model,omitempty"`
	FallbackModel          string   `json:"fallback_model,omitempty"`
	RequestID              string   `json:"request_id,omitempty"`
	APIRefusalCategory     string   `json:"api_refusal_category,omitempty"`
	APIRefusalExplanation  string   `json:"api_refusal_explanation,omitempty"`
	RefusedUserMessageUUID string   `json:"refused_user_message_uuid,omitempty"`
	Content                string   `json:"content,omitempty"`
	Scope                  string   `json:"scope,omitempty"`
	RetractedMessageUUIDs  []string `json:"retracted_message_uuids,omitempty"`

	// Other optional fields.
	PermissionMode     PermissionMode      `json:"permissionMode,omitempty"`
	Commands           []CommandWire       `json:"commands,omitempty"`
	CompactMetadata    CompactMetadataWire `json:"compact_metadata,omitzero"`
	CompactResult      string              `json:"compact_result,omitempty"`
	CompactError       string              `json:"compact_error,omitempty"`
	CompactOutputChars int64               `json:"compact_output_chars,omitzero"`
	LogicalParentUUID  string              `json:"logical_parent_uuid,omitempty"`
	NoResponse         RetryNoResponse     `json:"no_response,omitzero"`
	UsageLimit         RetryUsageLimit     `json:"usage_limit,omitzero"`
	Prompt             jsontext.Value      `json:"prompt,omitzero"`
	Reason             string              `json:"reason,omitempty"`
	// Key names the transcript a [SystemMirrorError] failed to write.
	Key                 *SessionKey         `json:"key,omitzero"`
	Text                string              `json:"text,omitempty"`
	Priority            string              `json:"priority,omitempty"`
	Color               string              `json:"color,omitempty"`
	TimeoutMS           base.DurationMS     `json:"timeout_ms,omitzero"`
	Message             string              `json:"message,omitempty"`
	AgentID             string              `json:"agent_id,omitempty"`
	DecisionReasonType  string              `json:"decision_reason_type,omitempty"`
	DecisionReason      string              `json:"decision_reason,omitempty"`
	Level               string              `json:"level,omitempty"`
	PreventContinuation bool                `json:"prevent_continuation,omitzero"`
	Tag                 string              `json:"tag,omitempty"`
	Name                string              `json:"name,omitempty"`
	Mode                string              `json:"mode,omitempty"`
	Memories            []MemoryRecallEntry `json:"memories,omitempty"`

	// vcs_state_changed and dev_intent fields. Kind holds a [VCSStateKind] or a
	// [DevIntentKind] depending on Subtype; dev_intent puts its [DevIntentTrigger]
	// in Trigger.
	VCSKind VCSStateKind `json:"kind,omitempty"`
	Branch  string       `json:"branch,omitempty"`
	Cwd     string       `json:"cwd,omitempty"`

	// session_writes_lost fields.
	ErrorCode            WritesLostErrorCode `json:"error_code,omitempty"`
	Lost                 []WritesLostKind    `json:"lost,omitempty"`
	TranscriptSessionIDs []string            `json:"transcript_session_ids,omitempty"`

	// thinking_tokens fields.
	EstimatedTokens      int64 `json:"estimated_tokens,omitzero"`
	EstimatedTokensDelta int64 `json:"estimated_tokens_delta,omitzero"`

	// WrittenAt is when the CLI wrote the record. Runtime CLI field not
	// declared by SDK 0.3.346.
	WrittenAt string `json:"written_at,omitempty"`
}

// SessionKey names a session transcript in a session store.
type SessionKey struct {
	ProjectKey string `json:"projectKey"`
	SessionID  string `json:"sessionId"`
	// Subpath names a subagent transcript within the session.
	Subpath string `json:"subpath,omitempty"`
}

// OutputVCSStateChangedMsg reports a version-control state change.
type OutputVCSStateChangedMsg struct {
	Type      OutputType    `json:"type"`    // [OutputSystem]
	Subtype   SystemSubtype `json:"subtype"` // [SystemVCSStateChanged]
	Kind      VCSStateKind  `json:"kind"`
	Branch    string        `json:"branch"`
	Cwd       string        `json:"cwd"`
	UUID      string        `json:"uuid"`
	SessionID string        `json:"session_id"`
	// WrittenAt is when the CLI wrote the record. Runtime CLI field not
	// declared by SDK 0.3.346.
	WrittenAt string `json:"written_at,omitempty"`
}

// OutputDevIntentMsg reports the kind of app development a session shows.
// The runtime CLI emits it; SDK 0.3.325 does not declare it.
type OutputDevIntentMsg struct {
	Type      OutputType       `json:"type"`    // [OutputSystem]
	Subtype   SystemSubtype    `json:"subtype"` // [SystemDevIntent]
	Kind      DevIntentKind    `json:"kind"`
	Trigger   DevIntentTrigger `json:"trigger,omitempty"`
	UUID      string           `json:"uuid"`
	SessionID string           `json:"session_id"`
	// WrittenAt is when the CLI wrote the record. Runtime CLI field not
	// declared by SDK 0.3.346.
	WrittenAt string `json:"written_at,omitempty"`
}

// DevIntentKind is the kind of development a dev_intent message reports.
type DevIntentKind string

// Dev intent kinds.
const (
	DevIntentAndroidApp DevIntentKind = "android_app"
	DevIntentIOSApp     DevIntentKind = "ios_app"
)

// DevIntentTrigger is the evidence behind a dev_intent message.
type DevIntentTrigger string

// Dev intent triggers.
const (
	DevIntentAndroidCommand  DevIntentTrigger = "android_command"
	DevIntentAndroidImport   DevIntentTrigger = "android_import"
	DevIntentAndroidManifest DevIntentTrigger = "android_manifest"
	DevIntentGradlePlugin    DevIntentTrigger = "gradle_plugin"
	DevIntentIOSCommand      DevIntentTrigger = "ios_command"
	DevIntentJavaEdit        DevIntentTrigger = "java_edit"
	DevIntentKotlinEdit      DevIntentTrigger = "kotlin_edit"
	DevIntentProjectScan     DevIntentTrigger = "project_scan"
	DevIntentSwiftEdit       DevIntentTrigger = "swift_edit"
	DevIntentUIKitImport     DevIntentTrigger = "uikit_import"
	DevIntentXcodeProject    DevIntentTrigger = "xcode_project"
)

// OutputCodeChangePublishedMsg reports a pull request, merge request or
// review change the session acted on. The runtime CLI emits it; SDK 0.3.325
// does not declare it.
type OutputCodeChangePublishedMsg struct {
	Type    OutputType    `json:"type"`    // [OutputSystem]
	Subtype SystemSubtype `json:"subtype"` // [SystemCodeChangePublished]
	// Provider is the forge derived from URL, e.g. "github", "gitlab" or
	// "gerrit".
	Provider   string           `json:"provider"`
	URL        string           `json:"url"`
	Repo       string           `json:"repo"`
	Identifier string           `json:"identifier"`
	Action     CodeChangeAction `json:"action,omitempty"`
	Branch     string           `json:"branch,omitempty"`
	UUID       string           `json:"uuid"`
	SessionID  string           `json:"session_id"`
}

// CodeChangeAction is what the session did to a published code change.
type CodeChangeAction string

// Code change actions.
const (
	CodeChangeAutoMergeDisabled CodeChangeAction = "auto-merge-disabled"
	CodeChangeAutoMergeEnabled  CodeChangeAction = "auto-merge-enabled"
	CodeChangeCheckedOut        CodeChangeAction = "checked-out"
	CodeChangeClosed            CodeChangeAction = "closed"
	CodeChangeCommented         CodeChangeAction = "commented"
	CodeChangeCreated           CodeChangeAction = "created"
	CodeChangeDraft             CodeChangeAction = "draft"
	CodeChangeEdited            CodeChangeAction = "edited"
	CodeChangeMerged            CodeChangeAction = "merged"
	CodeChangePushed            CodeChangeAction = "pushed"
	CodeChangeReady             CodeChangeAction = "ready"
	CodeChangeReopened          CodeChangeAction = "reopened"
	CodeChangeStarted           CodeChangeAction = "started"
)

// OutputSessionWritesLostMsg reports transcript or global config writes the
// CLI could not save. Sent at most once, as the CLI exits with status 0.
type OutputSessionWritesLostMsg struct {
	Type                 OutputType          `json:"type"`    // [OutputSystem]
	Subtype              SystemSubtype       `json:"subtype"` // [SystemSessionWritesLost]
	ErrorCode            WritesLostErrorCode `json:"error_code"`
	Lost                 []WritesLostKind    `json:"lost"`
	TranscriptSessionIDs []string            `json:"transcript_session_ids,omitempty"`
	UUID                 string              `json:"uuid"`
	SessionID            string              `json:"session_id"`
}

// WritesLostErrorCode is why session writes failed.
type WritesLostErrorCode string

// Session writes lost error codes.
const (
	WritesLostEDQUOT WritesLostErrorCode = "EDQUOT"
	WritesLostENOSPC WritesLostErrorCode = "ENOSPC"
)

// WritesLostKind is what a session_writes_lost message did not save.
type WritesLostKind string

// Session writes lost kinds.
const (
	WritesLostGlobalConfig WritesLostKind = "global_config"
	WritesLostTranscript   WritesLostKind = "transcript"
)

// VCSStateKind identifies the version-control state change.
type VCSStateKind string

// VCS state change kinds.
const (
	VCSStateCommit VCSStateKind = "commit"
)

// PatchWire is the patch object on task system messages.
type PatchWire struct {
	Status         TaskPatchStatus `json:"status,omitempty"`
	Description    string          `json:"description,omitempty"`
	EndTime        base.TimeMS     `json:"end_time,omitzero"`
	TotalPausedMS  base.DurationMS `json:"total_paused_ms,omitzero"`
	Error          string          `json:"error,omitempty"`
	IsBackgrounded bool            `json:"is_backgrounded,omitzero"`
}

// TaskPatchStatus is the status field in task_updated patch objects.
type TaskPatchStatus string

// [TaskPatchStatus] values.
const (
	TaskPatchStatusCompleted TaskPatchStatus = "completed"
	TaskPatchStatusPending   TaskPatchStatus = "pending"
	TaskPatchStatusRunning   TaskPatchStatus = "running"
	TaskPatchStatusFailed    TaskPatchStatus = "failed"
	TaskPatchStatusKilled    TaskPatchStatus = "killed"
	TaskPatchStatusPaused    TaskPatchStatus = "paused"
)

// CompactMetadataWire is the compact_metadata object on compact_boundary system messages.
type CompactMetadataWire struct {
	Trigger    string `json:"trigger"`
	PreTokens  int    `json:"pre_tokens"`
	PostTokens int    `json:"post_tokens,omitzero"`
	// CumulativeDroppedTokens totals the context tokens every compaction so
	// far removed. Runtime CLI field not declared by SDK 0.3.325.
	CumulativeDroppedTokens int             `json:"cumulative_dropped_tokens,omitzero"`
	Duration                base.DurationMS `json:"duration_ms,omitzero"`
	// Runtime CLI fields not declared by SDK 0.3.325.
	UserContext                    string                       `json:"user_context,omitempty"`
	MessagesSummarized             int                          `json:"messages_summarized,omitzero"`
	Precomputed                    bool                         `json:"precomputed,omitzero"`
	PreCompactDiscoveredTools      []string                     `json:"pre_compact_discovered_tools,omitempty"`
	PreCompactArtifactReadVersions []CompactArtifactReadVersion `json:"pre_compact_artifact_read_versions,omitempty"`
	PreservedSegment               CompactPreservedSegment      `json:"preserved_segment,omitzero"`
	PreservedMessages              CompactPreservedMessages     `json:"preserved_messages,omitzero"`
}

// CompactArtifactReadVersion is an artifact version read before compaction.
type CompactArtifactReadVersion struct {
	Slug string `json:"slug"`
	Ver  string `json:"ver"`
}

// CompactPreservedSegment identifies a preserved linked transcript segment.
type CompactPreservedSegment struct {
	HeadUUID   string `json:"head_uuid"`
	AnchorUUID string `json:"anchor_uuid"`
	TailUUID   string `json:"tail_uuid"`
}

// IsZero reports whether no preserved segment was supplied.
func (c CompactPreservedSegment) IsZero() bool { return c.HeadUUID == "" }

// CompactPreservedMessages identifies explicitly preserved transcript messages.
type CompactPreservedMessages struct {
	AnchorUUID string   `json:"anchor_uuid"`
	UUIDs      []string `json:"uuids"`
	AllUUIDs   []string `json:"all_uuids,omitempty"`
}

// IsZero reports whether no preserved messages were supplied.
func (c CompactPreservedMessages) IsZero() bool { return c.AnchorUUID == "" }

// RetryNoResponse describes a retry caused by a first-byte timeout.
type RetryNoResponse struct {
	WaitedMS    base.DurationMS `json:"waited_ms"`
	RetryWaitMS base.DurationMS `json:"retry_wait_ms"`
}

// IsZero reports whether no first-byte timeout information was supplied.
func (r RetryNoResponse) IsZero() bool { return r.WaitedMS == 0 && r.RetryWaitMS == 0 }

// RetryUsageLimit describes a retry that waits for the account's usage limit to
// reset. One wait lasts at most six hours, so a retry can come before ResetsAt.
type RetryUsageLimit struct {
	// RateLimitType is empty when the API named no limit.
	RateLimitType RateLimitType `json:"rate_limit_type,omitempty"`
	ResetsAt      float64       `json:"resets_at"` // Unix seconds.
}

// TaskUsageWire is the usage object on task_progress/task_notification system messages.
type TaskUsageWire struct {
	TotalTokens int             `json:"total_tokens"`
	ToolUses    int             `json:"tool_uses"`
	Duration    base.DurationMS `json:"duration_ms"`
}

// TaskWire is one entry in a background_tasks_changed system message.
type TaskWire struct {
	TaskID       string `json:"task_id"`
	RunID        string `json:"run_id,omitempty"`
	ParentTaskID string `json:"parent_task_id,omitempty"`
	SubagentType string `json:"subagent_type,omitempty"`
	TaskType     string `json:"task_type"`
	Description  string `json:"description"`
	Ambient      bool   `json:"ambient,omitzero"`
	// Runtime CLI fields not declared by SDK 0.3.346.
	StartTime       base.TimeMS `json:"start_time,omitzero"`
	AcceptsMessages bool        `json:"accepts_messages,omitzero"`
	Awaited         bool        `json:"awaited,omitzero"`
	// WakesOnMessage is a runtime CLI field not declared by SDK 0.3.358. Logs
	// carry it on local_agent tasks that also set AcceptsMessages.
	WakesOnMessage bool `json:"wakes_on_message,omitzero"`
}

// MCPResourceLink is a file-like resource returned by an MCP task.
type MCPResourceLink struct {
	URI         string                    `json:"uri"`
	Name        string                    `json:"name"`
	Title       string                    `json:"title,omitempty"`
	Description string                    `json:"description,omitempty"`
	MimeType    string                    `json:"mimeType,omitempty"`
	Size        int64                     `json:"size,omitzero"`
	Annotations map[string]jsontext.Value `json:"annotations,omitempty"`
}

// MemoryRecallEntry is one memory surfaced by a memory_recall event.
type MemoryRecallEntry struct {
	Path    string `json:"path"`
	Scope   string `json:"scope"`
	Content string `json:"content,omitempty"`
}

// CommandWire is one entry in a commands_changed system message.
type CommandWire struct {
	Name         string   `json:"name"`
	Description  string   `json:"description"`
	ArgumentHint string   `json:"argumentHint"`
	Aliases      []string `json:"aliases,omitempty"`
	Builtin      bool     `json:"builtin,omitzero"`
	Plugin       string   `json:"plugin,omitempty"`
	// Runtime CLI fields not declared by SDK 0.3.346. DescriptionEnding is
	// the source suffix of Description, such as " (user)".
	DescriptionEnding string `json:"descriptionEnding,omitempty"`
	MenuDescription   string `json:"menuDescription,omitempty"`
	HostLineRunsOwn   bool   `json:"hostLineRunsOwn,omitzero"`
	// Source is where the command comes from, such as "project", "synced", or
	// "workflow". Runtime CLI field not declared by SDK 0.3.358.
	Source string `json:"source,omitempty"`
}

// ---------- assistant ----------

// OutputAssistantMsg is the wire representation of an assistant record.
type OutputAssistantMsg struct {
	Type                          OutputType                `json:"type"`
	SessionID                     string                    `json:"session_id"`
	UUID                          string                    `json:"uuid"`
	Timestamp                     string                    `json:"timestamp,omitempty"`
	Message                       AssistantMessageBody      `json:"message"`
	ParentToolUseID               string                    `json:"parent_tool_use_id"`
	Error                         AssistantMessageError     `json:"error,omitempty"`
	RequestID                     string                    `json:"request_id,omitempty"`
	AgentID                       string                    `json:"agent_id,omitempty"`
	SubagentType                  string                    `json:"subagent_type,omitempty"`
	TaskDescription               string                    `json:"task_description,omitempty"`
	WireToolInputs                map[string]jsontext.Value `json:"wire_tool_inputs,omitempty"`
	WireIngestContext             map[string]jsontext.Value `json:"wire_ingest_context,omitempty"`
	IsAPIErrorMessage             bool                      `json:"is_api_error_message,omitzero"`
	UserMessageUUID               string                    `json:"user_message_uuid,omitempty"`
	UserMessageUUIDs              []string                  `json:"user_message_uuids,omitempty"`
	ResumeReason                  string                    `json:"resume_reason,omitempty"`
	ResumedFromIncompleteThinking bool                      `json:"resumed_from_incomplete_thinking,omitzero"`
	Supersedes                    []string                  `json:"supersedes,omitempty"`
	Aborted                       bool                      `json:"aborted,omitzero"`
	ContextUsage                  ContextUsage              `json:"context_usage,omitzero"`
	ThinkingDurationMS            int64                     `json:"thinking_duration_ms,omitzero"`
	UsageReport                   *UsageReport              `json:"usage_report,omitzero"`
	// Runtime CLI metadata not declared by SDK 0.3.310.
	ThinkingDisplay       string            `json:"thinking_display,omitempty"` // Observed runtime value: "updates".
	NarrationBlockIndexes []int             `json:"narration_block_indexes,omitempty"`
	ToolUseMeta           []ToolUseMetadata `json:"tool_use_meta,omitempty"`
	APIErrorStatus        int               `json:"api_error_status,omitzero"`
	APIError              string            `json:"api_error,omitempty"`
	APIErrorOrigin        string            `json:"api_error_origin,omitempty"`
	APIErrorParams        APIErrorParams    `json:"api_error_params,omitzero"`
	// APIErrorType is the API error's type, such as "rate_limit_error".
	// Runtime CLI field not declared by SDK 0.3.346.
	APIErrorType string `json:"api_error_type,omitempty"`
}

// APIErrorParams contains structured details for a synthetic API error message.
type APIErrorParams struct {
	RateLimitInfo RateLimitInfo `json:"rate_limit_info,omitzero"`
	// LoginExpired reports that the OAuth login expired. Runtime CLI field not
	// declared by SDK 0.3.346.
	LoginExpired bool `json:"login_expired,omitzero"`
}

// UsageReport reports session usage and the server's current plan meters.
type UsageReport struct {
	Session    SessionUsageReport `json:"session"`
	RateLimits *UsageRateLimits   `json:"rate_limits"`
}

// SessionUsageReport reports accumulated costs and edits in the current session.
type SessionUsageReport struct {
	TotalCostUSD      float64                    `json:"total_cost_usd"`
	TotalAPIDuration  base.DurationMS            `json:"total_api_duration_ms"`
	TotalDuration     base.DurationMS            `json:"total_duration_ms"`
	TotalLinesAdded   int64                      `json:"total_lines_added"`
	TotalLinesRemoved int64                      `json:"total_lines_removed"`
	ModelUsage        map[string]ModelUsageEntry `json:"model_usage"`
}

// UsageRateLimits preserves the server's meter order and extra-usage spend.
type UsageRateLimits struct {
	Limits     []UsageLimit      `json:"limits"`
	ExtraUsage *ExtraUsageReport `json:"extra_usage,omitzero"`
}

// UsageLimit is a server-supplied plan meter. Kind, group and severity are open sets.
type UsageLimit struct {
	Kind     string           `json:"kind"`
	Group    string           `json:"group"`
	Percent  float64          `json:"percent"`
	ResetsAt *string          `json:"resets_at"`
	Scope    *UsageLimitScope `json:"scope,omitzero"`
	Severity string           `json:"severity"`
	IsActive bool             `json:"is_active"`
}

// UsageLimitScope identifies the model or surface to which a meter applies.
type UsageLimitScope struct {
	Model   *UsageLimitLabel `json:"model,omitzero"`
	Surface *UsageLimitLabel `json:"surface,omitzero"`
}

// UsageLimitLabel is the server's display label for a meter scope.
type UsageLimitLabel struct {
	DisplayName string `json:"display_name"`
}

// ExtraUsageReport reports overage spend in minor units of Currency.
type ExtraUsageReport struct {
	IsEnabled    bool     `json:"is_enabled"`
	MonthlyLimit *float64 `json:"monthly_limit"`
	UsedCredits  *float64 `json:"used_credits"`
	Utilization  *float64 `json:"utilization"`
	Currency     *string  `json:"currency,omitzero"`
}

// ToolUseMetadata supplies the runtime CLI's display name for a tool call.
type ToolUseMetadata struct {
	ID          string `json:"id"`
	DisplayName string `json:"display_name"`
	// Runtime CLI fields not declared by SDK 0.3.325.
	ServerDisplayName string `json:"server_display_name,omitempty"`
	IconURL           string `json:"icon_url,omitempty"`
	ServerID          string `json:"server_id,omitempty"`
	ServerIDStamp     string `json:"server_id_stamp,omitempty"`
	ToolName          string `json:"tool_name,omitempty"`
	ArtifactPublish   bool   `json:"artifact_publish,omitzero"`
}

// AssistantMessageError classifies a synthetic assistant API error.
type AssistantMessageError string

// Assistant message error values.
const (
	AssistantErrorAuthenticationFailed AssistantMessageError = "authentication_failed"
	AssistantErrorOAuthOrgNotAllowed   AssistantMessageError = "oauth_org_not_allowed"
	AssistantErrorAccountOnHold        AssistantMessageError = "account_on_hold"
	AssistantErrorVerificationRequired AssistantMessageError = "verification_required"
	AssistantErrorBilling              AssistantMessageError = "billing_error"
	AssistantErrorRateLimit            AssistantMessageError = "rate_limit"
	AssistantErrorOverloaded           AssistantMessageError = "overloaded"
	AssistantErrorInvalidRequest       AssistantMessageError = "invalid_request"
	AssistantErrorModelNotFound        AssistantMessageError = "model_not_found"
	AssistantErrorServer               AssistantMessageError = "server_error"
	AssistantErrorUnknown              AssistantMessageError = "unknown"
	AssistantErrorMaxOutputTokens      AssistantMessageError = "max_output_tokens"
	AssistantErrorCloudCredential      AssistantMessageError = "cloud_credential_error"
)

// ContextUsage is the structured form of Claude Code's /context report.
type ContextUsage struct {
	Model        string                 `json:"model"`
	TotalTokens  int64                  `json:"total_tokens"`
	RawMaxTokens int64                  `json:"raw_max_tokens"`
	Percentage   float64                `json:"percentage"`
	OverLimit    ContextOverLimit       `json:"over_limit,omitzero"`
	Categories   []ContextUsageCategory `json:"categories"`
	MCPTools     []ContextMCPTool       `json:"mcp_tools"`
	MemoryFiles  []ContextMemoryFile    `json:"memory_files"`
	Agents       []ContextAgent         `json:"agents"`
	Skills       []ContextSkill         `json:"skills,omitempty"`
}

// IsZero reports whether c contains no context report.
func (c *ContextUsage) IsZero() bool { return c.Model == "" }

// ContextOverLimit describes context usage beyond the resolved window.
type ContextOverLimit struct {
	TokensOver int64  `json:"tokens_over"`
	Kind       string `json:"kind"`
}

// IsZero reports whether no over-limit state was supplied.
func (c ContextOverLimit) IsZero() bool { return c.Kind == "" }

// ContextUsageCategory is one context usage breakdown row.
type ContextUsageCategory struct {
	Name   string `json:"name"`
	Tokens int64  `json:"tokens"`
	Kind   string `json:"kind"`
}

// ContextMCPTool reports schema tokens consumed by one MCP tool.
type ContextMCPTool struct {
	Name       string `json:"name"`
	ServerName string `json:"server_name"`
	Tokens     int64  `json:"tokens"`
}

// ContextMemoryFile reports tokens consumed by one memory file.
type ContextMemoryFile struct {
	Path   string `json:"path"`
	Type   string `json:"type"`
	Tokens int64  `json:"tokens"`
}

// ContextAgent reports tokens consumed by one custom agent definition.
type ContextAgent struct {
	AgentType string `json:"agent_type"`
	Source    string `json:"source"`
	Tokens    int64  `json:"tokens"`
}

// ContextSkill reports tokens consumed by one skill.
type ContextSkill struct {
	Name       string `json:"name"`
	Source     string `json:"source"`
	PluginName string `json:"plugin_name,omitempty"`
	Tokens     int64  `json:"tokens"`
}

// AssistantMessageBody is the inner message object within an assistant record.
type AssistantMessageBody struct {
	ID           string                       `json:"id"`
	Type         string                       `json:"type,omitempty"`
	Role         Role                         `json:"role"`
	Model        string                       `json:"model"`
	Content      []OutputContentBlock         `json:"content"`
	Usage        MsgUsage                     `json:"usage"`
	StopReason   string                       `json:"stop_reason"`
	StopSequence string                       `json:"stop_sequence"`
	StopDetails  anthropic.RefusalStopDetails `json:"stop_details,omitzero"`

	Container            Container             `json:"container,omitzero"`
	ContextManagement    ContextManagement     `json:"context_management,omitzero"`
	Diagnostics          Diagnostics           `json:"diagnostics,omitzero"`
	InputTransformations []InputTransformation `json:"input_transformations,omitzero"`
}

// InputTransformation describes a server-side change to a request's thinking blocks.
type InputTransformation struct {
	Path   string                    `json:"path"`
	Reason InputTransformationReason `json:"reason"`
	Type   InputTransformationType   `json:"type"`
}

// InputTransformationType identifies the change to a thinking block.
type InputTransformationType string

// Input transformation types.
const (
	InputTransformationThinkingDropped         InputTransformationType = "thinking_dropped"
	InputTransformationThinkingMismatchAllowed InputTransformationType = "thinking_mismatch_allowed"
)

// InputTransformationReason identifies the binding check that failed.
type InputTransformationReason string

// Input transformation reasons.
const (
	InputTransformationEndUserBindingMismatch      InputTransformationReason = "end_user_binding_mismatch"
	InputTransformationModelBindingMismatch        InputTransformationReason = "model_binding_mismatch"
	InputTransformationOrganizationBindingMismatch InputTransformationReason = "organization_binding_mismatch"
	InputTransformationPrefixBindingMismatch       InputTransformationReason = "prefix_binding_mismatch"
)

// ContentBlockStart is the content_block field in a content_block_start streaming event.
type ContentBlockStart struct {
	Type      string                    `json:"type"`
	Text      string                    `json:"text,omitempty"`
	ID        string                    `json:"id,omitempty"`
	Name      string                    `json:"name,omitempty"`
	Input     map[string]jsontext.Value `json:"input,omitempty"`
	Thinking  string                    `json:"thinking,omitempty"`
	Signature []byte                    `json:"signature,omitempty"`
	Caller    anthropic.Caller          `json:"caller,omitzero"`
	From      FallbackModelRef          `json:"from,omitzero"`
	To        FallbackModelRef          `json:"to,omitzero"`
}

// OutputContentBlock is a single content block inside an assistant message.
// This is a flat union: fields are populated depending on Type.
//
//   - "text":                Text
//   - "thinking":            Thinking, Signature
//   - "tool_use":            ID, Name, Input
//   - "tool_result":         ToolUseID, Content, IsError
//   - "fallback":            From, To
//   - "server_tool_use":     ID, Name, Input, Caller
//   - "web_search_tool_use": ID, Name, Input, Caller
type OutputContentBlock struct {
	Type      string                    `json:"type"`
	Text      string                    `json:"text,omitempty"`
	ID        string                    `json:"id,omitempty"`
	Name      string                    `json:"name,omitempty"`
	Input     map[string]jsontext.Value `json:"input,omitempty"`
	Thinking  string                    `json:"thinking,omitempty"`
	Signature []byte                    `json:"signature,omitempty"`
	Caller    anthropic.Caller          `json:"caller,omitzero"`
	From      FallbackModelRef          `json:"from,omitzero"`
	To        FallbackModelRef          `json:"to,omitzero"`
	// tool_result fields (inline MCP tool results).
	ToolUseID string            `json:"tool_use_id,omitempty"`
	Content   ToolResultPayload `json:"content"`
	IsError   bool              `json:"is_error,omitzero"`
}

// FallbackModelRef identifies a model in a fallback content block.
type FallbackModelRef struct {
	Model string `json:"model"`
}

// IsZero reports whether f carries no model reference.
func (f FallbackModelRef) IsZero() bool {
	return f.Model == ""
}

// AgentInput is the input for the Agent tool.
type AgentInput struct {
	Description  string `json:"description"`
	Prompt       string `json:"prompt"`
	SubagentType string `json:"subagent_type,omitempty"`
	// Model is a model alias such as "sonnet", "opus", "haiku", or "fable".
	// [AgentOutput.ResolvedModel] reports the model ID it selected. Claude Code
	// ignores Model and Effort when SubagentType is "fork".
	Model string `json:"model,omitempty"`
	// Effort is the requested reasoning effort. No output reports the effort
	// the agent ran at.
	Effort          Effort         `json:"effort,omitempty"`
	RunInBackground bool           `json:"run_in_background,omitzero"`
	Name            string         `json:"name,omitempty"`
	Isolation       AgentIsolation `json:"isolation,omitempty"`
	// TeamName is deprecated and ignored.
	TeamName string `json:"team_name,omitempty"`
	// Mode is deprecated and ignored.
	Mode string `json:"mode,omitempty"`
}

// AgentOutput is the Agent tool's tool_use_result. Status selects the fields
// that are set.
type AgentOutput struct {
	Status AgentOutputStatus `json:"status"`
	Prompt string            `json:"prompt"`
	// AgentID is set when Status is completed or async_launched.
	AgentID   string `json:"agentId,omitzero"`
	AgentType string `json:"agentType,omitzero"`
	// TaskID and SessionURL are set when Status is remote_launched.
	TaskID      string `json:"taskId,omitzero"`
	SessionURL  string `json:"sessionUrl,omitzero"`
	Description string `json:"description,omitzero"`
	// ResolvedModel is the model ID the agent ran, such as "claude-opus-5-5".
	// When Status is async_launched, it is the model in use when the agent moved
	// to the background.
	ResolvedModel string `json:"resolvedModel,omitzero"`
	// ModelsUsed lists the distinct models in order of use; more than one means
	// that the model changed during the run.
	ModelsUsed []string `json:"modelsUsed,omitempty"`
	// Completed fields.
	Content           []AgentOutputContent `json:"content,omitempty"`
	TotalToolUseCount int64                `json:"totalToolUseCount,omitzero"`
	TotalDurationMs   int64                `json:"totalDurationMs,omitzero"`
	TotalTokens       int64                `json:"totalTokens,omitzero"`
	Usage             MsgUsage             `json:"usage,omitzero"`
	ToolsUsed         []string             `json:"toolsUsed,omitempty"`
	ToolStats         AgentToolStats       `json:"toolStats,omitzero"`
	WorktreePath      string               `json:"worktreePath,omitzero"`
	WorktreeBranch    string               `json:"worktreeBranch,omitzero"`
	// Launched fields.
	IsAsync           bool   `json:"isAsync,omitzero"`
	OutputFile        string `json:"outputFile,omitzero"`
	CanReadOutputFile bool   `json:"canReadOutputFile,omitzero"`
}

// AgentOutputStatus is the outcome an [AgentOutput] reports.
type AgentOutputStatus string

// [AgentOutputStatus] values.
const (
	AgentOutputAsyncLaunched  AgentOutputStatus = "async_launched"
	AgentOutputCompleted      AgentOutputStatus = "completed"
	AgentOutputRemoteLaunched AgentOutputStatus = "remote_launched"
)

// AgentOutputContent is a text block of a completed agent's answer.
type AgentOutputContent struct {
	Type      string           `json:"type"`
	Text      string           `json:"text"`
	Citations []jsontext.Value `json:"citations,omitempty"`
}

// AgentToolStats counts the tool calls of a completed agent.
type AgentToolStats struct {
	ReadCount      int64 `json:"readCount"`
	SearchCount    int64 `json:"searchCount"`
	BashCount      int64 `json:"bashCount"`
	EditFileCount  int64 `json:"editFileCount"`
	LinesAdded     int64 `json:"linesAdded"`
	LinesRemoved   int64 `json:"linesRemoved"`
	OtherToolCount int64 `json:"otherToolCount"`
	FrameCount     int64 `json:"frameCount,omitzero"`
}

// AgentIsolation selects where an Agent tool's agent works.
type AgentIsolation string

// Agent isolation modes.
const (
	// AgentIsolationRemote runs the agent in a remote cloud environment.
	AgentIsolationRemote AgentIsolation = "remote"
	// AgentIsolationWorktree runs the agent in a temporary git worktree.
	AgentIsolationWorktree AgentIsolation = "worktree"
)

// BashInput is the input for the Bash tool.
type BashInput struct {
	Command     string          `json:"command"`
	Description string          `json:"description,omitempty"`
	Timeout     base.DurationMS `json:"timeout,omitzero"`
}

// ReadInput is the input for the Read tool.
type ReadInput struct {
	FilePath string `json:"file_path"`
	Offset   int    `json:"offset,omitzero"`
	Limit    int    `json:"limit,omitzero"`
}

// EditInput is the input for the Edit tool.
type EditInput struct {
	FilePath   string `json:"file_path"`
	OldString  string `json:"old_string"`
	NewString  string `json:"new_string"`
	ReplaceAll bool   `json:"replace_all,omitzero"`
}

// MultiEditInput is the input for the MultiEdit tool.
type MultiEditInput struct {
	FilePath string            `json:"file_path"`
	Edits    []EditReplacement `json:"edits"`
}

// EditReplacement is one old/new text replacement in a MultiEdit tool call.
type EditReplacement struct {
	OldString string `json:"old_string"`
	NewString string `json:"new_string"`
}

// WriteInput is the input for the Write tool.
type WriteInput struct {
	FilePath string `json:"file_path"`
	Content  string `json:"content"`
}

// GrepInput is the input for the Grep tool.
type GrepInput struct {
	Pattern string `json:"pattern"`
	Path    string `json:"path,omitempty"`
	Glob    string `json:"glob,omitempty"`
	Output  string `json:"output_mode,omitempty"`
	Head    int    `json:"head_limit,omitzero"`
}

// GlobInput is the input for the Glob tool.
type GlobInput struct {
	Pattern string `json:"pattern"`
	Path    string `json:"path,omitempty"`
}

// SkillInput is the input for the Skill tool.
type SkillInput struct {
	Skill string `json:"skill"`
	Args  string `json:"args,omitempty"`
}

// AskUserQuestionInput is the input for the [AskUserQuestion] tool.
type AskUserQuestionInput struct {
	Questions []AskUserQuestion `json:"questions"`
}

// AskUserQuestionUpdatedInput is the updated [AskUserQuestion] input returned
// in an approved control response.
type AskUserQuestionUpdatedInput struct {
	Questions []AskUserQuestion `json:"questions"`
	Answers   map[string]string `json:"answers"`
}

// AskUserQuestion is a single question in an AskUserQuestion tool call.
type AskUserQuestion struct {
	Question    string                  `json:"question"`
	Header      string                  `json:"header,omitempty"`
	Options     []AskUserQuestionOption `json:"options"`
	MultiSelect bool                    `json:"multiSelect,omitzero"`
}

// AskUserQuestionOption is a selectable option in an [AskUserQuestion].
type AskUserQuestionOption struct {
	Label       string `json:"label"`
	Description string `json:"description,omitempty"`
}

// TodoWriteInput is the input for the TodoWrite tool.
type TodoWriteInput struct {
	Todos []TodoWriteItem `json:"todos"`
}

// TodoWriteItem is a single todo entry in a TodoWrite tool call.
type TodoWriteItem struct {
	Content    string `json:"content"`
	Status     string `json:"status"`
	ActiveForm string `json:"activeForm,omitempty"`
}

// Container carries code-execution container metadata on a message.
type Container struct {
	ID        string    `json:"id"`
	ExpiresAt time.Time `json:"expires_at"`
	Skills    []Skill   `json:"skills,omitempty"`
}

// IsZero reports whether c carries no container metadata.
func (c Container) IsZero() bool {
	return c.ID == "" && c.ExpiresAt.IsZero() && len(c.Skills) == 0
}

// Skill is a skill loaded in a code-execution container.
type Skill struct {
	SkillID string    `json:"skill_id"`
	Type    SkillType `json:"type"`
	Version string    `json:"version"`
}

// SkillType identifies a loaded skill kind.
type SkillType string

// [SkillType] values.
const (
	SkillAnthropic SkillType = "anthropic"
	SkillCustom    SkillType = "custom"
)

// Diagnostics carries request-level prompt-cache diagnostic metadata.
type Diagnostics struct {
	CacheMissReason CacheMissReason `json:"cache_miss_reason,omitzero"`
}

// IsZero reports whether d carries no diagnostics metadata.
func (d Diagnostics) IsZero() bool {
	return d.CacheMissReason.IsZero()
}

// CacheMissReason explains why a prompt-cache prefix could not be reused.
type CacheMissReason struct {
	Type                   CacheMissReasonType `json:"type"`
	CacheMissedInputTokens int64               `json:"cache_missed_input_tokens,omitzero"`
}

// IsZero reports whether c carries no cache miss reason.
func (c CacheMissReason) IsZero() bool {
	return c.Type == "" && c.CacheMissedInputTokens == 0
}

// CacheMissReasonType identifies why a prompt-cache prefix was missed.
type CacheMissReasonType string

// [CacheMissReasonType] values.
const (
	CacheMissReasonModelChanged            CacheMissReasonType = "model_changed"
	CacheMissReasonSystemChanged           CacheMissReasonType = "system_changed"
	CacheMissReasonToolsChanged            CacheMissReasonType = "tools_changed"
	CacheMissReasonMessagesChanged         CacheMissReasonType = "messages_changed"
	CacheMissReasonPreviousMessageNotFound CacheMissReasonType = "previous_message_not_found"
	CacheMissReasonUnavailable             CacheMissReasonType = "unavailable"
)

// ---------- user (echoed) ----------

// OutputUserMsg is the wire representation of a user record.
type OutputUserMsg struct {
	Type            OutputType           `json:"type"`
	UUID            string               `json:"uuid"`
	SessionID       string               `json:"session_id,omitempty"`
	Timestamp       string               `json:"timestamp,omitempty"`
	Message         OutputUserMessage    `json:"message"`
	ParentToolUseID string               `json:"parent_tool_use_id"`
	ToolUseResult   jsontext.Value       `json:"tool_use_result,omitzero"`
	AgentID         string               `json:"agent_id,omitempty"`
	SubagentType    string               `json:"subagent_type,omitempty"`
	TaskDescription string               `json:"task_description,omitempty"`
	IsSynthetic     bool                 `json:"isSynthetic,omitzero"`
	IsReplay        bool                 `json:"isReplay,omitzero"`
	Priority        string               `json:"priority,omitempty"`
	Origin          MessageOrigin        `json:"origin,omitzero"`
	ShouldQuery     bool                 `json:"shouldQuery,omitzero"`
	FileAttachments []jsontext.Value     `json:"file_attachments,omitempty"`
	ClientComposed  bool                 `json:"client_composed,omitzero"`
	PastedContent   []UserMessageContent `json:"pasted_content,omitempty"`
	InlinePastes    []string             `json:"inline_pastes,omitempty"`

	// Runtime CLI metadata not declared by SDK 0.3.310.
	ToolResultMeta []ToolResultMetadata `json:"tool_result_meta,omitempty"`
	// LocalCommandRun names the slash command whose output the record echoes.
	// Runtime CLI field not declared by SDK 0.3.358.
	LocalCommandRun LocalCommandRun `json:"local_command_run,omitzero"`
}

// DecodeToolUseResult decodes the top-level tool_use_result summary.
func (m *OutputUserMsg) DecodeToolUseResult() (OutputToolUseResult, error) {
	var out OutputToolUseResult
	if len(m.ToolUseResult) == 0 {
		return out, nil
	}
	if err := json.Unmarshal(m.ToolUseResult, &out); err != nil {
		return OutputToolUseResult{}, err
	}
	return out, nil
}

// LocalCommandRun is a slash command that Claude Code ran without the model.
type LocalCommandRun struct {
	Command string `json:"command"` // Without the leading slash.
	Args    string `json:"args"`
}

// ToolResultMetadata reports execution and permission decisions for a tool call.
// The runtime CLI supplies non_execution_kind; observed values include "permission-rule".
type ToolResultMetadata struct {
	ID                 string                  `json:"id"`
	NonExecutionKind   string                  `json:"non_execution_kind,omitempty"`
	PermissionDecision *ToolPermissionDecision `json:"permission_decision,omitzero"`
	// Runtime CLI fields not declared by SDK 0.3.346.
	FileRefusal *ToolFileRefusal `json:"file_refusal,omitzero"`
	Remedy      *ToolRemedy      `json:"remedy,omitzero"`
	// WriteKind is "create" or "update" in recorded logs. Runtime CLI field not
	// declared by SDK 0.3.358.
	WriteKind string `json:"write_kind,omitempty"`
	// Parts splits the result text into consecutive spans. Runtime CLI field not
	// declared by SDK 0.3.358.
	Parts []ToolResultPart `json:"parts,omitempty"`
}

// ToolResultPart is one span of a tool result's text. Observed kinds are
// "note", "wording", "report" and "other".
type ToolResultPart struct {
	Kind   string `json:"kind"`
	Length int64  `json:"length"`
}

// ToolFileRefusal reports why a file tool refused a call. Reason is an open
// set; observed reasons include "file_not_found", "text_not_found" and
// "part_too_large".
type ToolFileRefusal struct {
	Reason string `json:"reason"`
}

// ToolRemedy is the CLI's advice attached to a blocked tool call. Kind is an
// open set; observed kinds include "advice_to_claude".
type ToolRemedy struct {
	Kind      string `json:"kind"`
	LongSleep bool   `json:"long_sleep,omitzero"`
}

// ToolPermissionDecision reports the runtime CLI's decision and its origin.
// Decision and Source are open sets; observed sources include "config" and "user_temporary".
type ToolPermissionDecision struct {
	Decision   string                       `json:"decision"`
	Source     string                       `json:"source"`
	ReasonType CanUseToolDecisionReasonType `json:"reason_type,omitempty"`
}

// UserMessageContent is user text or user content blocks, including pasted content.
type UserMessageContent struct {
	Text   string
	Blocks []OutputUserContentBlock
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (m *UserMessageContent) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	data, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	*m = UserMessageContent{}
	data = bytes.TrimSpace(data)
	if len(data) == 0 || string(data) == "null" {
		return errors.New("user content must be a string or array")
	}
	if data[0] == '"' {
		return json.Unmarshal(data, &m.Text, dec.Options())
	}
	return json.Unmarshal(data, &m.Blocks, dec.Options())
}

// MarshalJSON implements [json.Marshaler].
func (m UserMessageContent) MarshalJSON() ([]byte, error) {
	if m.Blocks == nil {
		return json.Marshal(m.Text, internal.JSONMarshalOptions)
	}
	return json.Marshal(m.Blocks, internal.JSONMarshalOptions)
}

// ---------- result ----------

// ResultSubtype is the terminal result discriminator.
type ResultSubtype string

// Result subtypes.
const (
	ResultSuccess                         ResultSubtype = "success"
	ResultErrorDuringExecution            ResultSubtype = "error_during_execution"
	ResultErrorMaxTurns                   ResultSubtype = "error_max_turns"
	ResultErrorMaxBudgetUSD               ResultSubtype = "error_max_budget_usd"
	ResultErrorMaxStructuredOutputRetries ResultSubtype = "error_max_structured_output_retries"
)

// OutputResultMsg is the wire representation of a result record.
type OutputResultMsg struct {
	Type                        OutputType      `json:"type"`
	Subtype                     ResultSubtype   `json:"subtype"`
	IsError                     bool            `json:"is_error"`
	Duration                    base.DurationMS `json:"duration_ms"`
	DurationAPI                 base.DurationMS `json:"duration_api_ms"`
	Ttft                        base.DurationMS `json:"ttft_ms,omitzero"`
	TtftStream                  base.DurationMS `json:"ttft_stream_ms,omitzero"`
	FirstContentFrame           base.DurationMS `json:"first_content_frame_ms,omitzero"`
	FirstStreamPost             base.DurationMS `json:"first_stream_post_ms,omitzero"`
	FirstStreamPostAck          base.DurationMS `json:"first_stream_post_ack_ms,omitzero"`
	FirstStreamPostQueueWait    base.DurationMS `json:"first_stream_post_queue_wait_ms,omitzero"`
	FirstStreamPostQueuedBehind PostQueueReason `json:"first_stream_post_queued_behind,omitempty"`
	FirstTextPost               base.DurationMS `json:"first_text_post_ms,omitzero"`
	FirstTextPostQueueWait      base.DurationMS `json:"first_text_post_queue_wait_ms,omitzero"`
	FirstTextPostQueuedBehind   PostQueueReason `json:"first_text_post_queued_behind,omitempty"`
	FirstTextPostWall           base.TimeMS     `json:"first_text_post_wall_ms,omitzero"`
	FirstStreamPostWall         base.TimeMS     `json:"first_stream_post_wall_ms,omitzero"`
	TimeToRequest               base.DurationMS `json:"time_to_request_ms,omitzero"`
	RequestSentWall             base.TimeMS     `json:"request_sent_wall_ms,omitzero"`
	TimeToRequestFromSpawn      base.DurationMS `json:"time_to_request_from_spawn_ms,omitzero"`
	WarmSpareClaimed            bool            `json:"warm_spare_claimed,omitzero"`
	TimeOrigin                  base.TimeMS     `json:"time_origin_ms,omitzero"`
	NumTurns                    int             `json:"num_turns"`
	Result                      string          `json:"result"`
	Errors                      []string        `json:"errors,omitempty"`
	SessionID                   string          `json:"session_id"`
	TotalCostUSD                float64         `json:"total_cost_usd"`
	Usage                       MsgUsage        `json:"usage"`
	UUID                        string          `json:"uuid"`
	StructuredOutput            jsontext.Value  `json:"structured_output,omitzero"`
	Timestamp                   string          `json:"timestamp,omitempty"`
	UserMessageUUID             string          `json:"user_message_uuid,omitempty"`
	UserMessageUUIDs            []string        `json:"user_message_uuids,omitempty"`
	ResumeReason                string          `json:"resume_reason,omitempty"`
	LocalCommand                string          `json:"local_command,omitempty"`
	// BegunMessageIDs lists API message IDs in the order their responses began
	// streaming for this turn. An empty list means none began.
	// Runtime CLI field not declared by SDK 0.3.330.
	BegunMessageIDs []string `json:"begun_message_ids,omitzero"`

	FastModeState          string                     `json:"fast_mode_state,omitempty"`
	FastModeDisabledReason FastModeDisabledReason     `json:"fast_mode_disabled_reason,omitempty"`
	ModelUsage             map[string]ModelUsageEntry `json:"modelUsage,omitempty"`
	PermissionDenials      []PermissionDenial         `json:"permission_denials,omitempty"`
	StopReason             string                     `json:"stop_reason,omitempty"`
	TerminalReason         string                     `json:"terminal_reason,omitempty"`
	APIErrorStatus         int                        `json:"api_error_status,omitzero"`
	APIError               string                     `json:"api_error,omitempty"`
	APIErrorOrigin         string                     `json:"api_error_origin,omitempty"`
	// APIErrorType is the API error's type, such as "rate_limit_error".
	// Runtime CLI field not declared by SDK 0.3.346.
	APIErrorType              string                     `json:"api_error_type,omitempty"`
	ModelUsageSinceLastResult map[string]ModelUsageEntry `json:"model_usage_since_last_result,omitempty"`
	StartupFailureReason      StartupFailureReason       `json:"startup_failure_reason,omitempty"`
	// SafetyStops counts safety-policy stops in the runtime CLI.
	SafetyStops     int             `json:"safety_stops,omitzero"`
	DeferredToolUse DeferredToolUse `json:"deferred_tool_use,omitzero"`
	Origin          MessageOrigin   `json:"origin,omitzero"`
	SubagentStats   SubagentStats   `json:"subagent_stats,omitzero"`
	QueuedTurnCount int             `json:"queued_turn_count,omitzero"`
	ResultIndex     int             `json:"result_index,omitzero"`
	// CredentialExpiresAt is when the claude.ai sign-in ends, as an ISO 8601
	// instant.
	CredentialExpiresAt string `json:"credential_expires_at,omitempty"`
	// InvalidConfigFile names the config file that did not parse when
	// [StartupFailureReason] is config_file_invalid.
	InvalidConfigFile InvalidConfigFile `json:"invalid_config_file,omitzero"`
	// WrittenAt is when the CLI wrote the record. Runtime CLI field not
	// declared by SDK 0.3.346.
	WrittenAt string `json:"written_at,omitempty"`
}

// AsError returns the Claude Code error represented by m, if any.
func (m *OutputResultMsg) AsError() error {
	if !m.IsError {
		return nil
	}
	errMsg := m.Result
	if errMsg == "" && len(m.Errors) > 0 {
		errMsg = strings.Join(m.Errors, "; ")
	}
	return errors.New("claude error (" + string(m.Subtype) + "): " + errMsg)
}

// InvalidConfigFile describes a config file that is not valid JSON.
type InvalidConfigFile struct {
	Path           string `json:"path"`
	IsGlobal       bool   `json:"is_global"`
	BackupSearched bool   `json:"backup_searched"`
	BackupPath     string `json:"backup_path,omitempty"`
}

// IsZero reports whether no invalid config file was supplied.
func (i InvalidConfigFile) IsZero() bool { return i.Path == "" }

// PostQueueReason identifies what delayed a hosted stream or text post.
type PostQueueReason string

// Post queue reasons.
const (
	PostQueueDurablePost   PostQueueReason = "durable_post"
	PostQueueEphemeralPost PostQueueReason = "ephemeral_post"
	PostQueueHold          PostQueueReason = "hold"
	PostQueueNone          PostQueueReason = "none"
	PostQueueRetryBackoff  PostQueueReason = "retry_backoff"
)

// StartupFailureReason identifies the policy or environment preventing startup.
type StartupFailureReason string

// Startup failure reasons.
const (
	StartupFailureBypassRoot                        StartupFailureReason = "bypass_root"
	StartupFailureCLIVersionTooOld                  StartupFailureReason = "cli_version_too_old"
	StartupFailureCwdUnavailable                    StartupFailureReason = "cwd_unavailable"
	StartupFailureGatewayAccessDenied               StartupFailureReason = "gateway_access_denied"
	StartupFailureGatewaySigninRequired             StartupFailureReason = "gateway_signin_required"
	StartupFailureManagedSettingsInvalid            StartupFailureReason = "managed_settings_invalid"
	StartupFailureOrgConfigRefused                  StartupFailureReason = "org_config_refused"
	StartupFailureOrgConfigRequiredUnavailable      StartupFailureReason = "org_config_required_unavailable"
	StartupFailureOrgPinAPIKeyConflict              StartupFailureReason = "org_pin_api_key_conflict"
	StartupFailureOrgPinMismatch                    StartupFailureReason = "org_pin_mismatch"
	StartupFailureOrgVerifyFailed                   StartupFailureReason = "org_verify_failed"
	StartupFailureProviderNotAllowed                StartupFailureReason = "provider_not_allowed"
	StartupFailureProxyInvalid                      StartupFailureReason = "proxy_invalid"
	StartupFailureRemoteSettingsRequiredUnavailable StartupFailureReason = "remote_settings_required_unavailable"
	StartupFailureSessionHeldByBackground           StartupFailureReason = "session_held_by_background"
	StartupFailureShellToolMissing                  StartupFailureReason = "shell_tool_missing"
	StartupFailureTempDirUnusable                   StartupFailureReason = "temp_dir_unusable"
	StartupFailureWorktreeResumeRefused             StartupFailureReason = "worktree_resume_refused"
	StartupFailureWorktreeUnverified                StartupFailureReason = "worktree_unverified"
)

// PermissionDenial is an authoritative denied tool call in a result.
type PermissionDenial struct {
	ToolName  string                    `json:"tool_name"`
	ToolUseID string                    `json:"tool_use_id"`
	ToolInput map[string]jsontext.Value `json:"tool_input"`
	// AutoModeUnchecked is set when the call was refused without auto mode's
	// safety check; it was not judged unsafe.
	AutoModeUnchecked AutoModeUncheckedReason `json:"auto_mode_unchecked,omitempty"`
}

// AutoModeUncheckedReason explains why auto mode's safety check did not run.
type AutoModeUncheckedReason string

// Auto mode unchecked reasons.
const (
	AutoModeUncheckedNoCheckInSession AutoModeUncheckedReason = "no_check_in_session"
	AutoModeUncheckedNoVerdict        AutoModeUncheckedReason = "no_verdict"
	AutoModeUncheckedNobodyToAsk      AutoModeUncheckedReason = "nobody_to_ask"
)

// MessageOriginKind identifies the producer of a user or result message.
type MessageOriginKind string

// Message origin kinds.
const (
	MessageOriginHuman            MessageOriginKind = "human"
	MessageOriginChannel          MessageOriginKind = "channel"
	MessageOriginPeer             MessageOriginKind = "peer"
	MessageOriginTaskNotification MessageOriginKind = "task-notification"
	MessageOriginCoordinator      MessageOriginKind = "coordinator"
	MessageOriginUnclassified     MessageOriginKind = "unclassified"
	MessageOriginObserver         MessageOriginKind = "observer"
	MessageOriginAutoContinuation MessageOriginKind = "auto-continuation"
	MessageOriginObserverActivity MessageOriginKind = "observer-activity"
)

// MessageOrigin is the current SDK message-provenance union flattened by kind.
type MessageOrigin struct {
	Kind            MessageOriginKind `json:"kind"`
	Server          string            `json:"server,omitempty"`
	From            string            `json:"from,omitempty"`
	FromMode        string            `json:"fromMode,omitempty"`
	Name            string            `json:"name,omitempty"`
	FromSession     string            `json:"fromSession,omitempty"`
	SenderTaskID    string            `json:"senderTaskId,omitempty"`
	Body            string            `json:"body,omitempty"`
	VerifiedPeerPID int               `json:"verifiedPeerPid,omitzero"`
	Subkind         string            `json:"subkind,omitempty"`
	FireReason      string            `json:"fireReason,omitempty"`
	// Producer is "session-task" for a task-notification a session task sent.
	Producer string `json:"producer,omitempty"`
	RunID    string `json:"runId,omitempty"`
	// TaskKind is "mcp-task" for a task-notification from an MCP task.
	TaskKind string `json:"taskKind,omitempty"`
}

// IsZero reports whether o carries no origin metadata.
func (o *MessageOrigin) IsZero() bool { return o.Kind == "" }

// SubagentStats summarizes subagent activity during a result.
type SubagentStats struct {
	Spawned             int                    `json:"spawned"`
	Requested           SubagentRequestedStats `json:"requested"`
	StartedInBackground int                    `json:"started_in_background"`
	MaxDepth            int                    `json:"max_depth"`
	SpawnedBySubagents  int                    `json:"spawned_by_subagents"`
	Completed           int                    `json:"completed"`
	Failed              int                    `json:"failed"`
	Killed              SubagentKilledStats    `json:"killed"`
	Refused             SubagentRefusedStats   `json:"refused"`
	ByType              map[string]int         `json:"by_type"`
}

// SubagentRequestedStats counts requested subagents by execution mode.
type SubagentRequestedStats struct {
	Background int `json:"background"`
	Foreground int `json:"foreground"`
	Unset      int `json:"unset"`
}

// SubagentKilledStats counts subagents killed by each source.
type SubagentKilledStats struct {
	Parent int `json:"parent"`
	User   int `json:"user"`
	System int `json:"system"`
}

// SubagentRefusedStats counts subagents refused by each limit.
type SubagentRefusedStats struct {
	DepthLimit       int `json:"depth_limit"`
	ConcurrencyLimit int `json:"concurrency_limit"`
	Budget           int `json:"budget"`
}

// ModelUsageEntry holds per-model usage metadata in a result message.
type ModelUsageEntry struct {
	InputTokens              int64 `json:"inputTokens"`
	OutputTokens             int64 `json:"outputTokens"`
	ThinkingTokens           int64 `json:"thinkingTokens"`
	CacheReadInputTokens     int64 `json:"cacheReadInputTokens"`
	CacheCreationInputTokens int64 `json:"cacheCreationInputTokens"`
	// CacheCreationEphemeral5mInputTokens and
	// CacheCreationEphemeral1hInputTokens split CacheCreationInputTokens by
	// cache lifetime. Their sum can be lower when a response omits it.
	CacheCreationEphemeral5mInputTokens int64   `json:"cacheCreationEphemeral5mInputTokens,omitzero"`
	CacheCreationEphemeral1hInputTokens int64   `json:"cacheCreationEphemeral1hInputTokens,omitzero"`
	WebSearchRequests                   int64   `json:"webSearchRequests"`
	CostUSD                             float64 `json:"costUSD"`
	ContextWindow                       int64   `json:"contextWindow"`
	MaxOutputTokens                     int64   `json:"maxOutputTokens"`
	CanonicalModel                      string  `json:"canonicalModel,omitempty"`
	Provider                            string  `json:"provider,omitempty"`
	CostBasis                           string  `json:"costBasis,omitempty"`
}

// DeferredToolUse is a tool call deferred from a previous turn in the result message.
type DeferredToolUse struct {
	ID    string                    `json:"id"`
	Name  string                    `json:"name"`
	Input map[string]jsontext.Value `json:"input"`
}

// ---------- Token usage ----------

// FallbackCredit describes repricing after a model fallback.
type FallbackCredit struct {
	Status FallbackCreditStatus `json:"status"`
}

// IsZero reports whether f carries no fallback credit metadata.
func (f FallbackCredit) IsZero() bool {
	return f.Status.Type == "" && f.Status.Reason == "" && len(f.Status.RemoveToRedeem) == 0
}

// FallbackCreditStatus describes the outcome of a fallback-credit request.
type FallbackCreditStatus struct {
	Type           FallbackCreditType   `json:"type"`
	Reason         FallbackCreditReason `json:"reason,omitzero"`
	RemoveToRedeem []string             `json:"remove_to_redeem,omitzero"`
}

// FallbackCreditType identifies whether repricing was applied.
type FallbackCreditType string

// Fallback credit types.
const (
	FallbackCreditNotApplied FallbackCreditType = "not_applied"
	FallbackCreditRedeemed   FallbackCreditType = "redeemed"
)

// FallbackCreditReason identifies why repricing was not applied.
type FallbackCreditReason string

// Fallback credit reasons.
const (
	FallbackCreditBodyMismatch           FallbackCreditReason = "body_mismatch"
	FallbackCreditContinuationExcluded   FallbackCreditReason = "continuation_excluded"
	FallbackCreditContinuationOnly       FallbackCreditReason = "continuation_only"
	FallbackCreditExpired                FallbackCreditReason = "expired"
	FallbackCreditInvalidTargetModel     FallbackCreditReason = "invalid_target_model"
	FallbackCreditNotEnabled             FallbackCreditReason = "not_enabled"
	FallbackCreditRepriceUnavailable     FallbackCreditReason = "reprice_unavailable"
	FallbackCreditTemporarilyUnavailable FallbackCreditReason = "temporarily_unavailable"
	FallbackCreditVariantFieldsPresent   FallbackCreditReason = "variant_fields_present"
	FallbackCreditWrongOrganization      FallbackCreditReason = "wrong_organization"
	FallbackCreditWrongPlatform          FallbackCreditReason = "wrong_platform"
	FallbackCreditWrongWorkspace         FallbackCreditReason = "wrong_workspace"
)

// MsgUsage holds token counts from the model.
type MsgUsage struct {
	InputTokens              int64  `json:"input_tokens"`
	OutputTokens             int64  `json:"output_tokens"`
	CacheCreationInputTokens int64  `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     int64  `json:"cache_read_input_tokens"`
	ServiceTier              string `json:"service_tier,omitzero"`
	InferenceGeo             string `json:"inference_geo,omitzero"`
	Speed                    string `json:"speed,omitzero"`

	Iterations []IterationUsage `json:"iterations,omitempty"`

	ServerToolUse ServerToolUse `json:"server_tool_use,omitzero"`
	CacheCreation CacheCreation `json:"cache_creation,omitzero"`

	OutputTokensDetails OutputTokensDetails `json:"output_tokens_details,omitzero"`
	FallbackCredit      FallbackCredit      `json:"fallback_credit,omitzero"`
}

// To copies the usage into out, leaving the fields it does not report intact.
//
// Claude Code relays Anthropic's usage, whose input_tokens excludes the prompt
// tokens read from or written to the cache. [genai.Usage.InputTokens] is the
// whole prompt.
func (m *MsgUsage) To(out *genai.Usage) {
	in := m.InputTokens + m.CacheReadInputTokens + m.CacheCreationInputTokens
	out.InputTokens = in
	out.InputCachedTokens = m.CacheReadInputTokens
	out.InputCacheWriteTokens = m.CacheCreationInputTokens
	out.ReasoningTokens = m.OutputTokensDetails.ThinkingTokens
	out.OutputTokens = m.OutputTokens
	out.TotalTokens = in + m.OutputTokens
	out.ServiceTier = m.ServiceTier
}

// IsZero reports whether m carries no usage data.
func (m *MsgUsage) IsZero() bool {
	if m == nil {
		return true
	}
	return m.InputTokens == 0 &&
		m.OutputTokens == 0 &&
		m.CacheCreationInputTokens == 0 &&
		m.CacheReadInputTokens == 0 &&
		m.ServiceTier == "" &&
		m.InferenceGeo == "" &&
		m.Speed == "" &&
		len(m.Iterations) == 0 &&
		m.ServerToolUse.IsZero() &&
		m.CacheCreation.IsZero() &&
		m.OutputTokensDetails.IsZero() &&
		m.FallbackCredit.IsZero()
}

// OutputTokensDetails breaks down output token usage.
type OutputTokensDetails struct {
	ThinkingTokens int64 `json:"thinking_tokens"`
}

// IsZero reports whether o carries no output token details.
func (o OutputTokensDetails) IsZero() bool {
	return o.ThinkingTokens == 0
}

// ServerToolUse tracks server-side tool use counts.
type ServerToolUse struct {
	WebSearchRequests int `json:"web_search_requests"`
	WebFetchRequests  int `json:"web_fetch_requests"`
}

// IsZero reports whether s carries no server-side tool use counts.
func (s ServerToolUse) IsZero() bool {
	return s.WebSearchRequests == 0 && s.WebFetchRequests == 0
}

// CacheCreation breaks down cache creation by time bucket.
type CacheCreation struct {
	Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens"`
	Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens"`
}

// IsZero reports whether c carries no cache creation token counts.
func (c CacheCreation) IsZero() bool {
	return c.Ephemeral1hInputTokens == 0 && c.Ephemeral5mInputTokens == 0
}

// IterationUsage holds per-iteration token usage.
type IterationUsage struct {
	Type                     IterationUsageType `json:"type"`
	Model                    string             `json:"model,omitempty"`
	InputTokens              int64              `json:"input_tokens"`
	OutputTokens             int64              `json:"output_tokens"`
	CacheReadInputTokens     int64              `json:"cache_read_input_tokens"`
	CacheCreationInputTokens int64              `json:"cache_creation_input_tokens"`
	CacheCreation            CacheCreation      `json:"cache_creation,omitzero"`
}

// IterationUsageType identifies the kind of usage iteration.
type IterationUsageType string

// [IterationUsageType] values.
const (
	IterationUsageMessage        IterationUsageType = "message"
	IterationUsageCompaction     IterationUsageType = "compaction"
	IterationUsageAdvisorMessage IterationUsageType = "advisor_message"
)

// ---------- stream_event ----------

// OutputStreamEventMsg is the wire representation of a stream_event record.
type OutputStreamEventMsg struct {
	Type            OutputType      `json:"type"`
	UUID            string          `json:"uuid"`
	SessionID       string          `json:"session_id"`
	Timestamp       string          `json:"timestamp,omitempty"`
	ParentToolUseID string          `json:"parent_tool_use_id"`
	Event           StreamEventData `json:"event"`
	// ThinkingDisplay is a runtime output mode, not the SDK control-request enum.
	ThinkingDisplay  string          `json:"thinking_display,omitempty"`
	APIMessageID     string          `json:"api_message_id,omitempty"`
	Ttft             base.DurationMS `json:"ttft_ms,omitzero"`
	UserMessageUUID  string          `json:"user_message_uuid,omitempty"`
	UserMessageUUIDs []string        `json:"user_message_uuids,omitempty"`
	ResumeReason     string          `json:"resume_reason,omitempty"`
}

// StreamEventData is the nested event body inside a stream_event record.
type StreamEventData struct {
	Type         string            `json:"type"`
	Index        int               `json:"index"`
	Delta        StreamDelta       `json:"delta,omitzero"`
	ContentBlock ContentBlockStart `json:"content_block,omitzero"`
	// message_start carries the full message object; message_delta carries
	// stop_reason and usage in a delta wrapper.
	Message              AssistantMessageBody  `json:"message,omitzero"`
	Usage                MsgUsage              `json:"usage,omitzero"`
	ContextManagement    ContextManagement     `json:"context_management,omitzero"`
	Error                jsontext.Value        `json:"error,omitzero"`
	InputTransformations []InputTransformation `json:"input_transformations,omitzero"`
}

// ContextManagement carries Claude Code context edit metadata.
type ContextManagement struct {
	AppliedEdits []AppliedEdit `json:"applied_edits,omitempty"`
}

// IsZero reports whether c carries no context management metadata.
func (c ContextManagement) IsZero() bool {
	return len(c.AppliedEdits) == 0
}

// AppliedEditType is the context management edit discriminator.
type AppliedEditType string

// [AppliedEditType] values returned in context management metadata.
const (
	AppliedEditClearToolUses AppliedEditType = "clear_tool_uses_20250919"
	AppliedEditClearThinking AppliedEditType = "clear_thinking_20251015"
)

// AppliedEdit is one context management edit applied during a request.
//
// The Type discriminator determines which variant-specific field is populated:
// ClearedToolUses for clear_tool_uses_20250919 or ClearedThinkingTurns for
// clear_thinking_20251015.
type AppliedEdit struct {
	Type                 AppliedEditType `json:"type"`
	ClearedInputTokens   int64           `json:"cleared_input_tokens"`
	ClearedToolUses      int64           `json:"cleared_tool_uses,omitzero"`
	ClearedThinkingTurns int64           `json:"cleared_thinking_turns,omitzero"`
}

// StreamDelta is a delta object inside a stream event.
type StreamDelta struct {
	Type                 string    `json:"type"`
	Text                 string    `json:"text"`
	PartialJSON          string    `json:"partial_json"`
	Thinking             string    `json:"thinking"`
	Signature            []byte    `json:"signature"`
	EstimatedTokens      int64     `json:"estimated_tokens,omitzero"`
	EstimatedTokensDelta int64     `json:"estimated_tokens_delta,omitzero"`
	Container            Container `json:"container,omitzero"`
	// message_delta carries terminal message metadata.
	StopReason   string                       `json:"stop_reason,omitempty"`
	StopSequence string                       `json:"stop_sequence,omitempty"`
	StopDetails  anthropic.RefusalStopDetails `json:"stop_details,omitzero"`
}

// ---------- rate_limit_event ----------

// OutputRateLimitEventMsg is the wire representation of a rate_limit_event record.
// Emitted when the CLI's rate limit status transitions (e.g. allowed → allowed_warning).
type OutputRateLimitEventMsg struct {
	Type          OutputType    `json:"type"`
	UUID          string        `json:"uuid"`
	SessionID     string        `json:"session_id"`
	Timestamp     string        `json:"timestamp,omitempty"`
	RateLimitInfo RateLimitInfo `json:"rate_limit_info"`
	// WrittenAt is when the CLI wrote the record. Runtime CLI field not
	// declared by SDK 0.3.346.
	WrittenAt string `json:"written_at,omitempty"`
}

// RateLimitStatus is the current availability of a rate-limited resource.
type RateLimitStatus string

// Rate limit statuses.
const (
	RateLimitAllowed        RateLimitStatus = "allowed"
	RateLimitAllowedWarning RateLimitStatus = "allowed_warning"
	RateLimitRejected       RateLimitStatus = "rejected"
)

// RateLimitType identifies the quota window that produced a rate-limit event.
type RateLimitType string

// Rate limit types.
const (
	RateLimitFiveHour        RateLimitType = "five_hour"
	RateLimitSevenDay        RateLimitType = "seven_day"
	RateLimitSevenDayOpus    RateLimitType = "seven_day_opus"
	RateLimitSevenDaySonnet  RateLimitType = "seven_day_sonnet"
	RateLimitSevenDayOverage RateLimitType = "seven_day_overage_included"
	RateLimitOverage         RateLimitType = "overage"
)

// OverageDisabledReason explains why overage spending is unavailable.
type OverageDisabledReason string

// Overage disabled reasons.
const (
	OverageDisabledNotProvisioned    OverageDisabledReason = "overage_not_provisioned"
	OverageDisabledOrg               OverageDisabledReason = "org_level_disabled"
	OverageDisabledOrgUntil          OverageDisabledReason = "org_level_disabled_until"
	OverageDisabledOutOfCredits      OverageDisabledReason = "out_of_credits"
	OverageDisabledSeatTier          OverageDisabledReason = "seat_tier_level_disabled"
	OverageDisabledMember            OverageDisabledReason = "member_level_disabled"
	OverageDisabledSeatTierZeroLimit OverageDisabledReason = "seat_tier_zero_credit_limit"
	OverageDisabledGroupZeroLimit    OverageDisabledReason = "group_zero_credit_limit"
	OverageDisabledMemberZeroLimit   OverageDisabledReason = "member_zero_credit_limit"
	OverageDisabledOrgService        OverageDisabledReason = "org_service_level_disabled"
	OverageDisabledNoLimits          OverageDisabledReason = "no_limits_configured"
	OverageDisabledFetchError        OverageDisabledReason = "fetch_error"
	OverageDisabledUnknown           OverageDisabledReason = "unknown"
)

// RateLimitErrorCode identifies an actionable rate-limit error.
type RateLimitErrorCode string

// Rate limit error codes.
const (
	RateLimitErrorCreditsRequired RateLimitErrorCode = "credits_required"
)

// RateLimitPeriod reports utilization and reset time for one quota window.
type RateLimitPeriod struct {
	Utilization        float64         `json:"utilization"`
	ResetsAt           float64         `json:"resetsAt,omitzero"`
	Status             RateLimitStatus `json:"status,omitempty"`
	SurpassedThreshold float64         `json:"surpassedThreshold,omitzero"`
}

// RateLimitInfo is the nested rate limit info inside a rate_limit_event.
// Wire format uses camelCase (matches Claude Code CLI JSON output).
type RateLimitInfo struct {
	Status                          RateLimitStatus                   `json:"status"`
	ResetsAt                        float64                           `json:"resetsAt,omitzero"`
	RateLimitType                   RateLimitType                     `json:"rateLimitType,omitempty"`
	Utilization                     float64                           `json:"utilization,omitzero"`
	OverageStatus                   RateLimitStatus                   `json:"overageStatus,omitempty"`
	OverageResetsAt                 float64                           `json:"overageResetsAt,omitzero"`
	OverageDisabledReason           OverageDisabledReason             `json:"overageDisabledReason,omitempty"`
	IsUsingOverage                  bool                              `json:"isUsingOverage,omitzero"`
	OverageInUse                    bool                              `json:"overageInUse,omitzero"`
	OverageEnabled                  bool                              `json:"overageEnabled,omitzero"`
	SurpassedThreshold              float64                           `json:"surpassedThreshold,omitzero"`
	LimitScope                      string                            `json:"limitScope,omitempty"`
	UnifiedWindows                  map[RateLimitType]RateLimitPeriod `json:"unifiedWindows,omitempty"`
	ErrorCode                       RateLimitErrorCode                `json:"errorCode,omitempty"`
	CanUserPurchaseCredits          bool                              `json:"canUserPurchaseCredits,omitzero"`
	HasChargeableSavedPaymentMethod bool                              `json:"hasChargeableSavedPaymentMethod,omitzero"`
	// UsageScopes is a runtime CLI field not declared by SDK 0.3.358.
	UsageScopes RateLimitUsageScopes `json:"usageScopes,omitzero"`
}

// RateLimitUsageScopes reports usage per scope.
type RateLimitUsageScopes struct {
	// Others is keyed by an opaque scope ID.
	Others map[string]RateLimitScopeUsage `json:"others,omitempty"`
}

// RateLimitScopeUsage is the usage of one scope.
type RateLimitScopeUsage struct {
	Utilization float64 `json:"utilization"`
	ResetsAt    float64 `json:"resets_at,omitzero"` // Unix seconds.
	AtLimit     bool    `json:"at_limit"`
}

// ---------- tool_progress ----------

// OutputToolProgressMsg is emitted periodically while a tool is running.
type OutputToolProgressMsg struct {
	Type            OutputType     `json:"type"` // [OutputToolProgress]
	ToolUseID       string         `json:"tool_use_id"`
	ToolName        string         `json:"tool_name"`
	ParentToolUseID string         `json:"parent_tool_use_id"` // nullable
	ElapsedTime     base.DurationS `json:"elapsed_time_seconds"`
	Heartbeat       bool           `json:"heartbeat,omitzero"`
	TaskID          string         `json:"task_id,omitempty"`
	UUID            string         `json:"uuid"`
	SessionID       string         `json:"session_id"`
	SubagentType    string         `json:"subagent_type,omitempty"`
	SubagentRetry   SubagentRetry  `json:"subagent_retry,omitzero"`
	// Description is the task description of an Agent heartbeat.
	// Runtime CLI field not declared by SDK 0.3.346.
	Description string `json:"description,omitempty"`
	// WrittenAt is when the CLI wrote the record. Runtime CLI field not
	// declared by SDK 0.3.346.
	WrittenAt string `json:"written_at,omitempty"`
}

// SubagentRetry reports an automatic subagent retry on a tool-progress frame.
type SubagentRetry struct {
	AgentID       string          `json:"agent_id"`
	Attempt       int             `json:"attempt"`
	MaxRetries    int             `json:"max_retries"`
	RetryDelay    base.DurationMS `json:"retry_delay_ms"`
	ErrorStatus   int             `json:"error_status,omitzero"`
	ErrorCategory string          `json:"error_category"`
}

// IsZero reports whether no subagent retry was supplied.
func (s SubagentRetry) IsZero() bool { return s.AgentID == "" }

// ---------- auth_status ----------

// OutputAuthStatusMsg reports authentication state changes.
type OutputAuthStatusMsg struct {
	Type             OutputType `json:"type"` // [OutputAuthStatus]
	IsAuthenticating bool       `json:"isAuthenticating"`
	Output           []string   `json:"output"`
	Error            string     `json:"error,omitempty"`
	UUID             string     `json:"uuid"`
	SessionID        string     `json:"session_id"`
}

// ---------- tool_use_summary ----------

// OutputToolUseSummaryMsg summarizes a group of preceding tool calls.
type OutputToolUseSummaryMsg struct {
	Type                OutputType `json:"type"` // [OutputToolUseSummary]
	Summary             string     `json:"summary"`
	PrecedingToolUseIDs []string   `json:"preceding_tool_use_ids"`
	UUID                string     `json:"uuid"`
	SessionID           string     `json:"session_id"`
}

// ---------- prompt_suggestion ----------

// OutputPromptSuggestionMsg is a predicted next user prompt.
type OutputPromptSuggestionMsg struct {
	Type       OutputType `json:"type"` // [OutputPromptSuggestion]
	Suggestion string     `json:"suggestion"`
	UUID       string     `json:"uuid"`
	SessionID  string     `json:"session_id"`
}

// OutputConversationResetMsg announces that subsequent traffic uses a new conversation ID.
type OutputConversationResetMsg struct {
	Type              OutputType `json:"type"`
	NewConversationID string     `json:"new_conversation_id"`
	UUID              string     `json:"uuid"`
	SessionID         string     `json:"session_id"`
}

// OutputActiveGoalMsg reports the /goal Stop hook's verdict: met clears the
// goal, and not met increments Iterations and sets LastReason.
type OutputActiveGoalMsg struct {
	Type OutputType `json:"type"` // [OutputActiveGoal]
	// Value is nil when the goal is cleared.
	Value     *ActiveGoal `json:"value"`
	UUID      string      `json:"uuid"`
	SessionID string      `json:"session_id"`
}

// ActiveGoal is the goal set with /goal.
type ActiveGoal struct {
	Condition  string `json:"condition"`
	Iterations int64  `json:"iterations"`
	// SetAt is when the goal was set. The SDK types it as a number without a
	// unit; epoch milliseconds is a hypothesis not yet seen in a log.
	SetAt         base.TimeMS `json:"set_at"`
	TokensAtStart int64       `json:"tokens_at_start"`
	LastReason    string      `json:"last_reason,omitempty"`
}

// OutputCommandLifecycleMsg reports the fate of a queued command: "queued",
// then "started", then one terminal state. The runtime CLI emits it; SDK
// 0.3.325 does not declare it.
type OutputCommandLifecycleMsg struct {
	Type OutputType `json:"type"` // [OutputCommandLifecycle]
	// CommandUUID is the client-supplied uuid of the inbound message.
	CommandUUID  string                `json:"command_uuid"`
	State        CommandLifecycleState `json:"state"`
	WakeupSource WakeupSource          `json:"wakeup_source,omitempty"`
	// ScheduledFor is when a loop_wakeup fire was set for.
	ScheduledFor base.TimeMS `json:"scheduled_for,omitzero"`
	RanAhead     bool        `json:"ran_ahead,omitzero"`
	UUID         string      `json:"uuid"`
	SessionID    string      `json:"session_id"`
	// WrittenAt is when the CLI wrote the record. Runtime CLI field not
	// declared by SDK 0.3.346.
	WrittenAt string `json:"written_at,omitempty"`
}

// CommandLifecycleState is the state of a queued command.
type CommandLifecycleState string

// Command lifecycle states.
const (
	CommandLifecycleCancelled CommandLifecycleState = "cancelled"
	CommandLifecycleCompleted CommandLifecycleState = "completed"
	CommandLifecycleDiscarded CommandLifecycleState = "discarded"
	CommandLifecycleQueued    CommandLifecycleState = "queued"
	CommandLifecycleRefused   CommandLifecycleState = "refused"
	CommandLifecycleStarted   CommandLifecycleState = "started"
)

// WakeupSource identifies the scheduler fire that started a command.
type WakeupSource string

// Wakeup sources.
const (
	WakeupLoop     WakeupSource = "loop_wakeup"
	WakeupSchedule WakeupSource = "schedule_wakeup"
)

// ---------- control_cancel_request ----------

// OutputControlCancelRequestMsg cancels a pending control request.
type OutputControlCancelRequestMsg struct {
	Type      OutputType `json:"type"` // [OutputControlCancelRequest]
	RequestID string     `json:"request_id"`
}

// ---------- system subtype output types ----------

// OutputSessionStateChangedMsg reports idle/running/requires_action transitions.
type OutputSessionStateChangedMsg struct {
	Type      OutputType    `json:"type"`    // [OutputSystem]
	Subtype   SystemSubtype `json:"subtype"` // [SystemSessionStateChanged]
	State     string        `json:"state"`   // "idle", "running", "requires_action"
	UUID      string        `json:"uuid"`
	SessionID string        `json:"session_id"`
}

// OutputPostTurnSummaryMsg is an AI-generated summary after each assistant turn.
type OutputPostTurnSummaryMsg struct {
	Type           OutputType    `json:"type"`    // [OutputSystem]
	Subtype        SystemSubtype `json:"subtype"` // [SystemPostTurnSummary]
	SummarizesUUID string        `json:"summarizes_uuid"`
	StatusCategory string        `json:"status_category"` // "blocked","waiting","completed","review_ready","failed"
	StatusDetail   string        `json:"status_detail"`
	IsNoteworthy   bool          `json:"is_noteworthy"`
	Title          string        `json:"title"`
	Description    string        `json:"description"`
	RecentAction   string        `json:"recent_action"`
	NeedsAction    string        `json:"needs_action"`
	ArtifactURLs   []string      `json:"artifact_urls"`
	UUID           string        `json:"uuid"`
	SessionID      string        `json:"session_id"`
}

// Reasoning returns the concise human-readable progress summary.
func (m *OutputPostTurnSummaryMsg) Reasoning() string {
	var parts []string
	for _, s := range []string{m.StatusDetail, m.NeedsAction, m.RecentAction, m.Description, m.Title} {
		s = strings.TrimSpace(s)
		if s != "" && !slices.Contains(parts, s) {
			parts = append(parts, s)
		}
	}
	return strings.Join(parts, "\n")
}

// OutputCommandsChangedMsg reports the full available slash command set.
type OutputCommandsChangedMsg struct {
	Type      OutputType    `json:"type"`    // [OutputSystem]
	Subtype   SystemSubtype `json:"subtype"` // [SystemCommandsChanged]
	Commands  []CommandWire `json:"commands"`
	UUID      string        `json:"uuid"`
	SessionID string        `json:"session_id"`
	// WrittenAt is when the CLI wrote the record. Runtime CLI field not
	// declared by SDK 0.3.346.
	WrittenAt string `json:"written_at,omitempty"`
}

// OutputTurnDurationMsg reports per-turn duration, budget, and pending work.
type OutputTurnDurationMsg struct {
	Type                        OutputType      `json:"type"`    // [OutputSystem]
	Subtype                     SystemSubtype   `json:"subtype"` // [SystemTurnDuration]
	Duration                    base.DurationMS `json:"duration_ms"`
	BudgetTokens                int             `json:"budget_tokens,omitzero"`
	BudgetLimit                 int             `json:"budget_limit,omitzero"`
	BudgetNudges                int             `json:"budget_nudges,omitzero"`
	MessageCount                int             `json:"message_count,omitzero"`
	PendingBackgroundAgentCount int             `json:"pending_background_agent_count,omitzero"`
	PendingWorkflowCount        int             `json:"pending_workflow_count,omitzero"`
	UUID                        string          `json:"uuid"`
	SessionID                   string          `json:"session_id"`
}

// OutputLocalCommandOutputMsg is output from a local slash command (e.g. /cost).
type OutputLocalCommandOutputMsg struct {
	Type      OutputType    `json:"type"`    // [OutputSystem]
	Subtype   SystemSubtype `json:"subtype"` // [SystemLocalCommandOutput]
	Content   string        `json:"content"`
	UUID      string        `json:"uuid"`
	SessionID string        `json:"session_id"`
}

// OutputHookStartedMsg signals a hook has started executing.
type OutputHookStartedMsg struct {
	Type      OutputType    `json:"type"`    // [OutputSystem]
	Subtype   SystemSubtype `json:"subtype"` // [SystemHookStarted]
	HookID    string        `json:"hook_id"`
	HookName  string        `json:"hook_name"`
	HookEvent string        `json:"hook_event"`
	UUID      string        `json:"uuid"`
	SessionID string        `json:"session_id"`
}

// OutputHookProgressMsg reports partial output from a running hook.
type OutputHookProgressMsg struct {
	Type      OutputType    `json:"type"`    // [OutputSystem]
	Subtype   SystemSubtype `json:"subtype"` // [SystemHookProgress]
	HookID    string        `json:"hook_id"`
	HookName  string        `json:"hook_name"`
	HookEvent string        `json:"hook_event"`
	Stdout    string        `json:"stdout"`
	Stderr    string        `json:"stderr"`
	Output    string        `json:"output"`
	UUID      string        `json:"uuid"`
	SessionID string        `json:"session_id"`
}

// OutputHookResponseMsg reports a hook's final result.
type OutputHookResponseMsg struct {
	Type      OutputType    `json:"type"`    // [OutputSystem]
	Subtype   SystemSubtype `json:"subtype"` // [SystemHookResponse]
	HookID    string        `json:"hook_id"`
	HookName  string        `json:"hook_name"`
	HookEvent string        `json:"hook_event"`
	Output    string        `json:"output"`
	Stdout    string        `json:"stdout"`
	Stderr    string        `json:"stderr"`
	ExitCode  int           `json:"exit_code,omitzero"`
	Outcome   string        `json:"outcome"` // "success", "error", "cancelled"
	UUID      string        `json:"uuid"`
	SessionID string        `json:"session_id"`
}

// OutputFilesPersistedMsg reports files uploaded to cloud storage.
type OutputFilesPersistedMsg struct {
	Type    OutputType    `json:"type"`    // [OutputSystem]
	Subtype SystemSubtype `json:"subtype"` // [SystemFilesPersisted]
	Files   []struct {
		Filename string `json:"filename"`
		FileID   string `json:"file_id"`
	} `json:"files"`
	Failed []struct {
		Filename string `json:"filename"`
		Error    string `json:"error"`
	} `json:"failed"`
	ProcessedAt string `json:"processed_at"`
	UUID        string `json:"uuid"`
	SessionID   string `json:"session_id"`
}

// OutputElicitationCompleteMsg signals an MCP URL-mode elicitation is done.
type OutputElicitationCompleteMsg struct {
	Type          OutputType    `json:"type"`    // [OutputSystem]
	Subtype       SystemSubtype `json:"subtype"` // [SystemElicitationComplete]
	MCPServerName string        `json:"mcp_server_name"`
	ElicitationID string        `json:"elicitation_id"`
	UUID          string        `json:"uuid"`
	SessionID     string        `json:"session_id"`
}

// ---------- output helper types ----------

// OutputUserMessage is the body of an [OutputUserMsg].
//
// A body with [RoleUser] is a prompt or carries inline tool results; its content
// is text or blocks. A role-less body is the result of the tool named by
// [OutputUserMsg.ParentToolUseID].
type OutputUserMessage struct {
	Role       Role
	Content    UserMessageContent // Set when Role is [RoleUser].
	ToolResult OutputToolResult   // Set when Role is not [RoleUser].
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (m *OutputUserMessage) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	data, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	*m = OutputUserMessage{}
	if string(bytes.TrimSpace(data)) == "null" {
		return nil
	}
	var p outputUserBody
	if err := json.Unmarshal(data, &p, dec.Options()); err != nil {
		return err
	}
	if len(p.Content) == 0 {
		return errors.New("user message content is required")
	}
	if p.Role != RoleUser {
		m.ToolResult.IsError = p.IsError
		return json.Unmarshal(p.Content, &m.ToolResult.Content, dec.Options())
	}
	m.Role = p.Role
	return json.Unmarshal(p.Content, &m.Content, dec.Options())
}

// MarshalJSON implements [json.Marshaler].
func (m OutputUserMessage) MarshalJSON() ([]byte, error) { //nolint:gocritic // hugeParam: a value receiver marshals non-addressable OutputUserMsg values too.
	if m.Role != RoleUser {
		return json.Marshal(m.ToolResult, internal.JSONMarshalOptions)
	}
	content, err := json.Marshal(m.Content, internal.JSONMarshalOptions)
	if err != nil {
		return nil, err
	}
	return json.Marshal(outputUserBody{Role: m.Role, Content: content}, internal.JSONMarshalOptions)
}

// outputUserBody holds the role and raw content of an OutputUserMessage; the
// role selects the type the content decodes into.
type outputUserBody struct {
	Role    Role           `json:"role"`
	Content jsontext.Value `json:"content"`
	IsError bool           `json:"is_error,omitzero"`
}

// OutputUserContentBlock is a single content block in a user message.
type OutputUserContentBlock struct {
	Type      string           `json:"type"`
	Text      string           `json:"text,omitempty"`
	Source    anthropic.Source `json:"source,omitzero"`
	ToolUseID string           `json:"tool_use_id,omitempty"`
	// Nested content and error flag for inline tool_result blocks (MCP tools).
	Content ToolResultPayload `json:"content,omitzero"`
	IsError bool              `json:"is_error,omitzero"`
}

// OutputToolResult is the message body format for tool results delivered via
// the top-level parent_tool_use_id path (standard Claude Code tools).
type OutputToolResult struct {
	Content ToolResultPayload `json:"content"`
	IsError bool              `json:"is_error"`
}

// OutputToolUseResult is the optional top-level tool_use_result summary on
// echoed user messages. Claude Code currently emits either a string such as
// "Error: ..." or an object.
type OutputToolUseResult struct {
	Text   string
	Object map[string]jsontext.Value
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (t *OutputToolUseResult) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	data, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	data = bytes.TrimSpace(data)
	*t = OutputToolUseResult{}
	if len(data) == 0 || string(data) == "null" {
		return nil
	}
	switch data[0] {
	case '"':
		return json.Unmarshal(data, &t.Text, dec.Options())
	case '{':
		return json.Unmarshal(data, &t.Object, dec.Options())
	default:
		return errors.New("tool_use_result must be a string or object")
	}
}

// ToolResultPayload is a tool result content payload.
//
// Claude Code emits content as either a plain string or an array of content
// blocks, depending on the tool path.
type ToolResultPayload struct {
	Text   string
	Blocks []anthropic.Content
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (t *ToolResultPayload) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	data, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	data = bytes.TrimSpace(data)
	if len(data) == 0 || string(data) == "null" {
		t.Text = ""
		t.Blocks = nil
		return nil
	}
	if data[0] == '"' {
		var s string
		if err := json.Unmarshal(data, &s, dec.Options()); err != nil {
			return err
		}
		t.Text = s
		t.Blocks = nil
		return nil
	}
	var blocks []anthropic.Content
	if err := json.Unmarshal(data, &blocks, dec.Options()); err != nil {
		return err
	}
	t.Text = ""
	t.Blocks = blocks
	return nil
}

// MarshalJSON implements [json.Marshaler].
func (t ToolResultPayload) MarshalJSON() ([]byte, error) {
	if t.Text != "" || t.Blocks == nil {
		return json.Marshal(t.Text, internal.JSONMarshalOptions)
	}
	return json.Marshal(t.Blocks, internal.JSONMarshalOptions)
}

// IsZero reports whether t carries no tool result content.
func (t ToolResultPayload) IsZero() bool {
	return t.Text == "" && len(t.Blocks) == 0
}

// TextBlocks returns content as text blocks.
func (t ToolResultPayload) TextBlocks() []anthropic.Content {
	if t.Text != "" {
		return []anthropic.Content{{Type: "text", Text: t.Text}}
	}
	return t.Blocks
}

// Effort is a reasoning effort level, as accepted by `claude --effort`.
type Effort string

// Effort levels.
const (
	EffortLow    Effort = "low"
	EffortMedium Effort = "medium"
	EffortHigh   Effort = "high"
	EffortXHigh  Effort = "xhigh"
	EffortMax    Effort = "max"
)
