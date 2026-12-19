// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the Codex CLI app-server JSON-RPC 2.0 protocol.
//
// Type names match the upstream Rust definitions in the Codex repository:
//
//	codex-rs/app-server-protocol/src/protocol/v2/       — notification and item structs
//	codex-rs/app-server-protocol/src/protocol/common.rs — method string ↔ struct mapping
//
// Source: https://github.com/openai/codex. Pinned releases, the single record
// of what these types were checked against:
//
//	rust-v0.154.0, commit 6b9826e3aa83b1a5947db50f4332cb9c65f1b340: full sync.
//	rust-v0.159.3: model access-program metadata, disabled plugin IDs and
//	  resume collaboration mode.
//	commit 0ada5d8806cdad498230d5b1b2924091e04c8feb: turn lineage, MCP app UI,
//	  sub-agent settings, attachment and prediction events, and gateway OAuth
//	  notifications.
//	rust-v0.167.0: ThreadItemTimes.
//	rust-v0.169.0, commit d32063f96c2dff1dc96af839b3952abb6acfeda4: every
//	  protocol change since rust-v0.167.0 that affects these types.
//	rust-v0.171.0, commit ccf9be8cc458bd6b8336fe84d68d8893f2691a5e:
//	  account update reason, MCP registration scope, and moderated display modes.
//	rust-v0.178.0, commit 1009efd55b938f3e7c7e04d2ca19e4e54b2d389d:
//	  config/read, account/rateLimits/read params, and nullable usage and
//	  spend-control availability.
//	rust-v0.169.0 (commit above): the server request params of
//	  NewServerRequestParams.

package codex

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"fmt"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
)

// ============================================================
// Shared types: enums, JSON-RPC envelope, routing probes.
// ============================================================

// Method is a JSON-RPC notification method string for the codex app-server protocol.
type Method string

// JSON-RPC notification method constants for codex app-server.
const (
	// MethodThreadStarted reports that a thread was created.
	MethodThreadStarted Method = "thread/started"
	// MethodThreadArchived reports that a thread was archived.
	MethodThreadArchived Method = "thread/archived"
	// MethodThreadDeleted reports that a thread was deleted.
	MethodThreadDeleted Method = "thread/deleted"
	// MethodThreadUnarchived reports that a thread was unarchived.
	MethodThreadUnarchived Method = "thread/unarchived"
	// MethodThreadClosed reports that a thread was closed.
	MethodThreadClosed Method = "thread/closed"
	// MethodThreadReverted reports that a thread rollback completed.
	MethodThreadReverted Method = "thread/reverted"
	// MethodTurnStarted reports that a turn started.
	MethodTurnStarted Method = "turn/started"
	// MethodTurnCompleted reports that a turn completed.
	MethodTurnCompleted Method = "turn/completed"
	// MethodItemStarted reports that an item started.
	MethodItemStarted Method = "item/started"
	// MethodItemCompleted reports that an item completed.
	MethodItemCompleted Method = "item/completed"
	// MethodItemDelta streams text deltas for an agent message item.
	MethodItemDelta Method = "item/agentMessage/delta"
	// MethodRawItemCompleted reports an internal raw response item.
	MethodRawItemCompleted Method = "rawResponseItem/completed"
	// MethodRawResponseCompleted reports an internal completed response.
	MethodRawResponseCompleted Method = "rawResponse/completed"
	// MethodTokenUsageUpdated reports updated thread token usage.
	MethodTokenUsageUpdated Method = "thread/tokenUsage/updated"

	// MethodItemGuardianApprovalReviewStarted reports the start of an approval auto-review.
	MethodItemGuardianApprovalReviewStarted Method = "item/autoApprovalReview/started"
	// MethodItemGuardianApprovalReviewCompleted reports the completion of an approval auto-review.
	MethodItemGuardianApprovalReviewCompleted Method = "item/autoApprovalReview/completed"
	// MethodStrictReviewRequired reports that an auto-approval needs strict review.
	MethodStrictReviewRequired Method = "autoApprovalReview/strictReviewRequired"
	// MethodCommandExecOutputDelta streams output from a command/exec session.
	MethodCommandExecOutputDelta Method = "command/exec/outputDelta"
	// MethodProcessOutputDelta streams output from a spawned process.
	MethodProcessOutputDelta Method = "process/outputDelta"
	// MethodProcessExited reports that a spawned process exited.
	MethodProcessExited Method = "process/exited"
	// MethodCommandOutputDelta streams output for a command execution item.
	MethodCommandOutputDelta Method = "item/commandExecution/outputDelta"
	// MethodCommandTerminalInteract reports terminal input for a command execution item.
	MethodCommandTerminalInteract Method = "item/commandExecution/terminalInteraction"
	// MethodFileChangePatchUpdated reports an updated file change patch.
	MethodFileChangePatchUpdated Method = "item/fileChange/patchUpdated"
	// MethodFileChangeOutputDelta streams legacy file-change output.
	MethodFileChangeOutputDelta Method = "item/fileChange/outputDelta"
	// MethodReasoningSummaryTextDelta streams reasoning summary text.
	MethodReasoningSummaryTextDelta Method = "item/reasoning/summaryTextDelta"
	// MethodReasoningSummaryPartAdded reports a new reasoning summary part.
	MethodReasoningSummaryPartAdded Method = "item/reasoning/summaryPartAdded"
	// MethodReasoningTextDelta streams full reasoning text.
	MethodReasoningTextDelta Method = "item/reasoning/textDelta"
	// MethodPlanDelta streams text for a plan item.
	MethodPlanDelta Method = "item/plan/delta"
	// MethodMcpToolCallProgress reports progress for an MCP tool call item.
	MethodMcpToolCallProgress Method = "item/mcpToolCall/progress"
	// MethodTurnDiffUpdated reports the current turn diff.
	MethodTurnDiffUpdated Method = "turn/diff/updated"
	// MethodTurnPlanUpdated reports the current turn plan.
	MethodTurnPlanUpdated Method = "turn/plan/updated"
	// MethodThreadStatusChanged reports a thread status transition.
	MethodThreadStatusChanged Method = "thread/status/changed"
	// MethodThreadSettingsUpdated reports updated thread settings.
	MethodThreadSettingsUpdated Method = "thread/settings/updated"
	// MethodThreadNameUpdated reports an updated thread name.
	MethodThreadNameUpdated Method = "thread/name/updated"
	// MethodThreadAttachmentUpdated reports creation or deletion of a thread attachment.
	MethodThreadAttachmentUpdated Method = "thread/attachment/updated"
	// MethodThreadPredictionUpdated reports the result of a thread prediction.
	MethodThreadPredictionUpdated Method = "thread/prediction/updated"
	// MethodThreadGoalUpdated reports an updated thread goal.
	MethodThreadGoalUpdated Method = "thread/goal/updated"
	// MethodThreadGoalCleared reports that the thread goal was cleared.
	MethodThreadGoalCleared Method = "thread/goal/cleared"
	// MethodThreadQueueChanged reports a thread queue update.
	MethodThreadQueueChanged Method = "thread/queue/changed"
	// MethodProjectChanged reports a project update.
	MethodProjectChanged Method = "project/changed"
	// MethodThreadProjectUpdated reports a thread project assignment update.
	MethodThreadProjectUpdated Method = "thread/project/updated"
	// MethodEnvironmentConnected reports a thread environment connection.
	MethodEnvironmentConnected Method = "thread/environment/connected"
	// MethodEnvironmentDisconnected reports a thread environment disconnection.
	MethodEnvironmentDisconnected Method = "thread/environment/disconnected"
	// MethodThreadCompacted reports legacy context compaction.
	MethodThreadCompacted Method = "thread/compacted"
	// MethodModelRerouted reports that Codex changed the model for a turn.
	MethodModelRerouted Method = "model/rerouted"
	// MethodModelVerification reports model verification requirements.
	MethodModelVerification Method = "model/verification"
	// MethodAuthRecoveryStarted reports the start of provider authentication recovery.
	MethodAuthRecoveryStarted Method = "modelProvider/authRecoveryStarted"
	// MethodAuthRecoveryCompleted reports completion of provider authentication recovery.
	MethodAuthRecoveryCompleted Method = "modelProvider/authRecoveryCompleted"
	// MethodModelSafetyBufferingUpdated reports model safety-buffering state.
	MethodModelSafetyBufferingUpdated Method = "model/safetyBuffering/updated"
	// MethodTurnModerationMetadata reports moderation metadata for a turn.
	MethodTurnModerationMetadata Method = "turn/moderationMetadata"
	// MethodWarning reports a non-fatal warning.
	MethodWarning Method = "warning"
	// MethodGuardianWarning reports a guardian warning.
	MethodGuardianWarning Method = "guardianWarning"
	// MethodErrorNotification reports an app-server error notification.
	MethodErrorNotification Method = "error"

	// MethodHookStarted — Hook lifecycle notifications.
	// MethodHookStarted reports that a hook started.
	MethodHookStarted Method = "hook/started"
	// MethodHookCompleted reports that a hook completed.
	MethodHookCompleted Method = "hook/completed"

	// MethodCommandRequestApproval — Server-to-client approval requests (requires permission mode).
	// MethodCommandRequestApproval requests approval for command execution.
	MethodCommandRequestApproval Method = "item/commandExecution/requestApproval"
	// MethodFileChangeRequestApproval requests approval for a file change.
	MethodFileChangeRequestApproval Method = "item/fileChange/requestApproval"
	// MethodPermissionsRequestApproval requests approval for additional permissions.
	MethodPermissionsRequestApproval Method = "item/permissions/requestApproval"
	// MethodDynamicToolCallRequest requests execution of a client-side dynamic tool.
	MethodDynamicToolCallRequest Method = "item/tool/call"
	// MethodToolRequestUserInput requests user input for a tool call.
	MethodToolRequestUserInput Method = "item/tool/requestUserInput"
	// MethodMcpElicitationRequest requests input for an MCP elicitation.
	MethodMcpElicitationRequest Method = "mcpServer/elicitation/request"
	// MethodServerRequestResolved reports that a server request was resolved.
	MethodServerRequestResolved Method = "serverRequest/resolved"
	// MethodChatgptAuthTokensRefresh requests refreshed ChatGPT auth tokens.
	MethodChatgptAuthTokensRefresh Method = "account/chatgptAuthTokens/refresh"
	// MethodAttestationGenerate requests an attestation result.
	MethodAttestationGenerate Method = "attestation/generate"
	// MethodCurrentTimeRead requests the current time from the client.
	MethodCurrentTimeRead Method = "currentTime/read"
	// MethodApplyPatchApproval is the legacy patch approval request.
	MethodApplyPatchApproval Method = "applyPatchApproval"
	// MethodExecCommandApproval is the legacy command approval request.
	MethodExecCommandApproval Method = "execCommandApproval"

	// MethodAccountUpdated — Account and configuration notifications.
	// MethodAccountUpdated reports updated account data.
	MethodAccountUpdated Method = "account/updated"
	// MethodGatewayOAuthChanged reports provider gateway authentication status.
	MethodGatewayOAuthChanged Method = "account/gatewayOAuth/changed"
	// MethodAccountRateLimitsUpdated reports updated account rate limits.
	MethodAccountRateLimitsUpdated Method = "account/rateLimits/updated"
	// MethodAccountLoginCompleted reports completion of account login.
	MethodAccountLoginCompleted Method = "account/login/completed"
	// MethodAppListUpdated reports an updated MCP app list.
	MethodAppListUpdated Method = "app/list/updated"
	// MethodRemoteControlStatusChanged reports a remote-control status change.
	MethodRemoteControlStatusChanged Method = "remoteControl/status/changed"
	// MethodExternalAgentConfigImportCompleted reports completion of external agent config import.
	MethodExternalAgentConfigImportCompleted Method = "externalAgentConfig/import/completed"
	// MethodExternalAgentConfigImportProgress reports external agent config import progress.
	MethodExternalAgentConfigImportProgress Method = "externalAgentConfig/import/progress"
	// MethodFsChanged reports watched filesystem changes.
	MethodFsChanged Method = "fs/changed"
	// MethodConfigWarning reports a configuration warning.
	MethodConfigWarning Method = "configWarning"
	// MethodDeprecationNotice reports a deprecation notice.
	MethodDeprecationNotice Method = "deprecationNotice"
	// MethodSkillsChanged reports that skills changed.
	MethodSkillsChanged Method = "skills/changed"
	// MethodMcpOauthLoginCompleted reports completion of MCP OAuth login.
	MethodMcpOauthLoginCompleted Method = "mcpServer/oauthLogin/completed"
	// MethodMcpServerStatusUpdated reports an MCP server startup status update.
	MethodMcpServerStatusUpdated Method = "mcpServer/startupStatus/updated"
	// MethodMcpServerEventStream reports an MCP server event-stream notification.
	MethodMcpServerEventStream Method = "mcpServer/event/stream/notification"

	// MethodFuzzyFileSearchSessionUpdated — Search and realtime notifications.
	// MethodFuzzyFileSearchSessionUpdated reports updated fuzzy file search results.
	MethodFuzzyFileSearchSessionUpdated Method = "fuzzyFileSearch/sessionUpdated"
	// MethodFuzzyFileSearchSessionCompleted reports completion of a fuzzy file search session.
	MethodFuzzyFileSearchSessionCompleted Method = "fuzzyFileSearch/sessionCompleted"
	// MethodThreadRealtimeStarted reports start of a realtime thread session.
	MethodThreadRealtimeStarted Method = "thread/realtime/started"
	// MethodThreadRealtimeItemAdded reports a new realtime item.
	MethodThreadRealtimeItemAdded Method = "thread/realtime/itemAdded"
	// MethodThreadRealtimeItemStarted reports a realtime item start.
	MethodThreadRealtimeItemStarted Method = "thread/realtime/item/started"
	// MethodThreadRealtimeItemTranscriptDelta streams a realtime item transcript.
	MethodThreadRealtimeItemTranscriptDelta Method = "thread/realtime/item/transcript/delta"
	// MethodThreadRealtimeItemCompleted reports a realtime item completion.
	MethodThreadRealtimeItemCompleted Method = "thread/realtime/item/completed"
	// MethodThreadRealtimeTranscriptDelta streams realtime transcript text.
	MethodThreadRealtimeTranscriptDelta Method = "thread/realtime/transcript/delta"
	// MethodThreadRealtimeTranscriptDone reports completion of realtime transcript text.
	MethodThreadRealtimeTranscriptDone Method = "thread/realtime/transcript/done"
	// MethodThreadRealtimeOutputAudioDelta streams realtime output audio.
	MethodThreadRealtimeOutputAudioDelta Method = "thread/realtime/outputAudio/delta"
	// MethodThreadRealtimeSdp carries realtime SDP negotiation data.
	MethodThreadRealtimeSdp Method = "thread/realtime/sdp"
	// MethodThreadRealtimeError reports a realtime session error.
	MethodThreadRealtimeError Method = "thread/realtime/error"
	// MethodThreadRealtimeClosed reports that a realtime session closed.
	MethodThreadRealtimeClosed Method = "thread/realtime/closed"
	// MethodWindowsWorldWritableWarning reports unsafe world-writable Windows paths.
	MethodWindowsWorldWritableWarning Method = "windows/worldWritableWarning"
	// MethodWindowsSandboxSetupCompleted reports completion of Windows sandbox setup.
	MethodWindowsSandboxSetupCompleted Method = "windowsSandbox/setupCompleted"
)

// NewNotificationParams returns a pointer to a new zero params DTO for the
// server notification m, or nil when this package does not type m.
func NewNotificationParams(m Method) any {
	switch m {
	case MethodThreadStarted:
		return &ThreadStartedNotification{}
	case MethodThreadArchived:
		return &ThreadArchivedNotification{}
	case MethodThreadDeleted:
		return &ThreadDeletedNotification{}
	case MethodThreadUnarchived:
		return &ThreadUnarchivedNotification{}
	case MethodThreadClosed:
		return &ThreadClosedNotification{}
	case MethodThreadReverted:
		return &ThreadRevertedNotification{}
	case MethodTurnStarted:
		return &TurnStartedNotification{}
	case MethodTurnCompleted:
		return &TurnCompletedNotification{}
	case MethodItemStarted:
		return &ItemStartedNotification{}
	case MethodItemCompleted:
		return &ItemCompletedNotification{}
	case MethodItemDelta:
		return &AgentMessageDeltaNotification{}
	case MethodRawItemCompleted:
		return &RawResponseItemCompletedNotification{}
	case MethodRawResponseCompleted:
		return &RawResponseCompletedNotification{}
	case MethodTokenUsageUpdated:
		return &ThreadTokenUsageUpdatedNotification{}
	case MethodItemGuardianApprovalReviewStarted:
		return &ItemGuardianApprovalReviewStartedNotification{}
	case MethodItemGuardianApprovalReviewCompleted:
		return &ItemGuardianApprovalReviewCompletedNotification{}
	case MethodStrictReviewRequired:
		return &StrictReviewRequiredNotification{}
	case MethodCommandOutputDelta:
		return &CommandExecutionOutputDeltaNotification{}
	case MethodCommandTerminalInteract:
		return &TerminalInteractionNotification{}
	case MethodFileChangePatchUpdated:
		return &FileChangePatchUpdatedNotification{}
	case MethodFileChangeOutputDelta:
		return &FileChangeOutputDeltaNotification{}
	case MethodReasoningSummaryTextDelta:
		return &ReasoningSummaryTextDeltaNotification{}
	case MethodReasoningSummaryPartAdded:
		return &ReasoningSummaryPartAddedNotification{}
	case MethodReasoningTextDelta:
		return &ReasoningTextDeltaNotification{}
	case MethodPlanDelta:
		return &PlanDeltaNotification{}
	case MethodMcpToolCallProgress:
		return &McpToolCallProgressNotification{}
	case MethodTurnDiffUpdated:
		return &TurnDiffUpdatedNotification{}
	case MethodTurnPlanUpdated:
		return &TurnPlanUpdatedNotification{}
	case MethodThreadStatusChanged:
		return &ThreadStatusChangedNotification{}
	case MethodThreadSettingsUpdated:
		return &ThreadSettingsUpdatedNotification{}
	case MethodThreadNameUpdated:
		return &ThreadNameUpdatedNotification{}
	case MethodThreadAttachmentUpdated:
		return &ThreadAttachmentUpdatedNotification{}
	case MethodThreadPredictionUpdated:
		return &ThreadPredictionUpdatedNotification{}
	case MethodThreadGoalUpdated:
		return &ThreadGoalUpdatedNotification{}
	case MethodThreadGoalCleared:
		return &ThreadGoalClearedNotification{}
	case MethodThreadQueueChanged:
		return &ThreadQueueChangedNotification{}
	case MethodProjectChanged:
		return &ProjectChangedNotification{}
	case MethodThreadProjectUpdated:
		return &ThreadProjectUpdatedNotification{}
	case MethodEnvironmentConnected:
		return &EnvironmentConnectionNotification{}
	case MethodEnvironmentDisconnected:
		return &EnvironmentConnectionNotification{}
	case MethodThreadCompacted:
		return &ContextCompactedNotification{}
	case MethodModelRerouted:
		return &ModelReroutedNotification{}
	case MethodModelVerification:
		return &ModelVerificationNotification{}
	case MethodAuthRecoveryStarted:
		return &AuthRecoveryNotification{}
	case MethodAuthRecoveryCompleted:
		return &AuthRecoveryNotification{}
	case MethodModelSafetyBufferingUpdated:
		return &ModelSafetyBufferingUpdatedNotification{}
	case MethodTurnModerationMetadata:
		return &TurnModerationMetadataNotification{}
	case MethodWarning:
		return &WarningNotification{}
	case MethodGuardianWarning:
		return &GuardianWarningNotification{}
	case MethodErrorNotification:
		return &ErrorNotification{}
	case MethodServerRequestResolved:
		return &ServerRequestResolvedNotification{}
	case MethodAccountUpdated:
		return &AccountUpdatedNotification{}
	case MethodGatewayOAuthChanged:
		return &GatewayOAuthChangedNotification{}
	case MethodAccountRateLimitsUpdated:
		return &AccountRateLimitsUpdatedNotification{}
	case MethodRemoteControlStatusChanged:
		return &RemoteControlStatusChangedNotification{}
	case MethodExternalAgentConfigImportProgress:
		return &ExternalAgentConfigImportProgressNotification{}
	case MethodConfigWarning:
		return &ConfigWarningNotification{}
	case MethodDeprecationNotice:
		return &DeprecationNoticeNotification{}
	case MethodSkillsChanged:
		return &SkillsChangedNotification{}
	case MethodMcpOauthLoginCompleted:
		return &McpServerOauthLoginCompletedNotification{}
	case MethodMcpServerStatusUpdated:
		return &McpServerStatusUpdatedNotification{}
	case MethodMcpServerEventStream:
		return &McpServerEventStreamNotification{}
	case MethodThreadRealtimeItemStarted:
		return &ThreadRealtimeItemStartedNotification{}
	case MethodThreadRealtimeItemTranscriptDelta:
		return &ThreadRealtimeItemTranscriptDeltaNotification{}
	case MethodThreadRealtimeItemCompleted:
		return &ThreadRealtimeItemCompletedNotification{}
	default:
		return nil
	}
}

// NewServerRequestParams returns a pointer to a new zero params DTO for the
// server request m, or nil when this package does not type m.
func NewServerRequestParams(m Method) any {
	switch m {
	case MethodCommandRequestApproval:
		return &CommandExecutionRequestApprovalParams{}
	case MethodFileChangeRequestApproval:
		return &FileChangeRequestApprovalParams{}
	case MethodToolRequestUserInput:
		return &ToolRequestUserInputParams{}
	case MethodMcpElicitationRequest:
		return &McpServerElicitationRequestParams{}
	case MethodPermissionsRequestApproval:
		return &PermissionsRequestApprovalParams{}
	case MethodDynamicToolCallRequest:
		return &DynamicToolCallParams{}
	case MethodChatgptAuthTokensRefresh:
		return &ChatgptAuthTokensRefreshParams{}
	case MethodAttestationGenerate:
		return &AttestationGenerateParams{}
	case MethodCurrentTimeRead:
		return &CurrentTimeReadParams{}
	case MethodApplyPatchApproval:
		return &ApplyPatchApprovalParams{}
	case MethodExecCommandApproval:
		return &ExecCommandApprovalParams{}
	default:
		return nil
	}
}

// ============================================================
// Server requests: params of the server-to-client JSON-RPC requests.
// ============================================================
//
// Source: codex-rs/app-server-protocol/src/protocol/common.rs
// server_request_definitions!, v2/*.rs and v1.rs at rust-v0.169.0. A null
// optional member decodes as its zero value.

// CommandExecutionApprovalKind identifies what a command approval covers.
type CommandExecutionApprovalKind string

// Command execution approval kinds.
const (
	CommandExecutionApprovalKindCommand      CommandExecutionApprovalKind = "command"
	CommandExecutionApprovalKindHumanCommand CommandExecutionApprovalKind = "humanCommand"
	CommandExecutionApprovalKindWriteStdin   CommandExecutionApprovalKind = "writeStdin"
)

// CommandExecutionRequestApprovalParams holds params for
// item/commandExecution/requestApproval.
type CommandExecutionRequestApprovalParams struct {
	// Kind defaults to command.
	Kind          CommandExecutionApprovalKind `json:"kind,omitzero"`
	ThreadID      string                       `json:"threadId"`
	TurnID        string                       `json:"turnId"`
	ItemID        string                       `json:"itemId"`
	StartedAt     base.TimeMS                  `json:"startedAtMs"`
	ApprovalID    string                       `json:"approvalId,omitzero"`
	EnvironmentID string                       `json:"environmentId,omitzero"`
	Reason        string                       `json:"reason,omitzero"`
	// NetworkApprovalContext is set for a network access approval.
	NetworkApprovalContext *NetworkApprovalContext `json:"networkApprovalContext,omitzero"`
	Command                string                  `json:"command,omitzero"`
	Cwd                    string                  `json:"cwd,omitzero"`
	CommandActions         []CommandAction         `json:"commandActions,omitzero"`
	AdditionalPermissions  *PermissionProfile      `json:"additionalPermissions,omitzero"`
	// ProposedExecpolicyAmendment is the command prefix an approval would
	// allow from then on.
	ProposedExecpolicyAmendment     []string                           `json:"proposedExecpolicyAmendment,omitzero"`
	ProposedNetworkPolicyAmendments []NetworkPolicyAmendment           `json:"proposedNetworkPolicyAmendments,omitzero"`
	AvailableDecisions              []CommandExecutionApprovalDecision `json:"availableDecisions,omitzero"`
}

// NetworkApprovalContext names the destination of a network access approval.
type NetworkApprovalContext struct {
	Host     string                  `json:"host"`
	Protocol NetworkApprovalProtocol `json:"protocol"`
}

// NetworkPolicyRuleAction is the action of a network policy rule.
type NetworkPolicyRuleAction string

// Network policy rule actions.
const (
	NetworkPolicyRuleActionAllow NetworkPolicyRuleAction = "allow"
	NetworkPolicyRuleActionDeny  NetworkPolicyRuleAction = "deny"
)

// NetworkPolicyAmendment is a network policy rule an approval would add.
type NetworkPolicyAmendment struct {
	Host   string                  `json:"host"`
	Action NetworkPolicyRuleAction `json:"action"`
}

// CommandExecutionApprovalDecisionKind identifies a
// [CommandExecutionApprovalDecision].
type CommandExecutionApprovalDecisionKind string

// Command execution approval decision kinds.
const (
	ApprovalDecisionAccept                        CommandExecutionApprovalDecisionKind = "accept"
	ApprovalDecisionAcceptForSession              CommandExecutionApprovalDecisionKind = "acceptForSession"
	ApprovalDecisionAcceptWithExecpolicyAmendment CommandExecutionApprovalDecisionKind = "acceptWithExecpolicyAmendment"
	ApprovalDecisionApplyNetworkPolicyAmendment   CommandExecutionApprovalDecisionKind = "applyNetworkPolicyAmendment"
	ApprovalDecisionDecline                       CommandExecutionApprovalDecisionKind = "decline"
	ApprovalDecisionCancel                        CommandExecutionApprovalDecisionKind = "cancel"
)

// CommandExecutionApprovalDecision is a decision on a command approval. On
// the wire, a decision without data is its kind as a string; the amendment
// decisions are an object whose only member is the kind.
type CommandExecutionApprovalDecision struct {
	Kind CommandExecutionApprovalDecisionKind
	// ExecpolicyAmendment is the command prefix of
	// acceptWithExecpolicyAmendment.
	ExecpolicyAmendment []string
	// NetworkPolicyAmendment is the rule of applyNetworkPolicyAmendment.
	NetworkPolicyAmendment *NetworkPolicyAmendment
}

// MarshalJSONTo implements [json.MarshalerTo].
func (d *CommandExecutionApprovalDecision) MarshalJSONTo(enc *jsontext.Encoder) error {
	var o commandExecutionApprovalDecisionObject
	switch d.Kind {
	case ApprovalDecisionAcceptWithExecpolicyAmendment:
		o.AcceptWithExecpolicyAmendment = &struct {
			ExecpolicyAmendment []string `json:"execpolicy_amendment"`
		}{d.ExecpolicyAmendment}
	case ApprovalDecisionApplyNetworkPolicyAmendment:
		if d.NetworkPolicyAmendment == nil {
			return fmt.Errorf("codex: %s decision without NetworkPolicyAmendment", d.Kind)
		}
		o.ApplyNetworkPolicyAmendment = &struct {
			NetworkPolicyAmendment NetworkPolicyAmendment `json:"network_policy_amendment"`
		}{*d.NetworkPolicyAmendment}
	default:
		return json.MarshalEncode(enc, d.Kind)
	}
	return json.MarshalEncode(enc, &o)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (d *CommandExecutionApprovalDecision) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	*d = CommandExecutionApprovalDecision{}
	if b.Kind() == '"' {
		return json.Unmarshal(b, &d.Kind, dec.Options())
	}
	var o commandExecutionApprovalDecisionObject
	if err := json.Unmarshal(b, &o, dec.Options()); err != nil {
		return err
	}
	switch {
	case o.AcceptWithExecpolicyAmendment != nil && o.ApplyNetworkPolicyAmendment == nil:
		d.Kind = ApprovalDecisionAcceptWithExecpolicyAmendment
		d.ExecpolicyAmendment = o.AcceptWithExecpolicyAmendment.ExecpolicyAmendment
	case o.ApplyNetworkPolicyAmendment != nil && o.AcceptWithExecpolicyAmendment == nil:
		d.Kind = ApprovalDecisionApplyNetworkPolicyAmendment
		d.NetworkPolicyAmendment = &o.ApplyNetworkPolicyAmendment.NetworkPolicyAmendment
	default:
		return fmt.Errorf("codex: approval decision object needs exactly one member: %s", b)
	}
	return nil
}

type commandExecutionApprovalDecisionObject struct {
	AcceptWithExecpolicyAmendment *struct {
		ExecpolicyAmendment []string `json:"execpolicy_amendment"`
	} `json:"acceptWithExecpolicyAmendment,omitzero"`
	ApplyNetworkPolicyAmendment *struct {
		NetworkPolicyAmendment NetworkPolicyAmendment `json:"network_policy_amendment"`
	} `json:"applyNetworkPolicyAmendment,omitzero"`
}

// PermissionProfile lists additional network and file system permissions.
type PermissionProfile struct {
	Network    *NetworkPermissions    `json:"network,omitzero"`
	FileSystem *FileSystemPermissions `json:"fileSystem,omitzero"`
}

// NetworkPermissions is the network part of a [PermissionProfile].
type NetworkPermissions struct {
	Enabled *bool `json:"enabled,omitzero"`
}

// FileSystemPermissions is the file system part of a [PermissionProfile].
type FileSystemPermissions struct {
	Read             []string                 `json:"read,omitzero"`
	Write            []string                 `json:"write,omitzero"`
	GlobScanMaxDepth int64                    `json:"globScanMaxDepth,omitzero"`
	Entries          []FileSystemSandboxEntry `json:"entries,omitzero"`
}

// FileSystemAccessMode is the access a [FileSystemSandboxEntry] grants.
type FileSystemAccessMode string

// File system access modes.
const (
	FileSystemAccessRead  FileSystemAccessMode = "read"
	FileSystemAccessWrite FileSystemAccessMode = "write"
	FileSystemAccessDeny  FileSystemAccessMode = "deny"
)

// FileSystemSandboxEntry grants access to a path.
type FileSystemSandboxEntry struct {
	Path   FileSystemPath       `json:"path"`
	Access FileSystemAccessMode `json:"access"`
}

// FileSystemPathType identifies a [FileSystemPath] variant.
type FileSystemPathType string

// File system path types.
const (
	FileSystemPathPath        FileSystemPathType = "path"
	FileSystemPathGlobPattern FileSystemPathType = "glob_pattern"
	FileSystemPathSpecial     FileSystemPathType = "special"
)

// FileSystemPath is a flattened tagged union: Path for path, Pattern for
// glob_pattern and Value for special.
type FileSystemPath struct {
	Type    FileSystemPathType     `json:"type"`
	Path    string                 `json:"path,omitzero"`
	Pattern string                 `json:"pattern,omitzero"`
	Value   *FileSystemSpecialPath `json:"value,omitzero"`
}

// FileSystemSpecialPathKind identifies a [FileSystemSpecialPath] variant.
type FileSystemSpecialPathKind string

// File system special path kinds.
const (
	FileSystemSpecialPathRoot         FileSystemSpecialPathKind = "root"
	FileSystemSpecialPathMinimal      FileSystemSpecialPathKind = "minimal"
	FileSystemSpecialPathProjectRoots FileSystemSpecialPathKind = "project_roots"
	// FileSystemSpecialPathCurrentWorkingDirectory is an older name of
	// project_roots that codex still accepts.
	FileSystemSpecialPathCurrentWorkingDirectory FileSystemSpecialPathKind = "current_working_directory"
	FileSystemSpecialPathTmpdir                  FileSystemSpecialPathKind = "tmpdir"
	FileSystemSpecialPathSlashTmp                FileSystemSpecialPathKind = "slash_tmp"
	FileSystemSpecialPathUnknown                 FileSystemSpecialPathKind = "unknown"
)

// FileSystemSpecialPath is a flattened tagged union of the special paths.
// Subpath applies to project_roots and unknown; Path to unknown.
type FileSystemSpecialPath struct {
	Kind    FileSystemSpecialPathKind `json:"kind"`
	Subpath string                    `json:"subpath,omitzero"`
	Path    string                    `json:"path,omitzero"`
}

// FileChangeRequestApprovalParams holds params for
// item/fileChange/requestApproval.
type FileChangeRequestApprovalParams struct {
	ThreadID  string      `json:"threadId"`
	TurnID    string      `json:"turnId"`
	ItemID    string      `json:"itemId"`
	StartedAt base.TimeMS `json:"startedAtMs"`
	Reason    string      `json:"reason,omitzero"`
	// GrantRoot is a directory the model asks to write to for the rest of
	// the session.
	GrantRoot string `json:"grantRoot,omitzero"`
}

// ToolRequestUserInputParams holds params for item/tool/requestUserInput.
type ToolRequestUserInputParams struct {
	ThreadID   string                         `json:"threadId"`
	TurnID     string                         `json:"turnId"`
	ItemID     string                         `json:"itemId"`
	Questions  []ToolRequestUserInputQuestion `json:"questions"`
	IsBlocking bool                           `json:"isBlocking"`
	// AutoResolution is how long codex waits before resolving the request
	// itself.
	AutoResolution base.DurationMS `json:"autoResolutionMs,omitzero"`
}

// ToolRequestUserInputQuestion is a question of [ToolRequestUserInputParams].
type ToolRequestUserInputQuestion struct {
	ID       string `json:"id"`
	Header   string `json:"header"`
	Question string `json:"question"`
	// IsOther allows a free-form answer.
	IsOther  bool                         `json:"isOther,omitzero"`
	IsSecret bool                         `json:"isSecret,omitzero"`
	Options  []ToolRequestUserInputOption `json:"options,omitzero"`
}

// ToolRequestUserInputOption is a choice of a [ToolRequestUserInputQuestion].
type ToolRequestUserInputOption struct {
	Label       string `json:"label"`
	Description string `json:"description"`
}

// McpElicitationMode identifies the variant of
// [McpServerElicitationRequestParams].
type McpElicitationMode string

// MCP elicitation modes.
const (
	McpElicitationModeUserVerification McpElicitationMode = "openai/userVerification"
	McpElicitationModeForm             McpElicitationMode = "form"
	// McpElicitationModeOpenAIForm is deprecated in favor of
	// [McpElicitationModeOpenAIElicitationForm].
	McpElicitationModeOpenAIForm            McpElicitationMode = "openai/form"
	McpElicitationModeOpenAIElicitationForm McpElicitationMode = "openaiForm"
	McpElicitationModeURL                   McpElicitationMode = "url"
)

// McpServerElicitationRequestParams holds params for
// mcpServer/elicitation/request. It flattens the mode-tagged request into the
// params: Title, Description and Challenge apply to openai/userVerification;
// Message to the other modes; RequestedSchema to the form modes; URL and
// ElicitationID to url.
type McpServerElicitationRequestParams struct {
	ThreadID   string             `json:"threadId"`
	TurnID     string             `json:"turnId,omitzero"`
	ServerName string             `json:"serverName"`
	Mode       McpElicitationMode `json:"mode"`
	Meta       jsontext.Value     `json:"_meta,omitzero"`
	// RequestedSchema is the JSON schema of the requested form.
	RequestedSchema jsontext.Value `json:"requestedSchema,omitzero"`
	Message         string         `json:"message,omitzero"`
	Title           string         `json:"title,omitzero"`
	Description     string         `json:"description,omitzero"`
	Challenge       string         `json:"challenge,omitzero"`
	URL             string         `json:"url,omitzero"`
	ElicitationID   string         `json:"elicitationId,omitzero"`
}

// PermissionsRequestApprovalParams holds params for
// item/permissions/requestApproval.
type PermissionsRequestApprovalParams struct {
	ThreadID      string            `json:"threadId"`
	TurnID        string            `json:"turnId"`
	ItemID        string            `json:"itemId"`
	EnvironmentID string            `json:"environmentId,omitzero"`
	StartedAt     base.TimeMS       `json:"startedAtMs"`
	Cwd           string            `json:"cwd"`
	Reason        string            `json:"reason,omitzero"`
	Permissions   PermissionProfile `json:"permissions"`
}

// DynamicToolCallParams holds params for item/tool/call, the call of a
// client-side dynamic tool.
type DynamicToolCallParams struct {
	ThreadID  string `json:"threadId"`
	TurnID    string `json:"turnId"`
	CallID    string `json:"callId"`
	Namespace string `json:"namespace,omitzero"`
	Tool      string `json:"tool"`
	// Arguments follows the tool's own input schema.
	Arguments jsontext.Value `json:"arguments"`
}

// ChatgptAuthTokensRefreshReason is why codex asks for fresh tokens.
type ChatgptAuthTokensRefreshReason string

// ChatGPT auth token refresh reasons.
const (
	ChatgptAuthTokensRefreshUnauthorized ChatgptAuthTokensRefreshReason = "unauthorized"
)

// ChatgptAuthTokensRefreshParams holds params for
// account/chatgptAuthTokens/refresh.
type ChatgptAuthTokensRefreshParams struct {
	Reason            ChatgptAuthTokensRefreshReason `json:"reason"`
	PreviousAccountID string                         `json:"previousAccountId,omitzero"`
}

// AttestationGenerateParams holds params for attestation/generate. It has no
// members.
type AttestationGenerateParams struct{}

// CurrentTimeReadParams holds params for currentTime/read.
type CurrentTimeReadParams struct {
	ThreadID string `json:"threadId"`
}

// ApplyPatchApprovalParams holds params for the v1 applyPatchApproval.
type ApplyPatchApprovalParams struct {
	ConversationID string `json:"conversationId"`
	CallID         string `json:"callId"`
	// FileChanges maps each path to its change.
	FileChanges map[string]V1FileChange `json:"fileChanges"`
	Reason      string                  `json:"reason,omitzero"`
	GrantRoot   string                  `json:"grantRoot,omitzero"`
}

// V1FileChangeType identifies a [V1FileChange] variant.
type V1FileChangeType string

// V1 file change types.
const (
	V1FileChangeAdd    V1FileChangeType = "add"
	V1FileChangeDelete V1FileChangeType = "delete"
	V1FileChangeUpdate V1FileChangeType = "update"
)

// V1FileChange is a flattened tagged union: Content for add and delete,
// UnifiedDiff and MovePath for update.
type V1FileChange struct {
	Type        V1FileChangeType `json:"type"`
	Content     string           `json:"content,omitzero"`
	UnifiedDiff string           `json:"unified_diff,omitzero"`
	MovePath    string           `json:"move_path,omitzero"`
}

// ExecCommandApprovalParams holds params for the v1 execCommandApproval.
type ExecCommandApprovalParams struct {
	ConversationID string            `json:"conversationId"`
	CallID         string            `json:"callId"`
	ApprovalID     string            `json:"approvalId,omitzero"`
	Command        []string          `json:"command"`
	Cwd            string            `json:"cwd"`
	Reason         string            `json:"reason,omitzero"`
	ParsedCmd      []V1ParsedCommand `json:"parsedCmd"`
}

// V1ParsedCommandType identifies a [V1ParsedCommand] variant.
type V1ParsedCommandType string

// V1 parsed command types.
const (
	V1ParsedCommandRead      V1ParsedCommandType = "read"
	V1ParsedCommandListFiles V1ParsedCommandType = "list_files"
	V1ParsedCommandSearch    V1ParsedCommandType = "search"
	V1ParsedCommandUnknown   V1ParsedCommandType = "unknown"
)

// V1ParsedCommand is a flattened tagged union of a best-effort parsed command.
type V1ParsedCommand struct {
	Type  V1ParsedCommandType `json:"type"`
	Cmd   string              `json:"cmd"`
	Name  string              `json:"name,omitzero"`
	Path  string              `json:"path,omitzero"`
	Query string              `json:"query,omitzero"`
}

// ItemType is the item type discriminator for codex app-server items (camelCase).
type ItemType string

// Item type constants (camelCase as emitted by Codex v2).
const (
	// ItemTypeUserMessage identifies user-submitted message items.
	ItemTypeUserMessage ItemType = "userMessage"
	// ItemTypeAgentMessage identifies assistant text message items.
	ItemTypeAgentMessage ItemType = "agentMessage"
	// ItemTypeFunctionCallOutput identifies client-provided tool output items.
	ItemTypeFunctionCallOutput ItemType = "functionCallOutput"
	// ItemTypePlan identifies plan items.
	ItemTypePlan ItemType = "plan"
	// ItemTypeReasoning identifies reasoning items.
	ItemTypeReasoning ItemType = "reasoning"
	// ItemTypeCommandExecution identifies shell command execution items.
	ItemTypeCommandExecution ItemType = "commandExecution"
	// ItemTypeFileChange identifies file change items.
	ItemTypeFileChange ItemType = "fileChange"
	// ItemTypeMCPToolCall identifies MCP tool call items.
	ItemTypeMCPToolCall ItemType = "mcpToolCall"
	// ItemTypeWebSearch identifies web search items.
	ItemTypeWebSearch ItemType = "webSearch"
	// ItemTypeImageView identifies image view items.
	ItemTypeImageView ItemType = "imageView"
	// ItemTypeImageGeneration identifies image generation items.
	ItemTypeImageGeneration ItemType = "imageGeneration"
	// ItemTypeContextCompaction identifies context compaction items.
	ItemTypeContextCompaction ItemType = "contextCompaction"
	// ItemTypeDynamicToolCall identifies dynamic tool call items.
	ItemTypeDynamicToolCall ItemType = "dynamicToolCall"
	// ItemTypeCollabAgentToolCall identifies collaborative agent tool call items.
	ItemTypeCollabAgentToolCall ItemType = "collabAgentToolCall"
	// ItemTypeSubAgentActivity identifies a sub-agent lifecycle activity item.
	ItemTypeSubAgentActivity ItemType = "subAgentActivity"
	// ItemTypeHookPrompt identifies hook prompt items.
	ItemTypeHookPrompt ItemType = "hookPrompt"
	// ItemTypeSleep identifies an interruptible sleep item.
	ItemTypeSleep ItemType = "sleep"
	// ItemTypeEnteredReviewMode identifies review-mode entry items.
	ItemTypeEnteredReviewMode ItemType = "enteredReviewMode"
	// ItemTypeExitedReviewMode identifies review-mode exit items.
	ItemTypeExitedReviewMode ItemType = "exitedReviewMode"
)

// ThreadStartSource describes why a new thread was started.
type ThreadStartSource string

// Thread start source constants.
const (
	// ThreadStartSourceStartup indicates a thread was started during startup.
	ThreadStartSourceStartup ThreadStartSource = "startup"
	// ThreadStartSourceClear indicates a thread was started by clearing state.
	ThreadStartSourceClear ThreadStartSource = "clear"
)

// ThreadSource classifies the analytics source for a thread.
type ThreadSource string

// Thread source constants.
const (
	// ThreadSourceUser indicates a user-created thread.
	ThreadSourceUser ThreadSource = "user"
	// ThreadSourceSubagent indicates a subagent-created thread.
	ThreadSourceSubagent ThreadSource = "subagent"
	// ThreadSourceMemoryConsolidation indicates a memory consolidation thread.
	ThreadSourceMemoryConsolidation ThreadSource = "memory_consolidation"
)

// ApprovalsReviewer configures where approval requests are routed.
type ApprovalsReviewer string

// Approval reviewer constants.
const (
	// ApprovalsReviewerUser routes approval requests to the user.
	ApprovalsReviewerUser ApprovalsReviewer = "user"
	// ApprovalsReviewerAutoReview routes approval requests through auto-review.
	ApprovalsReviewerAutoReview ApprovalsReviewer = "auto_review"
	// ApprovalsReviewerGuardianSubagent routes approval requests through a guardian subagent.
	ApprovalsReviewerGuardianSubagent ApprovalsReviewer = "guardian_subagent"
)

// SandboxMode controls the sandbox mode for a thread.
type SandboxMode string

// Sandbox mode constants.
const (
	// SandboxModeReadOnly allows read-only filesystem access.
	SandboxModeReadOnly SandboxMode = "read-only"
	// SandboxModeWorkspaceWrite allows writes within the workspace.
	SandboxModeWorkspaceWrite SandboxMode = "workspace-write"
	// SandboxModeDangerFullAccess disables sandbox restrictions.
	SandboxModeDangerFullAccess SandboxMode = "danger-full-access"
)

// ReasoningSummary controls whether reasoning summaries are produced.
type ReasoningSummary string

// Reasoning summary constants.
const (
	// ReasoningSummaryAuto lets Codex choose the reasoning summary behavior.
	ReasoningSummaryAuto ReasoningSummary = "auto"
	// ReasoningSummaryConcise requests concise reasoning summaries.
	ReasoningSummaryConcise ReasoningSummary = "concise"
	// ReasoningSummaryDetailed requests detailed reasoning summaries.
	ReasoningSummaryDetailed ReasoningSummary = "detailed"
	// ReasoningSummaryNone disables reasoning summaries.
	ReasoningSummaryNone ReasoningSummary = "none"
)

// Personality controls assistant personality instructions.
type Personality string

// Personality constants.
const (
	// PersonalityNone disables additional personality instructions.
	PersonalityNone Personality = "none"
	// PersonalityFriendly requests a friendly assistant personality.
	PersonalityFriendly Personality = "friendly"
	// PersonalityPragmatic requests a pragmatic assistant personality.
	PersonalityPragmatic Personality = "pragmatic"
)

// TurnInputType is the type discriminator for turn input entries.
type TurnInputType string

// Turn input type constants.
const (
	// TurnInputTypeText identifies text input.
	TurnInputTypeText TurnInputType = "text"
	// TurnInputTypeImage identifies image input by URL or data URL.
	TurnInputTypeImage TurnInputType = "image"
	// TurnInputTypeLocalImage identifies image input by local path.
	TurnInputTypeLocalImage TurnInputType = "localImage"
	// TurnInputTypeAudio identifies audio input by URL.
	TurnInputTypeAudio TurnInputType = "audio"
	// TurnInputTypeLocalAudio identifies audio input by local path.
	TurnInputTypeLocalAudio TurnInputType = "localAudio"
	// TurnInputTypeSkill identifies skill input.
	TurnInputTypeSkill TurnInputType = "skill"
	// TurnInputTypeMention identifies mention input.
	TurnInputTypeMention TurnInputType = "mention"
)

// ImageDetail controls how much image detail to send to the model.
type ImageDetail string

// Image detail constants.
const (
	// ImageDetailAuto lets Codex choose image detail.
	ImageDetailAuto ImageDetail = "auto"
	// ImageDetailLow requests low-detail image processing.
	ImageDetailLow ImageDetail = "low"
	// ImageDetailHigh requests high-detail image processing.
	ImageDetailHigh ImageDetail = "high"
	// ImageDetailOriginal requests original image detail.
	ImageDetailOriginal ImageDetail = "original"
)

// TurnStatus is a turn lifecycle status.
type TurnStatus string

// Turn status constants.
const (
	// TurnStatusCompleted indicates the turn completed normally.
	TurnStatusCompleted TurnStatus = "completed"
	// TurnStatusInterrupted indicates the turn was interrupted.
	TurnStatusInterrupted TurnStatus = "interrupted"
	// TurnStatusFailed indicates the turn failed.
	TurnStatusFailed TurnStatus = "failed"
	// TurnStatusInProgress indicates the turn is still running.
	TurnStatusInProgress TurnStatus = "inProgress"
)

// TurnItemsView describes how much item detail is included in a turn payload.
type TurnItemsView string

// Turn items view constants.
const (
	// TurnItemsViewNotLoaded indicates turn items were not loaded.
	TurnItemsViewNotLoaded TurnItemsView = "notLoaded"
	// TurnItemsViewSummary indicates a summary view of turn items.
	TurnItemsViewSummary TurnItemsView = "summary"
	// TurnItemsViewFull indicates full turn item payloads.
	TurnItemsViewFull TurnItemsView = "full"
)

// ThreadStatusType is the type discriminator for thread status.
type ThreadStatusType string

// Thread status type constants.
const (
	// ThreadStatusTypeNotLoaded indicates the thread status was not loaded.
	ThreadStatusTypeNotLoaded ThreadStatusType = "notLoaded"
	// ThreadStatusTypeIdle indicates the thread has no active turn.
	ThreadStatusTypeIdle ThreadStatusType = "idle"
	// ThreadStatusTypeSystemError indicates a system-level thread error.
	ThreadStatusTypeSystemError ThreadStatusType = "systemError"
	// ThreadStatusTypeActive indicates the thread has active work.
	ThreadStatusTypeActive ThreadStatusType = "active"
)

// ThreadActiveFlag describes why a thread is active.
type ThreadActiveFlag string

// Thread active flag constants.
const (
	// ThreadActiveFlagWaitingOnApproval indicates work is blocked on approval.
	ThreadActiveFlagWaitingOnApproval ThreadActiveFlag = "waitingOnApproval"
	// ThreadActiveFlagWaitingOnUserInput indicates work is blocked on user input.
	ThreadActiveFlagWaitingOnUserInput ThreadActiveFlag = "waitingOnUserInput"
)

// MessagePhase classifies an assistant message.
type MessagePhase string

// Message phase constants.
const (
	// MessagePhaseCommentary identifies non-final assistant commentary.
	MessagePhaseCommentary MessagePhase = "commentary"
	// MessagePhaseFinalAnswer identifies final assistant answer text.
	MessagePhaseFinalAnswer MessagePhase = "final_answer"
)

// CommandExecutionSource describes the source of a command execution item.
type CommandExecutionSource string

// Command execution source constants.
const (
	// CommandExecutionSourceAgent indicates a command requested by the agent.
	CommandExecutionSourceAgent CommandExecutionSource = "agent"
	// CommandExecutionSourceUserShell indicates a command from the user's shell.
	CommandExecutionSourceUserShell CommandExecutionSource = "userShell"
	// CommandExecutionSourceUnifiedExecStartup indicates startup command output.
	CommandExecutionSourceUnifiedExecStartup CommandExecutionSource = "unifiedExecStartup"
	// CommandExecutionSourceUnifiedExecInteraction indicates interactive command output.
	CommandExecutionSourceUnifiedExecInteraction CommandExecutionSource = "unifiedExecInteraction"
)

// CommandExecutionStatus is a command execution lifecycle status.
type CommandExecutionStatus string

// Command execution status constants.
const (
	// CommandExecutionStatusInProgress indicates the command is still running.
	CommandExecutionStatusInProgress CommandExecutionStatus = "inProgress"
	// CommandExecutionStatusCompleted indicates the command completed.
	CommandExecutionStatusCompleted CommandExecutionStatus = "completed"
	// CommandExecutionStatusFailed indicates the command failed.
	CommandExecutionStatusFailed CommandExecutionStatus = "failed"
	// CommandExecutionStatusDeclined indicates the command was not approved.
	CommandExecutionStatusDeclined CommandExecutionStatus = "declined"
)

// PatchApplyStatus is a file change lifecycle status.
type PatchApplyStatus string

// Patch apply status constants.
const (
	// PatchApplyStatusInProgress indicates the file change is still applying.
	PatchApplyStatusInProgress PatchApplyStatus = "inProgress"
	// PatchApplyStatusCompleted indicates the file change applied.
	PatchApplyStatusCompleted PatchApplyStatus = "completed"
	// PatchApplyStatusFailed indicates the file change failed.
	PatchApplyStatusFailed PatchApplyStatus = "failed"
	// PatchApplyStatusDeclined indicates the file change was not approved.
	PatchApplyStatusDeclined PatchApplyStatus = "declined"
)

// McpToolCallStatus is an MCP tool call lifecycle status.
type McpToolCallStatus string

// MCP tool call status constants.
const (
	// McpToolCallStatusInProgress indicates the MCP tool call is still running.
	McpToolCallStatusInProgress McpToolCallStatus = "inProgress"
	// McpToolCallStatusCompleted indicates the MCP tool call completed.
	McpToolCallStatusCompleted McpToolCallStatus = "completed"
	// McpToolCallStatusFailed indicates the MCP tool call failed.
	McpToolCallStatusFailed McpToolCallStatus = "failed"
)

// DynamicToolCallStatus is a dynamic tool call lifecycle status.
type DynamicToolCallStatus string

// Dynamic tool call status constants.
const (
	// DynamicToolCallStatusInProgress indicates the dynamic tool call is still running.
	DynamicToolCallStatusInProgress DynamicToolCallStatus = "inProgress"
	// DynamicToolCallStatusCompleted indicates the dynamic tool call completed.
	DynamicToolCallStatusCompleted DynamicToolCallStatus = "completed"
	// DynamicToolCallStatusFailed indicates the dynamic tool call failed.
	DynamicToolCallStatusFailed DynamicToolCallStatus = "failed"
)

// CollabAgentTool is a collaborative agent tool name.
type CollabAgentTool string

// Collaborative agent tool constants.
const (
	// CollabAgentToolSpawnAgent starts a collaborative agent.
	CollabAgentToolSpawnAgent CollabAgentTool = "spawnAgent"
	// CollabAgentToolSendInput sends input to a collaborative agent.
	CollabAgentToolSendInput CollabAgentTool = "sendInput"
	// CollabAgentToolResumeAgent resumes a collaborative agent.
	CollabAgentToolResumeAgent CollabAgentTool = "resumeAgent"
	// CollabAgentToolWait waits for a collaborative agent.
	CollabAgentToolWait CollabAgentTool = "wait"
	// CollabAgentToolCloseAgent closes a collaborative agent.
	CollabAgentToolCloseAgent CollabAgentTool = "closeAgent"
	// CollabAgentToolFollowupTask sends a follow-up task to a collaborative agent.
	CollabAgentToolFollowupTask CollabAgentTool = "followupTask"
	// CollabAgentToolInterruptAgent interrupts a collaborative agent.
	CollabAgentToolInterruptAgent CollabAgentTool = "interruptAgent"
	// CollabAgentToolListAgents lists collaborative agents.
	CollabAgentToolListAgents CollabAgentTool = "listAgents"
	// CollabAgentToolSendMessage sends a message to a collaborative agent.
	CollabAgentToolSendMessage CollabAgentTool = "sendMessage"
)

// CollabAgentToolCallStatus is a collaborative agent tool call status.
type CollabAgentToolCallStatus string

// Collaborative agent tool call status constants.
const (
	// CollabAgentToolCallStatusInProgress indicates the collaborative tool call is running.
	CollabAgentToolCallStatusInProgress CollabAgentToolCallStatus = "inProgress"
	// CollabAgentToolCallStatusCompleted indicates the collaborative tool call completed.
	CollabAgentToolCallStatusCompleted CollabAgentToolCallStatus = "completed"
	// CollabAgentToolCallStatusFailed indicates the collaborative tool call failed.
	CollabAgentToolCallStatusFailed CollabAgentToolCallStatus = "failed"
	// CollabAgentToolCallStatusInterrupted indicates the collaborative tool call was interrupted.
	CollabAgentToolCallStatusInterrupted CollabAgentToolCallStatus = "interrupted"
)

// CollabAgentStatus is a collaborative agent lifecycle status.
type CollabAgentStatus string

// Collaborative agent status constants.
const (
	// CollabAgentStatusPendingInit indicates the agent is pending initialization.
	CollabAgentStatusPendingInit CollabAgentStatus = "pendingInit"
	// CollabAgentStatusRunning indicates the agent is running.
	CollabAgentStatusRunning CollabAgentStatus = "running"
	// CollabAgentStatusInterrupted indicates the agent was interrupted.
	CollabAgentStatusInterrupted CollabAgentStatus = "interrupted"
	// CollabAgentStatusCompleted indicates the agent completed.
	CollabAgentStatusCompleted CollabAgentStatus = "completed"
	// CollabAgentStatusErrored indicates the agent errored.
	CollabAgentStatusErrored CollabAgentStatus = "errored"
	// CollabAgentStatusShutdown indicates the agent shut down.
	CollabAgentStatusShutdown CollabAgentStatus = "shutdown"
	// CollabAgentStatusNotFound indicates the agent was not found.
	CollabAgentStatusNotFound CollabAgentStatus = "notFound"
)

// PatchChangeKindType is the type discriminator for a file change kind.
type PatchChangeKindType string

// Patch change kind type constants.
const (
	// PatchChangeKindTypeAdd identifies an added file.
	PatchChangeKindTypeAdd PatchChangeKindType = "add"
	// PatchChangeKindTypeDelete identifies a deleted file.
	PatchChangeKindTypeDelete PatchChangeKindType = "delete"
	// PatchChangeKindTypeUpdate identifies an updated file.
	PatchChangeKindTypeUpdate PatchChangeKindType = "update"
)

// WebSearchActionType is the type discriminator for a web search action.
type WebSearchActionType string

// Web search action type constants.
const (
	// WebSearchActionTypeSearch identifies a search query action.
	WebSearchActionTypeSearch WebSearchActionType = "search"
	// WebSearchActionTypeOpenPage identifies an open-page action.
	WebSearchActionTypeOpenPage WebSearchActionType = "openPage"
	// WebSearchActionTypeFindInPage identifies an in-page find action.
	WebSearchActionTypeFindInPage WebSearchActionType = "findInPage"
	// WebSearchActionTypeOther identifies an action outside the typed cases.
	WebSearchActionTypeOther WebSearchActionType = "other"
)

// ModelRerouteReason explains why a model was rerouted.
type ModelRerouteReason string

// Model reroute reason constants.
const (
	// ModelRerouteReasonHighRiskCyberActivity indicates rerouting due to high-risk cyber activity.
	ModelRerouteReasonHighRiskCyberActivity ModelRerouteReason = "highRiskCyberActivity"
)

// ModelVerification describes a model verification requirement.
type ModelVerification string

// Model verification constants.
const (
	// ModelVerificationTrustedAccessForCyber indicates trusted access for cyber is required.
	ModelVerificationTrustedAccessForCyber ModelVerification = "trustedAccessForCyber"
)

// InputModality is a model input modality.
type InputModality string

// Input modality constants.
const (
	// InputModalityText indicates text input support.
	InputModalityText InputModality = "text"
	// InputModalityImage indicates image input support.
	InputModalityImage InputModality = "image"
	// InputModalityAudio indicates audio input support.
	InputModalityAudio InputModality = "audio"
)

// AutoReviewDecisionSource identifies what produced an auto-review decision.
type AutoReviewDecisionSource string

// Auto-review decision source constants.
const (
	// AutoReviewDecisionSourceAgent indicates the agent made the auto-review decision.
	AutoReviewDecisionSourceAgent AutoReviewDecisionSource = "agent"
)

// McpServerStartupState is an MCP server startup lifecycle state.
type McpServerStartupState string

// MCP server startup state constants.
const (
	// McpServerStartupStateStarting indicates the MCP server is starting.
	McpServerStartupStateStarting McpServerStartupState = "starting"
	// McpServerStartupStateReady indicates the MCP server is ready.
	McpServerStartupStateReady McpServerStartupState = "ready"
	// McpServerStartupStateFailed indicates MCP server startup failed.
	McpServerStartupStateFailed McpServerStartupState = "failed"
	// McpServerStartupStateCancelled indicates MCP server startup was cancelled.
	McpServerStartupStateCancelled McpServerStartupState = "cancelled"
)

// JSONRPCMessage is the JSON-RPC 2.0 envelope for codex app-server messages.
// Notifications have Method set, responses have an ID, and server requests have both.
type JSONRPCMessage struct {
	JSONRPC   string         `json:"jsonrpc"`
	EmittedAt base.TimeMS    `json:"emittedAtMs,omitzero"`
	Method    Method         `json:"method,omitzero"`
	ID        jsontext.Value `json:"id,omitzero"`
	Params    jsontext.Value `json:"params,omitzero"`
	Result    jsontext.Value `json:"result,omitzero"`
	Error     *JSONRPCError  `json:"error,omitzero"`
}

// IsResponse reports whether the message is a response to a client request.
func (m *JSONRPCMessage) IsResponse() bool { return len(m.ID) != 0 && m.Method == "" }

// IsServerRequest reports whether the server expects a response from the client.
func (m *JSONRPCMessage) IsServerRequest() bool { return len(m.ID) != 0 && m.Method != "" }

// JSONRPCError is a JSON-RPC 2.0 error object.
type JSONRPCError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

// MessageProbe extracts routing fields from a codex app-server line to
// distinguish injected JSON (has "type") from JSON-RPC (has "method"/"id").
type MessageProbe struct {
	Type   string          `json:"type,omitzero"`
	Method Method          `json:"method,omitzero"`
	ID     *jsontext.Value `json:"id,omitzero"`
}

// MethodProbe extracts the method field from a JSON-RPC message.
type MethodProbe struct {
	Method Method `json:"method,omitzero"`
}

// ============================================================
// Input types: requests sent to the codex app-server (stdin).
// ============================================================

// JSONRPCRequest is the envelope for all JSON-RPC 2.0 requests sent to codex.
type JSONRPCRequest struct {
	JSONRPC string         `json:"jsonrpc"`
	ID      int64          `json:"id,omitzero"`
	Method  RequestMethod  `json:"method"`
	Params  jsontext.Value `json:"params,omitzero"`
}

// RequestMethod is a client-to-server JSON-RPC request method.
type RequestMethod string

// Client request methods this package types.
const (
	RequestAccountRateLimitsRead RequestMethod = "account/rateLimits/read"
	RequestConfigRead            RequestMethod = "config/read"
	RequestInitialize            RequestMethod = "initialize"
	RequestModelList             RequestMethod = "model/list"
	RequestThreadCompactStart    RequestMethod = "thread/compact/start"
	RequestThreadResume          RequestMethod = "thread/resume"
	RequestThreadStart           RequestMethod = "thread/start"
	RequestTurnStart             RequestMethod = "turn/start"
)

// NewRequestParams returns a pointer to a new zero params DTO for the client
// request m, or nil when this package does not type m.
func NewRequestParams(m RequestMethod) any {
	switch m {
	case RequestAccountRateLimitsRead:
		return &GetAccountRateLimitsParams{}
	case RequestConfigRead:
		return &ConfigReadParams{}
	case RequestInitialize:
		return &InitializeParams{}
	case RequestModelList:
		return &ModelListParams{}
	case RequestThreadCompactStart:
		return &ThreadCompactStartParams{}
	case RequestThreadResume:
		return &ThreadResumeParams{}
	case RequestThreadStart:
		return &ThreadStartParams{}
	case RequestTurnStart:
		return &TurnStartParams{}
	default:
		return nil
	}
}

// JSONRPCNotification is a JSON-RPC 2.0 notification (no id, no response expected).
type JSONRPCNotification struct {
	JSONRPC string `json:"jsonrpc"`
	Method  string `json:"method"`
}

// Handshake request params.

// InitializeParams holds the params for the initialize request.
type InitializeParams struct {
	ClientInfo   ClientInfo   `json:"clientInfo"`
	Capabilities Capabilities `json:"capabilities"`
}

// ClientInfo identifies the client in the initialize handshake.
type ClientInfo struct {
	Name    string `json:"name"`
	Title   string `json:"title"`
	Version string `json:"version"`
}

// Capabilities declares client capabilities in the initialize handshake.
type Capabilities struct {
	ExperimentalAPI           bool                      `json:"experimentalApi"`
	RequestAttestation        bool                      `json:"requestAttestation"`
	McpServerOpenaiForm       bool                      `json:"mcpServerOpenaiFormElicitation,omitzero"`
	OptOutNotificationMethods []Method                  `json:"optOutNotificationMethods"`
	Extensions                map[string]jsontext.Value `json:"extensions,omitzero"`
}

// InitializeResponse is the result object from an initialize JSON-RPC response.
type InitializeResponse struct {
	// UserAgent is "<originator>/<version> (<os> <os version>; <arch>) ...",
	// where version is the running app-server build.
	UserAgent      string `json:"userAgent"`
	CodexHome      string `json:"codexHome"`
	PlatformFamily string `json:"platformFamily"`
	PlatformOS     string `json:"platformOs"`
}

// Version returns the running app-server build version from UserAgent, or ""
// when UserAgent has none. Unlike [Thread.CLIVersion], which names the version
// that created a thread, it reflects an upgrade after a resume.
func (r *InitializeResponse) Version() string {
	product, _, _ := strings.Cut(r.UserAgent, " ")
	_, version, _ := strings.Cut(product, "/")
	return version
}

// Thread management request params.

// ThreadStartParams holds the params for thread/start.
type ThreadStartParams struct {
	Model                 string                    `json:"model,omitzero"`
	ModelProvider         string                    `json:"modelProvider,omitzero"`
	ServiceTier           *string                   `json:"serviceTier,omitzero"`
	Cwd                   string                    `json:"cwd,omitzero"`
	RuntimeWorkspaceRoots []string                  `json:"runtimeWorkspaceRoots,omitzero"`
	ApprovalPolicy        jsontext.Value            `json:"approvalPolicy,omitzero"`
	ApprovalsReviewer     ApprovalsReviewer         `json:"approvalsReviewer,omitzero"`
	Sandbox               SandboxMode               `json:"sandbox,omitzero"`
	Permissions           string                    `json:"permissions,omitzero"`
	Config                map[string]jsontext.Value `json:"config,omitzero"`
	ServiceName           string                    `json:"serviceName,omitzero"`
	BaseInstructions      string                    `json:"baseInstructions,omitzero"`
	DeveloperInstructions string                    `json:"developerInstructions,omitzero"`
	Personality           Personality               `json:"personality,omitzero"`
	Ephemeral             bool                      `json:"ephemeral,omitzero"`
	SessionStartSource    ThreadStartSource         `json:"sessionStartSource,omitzero"`
	ThreadSource          ThreadSource              `json:"threadSource,omitzero"`
}

// ThreadResumeParams holds the params for thread/resume.
type ThreadResumeParams struct {
	ThreadID              string                    `json:"threadId"`
	Model                 string                    `json:"model,omitzero"`
	ModelProvider         string                    `json:"modelProvider,omitzero"`
	ServiceTier           *string                   `json:"serviceTier,omitzero"`
	Cwd                   string                    `json:"cwd,omitzero"`
	ApprovalPolicy        jsontext.Value            `json:"approvalPolicy,omitzero"`
	ApprovalsReviewer     ApprovalsReviewer         `json:"approvalsReviewer,omitzero"`
	Sandbox               SandboxMode               `json:"sandbox,omitzero"`
	Config                map[string]jsontext.Value `json:"config,omitzero"`
	BaseInstructions      string                    `json:"baseInstructions,omitzero"`
	DeveloperInstructions string                    `json:"developerInstructions,omitzero"`
	Personality           Personality               `json:"personality,omitzero"`
	ExcludeTurns          bool                      `json:"excludeTurns,omitzero"`
}

// ThreadStartResponse is the result object from a thread/start JSON-RPC response.
type ThreadStartResponse struct {
	Thread                  Thread                   `json:"thread"`
	Model                   string                   `json:"model,omitzero"`
	ModelProvider           string                   `json:"modelProvider,omitzero"`
	ServiceTier             *string                  `json:"serviceTier,omitzero"`
	Cwd                     string                   `json:"cwd,omitzero"`
	RuntimeWorkspaceRoots   []string                 `json:"runtimeWorkspaceRoots,omitzero"`
	InstructionSources      []string                 `json:"instructionSources,omitzero"`
	ApprovalPolicy          jsontext.Value           `json:"approvalPolicy,omitzero"`
	ApprovalsReviewer       ApprovalsReviewer        `json:"approvalsReviewer,omitzero"`
	Sandbox                 SandboxPolicy            `json:"sandbox,omitzero"`
	ActivePermissionProfile *ActivePermissionProfile `json:"activePermissionProfile,omitzero"`
	ReasoningEffort         *ReasoningEffort         `json:"reasoningEffort,omitzero"`
	MultiAgentMode          string                   `json:"multiAgentMode,omitzero"`
	DisabledPluginIDs       []string                 `json:"disabledPluginIds,omitzero"`
	InitialTurnsPage        base.Unknown             `json:"initialTurnsPage,omitzero"`
}

// ThreadResumeResponse is the result object from a thread/resume JSON-RPC response.
type ThreadResumeResponse struct {
	ThreadStartResponse

	TurnsBackwardsCursor string             `json:"turnsBackwardsCursor,omitzero"`
	ItemsBackwardsCursor string             `json:"itemsBackwardsCursor,omitzero"`
	CollaborationMode    *CollaborationMode `json:"collaborationMode,omitzero"`
}

// CollaborationMode holds the collaboration settings for a Codex session.
type CollaborationMode struct {
	Mode     ModeKind              `json:"mode"`
	Settings CollaborationSettings `json:"settings"`
}

// ModeKind identifies a collaboration mode.
type ModeKind string

// Collaboration modes.
const (
	ModeKindDefault ModeKind = "default"
	ModeKindPlan    ModeKind = "plan"
)

// CollaborationSettings holds the model and instructions for a collaboration mode.
type CollaborationSettings struct {
	Model                 string           `json:"model"`
	ReasoningEffort       *ReasoningEffort `json:"reasoning_effort"`
	DeveloperInstructions *string          `json:"developer_instructions"`
}

// SandboxPolicy describes the active filesystem and network sandbox.
type SandboxPolicy struct {
	Type                string               `json:"type"`
	NetworkAccess       SandboxNetworkAccess `json:"networkAccess,omitzero"`
	WritableRoots       []string             `json:"writableRoots,omitzero"`
	ExcludeTmpdirEnvVar bool                 `json:"excludeTmpdirEnvVar,omitzero"`
	ExcludeSlashTmp     bool                 `json:"excludeSlashTmp,omitzero"`
}

// SandboxNetworkAccess accepts the boolean and named network policies used by sandbox variants.
type SandboxNetworkAccess string

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (s *SandboxNetworkAccess) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	var enabled bool
	if err := json.Unmarshal(b, &enabled, dec.Options()); err == nil {
		if enabled {
			*s = SandboxNetworkAccessEnabled
		} else {
			*s = SandboxNetworkAccessRestricted
		}
		return nil
	}
	var policy string
	if err := json.Unmarshal(b, &policy, dec.Options()); err != nil {
		return err
	}
	*s = SandboxNetworkAccess(policy)
	return nil
}

// Sandbox network access policies.
const (
	SandboxNetworkAccessRestricted SandboxNetworkAccess = "restricted"
	SandboxNetworkAccessEnabled    SandboxNetworkAccess = "enabled"
)

// Turn request params.

// ReasoningEffort controls how much reasoning the model performs.
type ReasoningEffort string

// Validate returns an error when p is not a known effort level.
func (p ReasoningEffort) Validate() error {
	switch p {
	case ReasoningEffortNone, ReasoningEffortMinimal, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax, ReasoningEffortUltra:
		return nil
	default:
		return fmt.Errorf("invalid reasoning effort %q; use one of the ReasoningEffort* constants", string(p))
	}
}

// Reasoning effort levels, from least to most compute.
const (
	// ReasoningEffortNone disables model reasoning effort.
	ReasoningEffortNone ReasoningEffort = "none"
	// ReasoningEffortMinimal requests minimal model reasoning effort.
	ReasoningEffortMinimal ReasoningEffort = "minimal"
	// ReasoningEffortLow requests low model reasoning effort.
	ReasoningEffortLow ReasoningEffort = "low"
	// ReasoningEffortMedium requests medium model reasoning effort.
	ReasoningEffortMedium ReasoningEffort = "medium"
	// ReasoningEffortHigh requests high model reasoning effort.
	ReasoningEffortHigh ReasoningEffort = "high"
	// ReasoningEffortXHigh requests extra-high model reasoning effort.
	ReasoningEffortXHigh ReasoningEffort = "xhigh"
	// ReasoningEffortMax requests maximum model reasoning effort.
	ReasoningEffortMax ReasoningEffort = "max"
	// ReasoningEffortUltra requests maximum model reasoning with automatic task delegation.
	ReasoningEffortUltra ReasoningEffort = "ultra"
)

// TurnStartParams holds the params for turn/start.
type TurnStartParams struct {
	ThreadID string `json:"threadId"`
	// ParentTurnID identifies the completed turn whose work this turn continues.
	ParentTurnID string `json:"parentTurnId,omitzero"`
	// RootTurnID attributes descendant work to the first turn in the chain.
	RootTurnID string `json:"rootTurnId,omitzero"`
	// DisabledPluginIDs overrides the thread's saved disabled plugin selection.
	DisabledPluginIDs   []string          `json:"disabledPluginIds,omitzero"`
	ClientUserMessageID string            `json:"clientUserMessageId,omitzero"`
	Input               []TurnInput       `json:"input"`
	TurnTrigger         string            `json:"turnTrigger,omitzero"`
	ToolOutput          TurnToolOutput    `json:"toolOutput,omitzero"`
	Cwd                 string            `json:"cwd,omitzero"`
	ApprovalPolicy      jsontext.Value    `json:"approvalPolicy,omitzero"`
	ApprovalsReviewer   ApprovalsReviewer `json:"approvalsReviewer,omitzero"`
	SandboxPolicy       jsontext.Value    `json:"sandboxPolicy,omitzero"`
	Model               string            `json:"model,omitzero"`
	ServiceTier         *string           `json:"serviceTier,omitzero"`
	ServiceTierForTurn  string            `json:"serviceTierForTurn,omitzero"`
	Effort              ReasoningEffort   `json:"effort,omitzero"`
	Summary             ReasoningSummary  `json:"summary,omitzero"`
	Personality         Personality       `json:"personality,omitzero"`
	OutputSchema        jsontext.Value    `json:"outputSchema,omitzero"`
}

// TurnToolOutput is a function-call result supplied while starting a turn.
type TurnToolOutput struct {
	Name      string         `json:"name"`
	Namespace string         `json:"namespace,omitzero"`
	Output    jsontext.Value `json:"output"`
}

// TurnInput is a single item in the turn/start input array.
// Type is "text", "image" (with URL as data URI), "localImage" (with Path),
// "skill" (with Name + Path), or "mention" (with Name + Path).
type TurnInput struct {
	Type         TurnInputType `json:"type"`
	Text         string        `json:"text,omitzero"`
	TextElements []TextElement `json:"textElements,omitzero"`
	Detail       ImageDetail   `json:"detail,omitzero"`
	URL          string        `json:"url,omitzero"`
	Path         string        `json:"path,omitzero"`
	Name         string        `json:"name,omitzero"`
}

// UserInput is a single inbound user input content block in a userMessage item.
type UserInput struct {
	Type         TurnInputType `json:"type"`
	Text         string        `json:"text,omitzero"`
	TextElements []TextElement `json:"text_elements,omitzero"`
	Detail       ImageDetail   `json:"detail,omitzero"`
	URL          string        `json:"url,omitzero"`
	Path         string        `json:"path,omitzero"`
}

// TextElement is a UI-defined span within a user input text block.
type TextElement struct {
	ByteRange   ByteRange `json:"byteRange"`
	Placeholder *string   `json:"placeholder,omitzero"`
}

// ByteRange identifies a byte range in a parent text buffer.
type ByteRange struct {
	Start int `json:"start"`
	End   int `json:"end"`
}

// AdditionalContextKind identifies the trust level for turn context fragments.
type AdditionalContextKind string

// Additional context kind constants.
const (
	AdditionalContextKindUntrusted   AdditionalContextKind = "untrusted"
	AdditionalContextKindApplication AdditionalContextKind = "application"
)

// AdditionalContextEntry is one client-provided context fragment.
type AdditionalContextEntry struct {
	Value string                `json:"value"`
	Kind  AdditionalContextKind `json:"kind"`
}

// TurnEnvironmentParams selects a turn or thread environment.
type TurnEnvironmentParams struct {
	EnvironmentID         string   `json:"environmentId"`
	Cwd                   string   `json:"cwd"`
	RuntimeWorkspaceRoots []string `json:"runtimeWorkspaceRoots,omitzero"`
}

// DynamicToolSpec describes a dynamically registered tool.
type DynamicToolSpec struct {
	Type         string                     `json:"type"`
	Name         string                     `json:"name"`
	Description  string                     `json:"description"`
	InputSchema  jsontext.Value             `json:"inputSchema"`
	DeferLoading bool                       `json:"deferLoading,omitzero"`
	Tools        []DynamicToolNamespaceTool `json:"tools,omitzero"`
}

// DynamicToolNamespaceTool is one function exposed by a dynamic tool namespace.
type DynamicToolNamespaceTool struct {
	Type         string         `json:"type"`
	Name         string         `json:"name"`
	Description  string         `json:"description"`
	InputSchema  jsontext.Value `json:"inputSchema"`
	DeferLoading bool           `json:"deferLoading,omitzero"`
}

// ActivePermissionProfile identifies the permission profile active for a thread.
type ActivePermissionProfile struct {
	ID      string  `json:"id"`
	Extends *string `json:"extends,omitzero"`
}

// Future outbound request params — not yet used but documented for
// upcoming features.

// TurnInterruptParams holds the params for turn/interrupt.
type TurnInterruptParams struct {
	ThreadID string `json:"threadId"`
	TurnID   string `json:"turnId"`
}

// TurnSteerParams holds the params for turn/steer.
type TurnSteerParams struct {
	ThreadID                   string                            `json:"threadId"`
	ClientUserMessageID        string                            `json:"clientUserMessageId,omitzero"`
	Input                      []TurnInput                       `json:"input"`
	ResponsesAPIClientMetadata map[string]string                 `json:"responsesapiClientMetadata,omitzero"`
	AdditionalContext          map[string]AdditionalContextEntry `json:"additionalContext,omitzero"`
	ExpectedTurnID             string                            `json:"expectedTurnId"`
}

// ThreadCompactStartParams holds the params for thread/compact/start.
type ThreadCompactStartParams struct {
	ThreadID string `json:"threadId"`
}

// ThreadRollbackParams holds the params for thread/rollback.
type ThreadRollbackParams struct {
	ThreadID string `json:"threadId"`
	NumTurns uint32 `json:"numTurns"`
}

// ============================================================
// Output types: notifications received from the codex app-server (stdout).
// ============================================================

// Thread lifecycle.

// ThreadStartedNotification holds the params for thread/started notifications.
type ThreadStartedNotification struct {
	Thread Thread `json:"thread"`
}

// Thread describes a thread in thread/started params.
type Thread struct {
	ID           string              `json:"id"`
	Environments []ThreadEnvironment `json:"environments,omitzero"`
	SessionID    string              `json:"sessionId,omitzero"`
	ForkedFromID string              `json:"forkedFromId,omitzero"`
	// AttachedToThreadID is the parent that owns this persisted attached
	// thread, independent of fork or spawn lineage.
	AttachedToThreadID string     `json:"attachedToThreadId,omitzero"`
	ParentThreadID     string     `json:"parentThreadId,omitzero"`
	ProjectID          string     `json:"projectId,omitzero"`
	CLIVersion         string     `json:"cliVersion,omitzero"`
	CreatedAt          base.TimeS `json:"createdAt,omitzero"`
	CWD                string     `json:"cwd,omitzero"`
	Ephemeral          bool       `json:"ephemeral,omitzero"`
	GitInfo            *GitInfo   `json:"gitInfo,omitzero"`
	// Model is the current configured model or the latest persisted model. It is empty when unavailable.
	Model         string `json:"model,omitzero"`
	ModelProvider string `json:"modelProvider,omitzero"`
	// ReasoningEffort is the current configured effort or the latest persisted effort. It is empty when unavailable.
	ReasoningEffort      ReasoningEffort `json:"reasoningEffort,omitzero"`
	Path                 string          `json:"path,omitzero"`
	Preview              string          `json:"preview,omitzero"`
	Source               jsontext.Value  `json:"source,omitzero"`
	ThreadSource         ThreadSource    `json:"threadSource,omitzero"`
	UpdatedAt            base.TimeS      `json:"updatedAt,omitzero"`
	RecencyAt            base.TimeS      `json:"recencyAt,omitzero"`
	Status               ThreadStatus    `json:"status,omitzero"`
	Name                 string          `json:"name,omitzero"`
	Extra                base.Unknown    `json:"extra,omitzero"`
	Section              base.Unknown    `json:"section,omitzero"`
	SectionEnteredAt     base.Unknown    `json:"sectionEnteredAt,omitzero"`
	CanAcceptDirectInput bool            `json:"canAcceptDirectInput,omitzero"`
	DaybreakEnabled      bool            `json:"daybreakEnabled,omitzero"`
	// DaybreakProgramPropagationEnrolled reports whether the live thread joined
	// the Daybreak propagation experiment; nil when only stored metadata exists.
	DaybreakProgramPropagationEnrolled *bool  `json:"daybreakProgramPropagationEnrolled,omitzero"`
	HistoryMode                        string `json:"historyMode,omitzero"`
	Originator                         string `json:"originator,omitzero"`
	AgentNickname                      string `json:"agentNickname,omitzero"`
	AgentRole                          string `json:"agentRole,omitzero"`
	Turns                              []Turn `json:"turns,omitzero"`
}

// ThreadEnvironment is an environment selected by a loaded thread.
type ThreadEnvironment struct {
	EnvironmentID         string   `json:"environmentId"`
	CWD                   string   `json:"cwd"`
	RuntimeWorkspaceRoots []string `json:"runtimeWorkspaceRoots"`
}

// GitInfo is optional Git metadata captured for a thread.
type GitInfo struct {
	SHA       *string `json:"sha,omitzero"`
	Branch    *string `json:"branch,omitzero"`
	OriginURL *string `json:"originUrl,omitzero"`
}

// ThreadStatus is a tagged union representing thread lifecycle state.
// Variants: notLoaded, idle, systemError, active (with activeFlags).
type ThreadStatus struct {
	Type        ThreadStatusType   `json:"type"`
	ActiveFlags []ThreadActiveFlag `json:"activeFlags,omitzero"`
}

// ThreadStatusChangedNotification holds params for thread/status/changed.
type ThreadStatusChangedNotification struct {
	ThreadID string       `json:"threadId"`
	Status   ThreadStatus `json:"status"`
}

// ThreadNameUpdatedNotification holds params for thread/name/updated.
type ThreadNameUpdatedNotification struct {
	ThreadID   string  `json:"threadId"`
	ThreadName *string `json:"threadName,omitzero"`
}

// ThreadAttachmentOperation describes a persisted attachment change.
type ThreadAttachmentOperation string

// Thread attachment operations.
const (
	ThreadAttachmentOperationCreated ThreadAttachmentOperation = "created"
	ThreadAttachmentOperationDeleted ThreadAttachmentOperation = "deleted"
)

// ThreadAttachmentUpdatedNotification holds params for thread/attachment/updated.
type ThreadAttachmentUpdatedNotification struct {
	ThreadID       string                    `json:"threadId"`
	AttachmentType string                    `json:"attachmentType"`
	IdentityKey    string                    `json:"identityKey"`
	AttachmentID   string                    `json:"attachmentId"`
	Operation      ThreadAttachmentOperation `json:"operation"`
}

// ThreadPredictionResultType identifies the outcome of a thread prediction.
type ThreadPredictionResultType string

// Thread prediction outcomes.
const (
	ThreadPredictionResultTypeCompleted ThreadPredictionResultType = "completed"
	ThreadPredictionResultTypeFailed    ThreadPredictionResultType = "failed"
)

// ThreadPredictionResult is the tagged result of a thread prediction.
type ThreadPredictionResult struct {
	Type ThreadPredictionResultType `json:"type"`
	Text *string                    `json:"text,omitzero"`
}

// ThreadPredictionUpdatedNotification holds params for thread/prediction/updated.
type ThreadPredictionUpdatedNotification struct {
	ThreadID     string                 `json:"threadId"`
	SourceTurnID string                 `json:"sourceTurnId"`
	Result       ThreadPredictionResult `json:"result"`
}

// Turn lifecycle.

// TurnStartedNotification holds the params for turn/started notifications.
type TurnStartedNotification struct {
	ThreadID string `json:"threadId"`
	Turn     Turn   `json:"turn"`
}

// TurnCompletedNotification holds the params for turn/completed notifications.
type TurnCompletedNotification struct {
	ThreadID string `json:"threadId"`
	Turn     Turn   `json:"turn"`
}

// ItemStartedNotification holds params for item/started notifications.
type ItemStartedNotification struct {
	// Item is the raw upstream ThreadItem tagged union payload.
	Item jsontext.Value `json:"item"`
	// ThreadID is the thread containing the item.
	ThreadID string `json:"threadId"`
	// TurnID is the turn containing the item.
	TurnID string `json:"turnId"`
	// StartedAt is the Unix timestamp in milliseconds when the item started.
	StartedAt base.TimeMS `json:"startedAtMs"`
}

// ItemCompletedNotification holds params for item/completed notifications.
type ItemCompletedNotification struct {
	// Item is the raw upstream ThreadItem tagged union payload.
	Item jsontext.Value `json:"item"`
	// ThreadID is the thread containing the item.
	ThreadID string `json:"threadId"`
	// TurnID is the turn containing the item.
	TurnID string `json:"turnId"`
	// ContentTokenCount is the native content token count of a completed
	// assistant message, including a sampled footer. Nil when unavailable.
	ContentTokenCount *int64 `json:"contentTokenCount,omitzero"`
	// CompletedAt is the Unix timestamp in milliseconds when the item completed.
	CompletedAt base.TimeMS `json:"completedAtMs"`
}

// Turn describes a turn in turn/started and turn/completed params.
type Turn struct {
	ID string `json:"id"`
	// ClientTurnID is the opaque identifier the caller supplied when starting the turn.
	ClientTurnID string           `json:"clientTurnId,omitzero"`
	RootTurnID   string           `json:"rootTurnId,omitzero"`
	Items        []jsontext.Value `json:"items,omitzero"`
	ItemsView    TurnItemsView    `json:"itemsView,omitzero"`
	Status       TurnStatus       `json:"status"`
	Error        *TurnError       `json:"error,omitzero"`
	StartedAt    base.TimeS       `json:"startedAt,omitzero"`
	CompletedAt  base.TimeS       `json:"completedAt,omitzero"`
	Duration     *base.DurationMS `json:"durationMs,omitzero"`
}

// TurnError describes a turn failure.
type TurnError struct {
	Message           string                   `json:"message"`
	CodexErrorInfo    jsontext.Value           `json:"codexErrorInfo,omitzero"`
	AdditionalDetails string                   `json:"additionalDetails,omitzero"`
	Misalignment      MisalignmentErrorDetails `json:"misalignment,omitzero"`
}

// MisalignmentErrorDetails describes a model-response alignment block.
type MisalignmentErrorDetails struct {
	ErrorType           string            `json:"errorType,omitzero"`
	DetailedExplanation string            `json:"detailedExplanation,omitzero"`
	Steer               MisalignmentSteer `json:"steer,omitzero"`
	// ReviewTarget is an opaque block target echoed only on explicit continuation.
	ReviewTarget string `json:"reviewTarget,omitzero"`
}

// MisalignmentSteer is the suggested follow-up instruction for an alignment block.
type MisalignmentSteer struct {
	Message string `json:"message"`
}

// TurnDiffUpdatedNotification holds params for turn/diff/updated.
type TurnDiffUpdatedNotification struct {
	ThreadID string `json:"threadId"`
	TurnID   string `json:"turnId"`
	Diff     string `json:"diff"`
}

// TurnPlanUpdatedNotification holds params for turn/plan/updated.
type TurnPlanUpdatedNotification struct {
	ThreadID    string         `json:"threadId"`
	TurnID      string         `json:"turnId"`
	Explanation *string        `json:"explanation,omitzero"`
	Plan        []TurnPlanStep `json:"plan,omitzero"`
}

// ItemHeader extracts the discriminant fields from a raw item for dispatch.
type ItemHeader struct {
	ID   string   `json:"id"`
	Type ItemType `json:"type"`
}

// AgentMessageDeltaNotification holds the params for item/agentMessage/delta notifications.
type AgentMessageDeltaNotification struct {
	ThreadID string `json:"threadId"`
	TurnID   string `json:"turnId"`
	ItemID   string `json:"itemId"`
	Delta    string `json:"delta"`
}

// ThreadItemTimes holds the lifecycle times codex flattens into every
// ThreadItem payload.
type ThreadItemTimes struct {
	// StartedAt is the Unix timestamp in milliseconds when the item started,
	// if recorded.
	StartedAt base.TimeMS `json:"startedAtMs,omitzero"`
	// CompletedAt is the Unix timestamp in milliseconds when the item
	// completed, if recorded.
	CompletedAt base.TimeMS `json:"completedAtMs,omitzero"`
}

// Per-item-type structs.

// AgentMessageItem is an agent text response item.
type AgentMessageItem struct {
	ThreadItemTimes

	ID             string                   `json:"id"`
	Type           ItemType                 `json:"type"`
	Text           string                   `json:"text,omitzero"`
	Phase          MessagePhase             `json:"phase,omitzero"`
	MemoryCitation *MemoryCitation          `json:"memoryCitation,omitzero"`
	Delivery       AgentMessageDelivery     `json:"delivery,omitzero"`
	Questions      []AsyncUserInputQuestion `json:"questions,omitzero"`
	Moderation     *AgentMessageModeration  `json:"moderation,omitzero"`
}

// AgentMessageModeration reports whether moderation acted on an agent message.
type AgentMessageModeration struct {
	Moderated bool                 `json:"moderated"`
	Display   *AgentMessageDisplay `json:"display,omitzero"`
}

// AgentMessageDisplay describes how a client presents a moderated message.
type AgentMessageDisplay struct {
	// Mode selects the versioned display format emitted since Codex 0.171.0.
	Mode    AgentMessageDisplayMode `json:"mode,omitzero"`
	Version uint8                   `json:"version,omitzero"`
	// Annotation and [TrustedContacts] belong to the show mode.
	Annotation      *AnswerAnnotation `json:"annotation,omitzero"`
	TrustedContacts TrustedContacts   `json:"trustedContacts,omitzero"`
	// Replacement belongs to the hide mode.
	Replacement *AnswerReplacement `json:"replacement,omitzero"`
	// Reason belongs to the block mode.
	Reason *BlockReason `json:"reason,omitzero"`

	// Action and its options are the display format before Codex 0.171.0.
	Action               string `json:"action,omitzero"`
	BlockType            string `json:"blockType,omitzero"`
	CyberTrustedAccess   *bool  `json:"cyberTrustedAccess,omitzero"`
	CheckTrustedContacts *bool  `json:"checkTrustedContacts,omitzero"`
}

// AgentMessageDisplayMode identifies a versioned display instruction.
type AgentMessageDisplayMode string

// Agent message display modes.
const (
	AgentMessageDisplayBlock AgentMessageDisplayMode = "block"
	AgentMessageDisplayHide  AgentMessageDisplayMode = "hide"
	AgentMessageDisplayShow  AgentMessageDisplayMode = "show"
)

// AnswerAnnotation describes an annotation accompanying a shown answer.
type AnswerAnnotation struct {
	Kind    AnswerAnnotationKind `json:"kind"`
	Subject HelplineSubject      `json:"subject"`
}

// AnswerAnnotationKind identifies the annotation.
type AnswerAnnotationKind string

// AnswerAnnotationWellbeingHelpline identifies a wellbeing helpline annotation.
const AnswerAnnotationWellbeingHelpline AnswerAnnotationKind = "wellbeingHelpline"

// HelplineSubject identifies what the helpline annotation applies to.
type HelplineSubject string

// Helpline subjects.
const (
	HelplineSubjectAnswer HelplineSubject = "answer"
	HelplineSubjectPrompt HelplineSubject = "prompt"
)

// TrustedContacts determines whether the client checks trusted contacts.
type TrustedContacts string

// Trusted contacts instructions.
const (
	TrustedContactsCheck TrustedContacts = "check"
	TrustedContactsSkip  TrustedContacts = "skip"
)

// AnswerReplacement describes what the client presents in place of a hidden answer.
type AnswerReplacement struct {
	Kind AnswerReplacementKind `json:"kind"`
}

// AnswerReplacementKind identifies the replacement.
type AnswerReplacementKind string

// AnswerReplacementWellbeingPromptHelpline identifies a prompt helpline replacement.
const AnswerReplacementWellbeingPromptHelpline AnswerReplacementKind = "wellbeingPromptHelpline"

// BlockReason describes why the client blocks the answer.
type BlockReason struct {
	Kind           BlockReasonKind `json:"kind"`
	ProtectionType *string         `json:"protectionType,omitzero"`
	TrustedAccess  *bool           `json:"trustedAccess,omitzero"`
}

// BlockReasonKind identifies the type of block.
type BlockReasonKind string

// Block reason kinds.
const (
	BlockReasonCyber      BlockReasonKind = "cyber"
	BlockReasonProtection BlockReasonKind = "protection"
)

// AgentMessageDelivery describes asynchronous message delivery.
type AgentMessageDelivery string

// AgentMessageDeliveryAsync identifies an asynchronously delivered message.
const AgentMessageDeliveryAsync AgentMessageDelivery = "async"

// AsyncUserInputQuestion is an asynchronous question attached to an agent message.
type AsyncUserInputQuestion struct {
	Title   string   `json:"title"`
	Options []string `json:"options,omitzero"`
}

// FunctionCallOutputItem is a client-provided tool output in thread history.
type FunctionCallOutputItem struct {
	ThreadItemTimes

	ID        string         `json:"id"`
	Type      ItemType       `json:"type"`
	Name      string         `json:"name"`
	Namespace string         `json:"namespace,omitzero"`
	Output    jsontext.Value `json:"output"`
}

// PlanItem is an agent plan item.
type PlanItem struct {
	ThreadItemTimes

	ID   string   `json:"id"`
	Type ItemType `json:"type"`
	Text string   `json:"text,omitzero"`
}

// ReasoningItem is an agent reasoning/thinking item.
type ReasoningItem struct {
	ThreadItemTimes

	ID      string   `json:"id"`
	Type    ItemType `json:"type"`
	Summary []string `json:"summary,omitzero"`
	Content []string `json:"content,omitzero"`
}

// CommandExecutionItem is a shell command execution item.
// Source indicates the origin: "agent" (default), "userShell",
// "unifiedExecStartup", or "unifiedExecInteraction".
type CommandExecutionItem struct {
	ThreadItemTimes

	ID               string                 `json:"id"`
	Type             ItemType               `json:"type"`
	PluginID         string                 `json:"pluginId,omitzero"`
	ScriptPath       string                 `json:"scriptPath,omitzero"`
	Command          string                 `json:"command,omitzero"`
	Cwd              string                 `json:"cwd,omitzero"`
	ProcessID        string                 `json:"processId,omitzero"`
	Source           CommandExecutionSource `json:"source,omitzero"`
	Status           CommandExecutionStatus `json:"status,omitzero"`
	CommandActions   []CommandAction        `json:"commandActions,omitzero"`
	AggregatedOutput *string                `json:"aggregatedOutput,omitzero"`
	ExitCode         *int                   `json:"exitCode,omitzero"`
	Duration         *base.DurationMS       `json:"durationMs,omitzero"`
}

// FileChangeItem is a file creation/modification/deletion item.
type FileChangeItem struct {
	ThreadItemTimes

	ID      string             `json:"id"`
	Type    ItemType           `json:"type"`
	Changes []FileUpdateChange `json:"changes,omitzero"`
	Status  PatchApplyStatus   `json:"status,omitzero"`
}

// McpToolCallItem is an MCP tool call item.
type McpToolCallItem struct {
	ThreadItemTimes

	ID                string                `json:"id"`
	Type              ItemType              `json:"type"`
	Server            string                `json:"server,omitzero"`
	Tool              string                `json:"tool,omitzero"`
	Status            McpToolCallStatus     `json:"status,omitzero"`
	Arguments         jsontext.Value        `json:"arguments,omitzero"`
	AppContext        McpToolCallAppContext `json:"appContext,omitzero"`
	McpAppResourceURI string                `json:"mcpAppResourceUri,omitzero"`
	McpAppUI          *McpAppUi             `json:"mcpAppUi,omitzero"`
	PluginID          string                `json:"pluginId,omitzero"`
	ReadOnlyHint      bool                  `json:"readOnlyHint,omitzero"`
	Result            *McpToolCallResult    `json:"result,omitzero"`
	Error             *McpToolCallError     `json:"error,omitzero"`
	Duration          base.DurationMS       `json:"durationMs,omitzero"`
	// EnvironmentID identifies the registration scope of the MCP server.
	EnvironmentID *string `json:"environmentId,omitzero"`
}

// McpAppUi captures the tool descriptor's UI resource and preferred presentation.
type McpAppUi struct {
	ResourceURI               string            `json:"resourceUri"`
	PreferredModelDisplayMode McpAppDisplayMode `json:"preferredModelDisplayMode"`
}

// McpAppDisplayMode is the model-selected presentation for an MCP app UI resource.
type McpAppDisplayMode string

// MCP app display modes.
const (
	McpAppDisplayModeFullscreen McpAppDisplayMode = "fullscreen"
	McpAppDisplayModeInline     McpAppDisplayMode = "inline"
)

// McpToolCallAppContext identifies the installed app context for an MCP tool call.
type McpToolCallAppContext struct {
	ConnectorID string `json:"connectorId,omitzero"`
	LinkID      string `json:"linkId,omitzero"`
	ResourceURI string `json:"resourceUri,omitzero"`
	AppName     string `json:"appName,omitzero"`
	ActionName  string `json:"actionName,omitzero"`
}

// DynamicToolCallItem is a dynamically registered tool call item.
type DynamicToolCallItem struct {
	ThreadItemTimes

	ID           string                             `json:"id"`
	Type         ItemType                           `json:"type"`
	Namespace    string                             `json:"namespace,omitzero"`
	Tool         string                             `json:"tool,omitzero"`
	Arguments    jsontext.Value                     `json:"arguments,omitzero"`
	Status       DynamicToolCallStatus              `json:"status,omitzero"`
	ContentItems []DynamicToolCallOutputContentItem `json:"contentItems,omitzero"`
	Success      *bool                              `json:"success,omitzero"`
	Duration     base.DurationMS                    `json:"durationMs,omitzero"`
}

// CollabAgentToolCallItem is a collaborative multi-agent tool call item.
type CollabAgentToolCallItem struct {
	ThreadItemTimes

	ID                string                      `json:"id"`
	Type              ItemType                    `json:"type"`
	Tool              CollabAgentTool             `json:"tool,omitzero"`
	Status            CollabAgentToolCallStatus   `json:"status,omitzero"`
	SenderThreadID    string                      `json:"senderThreadId,omitzero"`
	ReceiverThreadIDs []string                    `json:"receiverThreadIds,omitzero"`
	Prompt            string                      `json:"prompt,omitzero"`
	Model             string                      `json:"model,omitzero"`
	ReasoningEffort   ReasoningEffort             `json:"reasoningEffort,omitzero"`
	AgentsStates      map[string]CollabAgentState `json:"agentsStates,omitzero"`
}

// SubAgentActivityKind identifies a sub-agent lifecycle activity.
type SubAgentActivityKind string

// Sub-agent activity kind constants.
const (
	// SubAgentActivityKindStarted identifies a newly started sub-agent.
	SubAgentActivityKindStarted SubAgentActivityKind = "started"
	// SubAgentActivityKindInteracted identifies an interaction with a sub-agent.
	SubAgentActivityKindInteracted SubAgentActivityKind = "interacted"
	// SubAgentActivityKindInterrupted identifies an interrupted sub-agent.
	SubAgentActivityKindInterrupted SubAgentActivityKind = "interrupted"
	// SubAgentActivityKindCompleted identifies a completed sub-agent.
	SubAgentActivityKindCompleted SubAgentActivityKind = "completed"
)

// SubAgentActivityItem reports a sub-agent lifecycle activity.
type SubAgentActivityItem struct {
	ThreadItemTimes

	ID            string               `json:"id"`
	Type          ItemType             `json:"type"`
	Kind          SubAgentActivityKind `json:"kind,omitzero"`
	AgentThreadID string               `json:"agentThreadId,omitzero"`
	AgentPath     string               `json:"agentPath,omitzero"`
	// Model and [ReasoningEffort] report resolved settings at sub-agent creation.
	Model           string          `json:"model,omitzero"`
	ReasoningEffort ReasoningEffort `json:"reasoningEffort,omitzero"`
}

// CollabAgentState describes the state of a collaborative agent.
type CollabAgentState struct {
	Status  CollabAgentStatus `json:"status"`
	Message *string           `json:"message,omitzero"`
}

// MemoryCitation describes memory citations attached to an agent message.
type MemoryCitation struct {
	Entries   []MemoryCitationEntry `json:"entries"`
	ThreadIDs []string              `json:"threadIds"`
}

// MemoryCitationEntry describes one memory citation span.
type MemoryCitationEntry struct {
	Path      string `json:"path"`
	LineStart uint32 `json:"lineStart"`
	LineEnd   uint32 `json:"lineEnd"`
	Note      string `json:"note"`
}

// WebSearchItem is a web search item.
type WebSearchItem struct {
	ThreadItemTimes

	ID      string           `json:"id"`
	Type    ItemType         `json:"type"`
	Query   string           `json:"query,omitzero"`
	Action  *WebSearchAction `json:"action,omitzero"`
	Results []jsontext.Value `json:"results,omitzero"`
}

// ImageViewItem is an image viewing item.
type ImageViewItem struct {
	ThreadItemTimes

	ID   string   `json:"id"`
	Type ItemType `json:"type"`
	Path string   `json:"path,omitzero"`
}

// SleepItem is an interruptible sleep tool item.
type SleepItem struct {
	ThreadItemTimes

	ID       string          `json:"id"`
	Type     ItemType        `json:"type"`
	Duration base.DurationMS `json:"durationMs,omitzero"`
}

// ImageGenerationItem is an image generation item.
type ImageGenerationItem struct {
	ThreadItemTimes

	ID                    string                 `json:"id"`
	Type                  ItemType               `json:"type"`
	Status                string                 `json:"status,omitzero"`
	RevisedPrompt         string                 `json:"revisedPrompt,omitzero"`
	Result                string                 `json:"result,omitzero"`
	TransparentBackground bool                   `json:"transparentBackground,omitzero"`
	Failure               ImageGenerationFailure `json:"failure,omitzero"`
	SavedPath             string                 `json:"savedPath,omitzero"`
}

// ImageGenerationFailure describes a failed image generation request.
type ImageGenerationFailure struct {
	Type     string     `json:"type"`
	LimitID  string     `json:"limitId"`
	ResetsAt base.TimeS `json:"resetsAt,omitzero"`
}

// HookPromptItem is a hook execution prompt item.
type HookPromptItem struct {
	ThreadItemTimes

	ID        string               `json:"id"`
	Type      ItemType             `json:"type"`
	Fragments []HookPromptFragment `json:"fragments,omitzero"`
}

// EnteredReviewModeItem signals the agent entered review mode.
type EnteredReviewModeItem struct {
	ThreadItemTimes

	ID     string   `json:"id"`
	Type   ItemType `json:"type"`
	Review string   `json:"review,omitzero"`
}

// ExitedReviewModeItem signals the agent exited review mode.
type ExitedReviewModeItem struct {
	ThreadItemTimes

	ID     string   `json:"id"`
	Type   ItemType `json:"type"`
	Review string   `json:"review,omitzero"`
}

// ContextCompactionThreadItem signals a context window compaction.
type ContextCompactionThreadItem struct {
	ThreadItemTimes

	ID   string   `json:"id"`
	Type ItemType `json:"type"`
}

// HookPromptFragment is one hook execution prompt fragment.
type HookPromptFragment struct {
	Text      string `json:"text"`
	HookRunID string `json:"hookRunId"`
}

// UserMessageItem is a user-submitted message item.
type UserMessageItem struct {
	ThreadItemTimes

	ID       string      `json:"id"`
	Type     ItemType    `json:"type"`
	ClientID *string     `json:"clientId,omitzero"`
	Content  []UserInput `json:"content,omitzero"`
}

// Item field types.

// CommandActionType identifies a parsed command action variant.
type CommandActionType string

// Command action type constants.
const (
	CommandActionTypeRead      CommandActionType = "read"
	CommandActionTypeListFiles CommandActionType = "listFiles"
	CommandActionTypeSearch    CommandActionType = "search"
	CommandActionTypeUnknown   CommandActionType = "unknown"
)

// CommandAction describes one best-effort parsed shell command action.
type CommandAction struct {
	Type    CommandActionType `json:"type"`
	Command string            `json:"command"`
	Name    string            `json:"name,omitzero"`
	Path    string            `json:"path,omitzero"`
	Query   string            `json:"query,omitzero"`
}

// FileUpdateChange describes a single file change within a fileChange item.
type FileUpdateChange struct {
	Path string          `json:"path"`
	Kind PatchChangeKind `json:"kind"`
	Diff string          `json:"diff,omitzero"`
}

// DynamicToolCallOutputContentItemType identifies a dynamic tool output content item.
type DynamicToolCallOutputContentItemType string

// Dynamic tool output content item type constants.
const (
	DynamicToolCallOutputContentItemTypeInputText  DynamicToolCallOutputContentItemType = "inputText"
	DynamicToolCallOutputContentItemTypeInputImage DynamicToolCallOutputContentItemType = "inputImage"
)

// DynamicToolCallOutputContentItem is one dynamic tool output content item.
type DynamicToolCallOutputContentItem struct {
	Type     DynamicToolCallOutputContentItemType `json:"type"`
	Text     string                               `json:"text,omitzero"`
	ImageURL string                               `json:"imageUrl,omitzero"`
}

// PatchChangeKind is the discriminated kind for [FileUpdateChange].
type PatchChangeKind struct {
	Type     PatchChangeKindType `json:"type"`
	MovePath *string             `json:"movePath,omitzero"`
}

// WebSearchAction is the action object within a webSearch item.
type WebSearchAction struct {
	Type    WebSearchActionType `json:"type"`
	Query   string              `json:"query,omitzero"`
	Queries []string            `json:"queries,omitzero"`
	URL     string              `json:"url,omitzero"`
	Pattern string              `json:"pattern,omitzero"`
}

// McpToolCallResult holds the result of a successful MCP tool call.
type McpToolCallResult struct {
	Content           []jsontext.Value `json:"content"`
	StructuredContent jsontext.Value   `json:"structuredContent,omitzero"`
	Meta              jsontext.Value   `json:"_meta,omitzero"`
}

// McpToolCallError holds the error from a failed MCP tool call.
type McpToolCallError struct {
	Message string `json:"message"`
}

// Token usage.

// ThreadTokenUsageUpdatedNotification holds params for thread/tokenUsage/updated notifications.
type ThreadTokenUsageUpdatedNotification struct {
	ThreadID   string           `json:"threadId"`
	TurnID     string           `json:"turnId"`
	TokenUsage ThreadTokenUsage `json:"tokenUsage"`
}

// ThreadTokenUsage holds cumulative and per-turn token usage for a thread.
type ThreadTokenUsage struct {
	Total              TokenUsageBreakdown `json:"total"`
	Last               TokenUsageBreakdown `json:"last"`
	ModelContextWindow *int64              `json:"modelContextWindow,omitzero"`
}

// TokenUsageBreakdown contains a detailed breakdown of token counts.
type TokenUsageBreakdown struct {
	TotalTokens           int64 `json:"totalTokens"`
	InputTokens           int64 `json:"inputTokens"`
	CachedInputTokens     int64 `json:"cachedInputTokens"`
	CacheWriteInputTokens int64 `json:"cacheWriteInputTokens"`
	OutputTokens          int64 `json:"outputTokens"`
	ReasoningOutputTokens int64 `json:"reasoningOutputTokens"`
}

// To copies the token counts into out, leaving the other fields intact.
//
// inputTokens includes cachedInputTokens (recordings: total = input + output).
// cacheWriteInputTokens follows the Responses API, which includes cache writes
// in input_tokens.
func (t *TokenUsageBreakdown) To(out *genai.Usage) {
	out.InputTokens = t.InputTokens
	out.InputCachedTokens = t.CachedInputTokens
	out.InputCacheWriteTokens = t.CacheWriteInputTokens
	out.ReasoningTokens = t.ReasoningOutputTokens
	out.OutputTokens = t.OutputTokens
	out.TotalTokens = t.TotalTokens
}

// TurnPlanStepStatus is a plan step lifecycle state.
type TurnPlanStepStatus string

// Turn plan step status constants.
const (
	TurnPlanStepStatusPending    TurnPlanStepStatus = "pending"
	TurnPlanStepStatusInProgress TurnPlanStepStatus = "inProgress"
	TurnPlanStepStatusCompleted  TurnPlanStepStatus = "completed"
)

// TurnPlanStep is one step in a turn plan update.
type TurnPlanStep struct {
	Step   string             `json:"step"`
	Status TurnPlanStepStatus `json:"status"`
}

// Delta notification params.

// CommandExecutionOutputDeltaNotification holds params for item/commandExecution/outputDelta.
type CommandExecutionOutputDeltaNotification struct {
	ThreadID string `json:"threadId"`
	TurnID   string `json:"turnId"`
	ItemID   string `json:"itemId"`
	Delta    string `json:"delta"`
}

// TerminalInteractionNotification holds params for item/commandExecution/terminalInteraction.
type TerminalInteractionNotification struct {
	ThreadID  string `json:"threadId"`
	TurnID    string `json:"turnId"`
	ItemID    string `json:"itemId"`
	ProcessID string `json:"processId"`
	Stdin     string `json:"stdin"`
}

// FileChangePatchUpdatedNotification holds params for item/fileChange/patchUpdated.
type FileChangePatchUpdatedNotification struct {
	ThreadID string             `json:"threadId"`
	TurnID   string             `json:"turnId"`
	ItemID   string             `json:"itemId"`
	Changes  []FileUpdateChange `json:"changes"`
}

// ReasoningSummaryTextDeltaNotification holds params for item/reasoning/summaryTextDelta.
type ReasoningSummaryTextDeltaNotification struct {
	ThreadID     string `json:"threadId"`
	TurnID       string `json:"turnId"`
	ItemID       string `json:"itemId"`
	Delta        string `json:"delta"`
	SummaryIndex int    `json:"summaryIndex"`
}

// ReasoningSummaryPartAddedNotification holds params for item/reasoning/summaryPartAdded.
type ReasoningSummaryPartAddedNotification struct {
	ThreadID     string `json:"threadId"`
	TurnID       string `json:"turnId"`
	ItemID       string `json:"itemId"`
	SummaryIndex int    `json:"summaryIndex"`
}

// ReasoningTextDeltaNotification holds params for item/reasoning/textDelta.
type ReasoningTextDeltaNotification struct {
	ThreadID     string `json:"threadId"`
	TurnID       string `json:"turnId"`
	ItemID       string `json:"itemId"`
	Delta        string `json:"delta"`
	ContentIndex int    `json:"contentIndex"`
}

// PlanDeltaNotification holds params for item/plan/delta.
type PlanDeltaNotification struct {
	ThreadID string `json:"threadId"`
	TurnID   string `json:"turnId"`
	ItemID   string `json:"itemId"`
	Delta    string `json:"delta"`
}

// McpToolCallProgressNotification holds params for item/mcpToolCall/progress.
type McpToolCallProgressNotification struct {
	ThreadID string `json:"threadId"`
	TurnID   string `json:"turnId"`
	ItemID   string `json:"itemId"`
	Message  string `json:"message"`
}

// RawResponseItemCompletedNotification holds params for rawResponseItem/completed.
type RawResponseItemCompletedNotification struct {
	ThreadID string         `json:"threadId"`
	TurnID   string         `json:"turnId"`
	Item     jsontext.Value `json:"item"`
}

// ItemGuardianApprovalReviewStartedNotification holds params for item/autoApprovalReview/started.
type ItemGuardianApprovalReviewStartedNotification struct {
	ThreadID     string                       `json:"threadId"`
	TurnID       string                       `json:"turnId"`
	StartedAt    base.TimeMS                  `json:"startedAtMs"`
	ReviewID     string                       `json:"reviewId"`
	TargetItemID *string                      `json:"targetItemId,omitzero"`
	Review       GuardianApprovalReview       `json:"review"`
	Action       GuardianApprovalReviewAction `json:"action"`
}

// ItemGuardianApprovalReviewCompletedNotification holds params for item/autoApprovalReview/completed.
type ItemGuardianApprovalReviewCompletedNotification struct {
	ThreadID       string                       `json:"threadId"`
	TurnID         string                       `json:"turnId"`
	StartedAt      base.TimeMS                  `json:"startedAtMs"`
	CompletedAt    base.TimeMS                  `json:"completedAtMs"`
	ReviewID       string                       `json:"reviewId"`
	TargetItemID   *string                      `json:"targetItemId,omitzero"`
	DecisionSource AutoReviewDecisionSource     `json:"decisionSource"`
	Review         GuardianApprovalReview       `json:"review"`
	Action         GuardianApprovalReviewAction `json:"action"`
}

// GuardianApprovalReviewStatus is an approval auto-review lifecycle status.
type GuardianApprovalReviewStatus string

// Guardian approval review status constants.
const (
	GuardianApprovalReviewStatusInProgress GuardianApprovalReviewStatus = "inProgress"
	GuardianApprovalReviewStatusApproved   GuardianApprovalReviewStatus = "approved"
	GuardianApprovalReviewStatusDenied     GuardianApprovalReviewStatus = "denied"
	GuardianApprovalReviewStatusTimedOut   GuardianApprovalReviewStatus = "timedOut"
	GuardianApprovalReviewStatusAborted    GuardianApprovalReviewStatus = "aborted"
)

// GuardianRiskLevel is the risk level assigned by approval auto-review.
type GuardianRiskLevel string

// Guardian risk level constants.
const (
	GuardianRiskLevelLow      GuardianRiskLevel = "low"
	GuardianRiskLevelMedium   GuardianRiskLevel = "medium"
	GuardianRiskLevelHigh     GuardianRiskLevel = "high"
	GuardianRiskLevelCritical GuardianRiskLevel = "critical"
)

// GuardianUserAuthorization is the authorization level assigned by approval auto-review.
type GuardianUserAuthorization string

// Guardian user authorization constants.
const (
	GuardianUserAuthorizationUnknown GuardianUserAuthorization = "unknown"
	GuardianUserAuthorizationLow     GuardianUserAuthorization = "low"
	GuardianUserAuthorizationMedium  GuardianUserAuthorization = "medium"
	GuardianUserAuthorizationHigh    GuardianUserAuthorization = "high"
)

// GuardianApprovalReview is the approval auto-review payload.
type GuardianApprovalReview struct {
	Status            GuardianApprovalReviewStatus `json:"status"`
	RiskLevel         *GuardianRiskLevel           `json:"riskLevel,omitzero"`
	UserAuthorization *GuardianUserAuthorization   `json:"userAuthorization,omitzero"`
	Rationale         *string                      `json:"rationale,omitzero"`
}

// GuardianCommandSource identifies the command source under guardian review.
type GuardianCommandSource string

// Guardian command source constants.
const (
	GuardianCommandSourceShell       GuardianCommandSource = "shell"
	GuardianCommandSourceUnifiedExec GuardianCommandSource = "unifiedExec"
)

// NetworkApprovalProtocol is the protocol for network approval review actions.
type NetworkApprovalProtocol string

// Network approval protocol constants.
const (
	NetworkApprovalProtocolHTTP      NetworkApprovalProtocol = "http"
	NetworkApprovalProtocolHTTPS     NetworkApprovalProtocol = "https"
	NetworkApprovalProtocolSocks5TCP NetworkApprovalProtocol = "socks5Tcp"
	NetworkApprovalProtocolSocks5UDP NetworkApprovalProtocol = "socks5Udp"
)

// GuardianApprovalReviewAction is a flattened tagged union for guardian review actions.
type GuardianApprovalReviewAction struct {
	Type          string                  `json:"type"`
	Source        GuardianCommandSource   `json:"source,omitzero"`
	Command       string                  `json:"command,omitzero"`
	Cwd           string                  `json:"cwd,omitzero"`
	Program       string                  `json:"program,omitzero"`
	Argv          []string                `json:"argv,omitzero"`
	Files         []string                `json:"files,omitzero"`
	Target        string                  `json:"target,omitzero"`
	Host          string                  `json:"host,omitzero"`
	Protocol      NetworkApprovalProtocol `json:"protocol,omitzero"`
	Port          *uint16                 `json:"port,omitzero"`
	Server        string                  `json:"server,omitzero"`
	ToolName      string                  `json:"toolName,omitzero"`
	ConnectorID   *string                 `json:"connectorId,omitzero"`
	ConnectorName *string                 `json:"connectorName,omitzero"`
	ToolTitle     *string                 `json:"toolTitle,omitzero"`
	Reason        *string                 `json:"reason,omitzero"`
	Permissions   jsontext.Value          `json:"permissions,omitzero"`
}

// Model rerouting.

// ModelReroutedNotification holds params for model/rerouted.
type ModelReroutedNotification struct {
	ThreadID  string             `json:"threadId"`
	TurnID    string             `json:"turnId"`
	FromModel string             `json:"fromModel"`
	ToModel   string             `json:"toModel"`
	Reason    ModelRerouteReason `json:"reason,omitzero"`
}

// Model list (handshake response).

// ModelListParams holds pagination options for model/list.
type ModelListParams struct {
	// ModelProvider lists models for this configured provider instead of the
	// app-server default.
	ModelProvider string `json:"modelProvider,omitzero"`
	Cursor        string `json:"cursor,omitzero"`
	Limit         int    `json:"limit,omitzero"`
	IncludeHidden bool   `json:"includeHidden,omitzero"`
}

// ModelListResponse is the result of a model/list request.
type ModelListResponse struct {
	Data       []ModelInfo `json:"data"`
	NextCursor string      `json:"nextCursor,omitzero"`
}

// ModelInfo describes a single model in a model/list result.
type ModelInfo struct {
	ID                        string               `json:"id"`
	DisplayName               string               `json:"displayName,omitzero"`
	Model                     string               `json:"model,omitzero"`
	Description               string               `json:"description,omitzero"`
	DefaultReasoningEffort    ReasoningEffort      `json:"defaultReasoningEffort,omitzero"`
	Hidden                    bool                 `json:"hidden,omitzero"`
	IsDefault                 bool                 `json:"isDefault,omitzero"`
	SupportsPersonality       bool                 `json:"supportsPersonality,omitzero"`
	Upgrade                   string               `json:"upgrade,omitzero"`
	UpgradeInfo               ModelUpgradeInfo     `json:"upgradeInfo,omitzero"`
	AvailabilityNux           ModelAvailabilityNux `json:"availabilityNux,omitzero"`
	SupportedReasoningEfforts []ModelReasoningOpt  `json:"supportedReasoningEfforts,omitzero"`
	InputModalities           []InputModality      `json:"inputModalities,omitzero"`
	AdditionalSpeedTiers      []string             `json:"additionalSpeedTiers,omitzero"`
	ServiceTiers              []ModelServiceTier   `json:"serviceTiers,omitzero"`
	DefaultServiceTier        string               `json:"defaultServiceTier,omitzero"`
	ModelSpecialty            ModelSpecialty       `json:"modelSpecialty,omitzero"`
	MultiAgentVersion         MultiAgentVersion    `json:"multiAgentVersion,omitzero"`
	AvailableAccessPrograms   *ModelAccessPrograms `json:"availableAccessPrograms,omitzero"`
}

// ModelAccessPrograms lists caller-specific explicit access programs from model discovery.
type ModelAccessPrograms struct {
	Cyber []CyberAccessProgram `json:"cyber"`
}

// CyberAccessProgram identifies an explicit cyber access selection.
type CyberAccessProgram string

// Cyber access programs.
const (
	CyberAccessProgramDaybreakBlue CyberAccessProgram = "daybreakBlue"
	CyberAccessProgramDaybreakRed  CyberAccessProgram = "daybreakRed"
	CyberAccessProgramStandard     CyberAccessProgram = "standard"
)

// ModelSpecialty identifies a model optimized for a specialized workload.
type ModelSpecialty string

// Model specialty values.
const (
	ModelSpecialtyCyber ModelSpecialty = "cyber"
)

// MultiAgentVersion identifies the multi-agent protocol supported by a model.
type MultiAgentVersion string

// Multi-agent protocol versions.
const (
	MultiAgentVersionDisabled MultiAgentVersion = "disabled"
	MultiAgentVersionV1       MultiAgentVersion = "v1"
	MultiAgentVersionV2       MultiAgentVersion = "v2"
)

// ModelAvailabilityNux holds a new-user-experience announcement for a model.
type ModelAvailabilityNux struct {
	Message string `json:"message,omitzero"`
}

// ModelUpgradeInfo holds upgrade migration information for a model.
type ModelUpgradeInfo struct {
	MigrationMarkdown string     `json:"migrationMarkdown,omitzero"`
	Model             string     `json:"model,omitzero"`
	ModelLink         string     `json:"modelLink,omitzero"`
	UpgradeCopy       string     `json:"upgradeCopy,omitzero"`
	RetirementAt      base.TimeS `json:"retirementAt,omitzero"`
}

// ModelReasoningOpt describes a supported reasoning effort level.
type ModelReasoningOpt struct {
	ReasoningEffort ReasoningEffort `json:"reasoningEffort"`
	Description     string          `json:"description,omitzero"`
}

// ModelServiceTier describes an available model service tier.
type ModelServiceTier struct {
	ID          string `json:"id"`
	Name        string `json:"name"`
	Description string `json:"description"`
}

// Account notifications and rate-limit responses.

// AuthMode identifies the active Codex authentication mode.
type AuthMode string

// Auth mode constants.
const (
	AuthModeAPIKey              AuthMode = "apikey"
	AuthModeChatGPT             AuthMode = "chatgpt"
	AuthModeChatGPTAuthTokens   AuthMode = "chatgptAuthTokens"
	AuthModeAgentIdentity       AuthMode = "agentIdentity"
	AuthModePersonalAccessToken AuthMode = "personalAccessToken"
	AuthModeBedrockAPIKey       AuthMode = "bedrockApiKey"
	AuthModeBedrockAccessKeys   AuthMode = "bedrockAccessKeys"
	AuthModeHeaders             AuthMode = "headers"
)

// RemoteControlConnectionStatus identifies the remote-control connection state.
type RemoteControlConnectionStatus string

// Remote-control connection states.
const (
	RemoteControlConnected  RemoteControlConnectionStatus = "connected"
	RemoteControlConnecting RemoteControlConnectionStatus = "connecting"
	RemoteControlDisabled   RemoteControlConnectionStatus = "disabled"
	RemoteControlErrored    RemoteControlConnectionStatus = "errored"
)

// RemoteControlStatusChangedNotification holds params for remoteControl/status/changed.
// Its shape follows the Codex 0.159.3 app-server protocol.
type RemoteControlStatusChangedNotification struct {
	Status         RemoteControlConnectionStatus `json:"status"`
	ServerName     string                        `json:"serverName"`
	InstallationID string                        `json:"installationId"`
	EnvironmentID  *string                       `json:"environmentId"`
}

// AccountUpdatedNotification holds params for account/updated.
type AccountUpdatedNotification struct {
	AuthMode AuthMode            `json:"authMode,omitzero"`
	PlanType PlanType            `json:"planType,omitzero"`
	Reason   AccountUpdateReason `json:"reason,omitzero"`
}

// AccountUpdateReason identifies why the server emitted an account update.
type AccountUpdateReason string

// Account update reasons.
const (
	AccountUpdateReasonUnknown               AccountUpdateReason = "unknown"
	AccountUpdateReasonWorkspaceRoutingReady AccountUpdateReason = "workspaceRoutingReady"
)

// GatewayOAuthStatus describes provider gateway authentication readiness.
type GatewayOAuthStatus string

// Gateway OAuth states.
const (
	GatewayOAuthStatusFailed    GatewayOAuthStatus = "failed"
	GatewayOAuthStatusNotReady  GatewayOAuthStatus = "notReady"
	GatewayOAuthStatusStarted   GatewayOAuthStatus = "started"
	GatewayOAuthStatusSucceeded GatewayOAuthStatus = "succeeded"
)

// GatewayOAuthChangedNotification holds params for account/gatewayOAuth/changed.
type GatewayOAuthChangedNotification struct {
	// AuthURL is an authorization handoff and must not be logged.
	AuthURL    string             `json:"authUrl,omitzero"`
	ProviderID string             `json:"providerId"`
	Status     GatewayOAuthStatus `json:"status"`
	Error      string             `json:"error,omitzero"`
}

// AccountLoginCompletedNotification holds params for account/login/completed.
type AccountLoginCompletedNotification struct {
	LoginID              string                      `json:"loginId,omitzero"`
	Success              bool                        `json:"success"`
	Error                string                      `json:"error,omitzero"`
	OnboardingEntrypoint DesktopOnboardingEntrypoint `json:"onboardingEntrypoint,omitzero"`
}

// DesktopOnboardingEntrypoint identifies a provider onboarding flow.
type DesktopOnboardingEntrypoint string

// DesktopOnboardingEntrypointLifeSciences identifies life-sciences onboarding.
const DesktopOnboardingEntrypointLifeSciences DesktopOnboardingEntrypoint = "life_sciences"

// ConfigReadParams holds the params for config/read.
type ConfigReadParams struct {
	IncludeLayers bool `json:"includeLayers,omitzero"`
	// CWD resolves project config layers between it and the project root.
	CWD string `json:"cwd,omitzero"`
}

// ConfigReadResponse is the response to config/read.
type ConfigReadResponse struct {
	Config  Config                         `json:"config"`
	Origins map[string]ConfigLayerMetadata `json:"origins"`
	// Layers is set only when [ConfigReadParams.IncludeLayers] is true.
	Layers []ConfigLayer `json:"layers,omitzero"`
}

// Config is the effective Codex configuration, with config.toml field names.
//
// Upstream flattens config.toml keys it does not name into Additional; this
// type names the keys from codex-rs/config/src/config_toml.rs that clients
// read.
type Config struct {
	Model                           string                     `json:"model,omitzero"`
	ReviewModel                     string                     `json:"review_model,omitzero"`
	ModelContextWindow              int64                      `json:"model_context_window,omitzero"`
	ModelAutoCompactTokenLimit      int64                      `json:"model_auto_compact_token_limit,omitzero"`
	ModelAutoCompactTokenLimitScope AutoCompactTokenLimitScope `json:"model_auto_compact_token_limit_scope,omitzero"`
	ModelProvider                   string                     `json:"model_provider,omitzero"`
	ApprovalPolicy                  jsontext.Value             `json:"approval_policy,omitzero"`
	// ApprovalsReviewer is experimental.
	ApprovalsReviewer        ApprovalsReviewer `json:"approvals_reviewer,omitzero"`
	SandboxMode              SandboxMode       `json:"sandbox_mode,omitzero"`
	SandboxWorkspaceWrite    jsontext.Value    `json:"sandbox_workspace_write,omitzero"`
	ForcedChatgptWorkspaceID jsontext.Value    `json:"forced_chatgpt_workspace_id,omitzero"`
	ForcedLoginMethod        ForcedLoginMethod `json:"forced_login_method,omitzero"`
	WebSearch                WebSearchMode     `json:"web_search,omitzero"`
	Tools                    jsontext.Value    `json:"tools,omitzero"`
	Instructions             string            `json:"instructions,omitzero"`
	DeveloperInstructions    string            `json:"developer_instructions,omitzero"`
	CompactPrompt            string            `json:"compact_prompt,omitzero"`
	ModelReasoningEffort     ReasoningEffort   `json:"model_reasoning_effort,omitzero"`
	ModelReasoningSummary    ReasoningSummary  `json:"model_reasoning_summary,omitzero"`
	ModelVerbosity           Verbosity         `json:"model_verbosity,omitzero"`
	ServiceTier              string            `json:"service_tier,omitzero"`
	Analytics                jsontext.Value    `json:"analytics,omitzero"`
	// Apps is experimental.
	Apps        jsontext.Value            `json:"apps,omitzero"`
	BrowserUse  jsontext.Value            `json:"browser_use,omitzero"`
	ComputerUse jsontext.Value            `json:"computer_use,omitzero"`
	Desktop     map[string]jsontext.Value `json:"desktop,omitzero"`
	// OpenAIBaseURL overrides the OpenAI API endpoint.
	OpenAIBaseURL string `json:"openai_base_url,omitzero"`
	// ChatGPTBaseURL overrides the ChatGPT backend endpoint.
	ChatGPTBaseURL string `json:"chatgpt_base_url,omitzero"`
	// Additional holds the other config.toml keys.
	Additional map[string]jsontext.Value `json:",unknown"`
}

// ConfigLayerMetadata identifies the config layer that set a value.
type ConfigLayerMetadata struct {
	// Name is the tagged ConfigLayerSource union.
	Name    jsontext.Value `json:"name"`
	Version string         `json:"version"`
}

// ConfigLayer is one config layer returned by config/read.
type ConfigLayer struct {
	// Name is the tagged ConfigLayerSource union.
	Name           jsontext.Value `json:"name"`
	Version        string         `json:"version"`
	Config         jsontext.Value `json:"config"`
	DisabledReason string         `json:"disabledReason,omitzero"`
}

// AutoCompactTokenLimitScope selects what counts against the auto-compaction limit.
type AutoCompactTokenLimitScope string

// Auto-compaction limit scope constants.
const (
	// AutoCompactTokenLimitScopeTotal counts the full active context.
	AutoCompactTokenLimitScopeTotal AutoCompactTokenLimitScope = "total"
	// AutoCompactTokenLimitScopeBodyAfterPrefix counts sampled output and later
	// growth after the carried window prefix.
	AutoCompactTokenLimitScopeBodyAfterPrefix AutoCompactTokenLimitScope = "body_after_prefix"
)

// ForcedLoginMethod restricts the login method.
type ForcedLoginMethod string

// Forced login method constants.
const (
	ForcedLoginMethodAPI     ForcedLoginMethod = "api"
	ForcedLoginMethodChatgpt ForcedLoginMethod = "chatgpt"
)

// Verbosity controls the model's output verbosity.
type Verbosity string

// Verbosity constants.
const (
	VerbosityHigh   Verbosity = "high"
	VerbosityLow    Verbosity = "low"
	VerbosityMedium Verbosity = "medium"
)

// WebSearchMode controls web search access.
type WebSearchMode string

// Web search mode constants.
const (
	WebSearchModeCached   WebSearchMode = "cached"
	WebSearchModeDisabled WebSearchMode = "disabled"
	WebSearchModeIndexed  WebSearchMode = "indexed"
	WebSearchModeLive     WebSearchMode = "live"
)

// GetAccountRateLimitsParams holds the optional params for account/rateLimits/read.
type GetAccountRateLimitsParams struct {
	// ThreadID selects the loaded thread's provider; empty selects the default provider.
	ThreadID                  string `json:"threadId,omitzero"`
	SupportsLunaReserve       bool   `json:"supportsLunaReserve,omitzero"`
	ExcludeResetCreditDetails bool   `json:"excludeResetCreditDetails,omitzero"`
}

// GetAccountRateLimitsResponse is the response to account/rateLimits/read.
type GetAccountRateLimitsResponse struct {
	// OrdinaryUsageAllowed is nil when unavailable; do not infer recovery from
	// percentages or reset times.
	OrdinaryUsageAllowed  *bool                         `json:"ordinaryUsageAllowed,omitzero"`
	RateLimits            RateLimitSnapshot             `json:"rateLimits"`
	RateLimitsByLimitID   map[string]RateLimitSnapshot  `json:"rateLimitsByLimitId,omitzero"`
	RateLimitResetCredits *RateLimitResetCreditsSummary `json:"rateLimitResetCredits,omitzero"`
	AccountID             string                        `json:"accountId,omitzero"`
	RateLimitUpsell       base.Unknown                  `json:"rateLimitUpsell,omitzero"`
}

// RateLimitResetCreditsSummary summarizes available rate-limit reset credits.
type RateLimitResetCreditsSummary struct {
	AvailableCount int64                  `json:"availableCount"`
	Credits        []RateLimitResetCredit `json:"credits,omitzero"`
}

// RateLimitResetCredit is one available account rate-limit reset credit.
type RateLimitResetCredit struct {
	ID          string                     `json:"id"`
	ResetType   RateLimitResetType         `json:"resetType"`
	Status      RateLimitResetCreditStatus `json:"status"`
	GrantedAt   base.TimeS                 `json:"grantedAt"`
	ExpiresAt   base.TimeS                 `json:"expiresAt,omitzero"`
	Title       string                     `json:"title,omitzero"`
	Description string                     `json:"description,omitzero"`
}

// RateLimitResetType identifies the quota reset performed by a credit.
type RateLimitResetType string

// Rate-limit reset types.
const (
	RateLimitResetTypeCodexRateLimits RateLimitResetType = "codexRateLimits"
	RateLimitResetTypeUnknown         RateLimitResetType = "unknown"
)

// RateLimitResetCreditStatus is a reset-credit lifecycle status.
type RateLimitResetCreditStatus string

// Rate-limit reset credit statuses.
const (
	RateLimitResetCreditStatusAvailable RateLimitResetCreditStatus = "available"
	RateLimitResetCreditStatusRedeeming RateLimitResetCreditStatus = "redeeming"
	RateLimitResetCreditStatusRedeemed  RateLimitResetCreditStatus = "redeemed"
	RateLimitResetCreditStatusUnknown   RateLimitResetCreditStatus = "unknown"
)

// ConsumeAccountRateLimitResetCreditParams holds params for account/rateLimitResetCredit/consume.
type ConsumeAccountRateLimitResetCreditParams struct {
	IdempotencyKey string `json:"idempotencyKey"`
	CreditID       string `json:"creditId,omitzero"`
}

// ConsumeAccountRateLimitResetCreditResponse is the response to account/rateLimitResetCredit/consume.
type ConsumeAccountRateLimitResetCreditResponse struct {
	Outcome ConsumeAccountRateLimitResetCreditOutcome `json:"outcome"`
}

// ConsumeAccountRateLimitResetCreditOutcome is the result of consuming a rate-limit reset credit.
type ConsumeAccountRateLimitResetCreditOutcome string

// Rate-limit reset credit outcome constants.
const (
	ConsumeAccountRateLimitResetCreditOutcomeReset           ConsumeAccountRateLimitResetCreditOutcome = "reset"
	ConsumeAccountRateLimitResetCreditOutcomeNothingToReset  ConsumeAccountRateLimitResetCreditOutcome = "nothingToReset"
	ConsumeAccountRateLimitResetCreditOutcomeNoCredit        ConsumeAccountRateLimitResetCreditOutcome = "noCredit"
	ConsumeAccountRateLimitResetCreditOutcomeAlreadyRedeemed ConsumeAccountRateLimitResetCreditOutcome = "alreadyRedeemed"
)

// AccountRateLimitsUpdatedNotification holds params for account/rateLimits/updated.
//
// It is a sparse rolling rate-limit update. Clients should merge available
// fields into the latest account/rateLimits/read snapshot or refetch it.
type AccountRateLimitsUpdatedNotification struct {
	RateLimits RateLimitSnapshot `json:"rateLimits"`
}

// RateLimitSnapshot is a Codex account rate-limit snapshot.
type RateLimitSnapshot struct {
	LimitID         string                     `json:"limitId,omitzero"`
	LimitName       string                     `json:"limitName,omitzero"`
	NormalModelSlug string                     `json:"normalModelSlug,omitzero"`
	Primary         *RateLimitWindow           `json:"primary,omitzero"`
	Secondary       *RateLimitWindow           `json:"secondary,omitzero"`
	Credits         *CreditsSnapshot           `json:"credits,omitzero"`
	IndividualLimit *SpendControlLimitSnapshot `json:"individualLimit,omitzero"`
	// SpendControlReached is nil when the backend does not report it.
	SpendControlReached  *bool                `json:"spendControlReached,omitzero"`
	PlanType             PlanType             `json:"planType,omitzero"`
	RateLimitReachedType RateLimitReachedType `json:"rateLimitReachedType,omitzero"`
}

// PlanType identifies a Codex account plan.
type PlanType string

// Plan type constants.
const (
	PlanTypeFree                        PlanType = "free"
	PlanTypeGo                          PlanType = "go"
	PlanTypePlus                        PlanType = "plus"
	PlanTypePro                         PlanType = "pro"
	PlanTypeProLite                     PlanType = "prolite"
	PlanTypeTeam                        PlanType = "team"
	PlanTypeSelfServeBusinessUsageBased PlanType = "self_serve_business_usage_based"
	PlanTypeSelfServeBusinessProLite    PlanType = "self_serve_business_prolite"
	PlanTypeBusiness                    PlanType = "business"
	PlanTypeEnt26                       PlanType = "ent26"
	PlanTypeEnterpriseCbpAutomation     PlanType = "enterprise_cbp_automation"
	PlanTypeEnterpriseCbpUsageBased     PlanType = "enterprise_cbp_usage_based"
	PlanTypeEnterprise                  PlanType = "enterprise"
	PlanTypeEdu                         PlanType = "edu"
	PlanTypeEduPlus                     PlanType = "edu_plus"
	PlanTypeEduPro                      PlanType = "edu_pro"
	PlanTypeUnknown                     PlanType = "unknown"
)

// RateLimitReachedType identifies which account limit was exhausted.
type RateLimitReachedType string

// Rate-limit reached type constants.
const (
	RateLimitReachedTypeRateLimitReached                 RateLimitReachedType = "rate_limit_reached"
	RateLimitReachedTypeWorkspaceOwnerCreditsDepleted    RateLimitReachedType = "workspace_owner_credits_depleted"
	RateLimitReachedTypeWorkspaceMemberCreditsDepleted   RateLimitReachedType = "workspace_member_credits_depleted"
	RateLimitReachedTypeWorkspaceOwnerUsageLimitReached  RateLimitReachedType = "workspace_owner_usage_limit_reached"
	RateLimitReachedTypeWorkspaceMemberUsageLimitReached RateLimitReachedType = "workspace_member_usage_limit_reached"
)

// RateLimitWindow is one Codex rate-limit window.
type RateLimitWindow struct {
	UsedPercent        int        `json:"usedPercent"`
	WindowDurationMins int64      `json:"windowDurationMins,omitzero"`
	ResetsAt           base.TimeS `json:"resetsAt,omitzero"`
}

// CreditsSnapshot describes Codex account credit availability.
type CreditsSnapshot struct {
	HasCredits bool   `json:"hasCredits"`
	Unlimited  bool   `json:"unlimited"`
	Balance    string `json:"balance,omitzero"`
}

// SpendControlLimitSnapshot describes a Codex workspace spend-control limit.
type SpendControlLimitSnapshot struct {
	Limit            string     `json:"limit"`
	Used             string     `json:"used"`
	RemainingPercent int        `json:"remainingPercent"`
	ResetsAt         base.TimeS `json:"resetsAt"`
}

// Error notification.

// ErrorNotification holds params for error notifications.
type ErrorNotification struct {
	Error     *TurnError `json:"error"`
	WillRetry bool       `json:"willRetry,omitzero"`
	ThreadID  string     `json:"threadId,omitzero"`
	TurnID    string     `json:"turnId,omitzero"`
}

// ThreadArchivedNotification holds params for thread/archived.
type ThreadArchivedNotification struct {
	ThreadID string `json:"threadId"`
}

// ThreadUnarchivedNotification holds params for thread/unarchived.
type ThreadUnarchivedNotification struct {
	ThreadID string `json:"threadId"`
}

// ThreadClosedNotification holds params for thread/closed.
type ThreadClosedNotification struct {
	ThreadID string `json:"threadId"`
}

// ThreadGoalUpdatedNotification holds params for thread/goal/updated.
type ThreadGoalUpdatedNotification struct {
	ThreadID string     `json:"threadId"`
	TurnID   *string    `json:"turnId,omitzero"`
	Goal     ThreadGoal `json:"goal"`
}

// ThreadGoalClearedNotification holds params for thread/goal/cleared.
type ThreadGoalClearedNotification struct {
	ThreadID string `json:"threadId"`
}

// ThreadSettingsUpdatedNotification holds params for thread/settings/updated.
type ThreadSettingsUpdatedNotification struct {
	ThreadID       string         `json:"threadId"`
	ThreadSettings ThreadSettings `json:"threadSettings"`
}

// ThreadGoalStatus is the lifecycle status of a thread goal.
type ThreadGoalStatus string

// Thread goal status constants.
const (
	ThreadGoalStatusActive        ThreadGoalStatus = "active"
	ThreadGoalStatusPaused        ThreadGoalStatus = "paused"
	ThreadGoalStatusBlocked       ThreadGoalStatus = "blocked"
	ThreadGoalStatusUsageLimited  ThreadGoalStatus = "usageLimited"
	ThreadGoalStatusBudgetLimited ThreadGoalStatus = "budgetLimited"
	ThreadGoalStatusComplete      ThreadGoalStatus = "complete"
)

// ThreadGoal is the current long-running goal state for a thread.
type ThreadGoal struct {
	ThreadID    string           `json:"threadId"`
	Objective   string           `json:"objective"`
	Status      ThreadGoalStatus `json:"status"`
	TokenBudget *int64           `json:"tokenBudget,omitzero"`
	TokensUsed  int64            `json:"tokensUsed"`
	TimeUsed    base.DurationS   `json:"timeUsedSeconds"`
	CreatedAt   base.TimeS       `json:"createdAt"`
	UpdatedAt   base.TimeS       `json:"updatedAt"`
}

// ThreadSettings contains the active settings for a thread.
type ThreadSettings struct {
	Cwd string `json:"cwd"`
	// Environments lists the environments for future turns, primary first.
	// Nil means the server does not expose the selection; empty means none.
	Environments            []ThreadEnvironment      `json:"environments,omitzero"`
	ApprovalPolicy          jsontext.Value           `json:"approvalPolicy"`
	ApprovalsReviewer       ApprovalsReviewer        `json:"approvalsReviewer"`
	SandboxPolicy           jsontext.Value           `json:"sandboxPolicy"`
	ActivePermissionProfile *ActivePermissionProfile `json:"activePermissionProfile,omitzero"`
	Model                   string                   `json:"model"`
	ModelProvider           string                   `json:"modelProvider"`
	ServiceTier             *string                  `json:"serviceTier,omitzero"`
	Effort                  *ReasoningEffort         `json:"effort,omitzero"`
	Summary                 *ReasoningSummary        `json:"summary,omitzero"`
	CollaborationMode       jsontext.Value           `json:"collaborationMode"`
	MultiAgentMode          string                   `json:"multiAgentMode,omitzero"`
	Personality             *Personality             `json:"personality,omitzero"`
	DisabledPluginIDs       []string                 `json:"disabledPluginIds,omitzero"`
}

// ModelVerificationNotification holds params for model/verification.
type ModelVerificationNotification struct {
	ThreadID      string              `json:"threadId"`
	TurnID        string              `json:"turnId"`
	Verifications []ModelVerification `json:"verifications"`
}

// TurnModerationMetadataNotification holds params for turn/moderationMetadata.
type TurnModerationMetadataNotification struct {
	ThreadID string         `json:"threadId"`
	TurnID   string         `json:"turnId"`
	Metadata jsontext.Value `json:"metadata"`
}

// WarningNotification holds params for warning.
type WarningNotification struct {
	ThreadID *string `json:"threadId,omitzero"`
	Message  string  `json:"message"`
}

// GuardianWarningNotification holds params for guardianWarning.
type GuardianWarningNotification struct {
	ThreadID string `json:"threadId"`
	Message  string `json:"message"`
}

// DeprecationNoticeNotification holds params for deprecationNotice.
type DeprecationNoticeNotification struct {
	Summary string  `json:"summary"`
	Details *string `json:"details,omitzero"`
}

// ConfigWarningNotification holds params for configWarning.
type ConfigWarningNotification struct {
	Summary string         `json:"summary"`
	Details *string        `json:"details,omitzero"`
	Path    *string        `json:"path,omitzero"`
	Range   jsontext.Value `json:"range,omitzero"`
}

// ServerRequestResolvedNotification holds params for serverRequest/resolved.
type ServerRequestResolvedNotification struct {
	ThreadID  string         `json:"threadId"`
	RequestID jsontext.Value `json:"requestId"`
}

// McpServerOauthLoginCompletedNotification holds params for mcpServer/oauthLogin/completed.
type McpServerOauthLoginCompletedNotification struct {
	LoginID  string `json:"loginId,omitzero"`
	ThreadID string `json:"threadId,omitzero"`
	Name     string `json:"name"`
	Success  bool   `json:"success"`
	Error    string `json:"error,omitzero"`
}

// McpServerStatusUpdatedNotification holds params for mcpServer/startupStatus/updated.
type McpServerStatusUpdatedNotification struct {
	ThreadID      string                `json:"threadId"`
	Name          string                `json:"name"`
	Status        McpServerStartupState `json:"status"`
	Error         string                `json:"error,omitzero"`
	FailureReason string                `json:"failureReason,omitzero"`
	// EnvironmentID identifies the registration scope of the MCP server.
	EnvironmentID *string `json:"environmentId,omitzero"`
	// Duration is the startup time of a measured attempt.
	Duration *base.DurationMS `json:"durationMs,omitzero"`
}

// SkillsChangedNotification holds params for skills/changed notifications.
type SkillsChangedNotification struct{}

// ThreadDeletedNotification holds params for thread/deleted.
type ThreadDeletedNotification struct {
	ThreadID string `json:"threadId"`
}

// ThreadRevertedNotification holds params for thread/reverted.
type ThreadRevertedNotification struct {
	ThreadID string `json:"threadId"`
}

// ThreadQueueChangedNotification holds params for thread/queue/changed.
type ThreadQueueChangedNotification struct {
	ThreadID string `json:"threadId"`
}

// ProjectChangedNotification holds params for project/changed.
type ProjectChangedNotification struct {
	ProjectID  string            `json:"projectId"`
	ChangeType ProjectChangeType `json:"changeType"`
}

// ProjectChangeType identifies how a project changed.
type ProjectChangeType string

// Project change types.
const (
	ProjectChangeTypeCreated ProjectChangeType = "created"
	ProjectChangeTypeUpdated ProjectChangeType = "updated"
	ProjectChangeTypeDeleted ProjectChangeType = "deleted"
)

// ThreadProjectUpdatedNotification holds params for thread/project/updated.
type ThreadProjectUpdatedNotification struct {
	ThreadID  string `json:"threadId"`
	ProjectID string `json:"projectId,omitzero"`
}

// EnvironmentConnectionNotification holds thread environment connection state.
type EnvironmentConnectionNotification struct {
	ThreadID      string `json:"threadId"`
	EnvironmentID string `json:"environmentId"`
}

// StrictReviewRequiredNotification requests a strict auto-approval review.
type StrictReviewRequiredNotification struct {
	ThreadID  string      `json:"threadId"`
	TurnID    string      `json:"turnId"`
	StartedAt base.TimeMS `json:"startedAtMs"`
}

// RawResponseCompletedNotification contains exact usage from one Responses API call.
type RawResponseCompletedNotification struct {
	ThreadID      string              `json:"threadId"`
	TurnID        string              `json:"turnId"`
	ResponseID    string              `json:"responseId"`
	Usage         TokenUsageBreakdown `json:"usage,omitzero"`
	UsageMetadata jsontext.Value      `json:"usageMetadata,omitzero"`
}

// FileChangeOutputDeltaNotification holds deprecated apply-patch output.
type FileChangeOutputDeltaNotification struct {
	ThreadID string `json:"threadId"`
	TurnID   string `json:"turnId"`
	ItemID   string `json:"itemId"`
	Delta    string `json:"delta"`
}

// McpServerEventStreamNotification holds an MCP event-stream update.
type McpServerEventStreamNotification struct {
	SubscriptionID string         `json:"subscriptionId"`
	Notification   jsontext.Value `json:"notification"`
}

// ExternalAgentConfigImportProgressNotification holds import progress.
type ExternalAgentConfigImportProgressNotification struct {
	ImportID        string           `json:"importId"`
	ItemTypeResults []jsontext.Value `json:"itemTypeResults"`
}

// ContextCompactedNotification holds the deprecated thread compaction event.
type ContextCompactedNotification struct {
	ThreadID string `json:"threadId"`
	TurnID   string `json:"turnId"`
}

// AuthRecoveryNotification holds provider authentication recovery state.
type AuthRecoveryNotification struct {
	ThreadID string `json:"threadId"`
	TurnID   string `json:"turnId"`
	Provider string `json:"provider"`
	Message  string `json:"message"`
}

// ModelSafetyBufferingUpdatedNotification holds model safety-buffering state.
type ModelSafetyBufferingUpdatedNotification struct {
	ThreadID        string   `json:"threadId"`
	TurnID          string   `json:"turnId"`
	Model           string   `json:"model"`
	UseCases        []string `json:"useCases"`
	Reasons         []string `json:"reasons"`
	ShowBufferingUI bool     `json:"showBufferingUi"`
	FasterModel     string   `json:"fasterModel,omitzero"`
}

// ThreadRealtimeItemStartedNotification holds a realtime item start.
type ThreadRealtimeItemStartedNotification struct {
	ThreadID string         `json:"threadId"`
	Item     jsontext.Value `json:"item"`
}

// ThreadRealtimeItemTranscriptDeltaNotification holds realtime item transcript text.
type ThreadRealtimeItemTranscriptDeltaNotification struct {
	ThreadID string `json:"threadId"`
	ItemID   string `json:"itemId"`
	Delta    string `json:"delta"`
}

// ThreadRealtimeItemCompletedNotification holds a completed realtime item.
type ThreadRealtimeItemCompletedNotification struct {
	ThreadID string         `json:"threadId"`
	Item     jsontext.Value `json:"item"`
}
