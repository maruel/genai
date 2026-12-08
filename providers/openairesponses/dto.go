// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the OpenAI Responses and shared OpenAI API endpoints.
//
// These types map directly to the JSON request/response structures documented at:
//   - https://platform.openai.com/docs/api-reference/responses
//   - https://platform.openai.com/docs/api-reference/models
//   - https://platform.openai.com/docs/api-reference/images
//   - https://platform.openai.com/docs/api-reference/files
//   - https://platform.openai.com/docs/api-reference/batch
//
// DTOs sourced from github.com/openai/openai-go v4.3.0 (f6b76b000a04b828595c3a694345c5604b0134b6).

package openairesponses

import (
	"bytes"
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"mime"
	"net/url"
	"slices"
	"strconv"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/bb"
	"github.com/maruel/genai/providers/openaibase"
)

//
// Shared types: aliases to openaibase.
//

// ServiceTier is the quality of service to determine the request's priority.
type ServiceTier = openaibase.ServiceTier

const (
	// ServiceTierAuto lets OpenAI choose the service tier.
	ServiceTierAuto = openaibase.ServiceTierAuto
	// ServiceTierDefault uses the default service tier.
	ServiceTierDefault = openaibase.ServiceTierDefault
	// ServiceTierFlex uses the flex service tier.
	ServiceTierFlex = openaibase.ServiceTierFlex
	// ServiceTierScale uses scale tier capacity.
	ServiceTierScale = openaibase.ServiceTierScale
	// ServiceTierPriority uses priority processing.
	ServiceTierPriority = openaibase.ServiceTierPriority
	// ServiceTierFast uses fast processing.
	ServiceTierFast = openaibase.ServiceTierFast
	// ServiceTierUltrafast uses ultrafast processing.
	ServiceTierUltrafast = openaibase.ServiceTierUltrafast
)

// ReasoningEffort is the effort the model should put into reasoning.
type ReasoningEffort = openaibase.ReasoningEffort

const (
	// ReasoningEffortNone disables reasoning effort.
	ReasoningEffortNone = openaibase.ReasoningEffortNone
	// ReasoningEffortMinimal requests minimal reasoning effort.
	ReasoningEffortMinimal = openaibase.ReasoningEffortMinimal
	// ReasoningEffortLow requests low reasoning effort.
	ReasoningEffortLow = openaibase.ReasoningEffortLow
	// ReasoningEffortMedium requests medium reasoning effort.
	ReasoningEffortMedium = openaibase.ReasoningEffortMedium
	// ReasoningEffortHigh requests high reasoning effort.
	ReasoningEffortHigh = openaibase.ReasoningEffortHigh
	// ReasoningEffortXHigh requests extra-high reasoning effort.
	ReasoningEffortXHigh = openaibase.ReasoningEffortXHigh
	// ReasoningEffortMax requests maximum reasoning effort.
	ReasoningEffortMax = openaibase.ReasoningEffortMax
)

// Background is only supported on gpt-image-1.
type Background = openaibase.Background

const (
	// BackgroundAuto lets OpenAI choose the image background.
	BackgroundAuto = openaibase.BackgroundAuto
	// BackgroundTransparent requests a transparent image background.
	BackgroundTransparent = openaibase.BackgroundTransparent
	// BackgroundOpaque requests an opaque image background.
	BackgroundOpaque = openaibase.BackgroundOpaque
)

// Verbosity constrains the verbosity of the model's response.
type Verbosity = openaibase.Verbosity

const (
	// VerbosityLow requests concise responses.
	VerbosityLow = openaibase.VerbosityLow
	// VerbosityMedium requests balanced responses.
	VerbosityMedium = openaibase.VerbosityMedium
	// VerbosityHigh requests detailed responses.
	VerbosityHigh = openaibase.VerbosityHigh
)

// PromptCacheMode controls whether OpenAI creates implicit prompt cache breakpoints.
type PromptCacheMode = openaibase.PromptCacheMode

const (
	// PromptCacheModeImplicit lets OpenAI create one implicit breakpoint alongside explicit ones.
	PromptCacheModeImplicit = openaibase.PromptCacheModeImplicit
	// PromptCacheModeExplicit uses only explicit breakpoints.
	PromptCacheModeExplicit = openaibase.PromptCacheModeExplicit
)

// PromptCacheTTL sets the minimum lifetime for prompt cache breakpoints.
type PromptCacheTTL = openaibase.PromptCacheTTL

const (
	// PromptCacheTTL30m requests 30-minute minimum cache retention.
	PromptCacheTTL30m = openaibase.PromptCacheTTL30m
	// PromptCacheTTL12h requests 12-hour minimum cache retention.
	PromptCacheTTL12h = openaibase.PromptCacheTTL12h
)

// ImageComplexity controls how much effort an image model spends on prompt complexity.
type ImageComplexity = openaibase.ImageComplexity

const (
	// ImageComplexityLow requests low complexity effort.
	ImageComplexityLow = openaibase.ImageComplexityLow
	// ImageComplexityMedium requests medium complexity effort.
	ImageComplexityMedium = openaibase.ImageComplexityMedium
	// ImageComplexityHigh requests high complexity effort.
	ImageComplexityHigh = openaibase.ImageComplexityHigh
)

// ImageQuality controls rendering quality for image generation and edits.
type ImageQuality = openaibase.ImageQuality

const (
	// ImageQualityAuto selects the default quality for the model.
	ImageQualityAuto = openaibase.ImageQualityAuto
	// ImageQualityLow requests low image quality.
	ImageQualityLow = openaibase.ImageQualityLow
	// ImageQualityMedium requests medium image quality.
	ImageQualityMedium = openaibase.ImageQualityMedium
	// ImageQualityHigh requests high image quality.
	ImageQualityHigh = openaibase.ImageQualityHigh
	// ImageQualityXHigh requests extra-high image quality.
	ImageQualityXHigh = openaibase.ImageQualityXHigh
	// ImageQualityMax requests maximum image quality.
	ImageQualityMax = openaibase.ImageQualityMax
	// ImageQualityStandard requests legacy standard image quality.
	ImageQualityStandard = openaibase.ImageQualityStandard
	// ImageQualityHD requests legacy HD image quality.
	ImageQualityHD = openaibase.ImageQualityHD
)

// ImageOutputFormat selects the encoded output format for generated or edited images.
type ImageOutputFormat = openaibase.ImageOutputFormat

const (
	// ImageOutputFormatPNG encodes output as PNG.
	ImageOutputFormatPNG = openaibase.ImageOutputFormatPNG
	// ImageOutputFormatJPEG encodes output as JPEG.
	ImageOutputFormatJPEG = openaibase.ImageOutputFormatJPEG
	// ImageOutputFormatWebP encodes output as WebP.
	ImageOutputFormatWebP = openaibase.ImageOutputFormatWebP
	// ImageOutputFormatGIF encodes output as GIF.
	ImageOutputFormatGIF = openaibase.ImageOutputFormatGIF
	// ImageOutputFormatSVG encodes output as SVG.
	ImageOutputFormatSVG = openaibase.ImageOutputFormatSVG
)

// ImageModeration controls content moderation for GPT image models.
type ImageModeration = openaibase.ImageModeration

const (
	// ImageModerationAuto uses the default content-moderation level.
	ImageModerationAuto = openaibase.ImageModerationAuto
	// ImageModerationLow uses less restrictive content filtering.
	ImageModerationLow = openaibase.ImageModerationLow
)

// ImageStreamEventType identifies an SSE event emitted by image generation or edit streaming.
type ImageStreamEventType = openaibase.ImageStreamEventType

const (
	// ImageStreamEventGenerationPartial marks a partial image during generation streaming.
	ImageStreamEventGenerationPartial = openaibase.ImageStreamEventGenerationPartial
	// ImageStreamEventGenerationCompleted marks the final image during generation streaming.
	ImageStreamEventGenerationCompleted = openaibase.ImageStreamEventGenerationCompleted
	// ImageStreamEventEditPartial marks a partial image during edit streaming.
	ImageStreamEventEditPartial = openaibase.ImageStreamEventEditPartial
	// ImageStreamEventEditCompleted marks the final image during edit streaming.
	ImageStreamEventEditCompleted = openaibase.ImageStreamEventEditCompleted
)

type (
	// PromptCacheBreakpoint is an alias to the shared OpenAI prompt cache breakpoint type.
	PromptCacheBreakpoint = openaibase.PromptCacheBreakpoint
	// ImageRequest is an alias to the shared OpenAI image request type.
	ImageRequest = openaibase.ImageRequest
	// ImageUsage is an alias to the shared OpenAI image token usage type.
	ImageUsage = openaibase.ImageUsage
	// ImageResponse is an alias to the shared OpenAI image response type.
	ImageResponse = openaibase.ImageResponse
	// ImageStreamEvent is an alias to the shared OpenAI image SSE event type.
	ImageStreamEvent = openaibase.ImageStreamEvent
	// ImageChoiceData is an alias to the shared OpenAI image choice type.
	ImageChoiceData = openaibase.ImageChoiceData
	// GenOptionImage is an alias to the shared OpenAI image generation options.
	GenOptionImage = openaibase.GenOptionImage
	// Model is an alias to the shared OpenAI model type.
	Model = openaibase.Model
	// ModelsResponse is an alias to the shared OpenAI models response type.
	ModelsResponse = openaibase.ModelsResponse
	// File is an alias to the shared OpenAI file type.
	File = openaibase.File
	// FileAddOptions is an alias to the shared OpenAI file upload options type.
	FileAddOptions = openaibase.FileAddOptions
	// FilesListOptions is an alias to the shared OpenAI file list options type.
	FilesListOptions = openaibase.FilesListOptions
	// ModerationPolicyRule is an alias to the shared OpenAI moderation policy rule type.
	ModerationPolicyRule = openaibase.ModerationPolicyRule
	// ModerationPolicy is an alias to the shared OpenAI moderation policy type.
	ModerationPolicy = openaibase.ModerationPolicy
	// FileDeleteResponse is an alias to the shared OpenAI file deletion response type.
	FileDeleteResponse = openaibase.FileDeleteResponse
	// FileListResponse is an alias to the shared OpenAI file list response type.
	FileListResponse = openaibase.FileListResponse
	// BatchRequest is an alias to the shared OpenAI batch request type.
	BatchRequest = openaibase.BatchRequest
	// Batch is an alias to the shared OpenAI batch type.
	Batch = openaibase.Batch
	// BatchUsage is an alias to the shared OpenAI batch usage type.
	BatchUsage = openaibase.BatchUsage
	// ErrorResponse is an alias to the shared OpenAI error response type.
	//nolint:errname // Preserve the exported provider wire type name.
	ErrorResponse = openaibase.ErrorResponse
	// ErrorResponseError is an alias to the shared OpenAI error detail type.
	ErrorResponseError = openaibase.ErrorResponseError
)

//
// Responses API types.
//

// Truncation controls the truncation strategy for long conversations.
type Truncation string

const (
	// TruncationDisabled means the request will fail if input exceeds the model's context.
	TruncationDisabled Truncation = "disabled"
	// TruncationAuto means the model will automatically truncate input if it exceeds the model's context.
	TruncationAuto Truncation = "auto"
)

// Known values for [Response] Include.
const (
	IncludeCodeInterpreterCallOutputs = "code_interpreter_call.outputs"
	IncludeComputerCallOutputImageURL = "computer_call_output.output.image_url"
	IncludeFileSearchCallResults      = "file_search_call.results"
	IncludeMessageInputImageURL       = "message.input_image.image_url"
	IncludeMessageOutputTextLogprobs  = "message.output_text.logprobs"
	IncludeReasoningEncryptedContent  = "reasoning.encrypted_content"
	IncludeWebSearchCallActionSources = "web_search_call.action.sources"
	IncludeWebSearchCallResults       = "web_search_call.results"
)

// BackgroundCompletionWindow selects the target completion window for background execution.
type BackgroundCompletionWindow string

// Background completion window values.
const (
	BackgroundCompletionWindowSoonest BackgroundCompletionWindow = "soonest"
	BackgroundCompletionWindow2h      BackgroundCompletionWindow = "2h"
	BackgroundCompletionWindow8h      BackgroundCompletionWindow = "8h"
)

// BackgroundOptions configures background execution behavior.
type BackgroundOptions struct {
	CompletionWindow BackgroundCompletionWindow `json:"completion_window,omitzero"`
	ContinuationID   string                     `json:"continuation_id,omitzero"`
}

// ContextManagementType identifies a server-side context management entry type.
type ContextManagementType string

// Context management entry types.
const (
	ContextManagementCompaction ContextManagementType = "compaction"
)

// ContextManagement configures server-side context management such as compaction.
type ContextManagement struct {
	Type             ContextManagementType `json:"type"`
	CompactThreshold int64                 `json:"compact_threshold,omitzero"` // Token threshold
}

// PromptCacheOptions configures prompt caching behavior.
type PromptCacheOptions struct {
	ComparisonResponseID string          `json:"comparison_response_id,omitzero"`
	Mode                 PromptCacheMode `json:"mode,omitzero"`
	Prewarm              *bool           `json:"prewarm,omitzero"` // Prepare prompt cache without generating output
	TTL                  PromptCacheTTL  `json:"ttl,omitzero"`
}

// PromptCacheDiagnosticsType identifies the variant of [PromptCacheDiagnostics].
type PromptCacheDiagnosticsType string

// Prompt cache diagnostics variant types.
const (
	PromptCacheDiagnosticsCacheHit                   PromptCacheDiagnosticsType = "cache_hit"
	PromptCacheDiagnosticsCacheMiss                  PromptCacheDiagnosticsType = "cache_miss"
	PromptCacheDiagnosticsComparisonResponseNotFound PromptCacheDiagnosticsType = "comparison_response_not_found"
	PromptCacheDiagnosticsUnavailable                PromptCacheDiagnosticsType = "unavailable"
)

// PromptCacheMissReason explains why prompt cache reuse did not occur.
type PromptCacheMissReason string

// Prompt cache miss reason values.
const (
	PromptCacheMissContextCompacted       PromptCacheMissReason = "context_compacted"
	PromptCacheMissInputChanged           PromptCacheMissReason = "input_changed"
	PromptCacheMissModelChanged           PromptCacheMissReason = "model_changed"
	PromptCacheMissPromptCacheKeyChanged  PromptCacheMissReason = "prompt_cache_key_changed"
	PromptCacheMissReasoningEffortChanged PromptCacheMissReason = "reasoning_effort_changed"
	PromptCacheMissServiceTierChanged     PromptCacheMissReason = "service_tier_changed"
	PromptCacheMissTextFormatChanged      PromptCacheMissReason = "text_format_changed"
	PromptCacheMissToolsChanged           PromptCacheMissReason = "tools_changed"
	PromptCacheMissVerbosityChanged       PromptCacheMissReason = "verbosity_changed"
)

// PromptCacheDiagnostics holds server-emitted prompt cache reuse diagnostics when
// ComparisonResponseID is set on [PromptCacheOptions].
type PromptCacheDiagnostics struct {
	Type PromptCacheDiagnosticsType

	// Fields when Type is [PromptCacheDiagnosticsCacheMiss].
	CacheMissedTokens        int64
	Reason                   PromptCacheMissReason
	ComparisonReusableTokens int64
}

// MarshalJSON emits the variant JSON object selected by Type.
func (d *PromptCacheDiagnostics) MarshalJSON() ([]byte, error) {
	switch d.Type {
	case PromptCacheDiagnosticsCacheMiss:
		return json.Marshal(promptCacheDiagnosticsCacheMiss{
			Type:                     d.Type,
			CacheMissedTokens:        d.CacheMissedTokens,
			Reason:                   d.Reason,
			ComparisonReusableTokens: d.ComparisonReusableTokens,
		}, internal.JSONMarshalOptions)
	case PromptCacheDiagnosticsCacheHit, PromptCacheDiagnosticsComparisonResponseNotFound, PromptCacheDiagnosticsUnavailable:
		return json.Marshal(promptCacheDiagnosticsTyped{Type: d.Type}, internal.JSONMarshalOptions)
	default:
		return nil, fmt.Errorf("unsupported prompt cache diagnostics type %q", d.Type)
	}
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (d *PromptCacheDiagnostics) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*d = PromptCacheDiagnostics{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	if b[0] != '{' {
		return fmt.Errorf("prompt_cache_diagnostics must be an object, got %s", b)
	}
	var disc promptCacheDiagnosticsTyped
	if err := json.Unmarshal(b, &disc); err != nil {
		return err
	}
	switch disc.Type {
	case PromptCacheDiagnosticsCacheMiss:
		var v promptCacheDiagnosticsCacheMiss
		if err := internal.DecodeJSON(b, &v, opts); err != nil {
			return err
		}
		d.Type = v.Type
		d.CacheMissedTokens = v.CacheMissedTokens
		d.Reason = v.Reason
		d.ComparisonReusableTokens = v.ComparisonReusableTokens
		return nil
	case PromptCacheDiagnosticsCacheHit, PromptCacheDiagnosticsComparisonResponseNotFound, PromptCacheDiagnosticsUnavailable:
		var v promptCacheDiagnosticsTyped
		if err := internal.DecodeJSON(b, &v, opts); err != nil {
			return err
		}
		d.Type = v.Type
		return nil
	default:
		return fmt.Errorf("unsupported prompt cache diagnostics type %q", disc.Type)
	}
}

type promptCacheDiagnosticsTyped struct {
	Type PromptCacheDiagnosticsType `json:"type"`
}

type promptCacheDiagnosticsCacheMiss struct {
	Type                     PromptCacheDiagnosticsType `json:"type"`
	CacheMissedTokens        int64                      `json:"cache_missed_tokens"`
	Reason                   PromptCacheMissReason      `json:"reason"`
	ComparisonReusableTokens int64                      `json:"comparison_reusable_tokens,omitzero"`
}

// StreamOptions configures response streaming behavior.
type StreamOptions struct {
	IncludeObfuscation *bool `json:"include_obfuscation,omitzero"`
}

// InputAudioFormat identifies the encoding of inline audio input.
type InputAudioFormat string

// Input audio formats.
const (
	InputAudioFormatMP3 InputAudioFormat = "mp3"
	InputAudioFormatWAV InputAudioFormat = "wav"
)

// InputAudio represents inline audio input content.
type InputAudio struct {
	Data   string           `json:"data,omitzero"` // Base64-encoded audio data
	Format InputAudioFormat `json:"format,omitzero"`
}

// FileSearchRanker identifies the ranker used for file_search tools.
type FileSearchRanker string

// File search ranker values.
const (
	FileSearchRankerAuto            FileSearchRanker = "auto"
	FileSearchRankerDefault20241115 FileSearchRanker = "default-2024-11-15"
)

// FileSearchHybridSearch configures hybrid search weighting for file_search tools.
type FileSearchHybridSearch struct {
	EmbeddingWeight float64 `json:"embedding_weight,omitzero"`
	TextWeight      float64 `json:"text_weight,omitzero"`
}

// FileSearchRankingOptions configures ranking for file_search tools.
type FileSearchRankingOptions struct {
	HybridSearch   *FileSearchHybridSearch `json:"hybrid_search,omitzero"`
	Ranker         FileSearchRanker        `json:"ranker,omitzero"`
	ScoreThreshold float64                 `json:"score_threshold,omitzero"`
}

// ToolChoiceMode selects the string form of tool_choice or the mode of allowed_tools.
type ToolChoiceMode string

// Tool choice modes.
const (
	ToolChoiceNone     ToolChoiceMode = "none"
	ToolChoiceAuto     ToolChoiceMode = "auto"
	ToolChoiceRequired ToolChoiceMode = "required"
)

// ToolChoiceType identifies the object variant of tool_choice.
type ToolChoiceType string

// Tool choice object types.
const (
	ToolChoiceTypeAllowedTools             ToolChoiceType = "allowed_tools"
	ToolChoiceTypeApplyPatch               ToolChoiceType = "apply_patch"
	ToolChoiceTypeCodeInterpreter          ToolChoiceType = "code_interpreter"
	ToolChoiceTypeComputer                 ToolChoiceType = "computer"
	ToolChoiceTypeComputerUse              ToolChoiceType = "computer_use"
	ToolChoiceTypeComputerUsePreview       ToolChoiceType = "computer_use_preview"
	ToolChoiceTypeCustom                   ToolChoiceType = "custom"
	ToolChoiceTypeFileSearch               ToolChoiceType = "file_search"
	ToolChoiceTypeFunction                 ToolChoiceType = "function"
	ToolChoiceTypeImageGeneration          ToolChoiceType = "image_generation"
	ToolChoiceTypeMCP                      ToolChoiceType = "mcp"
	ToolChoiceTypeProgrammaticToolCalling  ToolChoiceType = "programmatic_tool_calling"
	ToolChoiceTypeShell                    ToolChoiceType = "shell"
	ToolChoiceTypeWebSearchPreview         ToolChoiceType = "web_search_preview"
	ToolChoiceTypeWebSearchPreview20250311 ToolChoiceType = "web_search_preview_2025_03_11"
)

// ToolChoice selects how the model chooses tools: a mode string ("none", "auto", "required"),
// an allowed_tools constraint, a hosted tool type, or a named tool object.
type ToolChoice struct {
	Mode        ToolChoiceMode
	Type        ToolChoiceType
	Name        string
	ServerLabel string
	// Tools lists allowed tool descriptors when Type is [ToolChoiceTypeAllowedTools]
	// (e.g. {"type":"function","name":"..."} or {"type":"mcp","server_label":"..."}).
	Tools []map[string]any
}

// IsZero reports whether the tool choice is unset.
func (t *ToolChoice) IsZero() bool {
	return t.Mode == "" && t.Type == "" && t.Name == "" && t.ServerLabel == "" && len(t.Tools) == 0
}

// MarshalJSON emits a mode string or a tool_choice object.
func (t *ToolChoice) MarshalJSON() ([]byte, error) {
	if t.Type == "" && t.Name == "" && t.ServerLabel == "" && len(t.Tools) == 0 {
		return json.Marshal(t.Mode, internal.JSONMarshalOptions)
	}
	return json.Marshal(toolChoiceObject{
		Type:        t.Type,
		Mode:        t.Mode,
		Name:        t.Name,
		ServerLabel: t.ServerLabel,
		Tools:       t.Tools,
	}, internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (t *ToolChoice) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*t = ToolChoice{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	switch b[0] {
	case '"':
		return json.Unmarshal(b, &t.Mode)
	case '{':
		var o toolChoiceObject
		if err := internal.DecodeJSON(b, &o, opts); err != nil {
			return err
		}
		t.Type = o.Type
		t.Mode = o.Mode
		t.Name = o.Name
		t.ServerLabel = o.ServerLabel
		t.Tools = o.Tools
		return nil
	default:
		return fmt.Errorf("tool_choice must be a string or object, got %s", b)
	}
}

type toolChoiceObject struct {
	Type        ToolChoiceType `json:"type"`
	Mode        ToolChoiceMode `json:"mode,omitzero"`
	Name        string         `json:"name,omitzero"`
	ServerLabel string         `json:"server_label,omitzero"`
	// Tools lists allowed tool descriptors when Type is [ToolChoiceTypeAllowedTools]
	// (e.g. {"type":"function","name":"..."} or {"type":"mcp","server_label":"..."}).
	Tools []map[string]any `json:"tools,omitzero"`
}

// Instructions holds system instructions as a plain string or a list of input items.
type Instructions struct {
	Text  string
	Items []Message
}

// IsZero reports whether instructions are unset.
func (i *Instructions) IsZero() bool {
	return i.Text == "" && len(i.Items) == 0
}

// MarshalJSON emits a string or an array of input items.
func (i *Instructions) MarshalJSON() ([]byte, error) {
	if len(i.Items) != 0 {
		return json.Marshal(i.Items, internal.JSONMarshalOptions)
	}
	return json.Marshal(i.Text, internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (i *Instructions) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*i = Instructions{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	switch b[0] {
	case '"':
		return json.Unmarshal(b, &i.Text)
	case '[':
		return internal.DecodeJSON(b, &i.Items, opts)
	default:
		return fmt.Errorf("instructions must be a string or array, got %s", b)
	}
}

// Conversation identifies the conversation associated with a response.
// Requests accept a string ID or {"id": "..."}; responses return {"id": "..."}.
type Conversation struct {
	ID     string
	Object bool
}

// IsZero reports whether the conversation is unset.
func (c *Conversation) IsZero() bool {
	return c.ID == ""
}

// MarshalJSON emits a bare conversation ID string or {"id": "..."} when Object is true.
func (c *Conversation) MarshalJSON() ([]byte, error) {
	if c.Object {
		return json.Marshal(conversationObject{ID: c.ID}, internal.JSONMarshalOptions)
	}
	return json.Marshal(c.ID, internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (c *Conversation) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*c = Conversation{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	switch b[0] {
	case '"':
		return json.Unmarshal(b, &c.ID)
	case '{':
		var o conversationObject
		if err := internal.DecodeJSON(b, &o, opts); err != nil {
			return err
		}
		c.ID = o.ID
		c.Object = true
		return nil
	default:
		return fmt.Errorf("conversation must be a string or object, got %s", b)
	}
}

type conversationObject struct {
	ID string `json:"id"`
}

// InputTransformationReason explains why a server-side input transformation occurred.
type InputTransformationReason string

// Input transformation reason values.
const (
	InputTransformationOrganizationMismatch InputTransformationReason = "organization_mismatch"
	InputTransformationEndUserMismatch      InputTransformationReason = "end_user_mismatch"
	InputTransformationModelMismatch        InputTransformationReason = "model_mismatch"
	InputTransformationPrefixMismatch       InputTransformationReason = "prefix_mismatch"
	InputTransformationTurnBoundary         InputTransformationReason = "turn_boundary"
)

// InputTransformation records a server-side transformation applied to an input item.
type InputTransformation struct {
	ID     string                    `json:"id"`
	Action string                    `json:"action"` // "removed"
	Reason InputTransformationReason `json:"reason"`
	Type   string                    `json:"type"` // "reasoning"
}

// ListOrder controls sort order for paginated list endpoints.
type ListOrder = openaibase.ListOrder

const (
	// ListOrderAsc sorts results in ascending order.
	ListOrderAsc = openaibase.ListOrderAsc
	// ListOrderDesc sorts results in descending order.
	ListOrderDesc = openaibase.ListOrderDesc
)

// ModerationPolicyMode selects the moderation action for response input or output.
type ModerationPolicyMode = openaibase.ModerationPolicyMode

const (
	// ModerationPolicyModeBlock blocks flagged content.
	ModerationPolicyModeBlock = openaibase.ModerationPolicyModeBlock
	// ModerationPolicyModeScore scores flagged content without blocking.
	ModerationPolicyModeScore = openaibase.ModerationPolicyModeScore
)

// CustomToolFormatType identifies the input format for a custom tool.
type CustomToolFormatType = openaibase.CustomToolFormatType

const (
	// CustomToolFormatGrammar constrains custom tool input with a grammar.
	CustomToolFormatGrammar = openaibase.CustomToolFormatGrammar
	// CustomToolFormatText accepts unconstrained free-form text input.
	CustomToolFormatText = openaibase.CustomToolFormatText
)

// CustomToolGrammarSyntax identifies the syntax of a custom tool grammar.
type CustomToolGrammarSyntax = openaibase.CustomToolGrammarSyntax

const (
	// CustomToolGrammarSyntaxLark specifies a Lark context-free grammar.
	CustomToolGrammarSyntaxLark = openaibase.CustomToolGrammarSyntaxLark
	// CustomToolGrammarSyntaxRegex specifies a regular expression grammar.
	CustomToolGrammarSyntaxRegex = openaibase.CustomToolGrammarSyntaxRegex
)

// ModerationResultType identifies the variant of a [ModerationResult].
type ModerationResultType string

// Moderation result variant types.
const (
	ModerationResultTypeError            ModerationResultType = "error"
	ModerationResultTypeModerationResult ModerationResultType = "moderation_result"
)

// ModerationResult holds either a moderation result or a moderation error for response
// input or output.
type ModerationResult struct {
	Type ModerationResultType

	// Fields when Type is [ModerationResultTypeModerationResult].
	Model                     string
	Flagged                   bool
	Categories                map[string]bool
	CategoryScores            map[string]float64
	CategoryAppliedInputTypes map[string][]string

	// Fields when Type is [ModerationResultTypeError].
	Code    string
	Message string
}

// MarshalJSON emits the moderation result or error variant selected by Type.
func (r *ModerationResult) MarshalJSON() ([]byte, error) {
	switch r.Type {
	case ModerationResultTypeModerationResult:
		return json.Marshal(moderationResultPayload{
			Type:                      r.Type,
			Model:                     r.Model,
			Flagged:                   r.Flagged,
			Categories:                r.Categories,
			CategoryScores:            r.CategoryScores,
			CategoryAppliedInputTypes: r.CategoryAppliedInputTypes,
		}, internal.JSONMarshalOptions)
	case ModerationResultTypeError:
		return json.Marshal(moderationResultError{
			Type:    r.Type,
			Code:    r.Code,
			Message: r.Message,
		}, internal.JSONMarshalOptions)
	default:
		return nil, fmt.Errorf("unsupported moderation result type %q", r.Type)
	}
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (r *ModerationResult) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*r = ModerationResult{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	if b[0] != '{' {
		return fmt.Errorf("moderation result must be an object, got %s", b)
	}
	var disc moderationResultDisc
	if err := json.Unmarshal(b, &disc); err != nil {
		return err
	}
	switch disc.Type {
	case ModerationResultTypeModerationResult:
		var v moderationResultPayload
		if err := internal.DecodeJSON(b, &v, opts); err != nil {
			return err
		}
		r.Type = v.Type
		r.Model = v.Model
		r.Flagged = v.Flagged
		r.Categories = v.Categories
		r.CategoryScores = v.CategoryScores
		r.CategoryAppliedInputTypes = v.CategoryAppliedInputTypes
		return nil
	case ModerationResultTypeError:
		var v moderationResultError
		if err := internal.DecodeJSON(b, &v, opts); err != nil {
			return err
		}
		r.Type = v.Type
		r.Code = v.Code
		r.Message = v.Message
		return nil
	default:
		return fmt.Errorf("unsupported moderation result type %q", disc.Type)
	}
}

type moderationResultDisc struct {
	Type ModerationResultType `json:"type"`
}

type moderationResultPayload struct {
	Type                      ModerationResultType `json:"type"`
	Model                     string               `json:"model,omitzero"`
	Flagged                   bool                 `json:"flagged"`
	Categories                map[string]bool      `json:"categories,omitzero"`
	CategoryScores            map[string]float64   `json:"category_scores,omitzero"`
	CategoryAppliedInputTypes map[string][]string  `json:"category_applied_input_types,omitzero"`
}

type moderationResultError struct {
	Type    ModerationResultType `json:"type"`
	Code    string               `json:"code,omitzero"`
	Message string               `json:"message,omitzero"`
}

// ResponseModeration configures moderation on a request ({model, policy}) or carries
// moderation results on a response ({input, output}).
type ResponseModeration struct {
	// Request fields.
	Model  string
	Policy *ModerationPolicy

	// Response fields.
	Input  *ModerationResult
	Output *ModerationResult
}

// MarshalJSON emits either the request config ({model, policy}) or the response result ({input, output}).
func (m *ResponseModeration) MarshalJSON() ([]byte, error) {
	hasReq := m.Model != "" || m.Policy != nil
	hasResp := m.Input != nil || m.Output != nil
	if hasReq && hasResp {
		return nil, errors.New("moderation cannot set both request (model/policy) and response (input/output) fields")
	}
	if hasResp {
		return json.Marshal(responseModerationResult{
			Input:  m.Input,
			Output: m.Output,
		}, internal.JSONMarshalOptions)
	}
	return json.Marshal(responseModerationRequest{
		Model:  m.Model,
		Policy: m.Policy,
	}, internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (m *ResponseModeration) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*m = ResponseModeration{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	if b[0] != '{' {
		return fmt.Errorf("moderation must be an object, got %s", b)
	}
	var raw map[string]jsontext.Value
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	_, hasModel := raw["model"]
	_, hasPolicy := raw["policy"]
	_, hasInput := raw["input"]
	_, hasOutput := raw["output"]
	if (hasModel || hasPolicy) && (hasInput || hasOutput) {
		return errors.New("moderation cannot mix request (model/policy) and response (input/output) fields")
	}
	if hasInput || hasOutput {
		var v responseModerationResult
		if err := internal.DecodeJSON(b, &v, opts); err != nil {
			return err
		}
		m.Input = v.Input
		m.Output = v.Output
		return nil
	}
	var v responseModerationRequest
	if err := internal.DecodeJSON(b, &v, opts); err != nil {
		return err
	}
	m.Model = v.Model
	m.Policy = v.Policy
	return nil
}

type responseModerationRequest struct {
	Model  string            `json:"model,omitzero"`
	Policy *ModerationPolicy `json:"policy,omitzero"`
}

type responseModerationResult struct {
	Input  *ModerationResult `json:"input,omitzero"`
	Output *ModerationResult `json:"output,omitzero"`
}

// Response represents a request to the OpenAI Responses API.
//
// https://platform.openai.com/docs/api-reference/responses/object
type Response struct {
	codex bool

	Model                string              `json:"model"`
	Background           bool                `json:"background,omitzero"`
	BackgroundOptions    *BackgroundOptions  `json:"background_options,omitzero"`
	ContextManagement    []ContextManagement `json:"context_management,omitzero"`
	Conversation         Conversation        `json:"conversation,omitzero"`
	Instructions         Instructions        `json:"instructions,omitzero"`
	MaxOutputTokens      int64               `json:"max_output_tokens,omitzero"`
	MaxToolCalls         int64               `json:"max_tool_calls,omitzero"`
	Metadata             map[string]string   `json:"metadata,omitzero"`
	ParallelToolCalls    bool                `json:"parallel_tool_calls,omitzero"`
	PreviousResponseID   string              `json:"previous_response_id,omitzero"`
	PromptCacheKey       string              `json:"prompt_cache_key,omitzero"`
	PromptCacheOptions   *PromptCacheOptions `json:"prompt_cache_options,omitzero"`
	PromptCacheRetention string              `json:"prompt_cache_retention,omitzero"`
	Reasoning            ReasoningConfig     `json:"reasoning,omitzero"`
	SafetyIdentifier     string              `json:"safety_identifier,omitzero"`
	ServiceTier          ServiceTier         `json:"service_tier,omitzero"`
	// Store enables server-side response storage (free, retained up to 30 days).
	// Required for previous_response_id to work. Enabled by default.
	Store            bool    `json:"store"`
	FrequencyPenalty float64 `json:"frequency_penalty,omitzero"`
	// Image holds image generation settings the server echoes on every response.
	Image struct {
		ContextCompression string `json:"context_compression,omitzero"` // "enabled"
	} `json:"image,omitzero"`
	PresencePenalty float64 `json:"presence_penalty,omitzero"`
	Temperature     float64 `json:"temperature,omitzero"`
	Text            struct {
		Format struct {
			Type        string           `json:"type"` // "text", "json_schema", "json_object"
			Name        string           `json:"name,omitzero"`
			Description string           `json:"description,omitzero"`
			Schema      genai.JSONSchema `json:"schema,omitzero"`
			Strict      bool             `json:"strict,omitzero"`
		} `json:"format"`
		Verbosity Verbosity `json:"verbosity,omitzero"`
	} `json:"text,omitzero"`
	TopLogprobs int64      `json:"top_logprobs,omitzero"` // [0, 20]
	TopP        float64    `json:"top_p,omitzero"`
	ToolChoice  ToolChoice `json:"tool_choice,omitzero"`
	ToolUsage   ToolUsage  `json:"tool_usage,omitzero"`
	Truncation  string     `json:"truncation,omitzero"` // "disabled", "auto"
	Tools       []Tool     `json:"tools,omitzero"`
	User        string     `json:"user,omitzero"`    // Deprecated, use SafetyIdentifier and PromptCacheKey
	Include     []string   `json:"include,omitzero"` // e.g. [IncludeWebSearchCallActionSources]

	// Request only
	Input         []Message      `json:"input,omitzero"`
	Stream        bool           `json:"stream,omitzero"`
	StreamOptions *StreamOptions `json:"stream_options,omitzero"`

	// Response only
	ID                string            `json:"id,omitzero"`
	Object            string            `json:"object,omitzero"` // "response"
	CreatedAt         base.TimeS        `json:"created_at,omitzero"`
	CompletedAt       base.TimeS        `json:"completed_at,omitzero"`
	Status            string            `json:"status,omitzero"` // "completed", "failed", "in_progress", "cancelled", "queued", "incomplete"
	IncompleteDetails IncompleteDetails `json:"incomplete_details,omitzero"`
	Error             APIError          `json:"error,omitzero"`
	Output            []Message         `json:"output,omitzero"`
	Usage             Usage             `json:"usage,omitzero"`
	Billing           map[string]string `json:"billing,omitzero"` // e.g. {"payer": "openai"}
	// Moderation is either a request config ({model, policy}) or a response result ({input, output}).
	Moderation           *ResponseModeration   `json:"moderation,omitzero"`
	AccessPrograms       *AccessPrograms       `json:"access_programs,omitzero"`
	InputTransformations []InputTransformation `json:"input_transformations,omitzero"`
	// PromptCacheDiagnostics is a server-emitted diagnostic union object when comparison_response_id is set.
	PromptCacheDiagnostics *PromptCacheDiagnostics `json:"prompt_cache_diagnostics,omitzero"`
}

// Init implements [base.InitializableRequest].
func (r *Response) Init(msgs genai.Messages, model string, opts ...genai.GenOption) error {
	if err := msgs.Validate(); err != nil {
		return err
	}
	var unsupported []string
	var errs []error
	r.Model = model
	r.Store = true
	r.Reasoning.Summary = "auto"
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return err
		}
		switch v := opt.(type) {
		case *GenOptionText:
			r.ServiceTier = v.ServiceTier
			r.Truncation = string(v.Truncation)
			r.PreviousResponseID = v.PreviousResponseID
			r.PromptCacheKey = v.PromptCacheKey
			r.PromptCacheRetention = v.PromptCacheRetention
			r.SafetyIdentifier = v.SafetyIdentifier
			r.Metadata = v.Metadata
			r.MaxToolCalls = v.MaxToolCalls
			if v.Verbosity != "" {
				r.Text.Verbosity = v.Verbosity
			}
			if v.Store != nil {
				r.Store = *v.Store
			}
			for _, inc := range v.Include {
				if !slices.Contains(r.Include, inc) {
					r.Include = append(r.Include, inc)
				}
			}
		case genai.EffortLevel:
			e, err := openaibase.ThinkingEffort(v, model)
			if err != nil {
				return err
			}
			r.Reasoning.Effort = e
		case genai.ReasoningOutput:
			r.Reasoning.Summary = "auto"
		case *genai.GenOptionText:
			u, e := r.initOptionsText(v)
			unsupported = append(unsupported, u...)
			errs = append(errs, e...)
		case *genai.GenOptionTools:
			errs = append(errs, r.initOptionsTools(v)...)
		case *genai.GenOptionWeb:
			if v.Search {
				r.Tools = append(r.Tools, Tool{
					Type: ToolTypeWebSearch,
					// SearchContextSize: "medium",
				})
				if !slices.Contains(r.Include, IncludeWebSearchCallActionSources) {
					r.Include = append(r.Include, IncludeWebSearchCallActionSources)
				}
			}
			if v.Fetch {
				errs = append(errs, errors.New("unsupported GenOptionWeb.Fetch"))
			}
		default:
			return &base.ErrNotSupported{Options: []string{internal.TypeName(opt)}}
		}
	}
	if len(msgs) == 0 && r.PreviousResponseID == "" {
		return errors.New("no messages provided")
	}
	hasAudioVideoInput := openaibase.HasInputWithMimePrefix(msgs, "audio/") || openaibase.HasInputWithMimePrefix(msgs, "video/")
	if strings.HasPrefix(model, "gpt-5.6") && hasAudioVideoInput {
		unsupported = append(unsupported, "audio/video input")
	}

	for i := range msgs {
		m := &msgs[i]
		// Each "Message" in OpenAI responses API is a content.
		switch {
		case len(m.ToolCallResults) > 1:
			// Handle messages with multiple tool call results by creating multiple messages
			for j := range m.ToolCallResults {
				// Create a copy of the message with only one tool call result
				msgCopy := *m
				msgCopy.ToolCallResults = []genai.ToolCallResult{m.ToolCallResults[j]}
				var newMsg Message
				if skip, err := newMsg.From(&msgCopy); err != nil {
					errs = append(errs, fmt.Errorf("message #%d: tool call results #%d: %w", i, j, err))
				} else if !skip {
					r.Input = append(r.Input, newMsg)
				}
			}
		case len(m.Replies) > 1:
			// Split standalone items (tool calls, reasoning, opaque-only) and phase transitions
			// into separate input items without reordering.
			for j := 0; j < len(m.Replies); {
				end := j + 1
				if isGroupableContentReply(&m.Replies[j]) {
					phase, _ := extractPhase(m.Replies[j].Opaque)
					for end < len(m.Replies) && isGroupableContentReply(&m.Replies[end]) {
						nextPhase, _ := extractPhase(m.Replies[end].Opaque)
						if nextPhase != phase {
							break
						}
						end++
					}
				}
				msgCopy := *m
				msgCopy.Replies = m.Replies[j:end]
				var newMsg Message
				if skip, err := newMsg.From(&msgCopy); err != nil {
					errs = append(errs, fmt.Errorf("message #%d: reply #%d: %w", i, j, err))
				} else if !skip {
					r.Input = append(r.Input, newMsg)
				}
				j = end
			}
		default:
			// It's a Request, send it as-is.
			var newMsg Message
			if skip, err := newMsg.From(m); err != nil {
				errs = append(errs, fmt.Errorf("message #%d: %w", i, err))
			} else if !skip {
				r.Input = append(r.Input, newMsg)
			}
		}
	}
	// If we have unsupported features but no other errors, return a structured error.
	if len(unsupported) > 0 && len(errs) == 0 {
		return &base.ErrNotSupported{Options: unsupported}
	}
	return errors.Join(errs...)
}

// SetStream implements [base.InitializableRequest].
func (r *Response) SetStream(stream bool) {
	r.Stream = stream
}

// ToResult implements [base.ResultConverter].
func (r *Response) ToResult() (genai.Result, error) {
	res := genai.Result{}
	r.Usage.To(&res.Usage)
	res.Usage.ServiceTier = string(r.ServiceTier)
	for oi := range r.Output {
		if err := r.Output[oi].To(&res.Message); err != nil {
			return res, err
		}
		for i := range r.Output[oi].Content {
			for j := range r.Output[oi].Content[i].Logprobs {
				res.Logprobs = append(res.Logprobs, r.Output[oi].Content[i].Logprobs[j].To())
			}
		}
	}
	var err error
	hasRefusal := false
	for oi := range r.Output {
		for i := range r.Output[oi].Content {
			if r.Output[oi].Content[i].Type == ContentRefusal {
				hasRefusal = true
			}
		}
	}
	switch {
	case r.IncompleteDetails.Reason != "":
		if r.IncompleteDetails.Reason == "max_output_tokens" {
			res.Usage.FinishReason = genai.FinishedLength
		}
		err = errors.New(r.IncompleteDetails.Reason)
	case hasRefusal:
		res.Usage.FinishReason = genai.FinishedContentFilter
	case slices.ContainsFunc(res.Replies, func(r genai.Reply) bool { return !r.ToolCall.IsZero() }):
		res.Usage.FinishReason = genai.FinishedToolCalls
	default:
		res.Usage.FinishReason = genai.FinishedStop
	}
	return res, err
}

// MarshalJSON includes the subscription's mandatory instructions field even if empty.
func (r *Response) MarshalJSON() ([]byte, error) {
	if !r.codex {
		return json.Marshal((*responseEncoding)(r), internal.JSONMarshalOptions)
	}
	return json.Marshal(&codexRequestEncoding{(*responseEncoding)(r), r.Instructions}, internal.JSONMarshalOptions)
}

type responseEncoding Response
type codexRequestEncoding struct {
	*responseEncoding

	Instructions Instructions `json:"instructions"`
}

func (r *Response) initOptionsText(v *genai.GenOptionText) ([]string, []error) {
	var unsupported []string
	var errs []error
	r.MaxOutputTokens = v.MaxTokens
	r.Temperature = v.Temperature
	r.TopP = v.TopP
	if v.SystemPrompt != "" {
		r.Instructions = Instructions{Text: v.SystemPrompt}
	}
	if v.TopK != 0 {
		unsupported = append(unsupported, "GenOptionText.TopK")
	}
	if v.TopLogprobs > 0 {
		r.TopLogprobs = v.TopLogprobs
	}
	if len(v.Stop) != 0 {
		errs = append(errs, errors.New("unsupported option Stop"))
	}
	if v.DecodeAs != nil {
		r.Text.Format.Type = "json_schema"
		// OpenAI requires a name.
		r.Text.Format.Name = "response"
		r.Text.Format.Strict = true
		s, err := v.DecodeSchema()
		if err != nil {
			errs = append(errs, err)
		} else {
			r.Text.Format.Schema = s
		}
	} else if v.ReplyAsJSON {
		r.Text.Format.Type = "json_object"
	}
	return unsupported, errs
}

func (r *Response) initOptionsTools(v *genai.GenOptionTools) []error {
	var errs []error
	if len(v.Tools) != 0 {
		r.ParallelToolCalls = true
		switch v.Force {
		case genai.ToolCallAny:
			r.ToolChoice = ToolChoice{Mode: ToolChoiceAuto}
		case genai.ToolCallRequired:
			r.ToolChoice = ToolChoice{Mode: ToolChoiceRequired}
		case genai.ToolCallNone:
			r.ToolChoice = ToolChoice{Mode: ToolChoiceNone}
		}
		r.Tools = make([]Tool, len(v.Tools))
		for i, t := range v.Tools {
			if t.Name == "" {
				errs = append(errs, errors.New("tool name is required"))
			}
			r.Tools[i].Type = ToolTypeFunction
			r.Tools[i].Name = t.Name
			r.Tools[i].Description = t.Description
			s, err := t.GetInputSchema()
			if err != nil {
				errs = append(errs, err)
			}
			r.Tools[i].Parameters = s
		}
	}
	return errs
}

// AccessPrograms identifies the effective access programs used for a response.
type AccessPrograms struct {
	Cyber CyberAccessProgram `json:"cyber"`
}

// CyberAccessProgram identifies the effective Cyber access program.
type CyberAccessProgram string

// Cyber access programs.
const (
	CyberAccessProgramDaybreakBlue CyberAccessProgram = "daybreak_blue"
	CyberAccessProgramDaybreakRed  CyberAccessProgram = "daybreak_red"
	CyberAccessProgramStandard     CyberAccessProgram = "standard"
)

// ReasoningConfig represents reasoning configuration for o-series models.
type ReasoningConfig struct {
	Context string          `json:"context,omitzero"` // "auto", "current_turn", "all_turns"
	Effort  ReasoningEffort `json:"effort,omitzero"`
	Mode    string          `json:"mode,omitzero"`    // "standard", "pro"
	Summary string          `json:"summary,omitzero"` // "auto", "concise", "detailed"
}

// ToolUsage represents token usage for built-in tools.
type ToolUsage struct {
	ImageGen struct {
		CachedTokens        int64 `json:"cached_tokens,omitzero"`
		CachedTokensDetails struct {
			CachedImageTokens int64 `json:"cached_image_tokens,omitzero"`
			CachedTextTokens  int64 `json:"cached_text_tokens,omitzero"`
		} `json:"cached_tokens_details,omitzero"`
		InputTokens        int64 `json:"input_tokens"`
		InputTokensDetails struct {
			ImageTokens int64 `json:"image_tokens"`
			TextTokens  int64 `json:"text_tokens"`
		} `json:"input_tokens_details"`
		OutputTokens        int64 `json:"output_tokens"`
		OutputTokensDetails struct {
			ImageTokens int64 `json:"image_tokens"`
			TextTokens  int64 `json:"text_tokens"`
		} `json:"output_tokens_details"`
		TotalTokens int64 `json:"total_tokens"`
	} `json:"image_gen,omitzero"`
	WebSearch struct {
		NumRequests int64 `json:"num_requests"`
	} `json:"web_search,omitzero"`
}

// ToolType identifies the kind of tool in a Responses API request or response.
type ToolType string

// Tool type values.
const (
	ToolTypeApplyPatch               ToolType = "apply_patch"
	ToolTypeCodeInterpreter          ToolType = "code_interpreter"
	ToolTypeComputer                 ToolType = "computer"
	ToolTypeComputerUsePreview       ToolType = "computer_use_preview"
	ToolTypeCustom                   ToolType = "custom"
	ToolTypeFileSearch               ToolType = "file_search"
	ToolTypeFunction                 ToolType = "function"
	ToolTypeImageGeneration          ToolType = "image_generation"
	ToolTypeLocalShell               ToolType = "local_shell"
	ToolTypeMCP                      ToolType = "mcp"
	ToolTypeNamespace                ToolType = "namespace"
	ToolTypeProgrammaticToolCalling  ToolType = "programmatic_tool_calling"
	ToolTypeShell                    ToolType = "shell"
	ToolTypeToolSearch               ToolType = "tool_search"
	ToolTypeWebSearch                ToolType = "web_search"
	ToolTypeWebSearch20250826        ToolType = "web_search_2025_08_26"
	ToolTypeWebSearchPreview         ToolType = "web_search_preview"
	ToolTypeWebSearchPreview20250311 ToolType = "web_search_preview_2025_03_11"
)

// ToolSearchExecution selects where tool search runs.
type ToolSearchExecution string

// Tool search execution modes.
const (
	ToolSearchExecutionClient ToolSearchExecution = "client"
	ToolSearchExecutionServer ToolSearchExecution = "server"
)

// ToolFilters holds filters for either a web_search tool (AllowedDomains) or a
// file_search tool (comparison filter with Type/Key/Value or compound filter with Type/Filters).
type ToolFilters struct {
	// Type == [ToolTypeWebSearch], [ToolTypeWebSearch20250826].
	AllowedDomains []string `json:"allowed_domains,omitzero"`

	// Type == [ToolTypeFileSearch] comparison ("eq", "ne", "gt", "gte", "lt", "lte", "in", "nin")
	// or compound ("and", "or") filter.
	Type string `json:"type,omitzero"`
	Key  string `json:"key,omitzero"`
	// Value is a comparison operand: string, float64, bool, []string, or []float64.
	Value   any           `json:"value,omitzero"`
	Filters []ToolFilters `json:"filters,omitzero"`
}

// ContainerNetworkPolicyType identifies the outbound network policy for a container.
type ContainerNetworkPolicyType string

// Container network policy types.
const (
	ContainerNetworkPolicyDisabled  ContainerNetworkPolicyType = "disabled"
	ContainerNetworkPolicyAllowlist ContainerNetworkPolicyType = "allowlist"
)

// ContainerNetworkPolicyDomainSecret injects a secret for an allowlisted domain.
type ContainerNetworkPolicyDomainSecret struct {
	Domain string `json:"domain"`
	Name   string `json:"name"`
	Value  string `json:"value"`
}

// ContainerNetworkPolicy configures outbound network access for a container.
type ContainerNetworkPolicy struct {
	Type           ContainerNetworkPolicyType           `json:"type"`
	AllowedDomains []string                             `json:"allowed_domains,omitzero"`
	DomainSecrets  []ContainerNetworkPolicyDomainSecret `json:"domain_secrets,omitzero"`
}

// ToolSkillType identifies a container skill definition.
type ToolSkillType string

// Tool skill types.
const (
	ToolSkillReference ToolSkillType = "skill_reference"
	ToolSkillInline    ToolSkillType = "inline"
)

// InlineSkillSource carries a base64-encoded skill zip bundle.
type InlineSkillSource struct {
	Type      string `json:"type"`       // "base64"
	MediaType string `json:"media_type"` // "application/zip"
	Data      string `json:"data"`
}

// ToolSkill configures a skill attached to a shell tool environment.
// Container environments use Type [ToolSkillReference] (SkillID, Version) or
// [ToolSkillInline] (Name, Description, Source); local environments omit Type
// and set Name, Description, and Path.
type ToolSkill struct {
	Type        ToolSkillType      `json:"type,omitzero"`
	SkillID     string             `json:"skill_id,omitzero"`
	Version     string             `json:"version,omitzero"`
	Name        string             `json:"name,omitzero"`
	Description string             `json:"description,omitzero"`
	Path        string             `json:"path,omitzero"`
	Source      *InlineSkillSource `json:"source,omitzero"`
}

// ToolEnvironment holds the polymorphic "environment" field: a platform string
// ("windows", "mac", "linux", "ubuntu", "browser") for computer_use_preview, or
// a container/local environment object for shell tools.
type ToolEnvironment struct {
	Name          string
	Type          string // "container_auto", "local", "container_reference"
	ContainerID   string
	FileIDs       []string
	MemoryLimit   string
	NetworkPolicy *ContainerNetworkPolicy
	Skills        []ToolSkill
}

// IsZero reports whether the tool environment is unset.
func (e *ToolEnvironment) IsZero() bool {
	return e.Name == "" && e.Type == "" && e.ContainerID == "" && len(e.FileIDs) == 0 && e.MemoryLimit == "" && e.NetworkPolicy == nil && len(e.Skills) == 0
}

// MarshalJSON emits a platform string or a shell environment object.
func (e *ToolEnvironment) MarshalJSON() ([]byte, error) {
	if e.Name != "" && e.Type == "" {
		return json.Marshal(e.Name, internal.JSONMarshalOptions)
	}
	return json.Marshal(toolEnvironmentObject{
		Type:          e.Type,
		ContainerID:   e.ContainerID,
		FileIDs:       e.FileIDs,
		MemoryLimit:   e.MemoryLimit,
		NetworkPolicy: e.NetworkPolicy,
		Skills:        e.Skills,
	}, internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (e *ToolEnvironment) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*e = ToolEnvironment{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	switch b[0] {
	case '"':
		return json.Unmarshal(b, &e.Name)
	case '{':
		var o toolEnvironmentObject
		if err := internal.DecodeJSON(b, &o, opts); err != nil {
			return err
		}
		e.Type = o.Type
		e.ContainerID = o.ContainerID
		e.FileIDs = o.FileIDs
		e.MemoryLimit = o.MemoryLimit
		e.NetworkPolicy = o.NetworkPolicy
		e.Skills = o.Skills
		return nil
	default:
		return fmt.Errorf("tool environment must be a string or object, got %s", b)
	}
}

type toolEnvironmentObject struct {
	Type          string                  `json:"type,omitzero"`
	ContainerID   string                  `json:"container_id,omitzero"`
	FileIDs       []string                `json:"file_ids,omitzero"`
	MemoryLimit   string                  `json:"memory_limit,omitzero"`
	NetworkPolicy *ContainerNetworkPolicy `json:"network_policy,omitzero"`
	Skills        []ToolSkill             `json:"skills,omitzero"`
}

// CodeInterpreterContainer holds either a container ID string or an auto container configuration.
type CodeInterpreterContainer struct {
	ID            string
	Type          string // "auto"
	FileIDs       []string
	MemoryLimit   string
	NetworkPolicy *ContainerNetworkPolicy
}

// IsZero reports whether the container configuration is unset.
func (c *CodeInterpreterContainer) IsZero() bool {
	return c.ID == "" && c.Type == "" && len(c.FileIDs) == 0 && c.MemoryLimit == "" && c.NetworkPolicy == nil
}

// MarshalJSON emits a container ID string or an auto container object.
func (c *CodeInterpreterContainer) MarshalJSON() ([]byte, error) {
	if c.ID != "" && c.Type == "" {
		return json.Marshal(c.ID, internal.JSONMarshalOptions)
	}
	return json.Marshal(codeInterpreterContainerObject{
		Type:          c.Type,
		FileIDs:       c.FileIDs,
		MemoryLimit:   c.MemoryLimit,
		NetworkPolicy: c.NetworkPolicy,
	}, internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (c *CodeInterpreterContainer) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*c = CodeInterpreterContainer{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	switch b[0] {
	case '"':
		return json.Unmarshal(b, &c.ID)
	case '{':
		var o codeInterpreterContainerObject
		if err := internal.DecodeJSON(b, &o, opts); err != nil {
			return err
		}
		c.Type = o.Type
		c.FileIDs = o.FileIDs
		c.MemoryLimit = o.MemoryLimit
		c.NetworkPolicy = o.NetworkPolicy
		return nil
	default:
		return fmt.Errorf("code_interpreter container must be a string or object, got %s", b)
	}
}

type codeInterpreterContainerObject struct {
	Type          string                  `json:"type,omitzero"`
	FileIDs       []string                `json:"file_ids,omitzero"`
	MemoryLimit   string                  `json:"memory_limit,omitzero"`
	NetworkPolicy *ContainerNetworkPolicy `json:"network_policy,omitzero"`
}

// WebSearchUserLocation specifies the approximate user location for web search tools.
type WebSearchUserLocation struct {
	Type     string `json:"type,omitzero"`    // "approximate"
	Country  string `json:"country,omitzero"` // "GB"
	City     string `json:"city,omitzero"`    // "London"
	Region   string `json:"region,omitzero"`  // "London"
	Timezone string `json:"timezone,omitzero"`
}

// ImageGenerationInputMask holds an optional inpainting mask for image_generation tools.
type ImageGenerationInputMask struct {
	FileID   string `json:"file_id,omitzero"`
	ImageURL string `json:"image_url,omitzero"`
}

// ImageGenerationSVG configures SVG authoring for image_generation tools.
type ImageGenerationSVG struct {
	Model     string           `json:"model,omitzero"`
	Reasoning *ReasoningConfig `json:"reasoning,omitzero"`
}

// CustomToolFormat specifies the input format for a custom tool ("text" or "grammar").
type CustomToolFormat struct {
	Type       CustomToolFormatType    `json:"type,omitzero"`
	Syntax     CustomToolGrammarSyntax `json:"syntax,omitzero"`
	Definition string                  `json:"definition,omitzero"` // Grammar definition
}

// Tool represents a tool that can be called by the model.
type Tool struct {
	Type ToolType `json:"type,omitzero"`

	// Type == [ToolTypeFunction], [ToolTypeCustom], [ToolTypeNamespace], [ToolTypeToolSearch].
	Name              string           `json:"name,omitzero"`
	Description       string           `json:"description,omitzero"`
	OutputSchema      genai.JSONSchema `json:"output_schema,omitzero"`
	Parameters        genai.JSONSchema `json:"parameters,omitzero"`
	Strict            bool             `json:"strict,omitzero"`
	ReturnTokenBudget string           `json:"return_token_budget,omitzero"` // "default"
	Async             bool             `json:"async,omitzero"`
	DeferLoading      bool             `json:"defer_loading,omitzero"`
	AllowedCallers    []string         `json:"allowed_callers,omitzero"` // "direct", "programmatic"

	// Type == [ToolTypeFileSearch].
	FileSearchVectorStoreIDs []string                  `json:"vector_store_ids,omitzero"`
	MaxNumResults            int64                     `json:"max_num_results,omitzero"`
	RankingOptions           *FileSearchRankingOptions `json:"ranking_options,omitzero"`

	// Type == [ToolTypeWebSearch], [ToolTypeWebSearch20250826], [ToolTypeWebSearchPreview],
	// [ToolTypeWebSearchPreview20250311], [ToolTypeFileSearch].
	ExternalWebAccess  *bool                 `json:"external_web_access,omitzero"`
	Filters            ToolFilters           `json:"filters,omitzero"`
	SearchContentTypes []string              `json:"search_content_types,omitzero"`
	SearchContextSize  string                `json:"search_context_size,omitzero"` // "low", "medium", "high"
	UserLocation       WebSearchUserLocation `json:"user_location,omitzero"`

	// Type == [ToolTypeComputerUsePreview], [ToolTypeShell].
	DisplayHeight int64           `json:"display_height,omitzero"`
	DisplayWidth  int64           `json:"display_width,omitzero"`
	Environment   ToolEnvironment `json:"environment,omitzero"`

	// Type == [ToolTypeMCP].
	ServerLabel       string                         `json:"server_label,omitzero"`
	AllowedTools      *openaibase.McpAllowedTools    `json:"allowed_tools,omitzero"`
	Authorization     string                         `json:"authorization,omitzero"`
	ConnectorID       string                         `json:"connector_id,omitzero"`
	Headers           map[string]string              `json:"headers,omitzero"`
	RequireApproval   *openaibase.McpRequireApproval `json:"require_approval,omitzero"`
	ServerDescription string                         `json:"server_description,omitzero"`
	ServerURL         string                         `json:"server_url,omitzero"`
	TunnelID          string                         `json:"tunnel_id,omitzero"`

	// Type == [ToolTypeCodeInterpreter].
	Container CodeInterpreterContainer `json:"container,omitzero"`

	// Type == [ToolTypeImageGeneration].
	Action            string                    `json:"action,omitzero"` // "generate", "edit", "auto"
	Background        Background                `json:"background,omitzero"`
	Complexity        ImageComplexity           `json:"complexity,omitzero"`
	FrameCount        int64                     `json:"frame_count,omitzero"`
	FrameDurationMs   int64                     `json:"frame_duration_ms,omitzero"`
	InputFidelity     string                    `json:"input_fidelity,omitzero"`
	InputImageMask    *ImageGenerationInputMask `json:"input_image_mask,omitzero"`
	Model             string                    `json:"model,omitzero"`
	Moderation        string                    `json:"moderation,omitzero"`
	OutputCompression int64                     `json:"output_compression,omitzero"`
	OutputFormat      string                    `json:"output_format,omitzero"`
	PartialImages     int64                     `json:"partial_images,omitzero"`
	Quality           string                    `json:"quality,omitzero"`
	Size              string                    `json:"size,omitzero"`
	Svg               *ImageGenerationSVG       `json:"svg,omitzero"`

	// Type == [ToolTypeCustom].
	Format *CustomToolFormat `json:"format,omitzero"`

	// Type == [ToolTypeNamespace].
	Tools []Tool `json:"tools,omitzero"`

	// Type == [ToolTypeToolSearch].
	Execution ToolSearchExecution `json:"execution,omitzero"`
}

// MessageType controls what kind of content is allowed.
//
// This means a single message cannot contain multiple kind of calls at the time time. I really don't know
// why they did this especially that they have parallel tool calling support.
type MessageType string

// Message type values for inputs and outputs.
const (
	// MessageMessage represents inputs and outputs.
	MessageMessage MessageType = "message"
	// MessageFileSearchCall represents outputs.
	MessageFileSearchCall      MessageType = "file_search_call"
	MessageComputerCall        MessageType = "computer_call"
	MessageWebSearchCall       MessageType = "web_search_call"
	MessageFunctionCall        MessageType = "function_call"
	MessageReasoning           MessageType = "reasoning"
	MessageImageGenerationCall MessageType = "image_generation_call"
	MessageCodeInterpreterCall MessageType = "code_interpreter_call"
	MessageLocalShellCall      MessageType = "local_shell_call"
	MessageMcpListTools        MessageType = "mcp_list_tools"
	MessageMcpApprovalRequest  MessageType = "mcp_approval_request"
	MessageMcpCall             MessageType = "mcp_call"
	MessageShellCall           MessageType = "shell_call"
	MessageApplyPatchCall      MessageType = "apply_patch_call"
	MessageCustomToolCall      MessageType = "custom_tool_call"
	MessageToolSearchCall      MessageType = "tool_search_call"
	MessageToolSearchOutput    MessageType = "tool_search_output"
	MessageProgram             MessageType = "program"
	MessageProgramOutput       MessageType = "program_output"
	MessageAdditionalTools     MessageType = "additional_tools"
	// MessageComputerCallOutput represents inputs.
	MessageComputerCallOutput   MessageType = "computer_call_output"
	MessageFunctionCallOutput   MessageType = "function_call_output"
	MessageLocalShellCallOutput MessageType = "local_shell_call_output"
	MessageMcpApprovalResponse  MessageType = "mcp_approval_response"
	MessageShellCallOutput      MessageType = "shell_call_output"
	MessageApplyPatchCallOutput MessageType = "apply_patch_call_output"
	MessageCustomToolCallOutput MessageType = "custom_tool_call_output"
	MessageItemReference        MessageType = "item_reference"
	MessageCompaction           MessageType = "compaction"
	MessageCompactionTrigger    MessageType = "compaction_trigger"
	MessageConfigurationUpdate  MessageType = "configuration_update"
)

// WebSearchActionType describes an action performed by the web search tool.
type WebSearchActionType string

const (
	// WebSearchActionSearch performs a web search query.
	WebSearchActionSearch WebSearchActionType = "search"
	// WebSearchActionOpenPage opens a URL from the search results.
	WebSearchActionOpenPage WebSearchActionType = "open_page"
	// WebSearchActionFindInPage finds text in an opened page.
	WebSearchActionFindInPage WebSearchActionType = "find_in_page"
)

// WebSearchSource is a source returned by a web search action.
type WebSearchSource struct {
	Type string `json:"type,omitzero"` // "url"
	URL  string `json:"url,omitzero"`
}

// ComputerDragPoint represents a coordinate along a computer_call drag path.
type ComputerDragPoint struct {
	X int64 `json:"x"`
	Y int64 `json:"y"`
}

// ComputerSafetyCheck describes a safety check on a computer_call or computer_call_output item.
type ComputerSafetyCheck struct {
	ID      string `json:"id,omitzero"`
	Code    string `json:"code,omitzero"`
	Message string `json:"message,omitzero"`
}

// ComputerScreenshot is the output payload of a computer_call_output item.
type ComputerScreenshot struct {
	Type     string `json:"type,omitzero"` // "computer_screenshot"
	FileID   string `json:"file_id,omitzero"`
	ImageURL string `json:"image_url,omitzero"`
}

// ShellCallOutcome describes whether a shell command exited or timed out.
type ShellCallOutcome struct {
	Type     string `json:"type,omitzero"` // "exit", "timeout"
	ExitCode *int64 `json:"exit_code,omitzero"`
}

// ShellCallOutputChunk represents one output chunk in a shell_call_output item.
type ShellCallOutputChunk struct {
	Outcome   ShellCallOutcome `json:"outcome,omitzero"`
	Stderr    string           `json:"stderr,omitzero"`
	Stdout    string           `json:"stdout,omitzero"`
	CreatedBy string           `json:"created_by,omitzero"`
}

// ToolOutput represents the polymorphic "output" field on tool call output items:
// a string (function_call_output, custom_tool_call_output, local_shell_call_output,
// apply_patch_call_output, mcp_call), a list of Content items (function_call_output,
// custom_tool_call_output), a list of ShellCallOutputChunk items (shell_call_output),
// or a ComputerScreenshot object (computer_call_output).
type ToolOutput struct {
	Text       string
	Content    []Content
	Shell      []ShellCallOutputChunk
	Screenshot *ComputerScreenshot
}

// IsZero reports whether the tool output is unset.
func (o *ToolOutput) IsZero() bool {
	return o.Text == "" && len(o.Content) == 0 && len(o.Shell) == 0 && o.Screenshot == nil
}

// MarshalJSON emits a string, content array, shell output array, or screenshot object.
func (o *ToolOutput) MarshalJSON() ([]byte, error) {
	switch {
	case o.Screenshot != nil:
		return json.Marshal(o.Screenshot, internal.JSONMarshalOptions)
	case len(o.Shell) != 0:
		return json.Marshal(o.Shell, internal.JSONMarshalOptions)
	case len(o.Content) != 0:
		return json.Marshal(o.Content, internal.JSONMarshalOptions)
	default:
		return json.Marshal(o.Text, internal.JSONMarshalOptions)
	}
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (o *ToolOutput) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*o = ToolOutput{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	switch b[0] {
	case '"':
		return json.Unmarshal(b, &o.Text)
	case '{':
		var s ComputerScreenshot
		if err := internal.DecodeJSON(b, &s, opts); err != nil {
			return err
		}
		o.Screenshot = &s
		return nil
	case '[':
		var rawElems []map[string]jsontext.Value
		if err := json.Unmarshal(b, &rawElems); err != nil {
			return err
		}
		if len(rawElems) == 0 {
			return nil
		}
		if _, hasOutcome := rawElems[0]["outcome"]; hasOutcome {
			return internal.DecodeJSON(b, &o.Shell, opts)
		}
		if _, hasStdout := rawElems[0]["stdout"]; hasStdout {
			return internal.DecodeJSON(b, &o.Shell, opts)
		}
		if _, hasStderr := rawElems[0]["stderr"]; hasStderr {
			return internal.DecodeJSON(b, &o.Shell, opts)
		}
		return internal.DecodeJSON(b, &o.Content, opts)
	default:
		return fmt.Errorf("tool output must be a string, array, or object, got %s", b)
	}
}

// ToolArguments holds either a JSON-encoded argument string (function_call, mcp_call,
// mcp_approval_request) or a structured JSON value (tool_search_call).
type ToolArguments struct {
	Text string
	// Value holds an arbitrary JSON value (typically map[string]any) when arguments are not a JSON string.
	Value any
}

// IsZero reports whether arguments are unset.
func (a *ToolArguments) IsZero() bool {
	return a.Text == "" && a.Value == nil
}

// MarshalJSON emits a string or structured JSON value.
func (a *ToolArguments) MarshalJSON() ([]byte, error) {
	if a.Value != nil {
		return json.Marshal(a.Value, internal.JSONMarshalOptions)
	}
	return json.Marshal(a.Text, internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (a *ToolArguments) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*a = ToolArguments{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	if b[0] == '"' {
		return json.Unmarshal(b, &a.Text)
	}
	return internal.DecodeJSON(b, &a.Value, opts)
}

// MessageAction holds the polymorphic "action" field on tool call items: a string
// ("generate", "edit", "auto") on image_generation_call, or an action object on
// web_search_call, computer_call, local_shell_call, and shell_call.
type MessageAction struct {
	// Bare string form for [MessageImageGenerationCall] ("generate", "edit", "auto").
	Name string

	// Object forms.
	Type WebSearchActionType

	// [WebSearchActionSearch] only. Query is deprecated by OpenAI in favor of Queries.
	Queries []string
	Query   string
	Sources []WebSearchSource

	// [WebSearchActionOpenPage] and WebSearchActionFindInPage.
	URL     string
	Pattern string

	// Computer call action fields.
	Button  string
	X       int64
	Y       int64
	Keys    []string
	Path    []ComputerDragPoint
	ScrollX int64
	ScrollY int64
	Text    string

	// Local shell and shell call action fields.
	Command          []string
	Commands         []string
	Env              map[string]string
	MaxOutputLength  int64
	TimeoutMs        int64
	User             string
	WorkingDirectory string
}

// IsZero reports whether the action is unset.
func (a *MessageAction) IsZero() bool {
	return a.Name == "" && a.Type == "" && len(a.Queries) == 0 && a.Query == "" && len(a.Sources) == 0 &&
		a.URL == "" && a.Pattern == "" && a.Button == "" && a.X == 0 && a.Y == 0 && len(a.Keys) == 0 &&
		len(a.Path) == 0 && a.ScrollX == 0 && a.ScrollY == 0 && a.Text == "" &&
		len(a.Command) == 0 && len(a.Commands) == 0 && len(a.Env) == 0 &&
		a.MaxOutputLength == 0 && a.TimeoutMs == 0 && a.User == "" && a.WorkingDirectory == ""
}

// MarshalJSON emits a bare action string or an action object.
func (a *MessageAction) MarshalJSON() ([]byte, error) {
	if a.Name != "" && a.Type == "" && len(a.Commands) == 0 && len(a.Command) == 0 {
		return json.Marshal(a.Name, internal.JSONMarshalOptions)
	}
	return json.Marshal(messageActionObject{
		Type:             a.Type,
		Queries:          a.Queries,
		Query:            a.Query,
		Sources:          a.Sources,
		URL:              a.URL,
		Pattern:          a.Pattern,
		Button:           a.Button,
		X:                a.X,
		Y:                a.Y,
		Keys:             a.Keys,
		Path:             a.Path,
		ScrollX:          a.ScrollX,
		ScrollY:          a.ScrollY,
		Text:             a.Text,
		Command:          a.Command,
		Commands:         a.Commands,
		Env:              a.Env,
		MaxOutputLength:  a.MaxOutputLength,
		TimeoutMs:        a.TimeoutMs,
		User:             a.User,
		WorkingDirectory: a.WorkingDirectory,
	}, internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (a *MessageAction) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*a = MessageAction{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	switch b[0] {
	case '"':
		return json.Unmarshal(b, &a.Name)
	case '{':
		var o messageActionObject
		if err := internal.DecodeJSON(b, &o, opts); err != nil {
			return err
		}
		a.Type = o.Type
		a.Queries = o.Queries
		a.Query = o.Query
		a.Sources = o.Sources
		a.URL = o.URL
		a.Pattern = o.Pattern
		a.Button = o.Button
		a.X = o.X
		a.Y = o.Y
		a.Keys = o.Keys
		a.Path = o.Path
		a.ScrollX = o.ScrollX
		a.ScrollY = o.ScrollY
		a.Text = o.Text
		a.Command = o.Command
		a.Commands = o.Commands
		a.Env = o.Env
		a.MaxOutputLength = o.MaxOutputLength
		a.TimeoutMs = o.TimeoutMs
		a.User = o.User
		a.WorkingDirectory = o.WorkingDirectory
		return nil
	default:
		return fmt.Errorf("action must be a string or object, got %s", b)
	}
}

type messageActionObject struct {
	Type             WebSearchActionType `json:"type,omitzero"`
	Queries          []string            `json:"queries,omitzero"`
	Query            string              `json:"query,omitzero"`
	Sources          []WebSearchSource   `json:"sources,omitzero"`
	URL              string              `json:"url,omitzero"`
	Pattern          string              `json:"pattern,omitzero"`
	Button           string              `json:"button,omitzero"`
	X                int64               `json:"x,omitzero"`
	Y                int64               `json:"y,omitzero"`
	Keys             []string            `json:"keys,omitzero"`
	Path             []ComputerDragPoint `json:"path,omitzero"`
	ScrollX          int64               `json:"scroll_x,omitzero"`
	ScrollY          int64               `json:"scroll_y,omitzero"`
	Text             string              `json:"text,omitzero"`
	Command          []string            `json:"command,omitzero"`
	Commands         []string            `json:"commands,omitzero"`
	Env              map[string]string   `json:"env,omitzero"`
	MaxOutputLength  int64               `json:"max_output_length,omitzero"`
	TimeoutMs        int64               `json:"timeout_ms,omitzero"`
	User             string              `json:"user,omitzero"`
	WorkingDirectory string              `json:"working_directory,omitzero"`
}

func (a *MessageAction) toCitation() (genai.Citation, bool, error) {
	switch a.Type {
	case WebSearchActionSearch:
		n := len(a.Queries)
		if n == 0 && a.Query != "" {
			n = 1
		}
		s := make([]genai.CitationSource, 0, n+len(a.Sources))
		for _, q := range a.Queries {
			s = append(s, genai.CitationSource{Type: genai.CitationWebQuery, Snippet: q})
		}
		if n == 1 && len(a.Queries) == 0 {
			s = append(s, genai.CitationSource{Type: genai.CitationWebQuery, Snippet: a.Query})
		}
		for _, src := range a.Sources {
			if src.URL != "" {
				s = append(s, genai.CitationSource{Type: genai.CitationWeb, URL: src.URL})
			}
		}
		return genai.Citation{Sources: s}, len(s) != 0, nil
	case WebSearchActionOpenPage, WebSearchActionFindInPage:
		if a.URL == "" {
			return genai.Citation{}, false, nil
		}
		return genai.Citation{Sources: []genai.CitationSource{{Type: genai.CitationWeb, URL: a.URL}}}, true, nil
	default:
		return genai.Citation{}, false, &internal.BadError{Err: fmt.Errorf("implement action type %q", a.Type)}
	}
}

// ErrorCode is an error code that OpenAI sends as either a JSON string or a number.
type ErrorCode string

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (c *ErrorCode) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	v, err := dec.ReadValue()
	if err != nil {
		return err
	}
	switch v.Kind() {
	case '"':
		var str string
		if err := json.Unmarshal(v, &str); err != nil {
			return err
		}
		*c = ErrorCode(str)
	case '0':
		*c = ErrorCode(v)
	case 'n':
		*c = ""
	default:
		return fmt.Errorf("want a string or number, got %s", v)
	}
	return nil
}

// MessageError holds the polymorphic "error" field on tool call items:
// a string (mcp_list_tools) or an object (mcp_call, image_generation_call).
type MessageError struct {
	Text    string
	Type    string
	Code    ErrorCode
	Message string
	// Content holds arbitrary JSON error content returned by an MCP tool execution error (typically []any or map[string]any).
	Content any
}

// IsZero reports whether the error is unset.
func (e *MessageError) IsZero() bool {
	return e.Text == "" && e.Type == "" && e.Code == "" && e.Message == "" && e.Content == nil
}

// MarshalJSON emits a string or error object.
func (e *MessageError) MarshalJSON() ([]byte, error) {
	if e.Text != "" && e.Type == "" && e.Code == "" && e.Message == "" && e.Content == nil {
		return json.Marshal(e.Text, internal.JSONMarshalOptions)
	}
	return json.Marshal(messageErrorObject{
		Type:    e.Type,
		Code:    e.Code,
		Message: e.Message,
		Content: e.Content,
	}, internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (e *MessageError) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*e = MessageError{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	switch b[0] {
	case '"':
		return json.Unmarshal(b, &e.Text)
	case '{':
		var o messageErrorObject
		if err := internal.DecodeJSON(b, &o, opts); err != nil {
			return err
		}
		e.Type = o.Type
		e.Code = o.Code
		e.Message = o.Message
		e.Content = o.Content
		return nil
	default:
		return fmt.Errorf("message error must be a string or object, got %s", b)
	}
}

type messageErrorObject struct {
	Type    string    `json:"type,omitzero"`
	Code    ErrorCode `json:"code,omitzero"`
	Message string    `json:"message,omitzero"`
	Content any       `json:"content,omitzero"`
}

// MCPListTool describes a tool advertised by an MCP server in a mcp_list_tools item.
type MCPListTool struct {
	Name        string           `json:"name,omitzero"`
	InputSchema genai.JSONSchema `json:"input_schema,omitzero"`
	Description string           `json:"description,omitzero"`
	// Annotations holds arbitrary MCP tool annotations (typically map[string]any or nil).
	Annotations any `json:"annotations,omitzero"`
}

// MessageTools holds either a list of Responses [Tool] definitions (tool_search_output,
// additional_tools) or a list of [MCPListTool] definitions (mcp_list_tools).
type MessageTools struct {
	Tools    []Tool
	MCPTools []MCPListTool
}

// IsZero reports whether tools are unset.
func (t *MessageTools) IsZero() bool {
	return len(t.Tools) == 0 && len(t.MCPTools) == 0
}

// MarshalJSON emits whichever tool list is populated.
func (t *MessageTools) MarshalJSON() ([]byte, error) {
	if len(t.MCPTools) != 0 {
		return json.Marshal(t.MCPTools, internal.JSONMarshalOptions)
	}
	return json.Marshal(t.Tools, internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (t *MessageTools) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*t = MessageTools{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	var rawElems []map[string]jsontext.Value
	if err := json.Unmarshal(b, &rawElems); err != nil {
		return err
	}
	if len(rawElems) == 0 {
		return nil
	}
	if _, hasSchema := rawElems[0]["input_schema"]; hasSchema {
		return internal.DecodeJSON(b, &t.MCPTools, opts)
	}
	return internal.DecodeJSON(b, &t.Tools, opts)
}

// ToolCaller identifies the execution context that produced a tool call.
type ToolCaller struct {
	Type     string `json:"type,omitzero"` // "direct", "program"
	CallerID string `json:"caller_id,omitzero"`
}

// FileSearchResult represents a single result returned by a file_search_call item.
type FileSearchResult struct {
	// Attributes holds vector-store file metadata; each value is string, float64, or bool.
	Attributes map[string]any `json:"attributes,omitzero"`
	FileID     string         `json:"file_id,omitzero"`
	Filename   string         `json:"filename,omitzero"`
	Score      float64        `json:"score,omitzero"` // [0, 1]
	Text       string         `json:"text,omitzero"`
}

// CodeInterpreterOutput represents a single log or image output from code_interpreter_call.
type CodeInterpreterOutput struct {
	Type string `json:"type,omitzero"` // "logs", "image"
	Logs string `json:"logs,omitzero"`
	URL  string `json:"url,omitzero"`
}

// ImageGenerationSVGUsage holds token usage for SVG image generation calls.
type ImageGenerationSVGUsage struct {
	InputTokens     int64  `json:"input_tokens,omitzero"`
	Model           string `json:"model,omitzero"`
	OutputTokens    int64  `json:"output_tokens,omitzero"`
	ReasoningTokens int64  `json:"reasoning_tokens,omitzero"`
	TotalTokens     int64  `json:"total_tokens,omitzero"`
}

// ApplyPatchOperation describes a file mutation in an apply_patch_call item.
type ApplyPatchOperation struct {
	Type string `json:"type,omitzero"` // "create_file", "delete_file", "update_file"
	Path string `json:"path,omitzero"`
	Diff string `json:"diff,omitzero"`
}

// Message represents a message input or output to the model.
//
// In OpenAI Responses API, Message is a mix of Message and Content because the tool call type is in the
// Message.Type.
type Message struct {
	Type MessageType `json:"type,omitzero"`

	// Type == [MessageMessage].
	Role    string    `json:"role,omitzero"` // "user", "assistant", "system", "developer"
	Content []Content `json:"content,omitzero"`

	// Type == [MessageMessage], [MessageFileSearchCall], [MessageFunctionCall], [MessageReasoning],
	// [MessageImageGenerationCall], [MessageCodeInterpreterCall], [MessageShellCall],
	// [MessageApplyPatchCall], [MessageMcpCall], [MessageToolSearchCall], [MessageProgramOutput].
	Status string `json:"status,omitzero"` // "in_progress", "completed", "incomplete", "searching", "generating", "interpreting", "calling", "failed"

	// Type == [MessageMessage].
	Phase string `json:"phase,omitzero"` // "commentary", "final_answer"

	// Item identifier across message, tool call, reasoning, compaction, and reference items.
	ID string `json:"id,omitzero"`

	// Type == [MessageFileSearchCall].
	Queries []string           `json:"queries,omitzero"`
	Results []FileSearchResult `json:"results,omitzero"`

	// Type == [MessageFunctionCall], [MessageMcpCall], [MessageMcpApprovalRequest], [MessageToolSearchCall].
	Arguments ToolArguments `json:"arguments,omitzero"`
	Async     bool          `json:"async,omitzero"`
	Name      string        `json:"name,omitzero"`

	// Type == [MessageFunctionCall], [MessageFunctionCallOutput], [MessageShellCall],
	// [MessageShellCallOutput], [MessageApplyPatchCall], [MessageApplyPatchCallOutput],
	// [MessageCustomToolCall], [MessageCustomToolCallOutput], [MessageComputerCall],
	// [MessageComputerCallOutput], [MessageLocalShellCall], [MessageLocalShellCallOutput],
	// [MessageToolSearchCall], [MessageToolSearchOutput], [MessageProgram], [MessageProgramOutput].
	CallID    string      `json:"call_id,omitzero"`
	Namespace string      `json:"namespace,omitzero"`
	Caller    *ToolCaller `json:"caller,omitzero"`

	// Type == [MessageFunctionCallOutput], [MessageCustomToolCallOutput], [MessageComputerCallOutput],
	// [MessageLocalShellCallOutput], [MessageShellCallOutput], [MessageApplyPatchCallOutput], [MessageMcpCall].
	Output ToolOutput `json:"output,omitzero"`

	// Type == [MessageReasoning], [MessageCompaction].
	EncryptedContent string             `json:"encrypted_content,omitzero"`
	Summary          []ReasoningSummary `json:"summary,omitzero"`

	// Type == [MessageCompaction], [MessageShellCall], [MessageShellCallOutput],
	// [MessageApplyPatchCall], [MessageApplyPatchCallOutput], [MessageFunctionCallOutput],
	// [MessageToolSearchCall], [MessageToolSearchOutput].
	CreatedBy string `json:"created_by,omitzero"`

	// Type == [MessageWebSearchCall], [MessageImageGenerationCall], [MessageComputerCall],
	// [MessageLocalShellCall], [MessageShellCall].
	Action MessageAction `json:"action,omitzero"`

	// Type == [MessageComputerCall], [MessageComputerCallOutput].
	Actions                  []MessageAction       `json:"actions,omitzero"`
	PendingSafetyChecks      []ComputerSafetyCheck `json:"pending_safety_checks,omitzero"`
	AcknowledgedSafetyChecks []ComputerSafetyCheck `json:"acknowledged_safety_checks,omitzero"`

	// Type == [MessageImageGenerationCall], [MessageProgramOutput].
	Result        string                   `json:"result,omitzero"`
	Background    Background               `json:"background,omitzero"`
	OutputFormat  string                   `json:"output_format,omitzero"`
	Quality       string                   `json:"quality,omitzero"`
	RevisedPrompt string                   `json:"revised_prompt,omitzero"`
	Size          string                   `json:"size,omitzero"`
	SvgUsage      *ImageGenerationSVGUsage `json:"svg_usage,omitzero"`

	// Type == [MessageCodeInterpreterCall], [MessageProgram].
	Code        string                  `json:"code,omitzero"`
	ContainerID string                  `json:"container_id,omitzero"`
	Outputs     []CodeInterpreterOutput `json:"outputs,omitzero"`
	Fingerprint string                  `json:"fingerprint,omitzero"`

	// Type == [MessageShellCall], [MessageShellCallOutput].
	Environment     *ToolEnvironment `json:"environment,omitzero"`
	MaxOutputLength int64            `json:"max_output_length,omitzero"`

	// Type == [MessageApplyPatchCall].
	Operation *ApplyPatchOperation `json:"operation,omitzero"`

	// Type == [MessageMcpCall], [MessageMcpListTools], [MessageMcpApprovalRequest], [MessageMcpApprovalResponse].
	ServerLabel       string       `json:"server_label,omitzero"`
	ApprovalRequestID string       `json:"approval_request_id,omitzero"`
	Approve           bool         `json:"approve,omitzero"`
	Reason            string       `json:"reason,omitzero"`
	Error             MessageError `json:"error,omitzero"`

	// Type == [MessageCustomToolCall].
	Input string `json:"input,omitzero"`

	// Type == [MessageToolSearchCall], [MessageToolSearchOutput], [MessageMcpListTools], [MessageAdditionalTools].
	Execution ToolSearchExecution `json:"execution,omitzero"`
	Tools     MessageTools        `json:"tools,omitzero"`

	// Type == [MessageConfigurationUpdate].
	Reasoning *ReasoningConfig `json:"reasoning,omitzero"`
	Text      *TextConfig      `json:"text,omitzero"`
}

// From must be called with at most one ToolCallResults.
func (m *Message) From(in *genai.Message) (bool, error) {
	if len(in.ToolCallResults) > 1 {
		return false, &internal.BadError{Err: errors.New("internal error")}
	}
	if len(in.ToolCallResults) != 0 {
		// Handle multiple tool call results by creating multiple messages
		// The caller (Init method) should handle this by creating separate messages
		m.Type = MessageFunctionCallOutput
		m.CallID = in.ToolCallResults[0].ID
		m.Name = in.ToolCallResults[0].Name
		// TODO: Multimodal tool results: function_call_output output accepts
		// input_text, input_image and input_file parts (openai-openapi
		// FunctionCallOutputItemParam at bf43877b43ba); ToolOutput.Content holds them.
		// genai.ToolCallResult.Result is a string, so tool results are text only.
		// Map documents here once ToolCallResult can carry them. Every site sharing
		// this gap starts with "TODO: Multimodal tool results".
		m.Output = ToolOutput{Text: in.ToolCallResults[0].Result}
		return false, nil
	}
	if len(in.Requests) != 0 {
		m.Type = MessageMessage
		m.Role = "user"
		m.Content = make([]Content, len(in.Requests))
		for j := range in.Requests {
			if err := m.Content[j].FromRequest(&in.Requests[j]); err != nil {
				return false, fmt.Errorf("request #%d: %w", j, err)
			}
		}
		return len(m.Content) == 0, nil
	}
	if len(in.Replies) != 0 {
		// Handle multiple tool calls and reasoning items by creating separate messages.
		// The caller (Init method) splits standalone items into separate calls.
		if !in.Replies[0].ToolCall.IsZero() {
			if len(in.Replies[0].Opaque) != 0 {
				return false, &internal.BadError{Err: errors.New("field Reply.Opaque not supported")}
			}
			if len(in.Replies[0].ToolCall.Opaque) != 0 {
				return false, &internal.BadError{Err: errors.New("field ToolCall.Opaque not supported")}
			}
			m.Type = MessageFunctionCall
			m.CallID = in.Replies[0].ToolCall.ID
			m.Name = in.Replies[0].ToolCall.Name
			m.Arguments = ToolArguments{Text: in.Replies[0].ToolCall.Arguments}
			return false, nil
		}
		if len(in.Replies) == 1 && isReasoningReply(&in.Replies[0]) {
			r := &in.Replies[0]
			if len(r.Opaque) == 0 {
				// Output-only reasoning summary without encrypted_content cannot be replayed.
				return true, nil
			}
			id, enc, err := extractReasoningOpaque(r.Opaque)
			if err != nil {
				return false, err
			}
			m.Type = MessageReasoning
			m.ID = id
			m.EncryptedContent = enc
			if r.Reasoning != "" {
				m.Summary = []ReasoningSummary{{Type: string(ContentSummaryText), Text: r.Reasoning}}
			}
			return false, nil
		}
		m.Type = MessageMessage
		m.Role = "assistant"
		for j := range in.Replies {
			phase, err := extractPhase(in.Replies[j].Opaque)
			if err != nil {
				return false, err
			}
			if phase != "" {
				if m.Phase != "" && m.Phase != phase {
					return false, &internal.BadError{Err: fmt.Errorf("conflicting reply phases %q and %q", m.Phase, phase)}
				}
				m.Phase = phase
			}
			m.Content = append(m.Content, Content{})
			if err := m.Content[len(m.Content)-1].FromReply(&in.Replies[j]); err != nil {
				return false, fmt.Errorf("reply #%d: %w", j, err)
			}
		}
		return len(m.Content) == 0, nil
	}
	return false, &internal.BadError{Err: fmt.Errorf("implement message: %#v", in)}
}

// To is different here because it can be called multiple times on the same out.
//
// In the Responses API, Message is actually a mix of Message and Content.
func (m *Message) To(out *genai.Message) error {
	// We only need to implement the types that can be returned from the LLM.
	switch m.Type {
	case MessageMessage:
		for i := range m.Content {
			replies, err := m.Content[i].To()
			if err != nil {
				return fmt.Errorf("reply %d: %w", i, err)
			}
			if m.Phase != "" {
				for j := range replies {
					if replies[j].Text != "" {
						replies[j].Opaque = map[string]any{opaquePhase: m.Phase}
					}
				}
			}
			out.Replies = append(out.Replies, replies...)
		}
	case MessageReasoning:
		opaque := reasoningOpaque(m.ID, m.EncryptedContent)
		if len(m.Summary) == 0 {
			if opaque != nil {
				out.Replies = append(out.Replies, genai.Reply{Opaque: opaque})
			}
			return nil
		}
		for i := range m.Summary {
			if m.Summary[i].Type != string(ContentSummaryText) {
				return &internal.BadError{Err: fmt.Errorf("implement summary type %q", m.Summary[i].Type)}
			}
			r := genai.Reply{Reasoning: m.Summary[i].Text}
			if i == len(m.Summary)-1 && opaque != nil {
				r.Opaque = opaque
			}
			out.Replies = append(out.Replies, r)
		}
	case MessageFunctionCall:
		// The model sends an empty string when it sends no arguments.
		args := m.Arguments.Text
		if args == "" {
			args = "{}"
		}
		out.Replies = append(out.Replies, genai.Reply{ToolCall: genai.ToolCall{ID: m.CallID, Name: m.Name, Arguments: args}})
	case MessageWebSearchCall:
		if m.Status != "" && m.Status != "completed" {
			return nil
		}
		c, ok, err := m.Action.toCitation()
		if err != nil {
			return err
		}
		if ok {
			out.Replies = append(out.Replies, genai.Reply{Citation: c})
		}
	case MessageFileSearchCall:
		if m.Status != "" && m.Status != "completed" {
			return nil
		}
		out.Replies = append(out.Replies, m.fileSearchCitations()...)
	case MessageImageGenerationCall:
		if m.Status != "" && m.Status != "completed" {
			return nil
		}
		if m.Result == "" {
			return nil
		}
		doc, err := m.imageGenerationDoc()
		if err != nil {
			return err
		}
		out.Replies = append(out.Replies, genai.Reply{Doc: doc})
	case MessageComputerCall, MessageCodeInterpreterCall, MessageLocalShellCall, MessageMcpListTools, MessageMcpApprovalRequest, MessageMcpCall, MessageShellCall, MessageApplyPatchCall, MessageCustomToolCall, MessageToolSearchCall, MessageToolSearchOutput, MessageProgram, MessageProgramOutput, MessageAdditionalTools, MessageComputerCallOutput, MessageFunctionCallOutput, MessageLocalShellCallOutput, MessageMcpApprovalResponse, MessageShellCallOutput, MessageApplyPatchCallOutput, MessageCustomToolCallOutput, MessageItemReference, MessageCompaction, MessageCompactionTrigger, MessageConfigurationUpdate:
		return &internal.BadError{Err: fmt.Errorf("unsupported output type %q", m.Type)}
	default:
		return &internal.BadError{Err: fmt.Errorf("unsupported output type %q", m.Type)}
	}
	return nil
}

func (m *Message) fileSearchCitations() []genai.Reply {
	out := make([]genai.Reply, 0, len(m.Queries)+len(m.Results))
	for _, q := range m.Queries {
		out = append(out, genai.Reply{Citation: genai.Citation{
			Sources: []genai.CitationSource{{Type: genai.CitationWebQuery, Snippet: q}},
		}})
	}
	for _, r := range m.Results {
		out = append(out, genai.Reply{Citation: genai.Citation{
			CitedText: r.Text,
			Sources: []genai.CitationSource{{
				Type:  genai.CitationDocument,
				ID:    r.FileID,
				Title: r.Filename,
			}},
		}})
	}
	return out
}

func (m *Message) imageGenerationDoc() (genai.Doc, error) {
	data, err := base64.StdEncoding.DecodeString(m.Result)
	if err != nil {
		return genai.Doc{}, fmt.Errorf("decoding image_generation_call result: %w", err)
	}
	ext := "png"
	switch m.OutputFormat {
	case "png", "webp", "gif", "svg":
		ext = m.OutputFormat
	case "jpeg":
		ext = "jpg"
	}
	return genai.Doc{
		Filename: "image." + ext,
		Src:      &bb.BytesBuffer{D: data},
	}, nil
}

// ContentType defines the data being transported. It only includes actual data (text, files), no tool call nor result.
type ContentType string

// Content type values.
const (
	// ContentInputText is an input text content type.
	ContentInputText  ContentType = "input_text"
	ContentInputImage ContentType = "input_image"
	ContentInputFile  ContentType = "input_file"
	ContentInputAudio ContentType = "input_audio"

	// ContentOutputText is an output text content type.
	ContentOutputText    ContentType = "output_text"
	ContentRefusal       ContentType = "refusal"
	ContentReasoningText ContentType = "reasoning_text"
	ContentSummaryText   ContentType = "summary_text"
)

// Content represents different types of input content.
type Content struct {
	Type ContentType `json:"type,omitzero"`

	// Type == [ContentInputText], [ContentOutputText], [ContentReasoningText], [ContentSummaryText].
	Text string `json:"text,omitzero"`

	// Type == [ContentInputImage], [ContentInputFile].
	FileID string `json:"file_id,omitzero"`

	// Type == [ContentInputImage] ("high", "low", "auto", "original") or [ContentInputFile] ("auto", "low", "high").
	ImageURL string `json:"image_url,omitzero"` // URL or base64
	Detail   string `json:"detail,omitzero"`

	// Type == [ContentInputFile].
	FileData string `json:"file_data,omitzero"` // Base64 data URL
	FileURL  string `json:"file_url,omitzero"`
	Filename string `json:"filename,omitzero"`

	// Type == [ContentInputAudio].
	InputAudio *InputAudio `json:"input_audio,omitzero"`

	// Type == [ContentInputText], [ContentInputImage], [ContentInputFile].
	PromptCacheBreakpoint *PromptCacheBreakpoint `json:"prompt_cache_breakpoint,omitzero"`

	// Type == [ContentOutputText].
	Annotations []Annotation `json:"annotations,omitzero"`
	Logprobs    []Logprobs   `json:"logprobs,omitzero"`

	// Type == [ContentRefusal].
	Refusal string `json:"refusal,omitzero"`
}

// To converts to the genai equivalent.
func (c *Content) To() ([]genai.Reply, error) {
	var out []genai.Reply
	for _, a := range c.Annotations {
		var ci genai.Citation
		switch a.Type {
		case "url_citation":
			ci = genai.Citation{
				StartIndex: a.StartIndex,
				EndIndex:   a.EndIndex,
				Sources:    []genai.CitationSource{{Type: genai.CitationWeb, URL: a.URL, Title: a.Title}},
			}
		case "file_citation", "container_file_citation":
			ci = genai.Citation{
				StartIndex: a.StartIndex,
				EndIndex:   a.EndIndex,
				Sources:    []genai.CitationSource{{Type: genai.CitationDocument, ID: a.FileID}},
			}
		case "file_path":
			ci = genai.Citation{
				Sources: []genai.CitationSource{{Type: genai.CitationDocument, ID: a.FileID}},
			}
		default:
			return out, &internal.BadError{Err: fmt.Errorf("unsupported annotation type %q", a.Type)}
		}
		out = append(out, genai.Reply{Citation: ci})
	}
	switch c.Type {
	case ContentOutputText:
		out = append(out, genai.Reply{Text: c.Text})
	case ContentRefusal:
		// Surface refusal as text so the caller can see the reason.
		out = append(out, genai.Reply{Text: c.Refusal})
	case ContentInputText, ContentInputImage, ContentInputFile:
		return out, &internal.BadError{Err: fmt.Errorf("implement content type %q", c.Type)}
	default:
		return out, &internal.BadError{Err: fmt.Errorf("implement content type %q", c.Type)}
	}
	return out, nil
}

// FromRequest converts from a genai request.
func (c *Content) FromRequest(in *genai.Request) error {
	if in.Text != "" {
		c.Type = ContentInputText
		c.Text = in.Text
		return nil
	}
	if !in.Doc.IsZero() {
		// https://platform.openai.com/docs/guides/images?api-mode=chat&format=base64-encoded#image-input-requirements
		mimeType, data, err := in.Doc.Read(10 * 1024 * 1024)
		if err != nil {
			return err
		}
		// OpenAI require a mime-type to determine if image, sound or PDF.
		if mimeType == "" {
			return fmt.Errorf("unspecified mime type for URL %q", in.Doc.URL)
		}
		switch {
		case strings.HasPrefix(mimeType, "image/"):
			c.Type = ContentInputImage
			c.Detail = "auto" // TODO: Make it configurable.
			if in.Doc.URL == "" {
				c.ImageURL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
			} else {
				c.ImageURL = in.Doc.URL
			}
			// text/plain, text/markdown
		case strings.HasPrefix(mimeType, "text/"):
			// OpenAI responses API doesn't support text documents as attachment.
			c.Type = ContentInputText
			if in.Doc.URL != "" {
				return fmt.Errorf("%s documents must be provided inline, not as a URL", mimeType)
			}
			c.Text = string(data)
		default:
			if in.Doc.URL != "" {
				return fmt.Errorf("URL to %s file not supported", mimeType)
			}
			filename := in.Doc.GetFilename()
			if filename == "" {
				exts, err := mime.ExtensionsByType(mimeType)
				if err != nil {
					return err
				}
				if len(exts) == 0 {
					return fmt.Errorf("unknown extension for mime type %s", mimeType)
				}
				filename = "content" + exts[0]
			}
			c.Type = ContentInputFile
			c.Filename = filename
			c.FileData = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
		}
		return nil
	}
	return errors.New("unknown Request type")
}

// FromReply converts from a genai reply.
func (c *Content) FromReply(in *genai.Reply) error {
	if _, err := extractPhase(in.Opaque); err != nil {
		return err
	}
	if in.Text != "" {
		c.Type = ContentOutputText
		c.Text = in.Text
		return nil
	}
	if !in.Doc.IsZero() {
		// https://platform.openai.com/docs/guides/images?api-mode=chat&format=base64-encoded#image-input-requirements
		mimeType, data, err := in.Doc.Read(10 * 1024 * 1024)
		if err != nil {
			return err
		}
		// OpenAI require a mime-type to determine if image, sound or PDF.
		if mimeType == "" {
			return fmt.Errorf("unspecified mime type for URL %q", in.Doc.URL)
		}
		switch {
		case strings.HasPrefix(mimeType, "image/"):
			c.Type = ContentInputImage
			c.Detail = "auto" // TODO: Make it configurable.
			if in.Doc.URL == "" {
				c.ImageURL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
			} else {
				c.ImageURL = in.Doc.URL
			}
			// text/plain, text/markdown
		case strings.HasPrefix(mimeType, "text/"):
			// OpenAI responses API doesn't support text documents as attachment.
			c.Type = ContentInputText
			if in.Doc.URL != "" {
				return fmt.Errorf("%s documents must be provided inline, not as a URL", mimeType)
			}
			c.Text = string(data)
		default:
			if in.Doc.URL != "" {
				return fmt.Errorf("URL to %s file not supported", mimeType)
			}
			filename := in.Doc.GetFilename()
			if filename == "" {
				exts, err := mime.ExtensionsByType(mimeType)
				if err != nil {
					return err
				}
				if len(exts) == 0 {
					return fmt.Errorf("unknown extension for mime type %s", mimeType)
				}
				filename = "content" + exts[0]
			}
			c.Type = ContentInputFile
			c.Filename = filename
			c.FileData = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
		}
		return nil
	}
	return &internal.BadError{Err: errors.New("unknown Reply type")}
}

// APIError represents an API error in the response.
type APIError struct {
	Code         string                        `json:"code"` // "server_error", "rate_limit_exceeded", "invalid_prompt", etc.
	Message      string                        `json:"message"`
	Param        string                        `json:"param,omitzero"`
	Type         string                        `json:"type,omitzero"`
	Headers      map[string]string             `json:"headers,omitzero"` // e.g. retry-after on rate limit errors.
	Misalignment *openaibase.ErrorMisalignment `json:"misalignment,omitzero"`
}

func (e *APIError) Error() string {
	return fmt.Sprintf("%s: %s", e.Code, e.Message)
}

// IncompleteReasonSteered is the [IncompleteDetails] Reason value when a
// response stops at a safe output boundary after a WebSocket response.steer
// event and continues into an automatic successor response on the same lane.
const IncompleteReasonSteered = "steered"

// IncompleteDetails represents details about why a response is incomplete.
type IncompleteDetails struct {
	Reason string `json:"reason"` // "max_output_tokens", "max_messages", "content_filter", "steered"
}

// Annotation represents annotations in output text.
type Annotation struct {
	// "file_citation", "url_citation", "container_file_citation", "file_path"
	Type string `json:"type,omitzero"`

	// Type == "file_citation", "container_file_citation", "file_path"
	FileID string `json:"file_id,omitzero"`

	// Type == "file_citation", "container_file_citation"
	Filename string `json:"filename,omitzero"`

	// Type == "container_file_citation"
	ContainerID string `json:"container_id,omitzero"`

	// Type == "file_citation", "file_path"
	Index int64 `json:"index,omitzero"`

	// Type == "url_citation"
	URL   string `json:"url,omitzero"`
	Title string `json:"title,omitzero"`

	// Type == "url_citation", "container_file_citation"
	StartIndex int64 `json:"start_index,omitzero"`
	EndIndex   int64 `json:"end_index,omitzero"`
}

// Logprobs is the provider-specific log probabilities.
type Logprobs struct {
	Token       string       `json:"token,omitzero"`
	Bytes       []base.Uint8 `json:"bytes,omitzero"`
	Logprob     float64      `json:"logprob,omitzero"`
	TopLogprobs []struct {
		Token   string       `json:"token,omitzero"`
		Bytes   []base.Uint8 `json:"bytes,omitzero"`
		Logprob float64      `json:"logprob,omitzero"`
	} `json:"top_logprobs,omitzero"`
}

// To converts to the genai equivalent.
func (l *Logprobs) To() []genai.Logprob {
	out := make([]genai.Logprob, 1, len(l.TopLogprobs)+1)
	// Intentionally discard Bytes.
	out[0] = genai.Logprob{Text: l.Token, Logprob: l.Logprob}
	for _, tlp := range l.TopLogprobs {
		out = append(out, genai.Logprob{Text: tlp.Token, Logprob: tlp.Logprob})
	}
	return out
}

// ReasoningSummary represents reasoning summary content.
type ReasoningSummary struct {
	Type string `json:"type,omitzero"` // "summary_text"
	Text string `json:"text,omitzero"`
}

// Usage represents token usage statistics.
type Usage struct {
	InputTokens        int64 `json:"input_tokens"`
	InputTokensDetails struct {
		CachedTokens            int64 `json:"cached_tokens"`
		CacheWriteTokens        int64 `json:"cache_write_tokens"`
		CacheWriteTokensDetails struct {
			TTL12hTokens int64 `json:"ttl_12h_tokens,omitzero"`
			TTL30mTokens int64 `json:"ttl_30m_tokens,omitzero"`
		} `json:"cache_write_tokens_details,omitzero"`
	} `json:"input_tokens_details"`
	OutputTokens        int64 `json:"output_tokens"`
	OutputTokensDetails struct {
		ReasoningTokens int64 `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
	TotalTokens int64 `json:"total_tokens"`
}

// To copies the token counts into out, leaving the other fields intact.
//
// input_tokens includes input_tokens_details.cached_tokens and cache_write_tokens.
func (u *Usage) To(out *genai.Usage) {
	out.InputTokens = u.InputTokens
	out.InputCachedTokens = u.InputTokensDetails.CachedTokens
	out.InputCacheWriteTokens = u.InputTokensDetails.CacheWriteTokens
	out.ReasoningTokens = u.OutputTokensDetails.ReasoningTokens
	out.OutputTokens = u.OutputTokens
	out.TotalTokens = u.TotalTokens
}

// TokenDetails provides detailed token usage breakdown.
type TokenDetails struct {
	CachedTokens    int64 `json:"cached_tokens,omitzero"`
	AudioTokens     int64 `json:"audio_tokens,omitzero"`
	ReasoningTokens int64 `json:"reasoning_tokens,omitzero"`
}

// ResponseType is one of the event at https://platform.openai.com/docs/api-reference/responses-streaming
type ResponseType string

// Response event type values.
const (
	ResponseAudioDelta                      ResponseType = "response.audio.delta"
	ResponseAudioDone                       ResponseType = "response.audio.done"
	ResponseAudioTranscriptDelta            ResponseType = "response.audio.transcript.delta"
	ResponseAudioTranscriptDone             ResponseType = "response.audio.transcript.done"
	ResponseCodeInterpreterCallCompleted    ResponseType = "response.code_interpreter_call.completed"
	ResponseCodeInterpreterCallDelta        ResponseType = "response.code_interpreter_call_code.delta"
	ResponseCodeInterpreterCallDone         ResponseType = "response.code_interpreter_call_code.done"
	ResponseCodeInterpreterCallInProgress   ResponseType = "response.code_interpreter_call.in_progress"
	ResponseCodeInterpreterCallInterpreting ResponseType = "response.code_interpreter_call.interpreting"
	ResponseCompactionCompacting            ResponseType = "response.compaction.compacting"
	ResponseCompleted                       ResponseType = "response.completed"
	ResponseContentPartAdded                ResponseType = "response.content_part.added"
	ResponseContentPartDone                 ResponseType = "response.content_part.done"
	ResponseCreated                         ResponseType = "response.created"
	ResponseCustomToolCallInputDelta        ResponseType = "response.custom_tool_call_input.delta"
	ResponseCustomToolCallInputDone         ResponseType = "response.custom_tool_call_input.done"
	ResponseError                           ResponseType = "error"
	ResponseFailed                          ResponseType = "response.failed"
	ResponseFileSearchCallCompleted         ResponseType = "response.file_search_call.completed"
	ResponseFileSearchCallInProgress        ResponseType = "response.file_search_call.in_progress"
	ResponseFileSearchCallSearching         ResponseType = "response.file_search_call.searching"
	ResponseFunctionCallArgumentsDelta      ResponseType = "response.function_call_arguments.delta"
	ResponseFunctionCallArgumentsDone       ResponseType = "response.function_call_arguments.done"
	ResponseImageGenerationCallCompleted    ResponseType = "response.image_generation_call.completed"
	ResponseImageGenerationCallGenerating   ResponseType = "response.image_generation_call.generating"
	ResponseImageGenerationCallInProgress   ResponseType = "response.image_generation_call.in_progress"
	ResponseImageGenerationCallPartialImage ResponseType = "response.image_generation_call.partial_image"
	ResponseInProgress                      ResponseType = "response.in_progress"
	ResponseIncomplete                      ResponseType = "response.incomplete"
	ResponseKeepalive                       ResponseType = "keepalive"
	ResponseMCPCallArgumentsDelta           ResponseType = "response.mcp_call_arguments.delta"
	ResponseMCPCallArgumentsDone            ResponseType = "response.mcp_call_arguments.done"
	ResponseMCPCallCompleted                ResponseType = "response.mcp_call.completed"
	ResponseMCPCallFailed                   ResponseType = "response.mcp_call.failed"
	ResponseMCPCallInProgress               ResponseType = "response.mcp_call.in_progress"
	ResponseMCPListToolsCompleted           ResponseType = "response.mcp_list_tools.completed"
	ResponseMCPListToolsFailed              ResponseType = "response.mcp_list_tools.failed"
	ResponseMCPListToolsInProgress          ResponseType = "response.mcp_list_tools.in_progress"
	ResponseOutputItemAdded                 ResponseType = "response.output_item.added"
	ResponseOutputItemDone                  ResponseType = "response.output_item.done"
	ResponseOutputTextAnnotationAdded       ResponseType = "response.output_text.annotation.added"
	ResponseOutputTextDelta                 ResponseType = "response.output_text.delta"
	ResponseOutputTextDone                  ResponseType = "response.output_text.done"
	ResponseQueued                          ResponseType = "response.queued"
	ResponseReasoningSummaryPartAdded       ResponseType = "response.reasoning_summary_part.added"
	ResponseReasoningSummaryPartDone        ResponseType = "response.reasoning_summary_part.done"
	ResponseReasoningSummaryTextDelta       ResponseType = "response.reasoning_summary_text.delta"
	ResponseReasoningSummaryTextDone        ResponseType = "response.reasoning_summary_text.done"
	ResponseReasoningTextDelta              ResponseType = "response.reasoning_text.delta"
	ResponseReasoningTextDone               ResponseType = "response.reasoning_text.done"
	ResponseRefusalDelta                    ResponseType = "response.refusal.delta"
	ResponseRefusalDone                     ResponseType = "response.refusal.done"
	ResponseShellCallCommandAdded           ResponseType = "response.shell_call_command.added"
	ResponseShellCallCommandDelta           ResponseType = "response.shell_call_command.delta"
	ResponseShellCallCommandDone            ResponseType = "response.shell_call_command.done"
	ResponseShellCallOutputContentDelta     ResponseType = "response.shell_call_output_content.delta"
	ResponseShellCallOutputContentDone      ResponseType = "response.shell_call_output_content.done"
	ResponseSteerAccepted                   ResponseType = "response.steer.accepted"
	ResponseSteerFailed                     ResponseType = "response.steer.failed"
	ResponseSteerPending                    ResponseType = "response.steer.pending"
	ResponseWebSearchCallCompleted          ResponseType = "response.web_search_call.completed"
	ResponseWebSearchCallInProgress         ResponseType = "response.web_search_call.in_progress"
	ResponseWebSearchCallSearching          ResponseType = "response.web_search_call.searching"
)

// ResponseStreamChunkResponse represents a streaming response chunk.
//
// https://platform.openai.com/docs/api-reference/responses-streaming
//
//nolint:errname // Preserve the exported API and provider wire type name.
type ResponseStreamChunkResponse struct {
	Type           ResponseType `json:"type,omitzero"`
	SequenceNumber int64        `json:"sequence_number,omitzero"`
	// ChatGPT subscription streams attach advisory moderation metadata.
	// Source: openai/codex 49f0c6022596c361fe676a5c4738fb2be34e3a93,
	// codex-rs/codex-api/src/sse/responses.rs.
	ResponseID string         `json:"response_id,omitzero"`
	Metadata   jsontext.Value `json:"metadata,omitzero"`

	// Type == [ResponseCreated], [ResponseInProgress], [ResponseCompleted], [ResponseFailed], [ResponseIncomplete],
	// [ResponseQueued].
	Response Response `json:"response,omitzero"`

	// Type == [ResponseOutputItemAdded], [ResponseOutputItemDone], [ResponseContentPartAdded],
	// [ResponseContentPartDone], [ResponseOutputTextDelta], [ResponseOutputTextDone], [ResponseRefusalDelta],
	// [ResponseRefusalDone], [ResponseFunctionCallArgumentsDelta], [ResponseFunctionCallArgumentsDone],
	// [ResponseReasoningSummaryPartAdded], [ResponseReasoningSummaryPartDone], [ResponseReasoningSummaryTextDelta],
	// [ResponseReasoningSummaryTextDone], [ResponseOutputTextAnnotationAdded].
	OutputIndex int64 `json:"output_index,omitzero"`

	// Type == [ResponseOutputItemAdded], [ResponseOutputItemDone].
	Item Message `json:"item,omitzero"`

	// Type == [ResponseContentPartAdded], [ResponseContentPartDone], [ResponseOutputTextDelta],
	// [ResponseOutputTextDone], [ResponseRefusalDelta], [ResponseRefusalDone],
	// [ResponseOutputTextAnnotationAdded].
	ContentIndex int64 `json:"content_index,omitzero"`

	// Type == [ResponseContentPartAdded], [ResponseContentPartDone], [ResponseOutputTextDelta],
	// [ResponseOutputTextDone], [ResponseRefusalDelta], [ResponseRefusalDone], [ResponseFunctionCallArgumentsDelta],
	// [ResponseFunctionCallArgumentsDone], [ResponseReasoningSummaryPartAdded], [ResponseReasoningSummaryPartDone],
	// [ResponseReasoningSummaryTextDelta], [ResponseReasoningSummaryTextDone], [ResponseOutputTextAnnotationAdded].
	ItemID string `json:"item_id,omitzero"`

	// Type == [ResponseContentPartAdded], [ResponseContentPartDone], [ResponseReasoningSummaryPartAdded],
	// [ResponseReasoningSummaryPartDone].
	Part Content `json:"part,omitzero"`

	// Type == [ResponseOutputTextDelta], [ResponseRefusalDelta], [ResponseFunctionCallArgumentsDelta],
	// [ResponseReasoningSummaryTextDelta].
	Delta string `json:"delta,omitzero"`

	// Type == [ResponseOutputTextDone], [ResponseReasoningSummaryTextDone].
	Text string `json:"text,omitzero"`

	// Type == [ResponseRefusalDone].
	Refusal string `json:"refusal,omitzero"`

	// Type == [ResponseFunctionCallArgumentsDone].
	Arguments string `json:"arguments,omitzero"`

	// Type == [ResponseReasoningSummaryPartAdded], [ResponseReasoningSummaryPartDone],
	// [ResponseReasoningSummaryTextDelta], [ResponseReasoningSummaryTextDone].
	SummaryIndex int64 `json:"summary_index,omitzero"`

	// Type == [ResponseOutputTextAnnotationAdded].
	Annotation      Annotation `json:"annotation,omitzero"`
	AnnotationIndex int64      `json:"annotation_index,omitzero"`

	// Type == [ResponseError].
	ErrorResponse //nolint:embeddedstructfieldcheck // Preserve serialized or displayed field order.

	Logprobs []Logprobs `json:"logprobs,omitzero"`

	Obfuscation string `json:"obfuscation,omitzero"`

	// Type == [ResponseSteerAccepted], [ResponseSteerPending], [ResponseSteerFailed].
	Steer         SteerEvent           `json:"steer,omitzero"`
	Reason        SteerPendingReason   `json:"reason,omitzero"`
	RequiredInput []SteerRequiredInput `json:"required_input,omitzero"`

	// WebSocket and additional tool streaming event fields.
	StreamID          string `json:"stream_id,omitzero"`
	Code              string `json:"code,omitzero"`
	Command           string `json:"command,omitzero"`
	CommandIndex      int64  `json:"command_index,omitzero"`
	PartialImageB64   string `json:"partial_image_b64,omitzero"`
	PartialImageIndex int64  `json:"partial_image_index,omitzero"`
	Background        string `json:"background,omitzero"`
	OutputFormat      string `json:"output_format,omitzero"`
	Quality           string `json:"quality,omitzero"`
	Size              string `json:"size,omitzero"`
	Input             string `json:"input,omitzero"`
}

//
// WebSocket types.
//

// WSClientEventType identifies an outbound Responses WebSocket client event.
type WSClientEventType string

// Responses WebSocket client event types.
const (
	WSClientEventResponseCreate WSClientEventType = "response.create"
	WSClientEventResponseSteer  WSClientEventType = "response.steer"
)

// SteerErrorCode is a machine-readable error code returned by [ResponseSteerFailed].
//
// Source: github.com/openai/openai-go v4.3.0 (f6b76b000a04b828595c3a694345c5604b0134b6).
type SteerErrorCode string

// Known steering error codes.
const (
	SteerErrorInvalidInput             SteerErrorCode = "invalid_input"
	SteerErrorResponseAlreadyCompleted SteerErrorCode = "response_already_completed"
	SteerErrorResponseNotActive        SteerErrorCode = "response_not_active"
	SteerErrorResponseNotFound         SteerErrorCode = "response_not_found"
	SteerErrorSteeringNotSupported     SteerErrorCode = "steering_not_supported"
	SteerErrorSuccessorCreationFailed  SteerErrorCode = "successor_creation_failed"
	SteerErrorTooManyPendingSteers     SteerErrorCode = "too_many_pending_steers"
)

// SteerPendingReason describes why accepted steering input remains queued in
// [ResponseSteerPending].
type SteerPendingReason string

// Known steering pending reasons.
const (
	SteerPendingWaitingForRequiredInput SteerPendingReason = "waiting_for_required_input"
)

// SteerInput carries steering input as either a plain string or a list of input items.
type SteerInput struct {
	Text  string
	Items []Message
}

// IsZero reports whether the steering input is unset.
func (s *SteerInput) IsZero() bool {
	return s.Text == "" && len(s.Items) == 0
}

// MarshalJSON emits a string or an array of input items.
func (s *SteerInput) MarshalJSON() ([]byte, error) {
	if len(s.Items) != 0 {
		return json.Marshal(s.Items, internal.JSONMarshalOptions)
	}
	return json.Marshal(s.Text, internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (s *SteerInput) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*s = SteerInput{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	switch b[0] {
	case '"':
		return json.Unmarshal(b, &s.Text)
	case '[':
		return internal.DecodeJSON(b, &s.Items, opts)
	default:
		return fmt.Errorf("steer input must be a string or array, got %s", b)
	}
}

// SteerEvent carries steering submission metadata in [ResponseSteerAccepted],
// [ResponseSteerPending], and [ResponseSteerFailed] events.
type SteerEvent struct {
	ID                 string     `json:"id,omitzero"`
	PreviousResponseID string     `json:"previous_response_id,omitzero"`
	Input              SteerInput `json:"input,omitzero"`
}

// SteerRequiredInput identifies an outstanding client-owned tool result or
// approval decision reported by [ResponseSteerPending].
type SteerRequiredInput struct {
	Type              MessageType `json:"type,omitzero"`
	CallID            string      `json:"call_id,omitzero"`
	Name              string      `json:"name,omitzero"`
	Execution         string      `json:"execution,omitzero"`
	ApprovalRequestID string      `json:"approval_request_id,omitzero"`
}

// WSRequest is a WebSocket message to create a response.
//
// It adds the "type" field required by the WebSocket protocol.
// The Stream and Background fields are excluded as they are not used in WebSocket mode.
// Response-only fields (ID, Status, Output, etc.) are naturally omitted by
// omitzero since they are zero-valued on outbound requests.
//
// https://developers.openai.com/api/docs/guides/websocket-mode
type WSRequest struct {
	Type     WSClientEventType `json:"type"` // Always [WSClientEventResponseCreate]
	StreamID string            `json:"stream_id,omitzero"`
	Generate *bool             `json:"generate,omitzero"`
	Response                   //nolint:embeddedstructfieldcheck // Preserve serialized or displayed field order.
}

// MarshalJSON implements [json.Marshaler] to exclude Stream and Background.
func (r *WSRequest) MarshalJSON() ([]byte, error) {
	return json.Marshal(&wsRequestEncoding{
		Type:             r.Type,
		StreamID:         r.StreamID,
		Generate:         r.Generate,
		responseEncoding: responseEncoding(r.Response),
	}, internal.JSONMarshalOptions)
}

type wsRequestEncoding struct {
	Type             WSClientEventType `json:"type"`
	StreamID         string            `json:"stream_id,omitzero"`
	Generate         *bool             `json:"generate,omitzero"`
	responseEncoding                   //nolint:embeddedstructfieldcheck // Preserve serialized or displayed field order.
	Stream           bool              `json:"-"`
	Background       bool              `json:"-"`
}

// WSSteerRequest is a WebSocket client event that queues user input to steer an
// active response on the connection.
//
// Per the OpenAI Responses WebSocket protocol, this event accepts only type,
// previous_response_id, and input; do not send stream_id (the target response
// determines the WebSocket lane).
//
// Source: github.com/openai/openai-go v4.3.0 (f6b76b000a04b828595c3a694345c5604b0134b6).
type WSSteerRequest struct {
	Type               WSClientEventType `json:"type"` // Always [WSClientEventResponseSteer]
	PreviousResponseID string            `json:"previous_response_id"`
	Input              SteerInput        `json:"input,omitzero"`
}

//
// Responses auxiliary endpoint types (compact, input_tokens, input_items, delete, stream resume).
//

// ImageContextCompression controls image context optimization.
type ImageContextCompression string

// Image context compression values.
const (
	ImageContextCompressionAuto     ImageContextCompression = "auto"
	ImageContextCompressionDisabled ImageContextCompression = "disabled"
	ImageContextCompressionEnabled  ImageContextCompression = "enabled"
)

// ImageOptions configures request-level or effective response image options.
type ImageOptions struct {
	ContextCompression ImageContextCompression `json:"context_compression,omitzero"`
}

// PromptCacheRetention controls how long a prompt cache entry is retained.
type PromptCacheRetention string

// Prompt cache retention values.
const (
	PromptCacheRetention24h      PromptCacheRetention = "24h"
	PromptCacheRetentionInMemory PromptCacheRetention = "in_memory"
)

// Personality selects a model-owned style preset.
type Personality string

// Personality values.
const (
	PersonalityFriendly  Personality = "friendly"
	PersonalityPragmatic Personality = "pragmatic"
)

// TextFormat configures the output format for text responses.
type TextFormat struct {
	Type        string           `json:"type"` // "text", "json_schema", "json_object"
	Name        string           `json:"name,omitzero"`
	Description string           `json:"description,omitzero"`
	Schema      genai.JSONSchema `json:"schema,omitzero"`
	Strict      bool             `json:"strict,omitzero"`
}

// TextConfig configures text response format and verbosity.
type TextConfig struct {
	Format    TextFormat `json:"format,omitzero"`
	Verbosity Verbosity  `json:"verbosity,omitzero"`
}

// CompactRequest is the request body for POST /v1/responses/compact.
type CompactRequest struct {
	Model                string               `json:"model"`
	Image                *ImageOptions        `json:"image,omitzero"`
	Input                []Message            `json:"input,omitzero"`
	Instructions         string               `json:"instructions,omitzero"`
	PreviousResponseID   string               `json:"previous_response_id,omitzero"`
	PromptCacheKey       string               `json:"prompt_cache_key,omitzero"`
	PromptCacheOptions   *PromptCacheOptions  `json:"prompt_cache_options,omitzero"`
	PromptCacheRetention PromptCacheRetention `json:"prompt_cache_retention,omitzero"`
	SafetyIdentifier     string               `json:"safety_identifier,omitzero"`
	ServiceTier          ServiceTier          `json:"service_tier,omitzero"`
}

// CompactedResponse is the response body from POST /v1/responses/compact.
type CompactedResponse struct {
	ID               string        `json:"id,omitzero"`
	CreatedAt        base.TimeS    `json:"created_at,omitzero"`
	Object           string        `json:"object,omitzero"` // "response.compaction"
	Output           []Message     `json:"output,omitzero"`
	Usage            Usage         `json:"usage,omitzero"`
	Image            *ImageOptions `json:"image,omitzero"`
	SafetyIdentifier string        `json:"safety_identifier,omitzero"`
	ServiceTier      ServiceTier   `json:"service_tier,omitzero"`
}

// InputTokensRequest is the request body for POST /v1/responses/input_tokens.
type InputTokensRequest struct {
	AccessPrograms     *AccessPrograms  `json:"access_programs,omitzero"`
	Conversation       Conversation     `json:"conversation,omitzero"`
	Input              []Message        `json:"input,omitzero"`
	Instructions       string           `json:"instructions,omitzero"`
	Model              string           `json:"model,omitzero"`
	ParallelToolCalls  *bool            `json:"parallel_tool_calls,omitzero"`
	Personality        Personality      `json:"personality,omitzero"`
	PreviousResponseID string           `json:"previous_response_id,omitzero"`
	Reasoning          *ReasoningConfig `json:"reasoning,omitzero"`
	Text               *TextConfig      `json:"text,omitzero"`
	ToolChoice         ToolChoice       `json:"tool_choice,omitzero"`
	Tools              []Tool           `json:"tools,omitzero"`
	Truncation         Truncation       `json:"truncation,omitzero"`
}

// InputTokensResponse is the response body from POST /v1/responses/input_tokens.
type InputTokensResponse struct {
	InputTokens int64  `json:"input_tokens"`
	Object      string `json:"object,omitzero"` // "response.input_tokens"
}

// InputItemsListOptions configures GET /v1/responses/{id}/input_items.
type InputItemsListOptions struct {
	After   string
	Include []string
	Limit   int64
	Order   ListOrder
}

// Validate checks for invalid query parameters.
func (o *InputItemsListOptions) Validate() error {
	if o.Limit < 0 {
		return fmt.Errorf("limit must be nonnegative, got %d", o.Limit)
	}
	switch o.Order {
	case "", ListOrderAsc, ListOrderDesc:
	default:
		return fmt.Errorf("invalid order %q", o.Order)
	}
	return nil
}

func (o *InputItemsListOptions) query() string {
	q := url.Values{}
	if o.After != "" {
		q.Set("after", o.After)
	}
	for _, inc := range o.Include {
		q.Add("include[]", inc)
	}
	if o.Limit > 0 {
		q.Set("limit", strconv.FormatInt(o.Limit, 10))
	}
	if o.Order != "" {
		q.Set("order", string(o.Order))
	}
	return q.Encode()
}

// InputItemsListResponse is the response body from GET /v1/responses/{id}/input_items.
type InputItemsListResponse struct {
	Data    []Message `json:"data,omitzero"`
	FirstID string    `json:"first_id,omitzero"`
	HasMore bool      `json:"has_more,omitzero"`
	LastID  string    `json:"last_id,omitzero"`
	Object  string    `json:"object,omitzero"` // "list"
}

// ResponseDeleteResponse is the response body from DELETE /v1/responses/{id}.
type ResponseDeleteResponse struct {
	ID      string `json:"id,omitzero"`
	Object  string `json:"object,omitzero"` // "response"
	Deleted bool   `json:"deleted,omitzero"`
}

// PokeStreamOptions configures streaming retrieval via GET /v1/responses/{id}?stream=true.
type PokeStreamOptions struct {
	Include            []string
	IncludeObfuscation *bool
	StartingAfter      *int64
}

func (o *PokeStreamOptions) apply(q url.Values) {
	for _, inc := range o.Include {
		q.Add("include[]", inc)
	}
	if o.IncludeObfuscation != nil {
		q.Set("include_obfuscation", strconv.FormatBool(*o.IncludeObfuscation))
	}
	if o.StartingAfter != nil {
		q.Set("starting_after", strconv.FormatInt(*o.StartingAfter, 10))
	}
}

//
// Conversations API types (POST/GET/DELETE /v1/conversations and /items).
//

// ConversationResource represents a stored conversation returned by /v1/conversations.
type ConversationResource struct {
	ID        string            `json:"id"`
	CreatedAt base.TimeS        `json:"created_at"`
	Metadata  map[string]string `json:"metadata,omitzero"`
	Object    string            `json:"object"` // "conversation"
}

// ConversationCreateRequest is the request body for POST /v1/conversations.
type ConversationCreateRequest struct {
	Items            []Message         `json:"items,omitzero"`
	Metadata         map[string]string `json:"metadata,omitzero"`
	SafetyIdentifier string            `json:"safety_identifier,omitzero"`
}

// ConversationUpdateRequest is the request body for POST /v1/conversations/{id}.
type ConversationUpdateRequest struct {
	Metadata map[string]string `json:"metadata"`
}

// ConversationDeleteResponse is the response body from DELETE /v1/conversations/{id}.
type ConversationDeleteResponse struct {
	ID      string `json:"id"`
	Deleted bool   `json:"deleted"`
	Object  string `json:"object"` // "conversation.deleted"
}

// ConversationItemsCreateRequest is the request body and query options for POST /v1/conversations/{id}/items.
type ConversationItemsCreateRequest struct {
	Items   []Message `json:"items"`
	Include []string  `json:"-"`
}

// Validate checks for invalid fields.
func (r *ConversationItemsCreateRequest) Validate() error {
	if len(r.Items) == 0 {
		return errors.New("items is required")
	}
	return nil
}

// ConversationItemsListOptions configures GET /v1/conversations/{id}/items.
type ConversationItemsListOptions struct {
	After   string
	Include []string
	Limit   int64
	Order   ListOrder
}

// Validate checks for invalid query parameters.
func (o *ConversationItemsListOptions) Validate() error {
	if o.Limit < 0 || o.Limit > 100 {
		return fmt.Errorf("limit must be between 0 and 100, got %d", o.Limit)
	}
	switch o.Order {
	case "", ListOrderAsc, ListOrderDesc:
	default:
		return fmt.Errorf("invalid order %q", o.Order)
	}
	return nil
}

func (o *ConversationItemsListOptions) query() string {
	q := url.Values{}
	if o.After != "" {
		q.Set("after", o.After)
	}
	for _, inc := range o.Include {
		q.Add("include[]", inc)
	}
	if o.Limit > 0 {
		q.Set("limit", strconv.FormatInt(o.Limit, 10))
	}
	if o.Order != "" {
		q.Set("order", string(o.Order))
	}
	return q.Encode()
}

// ConversationItemsListResponse is the response body from GET /v1/conversations/{id}/items
// and POST /v1/conversations/{id}/items.
type ConversationItemsListResponse struct {
	Data    []Message `json:"data,omitzero"`
	FirstID string    `json:"first_id,omitzero"`
	HasMore bool      `json:"has_more,omitzero"`
	LastID  string    `json:"last_id,omitzero"`
	Object  string    `json:"object,omitzero"` // "list"
}

//
// Batch API types (API-specific; use Response as body).
//

// BatchRequestInput is documented at https://platform.openai.com/docs/api-reference/batch/request-input
type BatchRequestInput struct {
	CustomID string   `json:"custom_id"`
	Method   string   `json:"method"` // "POST"
	URL      string   `json:"url"`    // "/v1/chat/completions", "/v1/embeddings", "/v1/completions", "/v1/responses"
	Body     Response `json:"body"`
}

// BatchRequestOutput is documented at https://platform.openai.com/docs/api-reference/batch/request-output
type BatchRequestOutput struct {
	CustomID string   `json:"custom_id"`
	ID       string   `json:"id"`
	Error    APIError `json:"error"`
	Response struct {
		StatusCode int      `json:"status_code"`
		RequestID  string   `json:"request_id"` // To use when contacting support
		Body       Response `json:"body"`
	} `json:"response"`
}

func reasoningOpaque(id, encrypted string) map[string]any {
	if encrypted == "" {
		return nil
	}
	m := map[string]any{opaqueEncryptedContent: encrypted}
	if id != "" {
		m[opaqueReasoningID] = id
	}
	return m
}

func extractReasoningOpaque(opaque map[string]any) (id, enc string, err error) {
	for k, v := range opaque {
		switch k {
		case opaqueEncryptedContent:
			s, ok := v.(string)
			if !ok || s == "" {
				return "", "", &internal.BadError{Err: errors.New("field Reply.Opaque not supported")}
			}
			enc = s
		case opaqueReasoningID:
			s, ok := v.(string)
			if !ok {
				return "", "", &internal.BadError{Err: errors.New("field Reply.Opaque not supported")}
			}
			id = s
		default:
			return "", "", &internal.BadError{Err: errors.New("field Reply.Opaque not supported")}
		}
	}
	if enc == "" {
		return "", "", &internal.BadError{Err: errors.New("field Reply.Opaque not supported")}
	}
	return id, enc, nil
}

func extractPhase(opaque map[string]any) (string, error) {
	if len(opaque) == 0 {
		return "", nil
	}
	if len(opaque) != 1 {
		return "", &internal.BadError{Err: errors.New("field Reply.Opaque not supported")}
	}
	phase, ok := opaque[opaquePhase].(string)
	if !ok || phase == "" {
		return "", &internal.BadError{Err: errors.New("field Reply.Opaque not supported")}
	}
	return phase, nil
}

func isReasoningReply(r *genai.Reply) bool {
	return r.Reasoning != "" || (r.Text == "" && r.Doc.IsZero() && r.Citation.IsZero() && r.ToolCall.IsZero() && len(r.Opaque) != 0)
}

func isGroupableContentReply(r *genai.Reply) bool {
	return r.ToolCall.IsZero() && !isReasoningReply(r)
}
