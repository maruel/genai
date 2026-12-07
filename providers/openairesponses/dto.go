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
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"mime"
	"slices"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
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

type (
	// PromptCacheBreakpoint is an alias to the shared OpenAI prompt cache breakpoint type.
	PromptCacheBreakpoint = openaibase.PromptCacheBreakpoint
	// ImageRequest is an alias to the shared OpenAI image request type.
	ImageRequest = openaibase.ImageRequest
	// ImageResponse is an alias to the shared OpenAI image response type.
	ImageResponse = openaibase.ImageResponse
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

// FileSearchRankingOptions configures ranking for file_search tools.
type FileSearchRankingOptions struct {
	HybridSearch *struct {
		EmbeddingWeight float64 `json:"embedding_weight,omitzero"`
		TextWeight      float64 `json:"text_weight,omitzero"`
	} `json:"hybrid_search,omitzero"`
	Ranker         FileSearchRanker `json:"ranker,omitzero"`
	ScoreThreshold float64          `json:"score_threshold,omitzero"`
}

// Response represents a request to the OpenAI Responses API.
//
// https://platform.openai.com/docs/api-reference/responses/object
//
// TODO: Plan union-typed fields on Response and Message (openai-go v4.3.0 responses/response.go):
//   - ToolChoice: 9-variant union (mode string, allowed_tools, hosted tool, named function/mcp/
//     custom/shell/apply_patch/programmatic_tool_calling); currently string.
//   - Instructions: string on request, string or []ResponseInputItemUnion on response.
//   - Conversation: string or {"id": "..."} on request, {"id": "..."} on response.
//   - Moderation: typed request ({model, policy}) vs response ({input, output}) union structs;
//     currently any.
//   - Message.Output on function_call_output: string or []ResponseFunctionCallOutputItemUnion
//     (text/image/file tool outputs).
type Response struct {
	codex bool

	Model                string              `json:"model"`
	Background           bool                `json:"background,omitzero"`
	BackgroundOptions    *BackgroundOptions  `json:"background_options,omitzero"`
	ContextManagement    []ContextManagement `json:"context_management,omitzero"`
	Instructions         string              `json:"instructions,omitzero"`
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
	TopLogprobs int64     `json:"top_logprobs,omitzero"` // [0, 20]
	TopP        float64   `json:"top_p,omitzero"`
	ToolChoice  string    `json:"tool_choice,omitzero"` // "none", "auto", "required"
	ToolUsage   ToolUsage `json:"tool_usage,omitzero"`
	Truncation  string    `json:"truncation,omitzero"` // "disabled", "auto"
	Tools       []Tool    `json:"tools,omitzero"`
	User        string    `json:"user,omitzero"`    // Deprecated, use SafetyIdentifier and PromptCacheKey
	Include     []string  `json:"include,omitzero"` // e.g. [IncludeWebSearchCallActionSources]

	// Request only
	Input         []Message      `json:"input,omitzero"`
	Stream        bool           `json:"stream,omitzero"`
	StreamOptions *StreamOptions `json:"stream_options,omitzero"`

	// Response only
	ID                     string            `json:"id,omitzero"`
	Object                 string            `json:"object,omitzero"` // "response"
	CreatedAt              base.TimeS        `json:"created_at,omitzero"`
	CompletedAt            base.TimeS        `json:"completed_at,omitzero"`
	Status                 string            `json:"status,omitzero"` // "completed", "failed", "in_progress", "cancelled", "queued", "incomplete"
	IncompleteDetails      IncompleteDetails `json:"incomplete_details,omitzero"`
	Error                  APIError          `json:"error,omitzero"`
	Output                 []Message         `json:"output,omitzero"`
	Usage                  Usage             `json:"usage,omitzero"`
	Billing                map[string]string `json:"billing,omitzero"` // e.g. {"payer": "openai"}
	Moderation             any               `json:"moderation,omitzero"`
	AccessPrograms         *AccessPrograms   `json:"access_programs,omitzero"`
	InputTransformations   []any             `json:"input_transformations,omitzero"`
	PromptCacheDiagnostics any               `json:"prompt_cache_diagnostics,omitzero"`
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
					Type: "web_search",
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
			// Split tool calls into input items without moving them ahead of intervening content.
			for j := 0; j < len(m.Replies); {
				end := j + 1
				if m.Replies[j].ToolCall.IsZero() {
					for end < len(m.Replies) && m.Replies[end].ToolCall.IsZero() {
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
	return json.Marshal(codexRequestEncoding{(*responseEncoding)(r), r.Instructions}, internal.JSONMarshalOptions)
}

type responseEncoding Response
type codexRequestEncoding struct {
	*responseEncoding

	Instructions string `json:"instructions"`
}

func (r *Response) initOptionsText(v *genai.GenOptionText) ([]string, []error) {
	var unsupported []string
	var errs []error
	r.MaxOutputTokens = v.MaxTokens
	r.Temperature = v.Temperature
	r.TopP = v.TopP
	if v.SystemPrompt != "" {
		r.Instructions = v.SystemPrompt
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
			r.ToolChoice = "auto"
		case genai.ToolCallRequired:
			r.ToolChoice = "required"
		case genai.ToolCallNone:
			r.ToolChoice = "none"
		}
		r.Tools = make([]Tool, len(v.Tools))
		for i, t := range v.Tools {
			if t.Name == "" {
				errs = append(errs, errors.New("tool name is required"))
			}
			r.Tools[i].Type = "function"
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

// Tool represents a tool that can be called by the model.
//
// TODO: Plan full modeling and [Message.To]/[ProcessStream] handling for additional Responses tool types
// (openai-go v4.3.0 responses/response.go): shell, apply_patch, custom (text/grammar), computer and
// computer_use_preview, mcp, code_interpreter, image_generation, local_shell, namespace/tool_search,
// programmatic_tool_calling, web_search_preview, plus compaction/compaction_trigger/configuration_update
// items. Note: file_search filters collides with web_search filters on this flat struct, and several
// output item variants share field names (output, arguments, action, error, tools, caller) with
// incompatible types, so full support needs custom unmarshaling or typed union fields.
type Tool struct {
	// "function", "file_search", "computer_use_preview", "mcp", "code_interpreter", "image_generation",
	// "local_shell", "web_search", "web_search_2025_08_26", "shell", "apply_patch", "custom", "computer",
	// "namespace", "tool_search", "programmatic_tool_calling"
	Type string `json:"type,omitzero"`

	// Type == "function"
	Name              string           `json:"name,omitzero"`
	Description       string           `json:"description,omitzero"`
	OutputSchema      genai.JSONSchema `json:"output_schema,omitzero"`
	Parameters        genai.JSONSchema `json:"parameters,omitzero"`
	Strict            bool             `json:"strict,omitzero"`
	ReturnTokenBudget string           `json:"return_token_budget,omitzero"` // "default"
	Async             bool             `json:"async,omitzero"`
	DeferLoading      bool             `json:"defer_loading,omitzero"`
	AllowedCallers    []string         `json:"allowed_callers,omitzero"` // "direct", "programmatic"

	// Type == "file_search"
	FileSearchVectorStoreIDs []string                  `json:"vector_store_ids,omitzero"`
	MaxNumResults            int64                     `json:"max_num_results,omitzero"`
	RankingOptions           *FileSearchRankingOptions `json:"ranking_options,omitzero"`

	// Type == "web_search"
	ExternalWebAccess *bool `json:"external_web_access,omitzero"`
	Filters           struct {
		AllowedDomains []string `json:"allowed_domains,omitzero"`
	} `json:"filters,omitzero"`
	SearchContentTypes []string `json:"search_content_types,omitzero"`
	SearchContextSize  string   `json:"search_context_size,omitzero"` // "low", "medium", "high"
	UserLocation       struct {
		Type     string `json:"type,omitzero"`    // "approximate"
		Country  string `json:"country,omitzero"` // "GB"
		City     string `json:"city,omitzero"`    // "London"
		Region   string `json:"region,omitzero"`  // "London"
		Timezone string `json:"timezone,omitzero"`
	} `json:"user_location,omitzero"`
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
	// MessageComputerCallOutput represents inputs.
	MessageComputerCallOutput   MessageType = "computer_call_output"
	MessageFunctionCallOutput   MessageType = "function_call_output"
	MessageLocalShellCallOutput MessageType = "local_shell_call_output"
	MessageMcpApprovalResponse  MessageType = "mcp_approval_response"
	MessageItemReference        MessageType = "item_reference"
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

// WebSearchAction describes the action performed by a web search tool call.
type WebSearchAction struct {
	Type WebSearchActionType `json:"type,omitzero"`

	// Search only. Query is deprecated by OpenAI in favor of Queries.
	Queries []string          `json:"queries,omitzero"`
	Query   string            `json:"query,omitzero"`
	Sources []WebSearchSource `json:"sources,omitzero"`

	// OpenPage and FindInPage only.
	URL string `json:"url,omitzero"`
	// FindInPage only.
	Pattern string `json:"pattern,omitzero"`
}

func (a *WebSearchAction) toCitation() (genai.Citation, bool, error) {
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

// Message represents a message input or output to the model.
//
// In OpenAI Responses API, Message is a mix of Message and Content because the tool call type is in the
// Message.Type.
type Message struct {
	Type MessageType `json:"type,omitzero"`

	// Type == [MessageMessage].
	Role    string    `json:"role,omitzero"` // "user", "assistant", "system", "developer"
	Content []Content `json:"content,omitzero"`

	// Type == [MessageMessage], [MessageFileSearchCall], [MessageFunctionCall], [MessageReasoning].
	Status string `json:"status,omitzero"` // "in_progress", "completed", "incomplete", "searching", "failed"

	// Type == [MessageMessage].
	Phase string `json:"phase,omitzero"` // "commentary", "final_answer"

	// Type == [MessageMessage] (with Role == "assistant"), [MessageFileSearchCall], [MessageItemReference],
	// [MessageFunctionCall], [MessageFunctionCallOutput], [MessageReasoning].
	ID string `json:"id,omitzero"` // [MessageItemReference]: an internal identifier for an item to reference; Others: tool call ID

	// Type == [MessageFileSearchCall].
	Queries []string `json:"queries,omitzero"`
	Results []struct {
		Attributes map[string]string `json:"attributes,omitzero"`
		FileID     string            `json:"file_id,omitzero"`
		Filename   string            `json:"filename,omitzero"`
		Score      float64           `json:"score,omitzero"` // [0, 1]
		Text       string            `json:"text,omitzero"`
	} `json:"results,omitzero"`

	// Type == [MessageFunctionCall].
	Arguments string `json:"arguments,omitzero"` // JSON
	Async     bool   `json:"async,omitzero"`
	Name      string `json:"name,omitzero"`

	// Type == [MessageFunctionCall], [MessageFunctionCallOutput].
	CallID    string `json:"call_id,omitzero"`
	Namespace string `json:"namespace,omitzero"`
	Caller    any    `json:"caller,omitzero"`

	// Type == [MessageFunctionCallOutput].
	Output string `json:"output,omitzero"` // JSON

	// Type == [MessageReasoning].
	EncryptedContent string             `json:"encrypted_content,omitzero"`
	Summary          []ReasoningSummary `json:"summary,omitzero"`

	// Type == [MessageWebSearchCall].
	Action WebSearchAction `json:"action,omitzero"`
}

// From must be called with at most one ToolCallResults.
//
// TODO: Implement stateless multi-turn reasoning replay (sending encrypted_content reasoning items)
// and preserve Message.Phase ("commentary" vs "final_answer") across turns (openai-go v4.3.0).
func (m *Message) From(in *genai.Message) (bool, error) {
	if len(in.ToolCallResults) > 1 {
		return false, &internal.BadError{Err: errors.New("internal error")}
	}
	if len(in.ToolCallResults) != 0 {
		// Handle multiple tool call results by creating multiple messages
		// The caller (Init method) should handle this by creating separate messages
		m.Type = MessageFunctionCallOutput
		m.CallID = in.ToolCallResults[0].ID
		m.Output = in.ToolCallResults[0].Result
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
		// Handle multiple tool calls by creating multiple messages
		// The caller (Init method) should handle this by creating separate messages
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
			m.Arguments = in.Replies[0].ToolCall.Arguments
			return false, nil
		}
		m.Type = MessageMessage
		m.Role = "assistant"
		for j := range in.Replies {
			// Responses reasoning summaries are output-only; native reasoning-item replay is not implemented.
			// Reject replay-required metadata rather than silently discarding it with the summary.
			if in.Replies[j].Reasoning != "" {
				if len(in.Replies[j].Opaque) != 0 {
					return false, &internal.BadError{Err: errors.New("field Reply.Opaque not supported")}
				}
				continue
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
			out.Replies = append(out.Replies, replies...)
		}
	case MessageReasoning:
		for i := range m.Summary {
			if m.Summary[i].Type != "summary_text" {
				return &internal.BadError{Err: fmt.Errorf("implement summary type %q", m.Summary[i].Type)}
			}
			out.Replies = append(out.Replies, genai.Reply{Reasoning: m.Summary[i].Text})
		}
	case MessageFunctionCall:
		// The model sends an empty string when it sends no arguments.
		args := m.Arguments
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
		for _, q := range m.Queries {
			out.Replies = append(out.Replies, genai.Reply{Citation: genai.Citation{
				Sources: []genai.CitationSource{{Type: genai.CitationWebQuery, Snippet: q}},
			}})
		}
		for _, r := range m.Results {
			out.Replies = append(out.Replies, genai.Reply{Citation: genai.Citation{
				CitedText: r.Text,
				Sources: []genai.CitationSource{{
					Type:  genai.CitationDocument,
					ID:    r.FileID,
					Title: r.Filename,
				}},
			}})
		}
	case MessageComputerCall, MessageImageGenerationCall, MessageCodeInterpreterCall, MessageLocalShellCall, MessageMcpListTools, MessageMcpApprovalRequest, MessageMcpCall, MessageComputerCallOutput, MessageFunctionCallOutput, MessageLocalShellCallOutput, MessageMcpApprovalResponse, MessageItemReference:
		return &internal.BadError{Err: fmt.Errorf("unsupported output type %q", m.Type)}
	default:
		return &internal.BadError{Err: fmt.Errorf("unsupported output type %q", m.Type)}
	}
	return nil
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
	if len(in.Opaque) != 0 {
		return &internal.BadError{Err: errors.New("field Reply.Opaque not supported")}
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

// WSRequest is a WebSocket message to create a response.
//
// It adds the "type" field required by the WebSocket protocol.
// The Stream and Background fields are excluded as they are not used in WebSocket mode.
// Response-only fields (ID, Status, Output, etc.) are naturally omitted by
// omitzero since they are zero-valued on outbound requests.
//
// https://developers.openai.com/api/docs/guides/websocket-mode
type WSRequest struct {
	Type     string `json:"type"` // Always "response.create"
	StreamID string `json:"stream_id,omitzero"`
	Generate *bool  `json:"generate,omitzero"`
	Response        //nolint:embeddedstructfieldcheck // Preserve serialized or displayed field order.
}

// MarshalJSON implements [json.Marshaler] to exclude Stream and Background.
func (r *WSRequest) MarshalJSON() ([]byte, error) {
	// Use an alias to avoid infinite recursion.
	type alias Response
	return json.Marshal(struct {
		Type       string `json:"type"`
		StreamID   string `json:"stream_id,omitzero"`
		Generate   *bool  `json:"generate,omitzero"`
		alias             //nolint:embeddedstructfieldcheck // Preserve serialized or displayed field order.
		Stream     bool   `json:"-"`
		Background bool   `json:"-"`
	}{
		Type:     r.Type,
		StreamID: r.StreamID,
		Generate: r.Generate,
		alias:    alias(r.Response),
	}, internal.JSONMarshalOptions)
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
