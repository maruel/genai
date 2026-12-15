// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the OpenAI Chat Completion and related APIs.
//
// These structs map directly to the JSON objects exchanged with the OpenAI
// platform API. Documentation links are inline.
//
// Source: https://platform.openai.com/docs/api-reference/
// DTOs sourced from github.com/openai/openai-go v4.3.0 (f6b76b000a04b828595c3a694345c5604b0134b6).

package openaichat

import (
	"bytes"
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"mime"
	"net/url"
	"strconv"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/bb"
	"github.com/maruel/genai/providers/openaibase"
)

// ============================================================
// Shared types: aliases to openaibase.
// ============================================================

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

// ============================================================
// Chat completion request types.
// ============================================================

// PromptCacheOptions configures prompt caching behavior.
type PromptCacheOptions struct {
	Mode PromptCacheMode `json:"mode,omitzero"`
	TTL  PromptCacheTTL  `json:"ttl,omitzero"`
}

// ListOrder selects the sort order for paginated list endpoints.
type ListOrder = openaibase.ListOrder

const (
	// ListOrderAsc sorts results in ascending order.
	ListOrderAsc = openaibase.ListOrderAsc
	// ListOrderDesc sorts results in descending order.
	ListOrderDesc = openaibase.ListOrderDesc
)

// ModerationPolicyMode selects the moderation action for request input or generated output.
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

// ChatModerationRequest configures moderation on the request input and generated output.
type ChatModerationRequest struct {
	Model  string            `json:"model"`
	Policy *ModerationPolicy `json:"policy,omitzero"`
}

// ModerationResultType identifies the variant of a [ModerationOutcome] or [ModerationResult].
type ModerationResultType string

// Moderation result variant types.
const (
	ModerationResultTypeError             ModerationResultType = "error"
	ModerationResultTypeModerationResult  ModerationResultType = "moderation_result"
	ModerationResultTypeModerationResults ModerationResultType = "moderation_results"
)

// ModerationResult is a single moderation result item for request input or generated output.
type ModerationResult struct {
	Type                      ModerationResultType `json:"type"`
	Model                     string               `json:"model,omitzero"`
	Flagged                   bool                 `json:"flagged"`
	Categories                map[string]bool      `json:"categories,omitzero"`
	CategoryScores            map[string]float64   `json:"category_scores,omitzero"`
	CategoryAppliedInputTypes map[string][]string  `json:"category_applied_input_types,omitzero"`
}

// ModerationOutcome holds either moderation results or a moderation error for
// request input or generated output.
type ModerationOutcome struct {
	Type ModerationResultType

	// Fields when Type is [ModerationResultTypeModerationResults].
	Model   string
	Results []ModerationResult

	// Fields when Type is [ModerationResultTypeError].
	Code    string
	Message string
}

// MarshalJSON emits the moderation results or error variant selected by Type.
func (m *ModerationOutcome) MarshalJSON() ([]byte, error) {
	switch m.Type {
	case ModerationResultTypeModerationResults:
		return json.Marshal(moderationOutcomeResults{
			Type:    m.Type,
			Model:   m.Model,
			Results: m.Results,
		}, internal.JSONMarshalOptions)
	case ModerationResultTypeError:
		return json.Marshal(moderationOutcomeError{
			Type:    m.Type,
			Code:    m.Code,
			Message: m.Message,
		}, internal.JSONMarshalOptions)
	default:
		return nil, fmt.Errorf("unsupported moderation outcome type %q", m.Type)
	}
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (m *ModerationOutcome) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*m = ModerationOutcome{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	if b[0] != '{' {
		return fmt.Errorf("moderation outcome must be an object, got %s", b)
	}
	var disc moderationOutcomeDisc
	if err := json.Unmarshal(b, &disc); err != nil {
		return err
	}
	switch disc.Type {
	case ModerationResultTypeModerationResults:
		var v moderationOutcomeResults
		if err := internal.DecodeJSON(b, &v, opts); err != nil {
			return err
		}
		m.Type = v.Type
		m.Model = v.Model
		m.Results = v.Results
		return nil
	case ModerationResultTypeError:
		var v moderationOutcomeError
		if err := internal.DecodeJSON(b, &v, opts); err != nil {
			return err
		}
		m.Type = v.Type
		m.Code = v.Code
		m.Message = v.Message
		return nil
	default:
		return fmt.Errorf("unsupported moderation outcome type %q", disc.Type)
	}
}

type moderationOutcomeDisc struct {
	Type ModerationResultType `json:"type"`
}

type moderationOutcomeResults struct {
	Type    ModerationResultType `json:"type"`
	Model   string               `json:"model,omitzero"`
	Results []ModerationResult   `json:"results,omitzero"`
}

type moderationOutcomeError struct {
	Type    ModerationResultType `json:"type"`
	Code    string               `json:"code,omitzero"`
	Message string               `json:"message,omitzero"`
}

// ChatModerationResponse carries moderation results for request input and generated output.
type ChatModerationResponse struct {
	Input  *ModerationOutcome `json:"input,omitzero"`
	Output *ModerationOutcome `json:"output,omitzero"`
}

// AudioVoice selects the voice for audio output: either a built-in voice name string
// (e.g. "alloy") or a custom voice object ({"id": "voice_..."}).
type AudioVoice struct {
	Name string
	ID   string
}

// IsZero reports whether the audio voice is unset.
func (v *AudioVoice) IsZero() bool {
	return v.Name == "" && v.ID == ""
}

// MarshalJSON emits a built-in voice name string or a custom voice object {"id": "..."}.
func (v *AudioVoice) MarshalJSON() ([]byte, error) {
	if v.Name != "" && v.ID != "" {
		return nil, errors.New("audio voice cannot set both Name and ID")
	}
	if v.ID != "" {
		return json.Marshal(audioVoiceID{ID: v.ID}, internal.JSONMarshalOptions)
	}
	return json.Marshal(v.Name, internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (v *AudioVoice) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	opts := internal.JSONDecoderOptions(dec)
	*v = AudioVoice{}
	if bytes.Equal(b, []byte("null")) {
		return nil
	}
	switch b[0] {
	case '"':
		return json.Unmarshal(b, &v.Name)
	case '{':
		var o audioVoiceID
		if err := internal.DecodeJSON(b, &o, opts); err != nil {
			return err
		}
		v.ID = o.ID
		return nil
	default:
		return fmt.Errorf("audio voice must be a string or object, got %s", b)
	}
}

type audioVoiceID struct {
	ID string `json:"id"`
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
	ToolChoiceTypeAllowedTools ToolChoiceType = "allowed_tools"
	ToolChoiceTypeCustom       ToolChoiceType = "custom"
	ToolChoiceTypeFunction     ToolChoiceType = "function"
)

// ToolChoiceNamed identifies a specific function or custom tool by name.
type ToolChoiceNamed struct {
	Name string `json:"name"`
}

// AllowedTools constrains tool selection to a subset of declared tools.
type AllowedTools struct {
	Mode ToolChoiceMode `json:"mode"`
	// Tools lists allowed tool descriptors (e.g. {"type":"function","function":{"name":"..."}}).
	Tools []map[string]any `json:"tools"`
}

// ToolChoice selects how the model chooses tools: a mode string ("none", "auto", "required"),
// a named function or custom tool object, or an allowed_tools constraint.
type ToolChoice struct {
	Mode         ToolChoiceMode
	Type         ToolChoiceType
	Function     *ToolChoiceNamed
	Custom       *ToolChoiceNamed
	AllowedTools *AllowedTools
}

// IsZero reports whether the tool choice is unset.
func (t *ToolChoice) IsZero() bool {
	return t.Mode == "" && t.Type == "" && t.Function == nil && t.Custom == nil && t.AllowedTools == nil
}

// MarshalJSON emits a mode string or a tool_choice object.
func (t *ToolChoice) MarshalJSON() ([]byte, error) {
	hasObj := t.Type != "" || t.Function != nil || t.Custom != nil || t.AllowedTools != nil
	if t.Mode != "" && hasObj {
		return nil, errors.New("tool_choice cannot set both Mode and object fields")
	}
	if !hasObj {
		return json.Marshal(t.Mode, internal.JSONMarshalOptions)
	}
	return json.Marshal(toolChoiceObject{
		Type:         t.Type,
		Function:     t.Function,
		Custom:       t.Custom,
		AllowedTools: t.AllowedTools,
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
		t.Function = o.Function
		t.Custom = o.Custom
		t.AllowedTools = o.AllowedTools
		return nil
	default:
		return fmt.Errorf("tool_choice must be a string or object, got %s", b)
	}
}

type toolChoiceObject struct {
	Type         ToolChoiceType   `json:"type"`
	Function     *ToolChoiceNamed `json:"function,omitzero"`
	Custom       *ToolChoiceNamed `json:"custom,omitzero"`
	AllowedTools *AllowedTools    `json:"allowed_tools,omitzero"`
}

// ChatRequest is documented at https://platform.openai.com/docs/api-reference/chat/create
type ChatRequest struct {
	Model            string                 `json:"model"`
	MaxTokens        int64                  `json:"max_tokens,omitzero"` // Deprecated
	MaxChatTokens    int64                  `json:"max_completion_tokens,omitzero"`
	Stream           bool                   `json:"stream"`
	Messages         []Message              `json:"messages"`
	Seed             int64                  `json:"seed,omitzero"`
	Temperature      float64                `json:"temperature,omitzero"` // [0, 2]
	Store            bool                   `json:"store"`
	ReasoningEffort  ReasoningEffort        `json:"reasoning_effort,omitzero"`
	Metadata         map[string]string      `json:"metadata,omitzero"`
	Moderation       *ChatModerationRequest `json:"moderation,omitzero"`
	FrequencyPenalty float64                `json:"frequency_penalty,omitzero"` // [-2.0, 2.0]
	LogitBias        map[string]float64     `json:"logit_bias,omitzero"`
	// See https://cookbook.openai.com/examples/using_logprobs
	Logprobs    bool     `json:"logprobs,omitzero"`
	TopLogprobs int64    `json:"top_logprobs,omitzero"` // [0, 20]
	N           int64    `json:"n,omitzero"`            // Number of choices
	Modalities  []string `json:"modalities,omitzero"`   // text, audio
	Prediction  struct {
		Type    string `json:"type,omitzero"` // "content"
		Content []struct {
			Type string `json:"type,omitzero"` // "text"
			Text string `json:"text,omitzero"`
		} `json:"content,omitzero"`
	} `json:"prediction,omitzero"`
	Audio struct {
		// https://platform.openai.com/docs/guides/text-to-speech#voice-options
		Voice AudioVoice `json:"voice,omitzero"`
		// https://platform.openai.com/docs/guides/text-to-speech#supported-output-formats
		Format string `json:"format,omitzero"` // "mp3", "wav", "flac", "opus", "pcm16", "aac"
	} `json:"audio,omitzero"`
	PresencePenalty      float64             `json:"presence_penalty,omitzero"` // [-2.0, 2.0]
	PromptCacheKey       string              `json:"prompt_cache_key,omitzero"`
	PromptCacheRetention string              `json:"prompt_cache_retention,omitzero"` // "in_memory", "24h" (deprecated: use [PromptCacheOptions.TTL])
	PromptCacheOptions   *PromptCacheOptions `json:"prompt_cache_options,omitzero"`
	ResponseFormat       struct {
		Type       string `json:"type,omitzero"` // "text", "json_object", "json_schema"
		JSONSchema struct {
			Description string           `json:"description,omitzero"`
			Name        string           `json:"name,omitzero"`
			Schema      genai.JSONSchema `json:"schema,omitzero"`
			Strict      bool             `json:"strict,omitzero"`
		} `json:"json_schema,omitzero"`
	} `json:"response_format,omitzero"`
	SafetyIdentifier string      `json:"safety_identifier,omitzero"`
	ServiceTier      ServiceTier `json:"service_tier,omitzero"`
	Stop             []string    `json:"stop,omitzero"` // keywords to stop completion
	StreamOptions    struct {
		IncludeObfuscation *bool `json:"include_obfuscation,omitzero"`
		IncludeUsage       bool  `json:"include_usage,omitzero"`
	} `json:"stream_options,omitzero"`
	TopP              float64           `json:"top_p,omitzero"` // [0, 1]
	Tools             []Tool            `json:"tools,omitzero"`
	ToolChoice        ToolChoice        `json:"tool_choice,omitzero"`
	ParallelToolCalls bool              `json:"parallel_tool_calls,omitzero"`
	User              string            `json:"user,omitzero"`
	Verbosity         Verbosity         `json:"verbosity,omitzero"`
	WebSearchOptions  *WebSearchOptions `json:"web_search_options,omitzero"`
}

// Init initializes the provider specific completion request with the generic completion request.
func (c *ChatRequest) Init(msgs genai.Messages, model string, opts ...genai.GenOption) error {
	c.Model = model
	c.Store = true
	var errs []error
	var unsupported []string
	if err := msgs.Validate(); err != nil {
		return err
	}
	sp := ""
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return err
		}
		switch v := opt.(type) {
		case *GenOptionText:
			c.ServiceTier = v.ServiceTier
			c.PromptCacheKey = v.PromptCacheKey
			c.PromptCacheRetention = v.PromptCacheRetention
			c.SafetyIdentifier = v.SafetyIdentifier
			c.Verbosity = v.Verbosity
			if v.Store != nil {
				c.Store = *v.Store
			}
		case genai.EffortLevel:
			e, err := openaibase.ThinkingEffort(v, model)
			if err != nil {
				return err
			}
			c.ReasoningEffort = e
		case genai.ReasoningOutput:
			// Chat Completions returns no reasoning, and IncludeReasoning only
			// requests reasoning where available.
		case *genai.GenOptionText:
			u, err := c.initOptionsText(v, model)
			unsupported = append(unsupported, u...)
			if err != nil {
				errs = append(errs, err)
			}
			sp = v.SystemPrompt
		case *genai.GenOptionTools:
			if err := c.initOptionsTools(v, model); err != nil {
				errs = append(errs, err)
			}
		case *genai.GenOptionWeb:
			if v.Search {
				if strings.HasPrefix(model, "gpt-4o-") && strings.Contains(model, "-search") {
					c.WebSearchOptions = &WebSearchOptions{SearchContextSize: "high"}
				} else {
					unsupported = append(unsupported, "GenOptionWeb.Search")
				}
			}
			if v.Fetch {
				errs = append(errs, errors.New("unsupported GenOptionWeb.Fetch"))
			}
		case *GenOptionAudio:
			c.Modalities = []string{"text", "audio"}
			switch {
			case v.VoiceID != "":
				c.Audio.Voice = AudioVoice{ID: v.VoiceID}
			case v.Voice != "":
				c.Audio.Voice = AudioVoice{Name: v.Voice}
			default:
				c.Audio.Voice = AudioVoice{Name: "alloy"}
			}
			c.Audio.Format = v.Format
			if c.Audio.Format == "" {
				c.Audio.Format = "mp3"
			}
		case *genai.GenOptionAudio:
			c.Modalities = []string{"text", "audio"}
			c.Audio.Voice = AudioVoice{Name: "alloy"}
			c.Audio.Format = "mp3"
		case genai.GenOptionSeed:
			if strings.HasPrefix(model, "gpt-4o-") && strings.Contains(model, "-search") {
				unsupported = append(unsupported, "GenOptionSeed")
			} else {
				c.Seed = int64(v)
			}
		default:
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}

	// Chat Completions has stricter tool and input support than Responses for these models.
	// https://developers.openai.com/api/docs/guides/latest-model
	gpt6 := false
	toolsNeedResponses := false
	toolsNeedNoReasoning := strings.HasPrefix(model, "gpt-5.6")
	switch openaibase.UndatedModelID(model) {
	case "gpt-6-astra", "gpt-6.1-sol", "gpt-6.1-terra":
		gpt6 = true
		toolsNeedResponses = true
	case "gpt-6-sol", "gpt-6-luna":
		gpt6 = true
		toolsNeedNoReasoning = true
	}
	if len(c.Tools) != 0 {
		switch {
		case toolsNeedResponses:
			unsupported = append(unsupported, "GenOptionTools")
		case toolsNeedNoReasoning:
			if c.ReasoningEffort == "" {
				c.ReasoningEffort = ReasoningEffortNone
			} else if c.ReasoningEffort != ReasoningEffortNone {
				unsupported = append(unsupported, "EffortLevel")
			}
		}
	}
	hasAudioVideoInput := openaibase.HasInputWithMimePrefix(msgs, "audio/") || openaibase.HasInputWithMimePrefix(msgs, "video/")
	if (gpt6 || strings.HasPrefix(model, "gpt-5.6")) && hasAudioVideoInput {
		unsupported = append(unsupported, "Request.Doc")
	}
	if sp != "" {
		// Starting with o1.
		c.Messages = append(c.Messages, Message{
			Role:    "developer",
			Content: Contents{{Type: "text", Text: sp}},
		})
	}
	for i := range msgs {
		results := msgs[i].ToolCallResults
		if len(results) > 1 {
			// Handle messages with multiple tool call results by creating multiple messages
			msg := msgs[i]
			for j := range results {
				msg.ToolCallResults = []genai.ToolCallResult{results[j]}
				var newMsg Message
				if err := newMsg.From(&msg); err != nil {
					errs = append(errs, fmt.Errorf("message %d, tool result %d: %w", i, j, err))
				} else {
					c.Messages = append(c.Messages, newMsg)
				}
			}
		} else {
			var newMsg Message
			if err := newMsg.From(&msgs[i]); err != nil {
				errs = append(errs, fmt.Errorf("message %d: %w", i, err))
			} else {
				c.Messages = append(c.Messages, newMsg)
			}
		}
	}
	// If we have unsupported features but no other errors, return a structured error.
	if len(unsupported) > 0 && len(errs) == 0 {
		return &base.ErrNotSupported{Options: unsupported}
	}
	// Audio models require audio in either input or output. If no audio input was provided
	// and no output modality was set, default to text+audio output with minimal config.
	if len(c.Modalities) == 0 && strings.Contains(model, "audio") && !openaibase.HasInputWithMimePrefix(msgs, "audio/") {
		c.Modalities = []string{"text", "audio"}
		if c.Audio.Voice.IsZero() {
			c.Audio.Voice = AudioVoice{Name: "alloy"}
		}
		if c.Audio.Format == "" {
			c.Audio.Format = "mp3"
		}
	}
	return errors.Join(errs...)
}

// SetStream sets the streaming mode.
func (c *ChatRequest) SetStream(stream bool) {
	c.Stream = stream
	c.StreamOptions.IncludeUsage = stream
}

func (c *ChatRequest) initOptionsText(v *genai.GenOptionText, model string) ([]string, error) {
	var unsupported []string
	c.MaxChatTokens = v.MaxTokens
	// TODO: This is not great.
	if (strings.HasPrefix(model, "gpt-4o-") && strings.Contains(model, "-search")) ||
		model == "o1" ||
		strings.HasPrefix(model, "o1-") ||
		strings.HasPrefix(model, "o3-") ||
		strings.HasPrefix(model, "o4-") {
		if v.Temperature != 0 {
			unsupported = append(unsupported, "GenOptionText.Temperature")
		}
	} else {
		c.Temperature = v.Temperature
	}
	c.TopP = v.TopP
	if v.TopLogprobs > 0 {
		c.TopLogprobs = v.TopLogprobs
		c.Logprobs = true
	}
	if v.TopK != 0 {
		// Track this as an unsupported feature that can be ignored
		unsupported = append(unsupported, "GenOptionText.TopK")
	}
	c.Stop = v.Stop
	if v.DecodeAs != nil {
		c.ResponseFormat.Type = "json_schema"
		// OpenAI requires a name.
		c.ResponseFormat.JSONSchema.Name = "response"
		c.ResponseFormat.JSONSchema.Strict = true
		s, err := v.DecodeSchema()
		if err != nil {
			return unsupported, err
		}
		c.ResponseFormat.JSONSchema.Schema = s
	} else if v.ReplyAsJSON {
		c.ResponseFormat.Type = "json_object"
	}
	return unsupported, nil
}

func (c *ChatRequest) initOptionsTools(v *genai.GenOptionTools, model string) error {
	if len(v.Tools) != 0 {
		// TODO: Determine exactly which models do not support this.
		if model != "o4-mini" {
			c.ParallelToolCalls = true
		}
		switch v.Force {
		case genai.ToolCallAny:
			c.ToolChoice = ToolChoice{Mode: ToolChoiceAuto}
		case genai.ToolCallRequired:
			c.ToolChoice = ToolChoice{Mode: ToolChoiceRequired}
		case genai.ToolCallNone:
			c.ToolChoice = ToolChoice{Mode: ToolChoiceNone}
		}
		c.Tools = make([]Tool, len(v.Tools))
		for i, t := range v.Tools {
			c.Tools[i].Type = ToolTypeFunction
			c.Tools[i].Function.Name = t.Name
			c.Tools[i].Function.Description = t.Description
			s, err := t.GetInputSchema()
			if err != nil {
				return err
			}
			c.Tools[i].Function.Parameters = s
		}
	}
	return nil
}

// WebSearchOptions configures legacy Chat Completions web search models.
type WebSearchOptions struct {
	SearchContextSize string `json:"search_context_size,omitzero"` // "low", "medium", "high"
	UserLocation      struct {
		Type        string `json:"type,omitzero"` // "approximate"
		Approximate struct {
			Country  string `json:"country,omitzero"`  // "GB"
			City     string `json:"city,omitzero"`     // "London"
			Region   string `json:"region,omitzero"`   // "London"
			Timezone string `json:"timezone,omitzero"` // IANA timezone, e.g. "America/Chicago"
		} `json:"approximate,omitzero"`
	} `json:"user_location,omitzero"`
}

// ============================================================
// Chat message types.
// ============================================================

// Message is documented at https://platform.openai.com/docs/api-reference/chat/create
type Message struct {
	Role    string   `json:"role,omitzero"` // "developer", "assistant", "user"
	Name    string   `json:"name,omitzero"` // An optional name for the participant. Provides the model information to differentiate between participants of the same role.
	Content Contents `json:"content,omitzero"`
	Refusal string   `json:"refusal,omitzero"` // The refusal message by the assistant.
	Audio   struct {
		ID         string `json:"id,omitzero"`
		Data       string `json:"data,omitzero"`       // base64-encoded audio bytes (output)
		ExpiresAt  int64  `json:"expires_at,omitzero"` // Unix timestamp (output)
		Transcript string `json:"transcript,omitzero"` // Transcript of generated audio (output)
	} `json:"audio,omitzero"`
	ToolCalls   []ToolCall   `json:"tool_calls,omitzero"`
	ToolCallID  string       `json:"tool_call_id,omitzero"` // Tool call that this message is responding to.
	Annotations []Annotation `json:"annotations,omitzero"`
}

// From must be called with at most one ToolCallResults.
func (m *Message) From(in *genai.Message) error {
	if len(in.ToolCallResults) > 1 {
		return errors.New("internal error")
	}
	switch r := in.Role(); r {
	case "user", "assistant":
		m.Role = r
	case "computer":
		m.Role = "tool"
	default:
		return fmt.Errorf("unsupported role %q", r)
	}
	m.Name = in.User
	if len(in.Requests) != 0 {
		m.Content = make([]Content, len(in.Requests))
		for i := range in.Requests {
			if err := m.Content[i].FromRequest(&in.Requests[i]); err != nil {
				return fmt.Errorf("request %d: %w", i, err)
			}
		}
	}
	if len(in.Replies) != 0 {
		for i := range in.Replies {
			if in.Replies[i].Reasoning != "" {
				// Ignore reasoning messages.
				continue
			}
			if !in.Replies[i].ToolCall.IsZero() {
				m.ToolCalls = append(m.ToolCalls, ToolCall{})
				if err := m.ToolCalls[len(m.ToolCalls)-1].From(&in.Replies[i].ToolCall); err != nil {
					return fmt.Errorf("reply #%d: %w", i, err)
				}
				continue
			}
			c := Content{}
			if err := c.FromReply(&in.Replies[i]); err != nil {
				return fmt.Errorf("reply #%d: %w", i, err)
			}
			m.Content = append(m.Content, c)
		}
	}
	if len(in.ToolCallResults) != 0 {
		// Process only the first tool call result in this method.
		// The Init method handles multiple tool call results by creating multiple messages.
		m.Content = Contents{{Type: ContentText, Text: in.ToolCallResults[0].Result}}
		m.ToolCallID = in.ToolCallResults[0].ID
	}
	return nil
}

// To converts to the genai equivalent.
func (m *Message) To(out *genai.Message) error {
	// Handle audio output at the message level (gpt-audio models).
	// Emit the audio Doc first so callers looking for Replies[0].Doc find it.
	if m.Audio.Data != "" {
		audioData, err := base64.StdEncoding.DecodeString(m.Audio.Data)
		if err != nil {
			return fmt.Errorf("failed to decode message audio data: %w", err)
		}
		out.Replies = append(out.Replies, genai.Reply{
			Doc: genai.Doc{
				Filename: "audio.bin",
				Src:      &bb.BytesBuffer{D: audioData},
			},
		})
	}
	if len(m.Content) != 0 {
		repliesBase := len(out.Replies)
		out.Replies = append(out.Replies, make([]genai.Reply, len(m.Content))...)
		for i := range m.Content {
			if err := m.Content[i].To(&out.Replies[repliesBase+i]); err != nil {
				return fmt.Errorf("reply #%d: %w", i, err)
			}
		}
	}
	// The text may be only in the audio transcript, not in m.Content.
	if m.Audio.Transcript != "" && len(m.Content) == 0 {
		out.Replies = append(out.Replies, genai.Reply{Text: m.Audio.Transcript})
	}
	for i := range m.ToolCalls {
		out.Replies = append(out.Replies, genai.Reply{})
		m.ToolCalls[i].To(&out.Replies[len(out.Replies)-1].ToolCall)
	}
	for _, a := range m.Annotations {
		if a.Type != "url_citation" {
			return &internal.BadError{Err: fmt.Errorf("unsupported annotation type %q", a.Type)}
		}
		c := genai.Citation{
			StartIndex: a.URLCitation.StartIndex,
			EndIndex:   a.URLCitation.EndIndex,
			Sources: []genai.CitationSource{{
				Type:  genai.CitationWeb,
				Title: a.URLCitation.Title,
				URL:   a.URLCitation.URL,
			}},
		}
		out.Replies = append(out.Replies, genai.Reply{Citation: c})
	}
	return nil
}

// Annotation is a provider-specific annotation.
type Annotation struct {
	Type        string `json:"type,omitzero"` // "url_citation"
	URLCitation struct {
		StartIndex int64  `json:"start_index,omitzero"`
		EndIndex   int64  `json:"end_index,omitzero"`
		Title      string `json:"title,omitzero"`
		URL        string `json:"url,omitzero"` // Has a ?utm_source=openai suffix.
	} `json:"url_citation,omitzero"`
}

// Contents is a collection of content blocks.
type Contents []Content

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
//
// OpenAI replies with content as a string.
func (c *Contents) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	opts := internal.JSONDecoderOptions(dec)
	if bytes.Equal(b, []byte("null")) {
		*c = nil
		return nil
	}
	if err := json.Unmarshal(b, (*[]Content)(c), opts); err == nil {
		return nil
	} else if internal.IsUnknownJSONField(err) {
		return err
	}

	s := ""
	if err := json.Unmarshal(b, &s); err != nil {
		return err
	}
	*c = Contents{{Type: ContentText, Text: s}}
	return nil
}

// Content is a provider-specific content block.
type Content struct {
	Type ContentType `json:"type,omitzero"`

	// Type == [ContentText]
	Text string `json:"text,omitzero"`

	// Type == [ContentRefusal]
	Refusal string `json:"refusal,omitzero"`

	// Type == [ContentImageURL]
	ImageURL struct {
		URL    string `json:"url,omitzero"`
		Detail string `json:"detail,omitzero"` // "auto", "low", "high", "original"
	} `json:"image_url,omitzero"`

	// Type == [ContentInputAudio]
	InputAudio struct {
		Data []byte `json:"data,omitzero"`
		// https://platform.openai.com/docs/guides/speech-to-text
		Format string `json:"format,omitzero"` // "mp3", "mp4", "mpeg", "mpga", "m4a", "wav", "webm"
	} `json:"input_audio,omitzero"`

	// Type == [ContentAudio] (output from audio generation)
	// https://platform.openai.com/docs/guides/audio
	Audio struct {
		ID         string `json:"id,omitzero"`
		Data       string `json:"data,omitzero"`       // base64-encoded audio bytes
		ExpiresAt  int64  `json:"expires_at,omitzero"` // Unix timestamp
		Transcript string `json:"transcript,omitzero"` // Transcript of the generated audio
	} `json:"audio,omitzero"`

	// Type == [ContentFile]
	File struct {
		// Either FileID or both Filename and FileData.
		FileID   string `json:"file_id,omitzero"` // Use https://platform.openai.com/docs/api-reference/files
		Filename string `json:"filename,omitzero"`
		FileData string `json:"file_data,omitzero"`
	} `json:"file,omitzero"`

	PromptCacheBreakpoint *PromptCacheBreakpoint `json:"prompt_cache_breakpoint,omitzero"`
}

// FromRequest converts from a genai request.
func (c *Content) FromRequest(in *genai.Request) error {
	if in.Text != "" {
		c.Type = ContentText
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
			c.Type = ContentImageURL
			if in.Doc.URL == "" {
				c.ImageURL.URL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
			} else {
				c.ImageURL.URL = in.Doc.URL
			}
		case mimeType == "audio/mpeg":
			if in.Doc.URL != "" {
				return errors.New("URL to audio file not supported")
			}
			c.Type = ContentInputAudio
			c.InputAudio.Data = data
			c.InputAudio.Format = "mp3"
		case mimeType == "audio/wav":
			if in.Doc.URL != "" {
				return errors.New("URL to audio file not supported")
			}
			c.Type = ContentInputAudio
			c.InputAudio.Data = data
			c.InputAudio.Format = "wav"
			// text/plain, text/markdown
		case strings.HasPrefix(mimeType, "text/"):
			// OpenAI chat API doesn't support text documents as attachment.
			c.Type = ContentText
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
			c.Type = ContentFile
			c.File.Filename = filename
			c.File.FileData = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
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
		c.Type = ContentText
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
			c.Type = ContentImageURL
			if in.Doc.URL == "" {
				c.ImageURL.URL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
			} else {
				c.ImageURL.URL = in.Doc.URL
			}
		case mimeType == "audio/mpeg":
			if in.Doc.URL != "" {
				return errors.New("URL to audio file not supported")
			}
			c.Type = ContentInputAudio
			c.InputAudio.Data = data
			c.InputAudio.Format = "mp3"
		case mimeType == "audio/wav":
			if in.Doc.URL != "" {
				return errors.New("URL to audio file not supported")
			}
			c.Type = ContentInputAudio
			c.InputAudio.Data = data
			c.InputAudio.Format = "wav"
			// text/plain, text/markdown
		case strings.HasPrefix(mimeType, "text/"):
			// OpenAI chat API doesn't support text documents as attachment.
			c.Type = ContentText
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
					return &internal.BadError{Err: fmt.Errorf("unknown extension for mime type %s", mimeType)}
				}
				filename = "content" + exts[0]
			}
			c.Type = ContentFile
			c.File.Filename = filename
			c.File.FileData = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
		}
		return nil
	}
	return &internal.BadError{Err: errors.New("unknown Reply type")}
}

// To converts to the genai equivalent.
func (c *Content) To(out *genai.Reply) error {
	switch c.Type {
	case ContentText:
		out.Text = c.Text
		if c.Text == "" {
			return errors.New("received empty text")
		}
	case ContentAudio:
		audioData, err := base64.StdEncoding.DecodeString(c.Audio.Data)
		if err != nil {
			return fmt.Errorf("failed to decode audio data: %w", err)
		}
		out.Doc = genai.Doc{
			Filename: "audio.bin",
			Src:      &bb.BytesBuffer{D: audioData},
		}
	case ContentImageURL, ContentInputAudio, ContentRefusal, ContentFile:
		return fmt.Errorf("unsupported content type %q", c.Type)
	default:
		return fmt.Errorf("unsupported content type %q", c.Type)
	}
	return nil
}

// ContentType is a provider-specific content type.
type ContentType string

// Content type values.
const (
	ContentText       ContentType = "text"
	ContentImageURL   ContentType = "image_url"
	ContentInputAudio ContentType = "input_audio"
	ContentRefusal    ContentType = "refusal"
	ContentAudio      ContentType = "audio"
	ContentFile       ContentType = "file"
)

// ============================================================
// Tool types.
// ============================================================

// ToolType identifies the kind of tool definition or tool call.
type ToolType string

// Tool types.
const (
	ToolTypeCustom   ToolType = "custom"
	ToolTypeFunction ToolType = "function"
)

// CustomToolGrammar defines a grammar constraining custom tool input.
type CustomToolGrammar struct {
	Definition string                  `json:"definition"`
	Syntax     CustomToolGrammarSyntax `json:"syntax"`
}

// CustomToolFormat configures the input format for a custom tool.
type CustomToolFormat struct {
	Type    CustomToolFormatType `json:"type"`
	Grammar *CustomToolGrammar   `json:"grammar,omitzero"`
}

// CustomTool defines a custom tool that accepts free-form text or grammar-constrained input.
type CustomTool struct {
	Name        string            `json:"name"`
	Description string            `json:"description,omitzero"`
	Format      *CustomToolFormat `json:"format,omitzero"`
}

// CustomToolCall is the payload of a custom tool call generated by the model.
type CustomToolCall struct {
	Name  string `json:"name,omitzero"`
	Input string `json:"input,omitzero"`
}

// ToolCall is a provider-specific tool call.
type ToolCall struct {
	Index    int64    `json:"index,omitzero"`
	ID       string   `json:"id,omitzero"`
	Type     ToolType `json:"type,omitzero"`
	Function struct {
		Name      string `json:"name,omitzero"`
		Arguments string `json:"arguments,omitzero"`
	} `json:"function,omitzero"`
	Custom *CustomToolCall `json:"custom,omitzero"`
}

// From converts from the genai equivalent.
func (t *ToolCall) From(in *genai.ToolCall) error {
	if len(in.Opaque) != 0 {
		return errors.New("field ToolCall.Opaque not supported")
	}
	t.Type = ToolTypeFunction
	t.ID = in.ID
	t.Function.Name = in.Name
	t.Function.Arguments = in.Arguments
	return nil
}

// To converts to the genai equivalent.
func (t *ToolCall) To(out *genai.ToolCall) {
	out.ID = t.ID
	if t.Type == ToolTypeCustom || t.Custom != nil {
		if t.Custom != nil {
			out.Name = t.Custom.Name
			out.Arguments = t.Custom.Input
		}
		return
	}
	out.Name = t.Function.Name
	// The model sends an empty string when it sends no arguments.
	out.Arguments = t.Function.Arguments
	if out.Arguments == "" {
		out.Arguments = "{}"
	}
}

// Tool is a provider-specific tool definition.
type Tool struct {
	Type     ToolType `json:"type,omitzero"`
	Function struct {
		Description string           `json:"description,omitzero"`
		Name        string           `json:"name,omitzero"`
		Parameters  genai.JSONSchema `json:"parameters,omitzero"`
		Strict      bool             `json:"strict,omitzero"`
	} `json:"function,omitzero"`
	Custom *CustomTool `json:"custom,omitzero"`
}

// ============================================================
// Chat completion response types.
// ============================================================

// ChatResponse is documented at
// https://platform.openai.com/docs/api-reference/chat/object
type ChatResponse struct {
	Choices []struct {
		FinishReason FinishReason `json:"finish_reason"`
		Index        int64        `json:"index"`
		Message      Message      `json:"message"`
		Logprobs     Logprobs     `json:"logprobs"`
	} `json:"choices"`
	Created           base.TimeS              `json:"created"`
	ID                string                  `json:"id"`
	Metadata          map[string]string       `json:"metadata,omitzero"`
	Moderation        *ChatModerationResponse `json:"moderation,omitzero"`
	Model             string                  `json:"model"`
	Object            string                  `json:"object"`
	Usage             Usage                   `json:"usage"`
	ServiceTier       string                  `json:"service_tier"`
	SystemFingerprint string                  `json:"system_fingerprint"`

	audioFormat string // Set by GenSyncRaw after Init; used by ToResult for Doc filenames.
}

// ToResult converts the response to a [genai.Result].
func (c *ChatResponse) ToResult() (genai.Result, error) {
	out := genai.Result{}
	c.Usage.To(&out.Usage)
	out.Usage.ServiceTier = c.ServiceTier
	if len(c.Choices) != 1 {
		return out, fmt.Errorf("server returned an unexpected number of choices, expected 1, got %d", len(c.Choices))
	}
	out.Usage.FinishReason = c.Choices[0].FinishReason.ToFinishReason()
	err := c.Choices[0].Message.To(&out.Message)
	// Fix audio Doc filenames to match the requested format.
	if c.audioFormat != "" {
		for i := range out.Replies {
			if out.Replies[i].Doc.Filename == "audio.bin" {
				out.Replies[i].Doc.Filename = "audio." + c.audioFormat
			}
		}
	}
	out.Logprobs = c.Choices[0].Logprobs.To()
	return out, err
}

// FinishReason is a provider-specific finish reason.
type FinishReason string

// ToFinishReason converts to a [genai.FinishReason].
func (f FinishReason) ToFinishReason() genai.FinishReason {
	switch f {
	case FinishStop:
		return genai.FinishedStop
	case FinishLength:
		return genai.FinishedLength
	case FinishToolCalls, FinishFunctionCall:
		return genai.FinishedToolCalls
	case FinishContentFilter:
		return genai.FinishedContentFilter
	default:
		if !internal.BeLenient {
			panic(f)
		}
		return genai.FinishReason(f)
	}
}

// Finish reason values.
const (
	FinishStop          FinishReason = "stop"
	FinishLength        FinishReason = "length"
	FinishToolCalls     FinishReason = "tool_calls"
	FinishContentFilter FinishReason = "content_filter"
	FinishFunctionCall  FinishReason = "function_call" // Deprecated
)

// Usage is the provider-specific token usage.
type Usage struct {
	PromptTokens        int64 `json:"prompt_tokens"`
	CompletionTokens    int64 `json:"completion_tokens"`
	TotalTokens         int64 `json:"total_tokens"`
	PromptTokensDetails struct {
		CachedTokens     int64 `json:"cached_tokens"`
		CacheWriteTokens int64 `json:"cache_write_tokens"`
		AudioTokens      int64 `json:"audio_tokens"`
		TextTokens       int64 `json:"text_tokens"`
		ImageTokens      int64 `json:"image_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		ReasoningTokens          int64 `json:"reasoning_tokens"`
		AudioTokens              int64 `json:"audio_tokens"`
		AcceptedPredictionTokens int64 `json:"accepted_prediction_tokens"`
		RejectedPredictionTokens int64 `json:"rejected_prediction_tokens"`
		TextTokens               int64 `json:"text_tokens"`
	} `json:"completion_tokens_details"`
}

// To copies the token counts into out, leaving the other fields intact.
//
// prompt_tokens includes prompt_tokens_details.cached_tokens and cache_write_tokens.
func (u *Usage) To(out *genai.Usage) {
	out.InputTokens = u.PromptTokens
	out.InputCachedTokens = u.PromptTokensDetails.CachedTokens
	out.InputCacheWriteTokens = u.PromptTokensDetails.CacheWriteTokens
	out.ReasoningTokens = u.CompletionTokensDetails.ReasoningTokens
	out.OutputTokens = u.CompletionTokens
	out.TotalTokens = u.TotalTokens
}

// TokenLogprob is log probability information for one output or refusal token.
type TokenLogprob struct {
	Token       string       `json:"token"`
	Bytes       []base.Uint8 `json:"bytes"`
	Logprob     float64      `json:"logprob"`
	TopLogprobs []struct {
		Token   string       `json:"token"`
		Bytes   []base.Uint8 `json:"bytes"`
		Logprob float64      `json:"logprob"`
	} `json:"top_logprobs"`
}

// Logprobs is the provider-specific log probabilities.
type Logprobs struct {
	Content []TokenLogprob `json:"content"`
	Refusal []TokenLogprob `json:"refusal"`
}

// To converts to the genai equivalent.
func (l *Logprobs) To() [][]genai.Logprob {
	if len(l.Content) == 0 {
		return nil
	}
	out := make([][]genai.Logprob, 0, len(l.Content))
	for _, p := range l.Content {
		lp := make([]genai.Logprob, 1, len(p.TopLogprobs)+1)
		// Intentionally discard Bytes.
		lp[0] = genai.Logprob{Text: p.Token, Logprob: p.Logprob}
		for _, tlp := range p.TopLogprobs {
			lp = append(lp, genai.Logprob{Text: tlp.Token, Logprob: tlp.Logprob})
		}
		out = append(out, lp)
	}
	// TODO: What happens if l.Refusal is not empty?
	return out
}

// ============================================================
// Streaming types.
// ============================================================

// ChatStreamChunkResponse is not documented?
type ChatStreamChunkResponse struct {
	Choices []struct {
		Delta struct {
			Content     string       `json:"content"`
			Role        string       `json:"role"`
			Refusal     string       `json:"refusal"`
			ToolCalls   []ToolCall   `json:"tool_calls"`
			Annotations []Annotation `json:"annotations"`
			Audio       struct {
				ID         string `json:"id,omitzero"`
				Data       string `json:"data,omitzero"` // base64-encoded audio bytes
				ExpiresAt  int64  `json:"expires_at,omitzero"`
				Transcript string `json:"transcript,omitzero"`
			} `json:"audio,omitzero"`
		} `json:"delta"`
		FinishReason FinishReason `json:"finish_reason"`
		Index        int64        `json:"index"`
		Logprobs     Logprobs     `json:"logprobs"`
	} `json:"choices"`
	Created           base.TimeS              `json:"created"`
	ID                string                  `json:"id"`
	Model             string                  `json:"model"`
	Moderation        *ChatModerationResponse `json:"moderation,omitzero"`
	Object            string                  `json:"object"` // "chat.completion.chunk"
	ServiceTier       string                  `json:"service_tier"`
	SystemFingerprint string                  `json:"system_fingerprint"`
	Usage             Usage                   `json:"usage"`
	Obfuscation       string                  `json:"obfuscation"`
	Error             *ErrorResponseError     `json:"error,omitzero"`
	Detail            *ErrorResponseError     `json:"detail,omitzero"`
}

// ============================================================
// Batch types (API-specific; use ChatRequest/ChatResponse as body).
// ============================================================

// BatchRequestInput is documented at https://platform.openai.com/docs/api-reference/batch/request-input
type BatchRequestInput struct {
	CustomID string      `json:"custom_id"`
	Method   string      `json:"method"` // "POST"
	URL      string      `json:"url"`    // "/v1/chat/completions", "/v1/embeddings", "/v1/completions", "/v1/responses"
	Body     ChatRequest `json:"body"`
}

// BatchRequestOutput is documented at https://platform.openai.com/docs/api-reference/batch/request-output
type BatchRequestOutput struct {
	CustomID string `json:"custom_id"`
	ID       string `json:"id"`
	Error    struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
	Response struct {
		StatusCode int          `json:"status_code"`
		RequestID  string       `json:"request_id"` // To use when contacting support
		Body       ChatResponse `json:"body"`
	} `json:"response"`
}

// ============================================================
// Stored Chat Completions CRUD and Messages types.
// ============================================================

// CompletionUpdateRequest updates metadata on a stored chat completion.
type CompletionUpdateRequest struct {
	Metadata map[string]string `json:"metadata"`
}

// CompletionDeleteResponse is returned when deleting a stored chat completion.
type CompletionDeleteResponse struct {
	ID      string `json:"id"`
	Deleted bool   `json:"deleted"`
	Object  string `json:"object"` // "chat.completion.deleted"
}

// CompletionsListOptions configures pagination and filtering for [Client.CompletionsListRaw].
type CompletionsListOptions struct {
	After    string
	Limit    int64
	Metadata map[string]string
	Model    string
	Order    ListOrder
}

// Validate checks for invalid query parameters.
func (o *CompletionsListOptions) Validate() error {
	if o.Limit < 0 {
		return fmt.Errorf("limit must be non-negative, got %d", o.Limit)
	}
	switch o.Order {
	case "", ListOrderAsc, ListOrderDesc:
	default:
		return fmt.Errorf("invalid order %q", o.Order)
	}
	return nil
}

func (o *CompletionsListOptions) query() string {
	q := url.Values{}
	if o.After != "" {
		q.Set("after", o.After)
	}
	if o.Limit > 0 {
		q.Set("limit", strconv.FormatInt(o.Limit, 10))
	}
	for k, v := range o.Metadata {
		q.Set("metadata["+k+"]", v)
	}
	if o.Model != "" {
		q.Set("model", o.Model)
	}
	if o.Order != "" {
		q.Set("order", string(o.Order))
	}
	return q.Encode()
}

// CompletionsListResponse is a page of stored chat completions.
type CompletionsListResponse struct {
	Data    []ChatResponse `json:"data,omitzero"`
	FirstID string         `json:"first_id,omitzero"`
	HasMore bool           `json:"has_more,omitzero"`
	LastID  string         `json:"last_id,omitzero"`
	Object  string         `json:"object,omitzero"` // "list"
}

// StoreMessage is a stored chat completion message returned by [Client.CompletionMessagesListRaw].
type StoreMessage struct {
	Message

	ID           string    `json:"id"`
	ContentParts []Content `json:"content_parts,omitzero"`
}

// CompletionMessagesListOptions configures pagination for [Client.CompletionMessagesListRaw].
type CompletionMessagesListOptions struct {
	After string
	Limit int64
	Order ListOrder
}

// Validate checks for invalid query parameters.
func (o *CompletionMessagesListOptions) Validate() error {
	if o.Limit < 0 {
		return fmt.Errorf("limit must be non-negative, got %d", o.Limit)
	}
	switch o.Order {
	case "", ListOrderAsc, ListOrderDesc:
	default:
		return fmt.Errorf("invalid order %q", o.Order)
	}
	return nil
}

func (o *CompletionMessagesListOptions) query() string {
	q := url.Values{}
	if o.After != "" {
		q.Set("after", o.After)
	}
	if o.Limit > 0 {
		q.Set("limit", strconv.FormatInt(o.Limit, 10))
	}
	if o.Order != "" {
		q.Set("order", string(o.Order))
	}
	return q.Encode()
}

// CompletionMessagesListResponse is a page of messages from a stored chat completion.
type CompletionMessagesListResponse struct {
	Data    []StoreMessage `json:"data,omitzero"`
	FirstID string         `json:"first_id,omitzero"`
	HasMore bool           `json:"has_more,omitzero"`
	LastID  string         `json:"last_id,omitzero"`
	Object  string         `json:"object,omitzero"` // "list"
}
