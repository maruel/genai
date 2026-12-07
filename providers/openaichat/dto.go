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

// ChatRequest is documented at https://platform.openai.com/docs/api-reference/chat/create
//
// TODO: Plan and implement remaining Chat Completions v4.3.0 features (openai-go chatcompletion.go):
//   - Moderation on ChatRequest, ChatResponse, and ChatStreamChunkResponse (discriminated unions
//     for input/output moderation_results vs error) and genai.Result surfacing.
//   - Custom tools (type: "custom" with text/lark/regex grammar formats) on Tool and ToolCall,
//     plus streaming delta support.
//   - Object forms of ToolChoice (named function, named custom, allowed_tools) and custom Voice IDs
//     ({"id": "voice_..."}) in Audio.Voice (breaking changes from string fields on exported DTOs).
//   - Option wiring for Store: false override (without altering Init's store=true default),
//     Prediction (including string content union), FrequencyPenalty/PresencePenalty/LogitBias,
//     WebSearchOptions.UserLocation, and cross-provider PromptCacheBreakpoint ergonomics.
type ChatRequest struct {
	Model            string             `json:"model"`
	MaxTokens        int64              `json:"max_tokens,omitzero"` // Deprecated
	MaxChatTokens    int64              `json:"max_completion_tokens,omitzero"`
	Stream           bool               `json:"stream"`
	Messages         []Message          `json:"messages"`
	Seed             int64              `json:"seed,omitzero"`
	Temperature      float64            `json:"temperature,omitzero"` // [0, 2]
	Store            bool               `json:"store,omitzero"`
	ReasoningEffort  ReasoningEffort    `json:"reasoning_effort,omitzero"`
	Metadata         map[string]string  `json:"metadata,omitzero"`
	FrequencyPenalty float64            `json:"frequency_penalty,omitzero"` // [-2.0, 2.0]
	LogitBias        map[string]float64 `json:"logit_bias,omitzero"`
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
		Voice string `json:"voice,omitzero"` // "alloy", "ash", "ballad", "cedar", "coral", "echo", "fable", "marin", "nova", "onyx", "sage", "shimmer", "verse"
		// https://platform.openai.com/docs/guides/text-to-speech#supported-output-formats
		Format string `json:"format,omitzero"` // "mp3", "wav", "flac", "opus", "pcm16", "aac"
	} `json:"audio,omitzero"`
	PresencePenalty      float64             `json:"presence_penalty,omitzero"` // [-2.0, 2.0]
	PromptCacheKey       string              `json:"prompt_cache_key,omitzero"`
	PromptCacheRetention string              `json:"prompt_cache_retention,omitzero"` // "in_memory", "24h" (deprecated: use PromptCacheOptions.TTL)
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
	TopP  float64 `json:"top_p,omitzero"` // [0, 1]
	Tools []Tool  `json:"tools,omitzero"`
	// Alternative when forcing a specific function. This can probably be achieved
	// by providing a single tool and ToolChoice == "required".
	// ToolChoice struct {
	// 	Type     string `json:"type,omitzero"` // "function"
	// 	Function struct {
	// 		Name string `json:"name,omitzero"`
	// 	} `json:"function,omitzero"`
	// } `json:"tool_choice,omitzero"`
	ToolChoice        string            `json:"tool_choice,omitzero"` // "none", "auto", "required"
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
		case genai.EffortLevel:
			e, err := openaibase.ThinkingEffort(v, model)
			if err != nil {
				return err
			}
			c.ReasoningEffort = e
		case genai.ReasoningOutput:
			unsupported = append(unsupported, "IncludeReasoning")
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
			c.Audio.Voice = v.Voice
			if c.Audio.Voice == "" {
				c.Audio.Voice = "alloy"
			}
			c.Audio.Format = v.Format
			if c.Audio.Format == "" {
				c.Audio.Format = "mp3"
			}
		case *genai.GenOptionAudio:
			c.Modalities = []string{"text", "audio"}
			c.Audio.Voice = "alloy"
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
			unsupported = append(unsupported, "GenOptionTools (requires Responses API)")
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
		unsupported = append(unsupported, "audio/video input")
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
		if c.Audio.Voice == "" {
			c.Audio.Voice = "alloy"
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
			c.ToolChoice = "auto"
		case genai.ToolCallRequired:
			c.ToolChoice = "required"
		case genai.ToolCallNone:
			c.ToolChoice = "none"
		}
		c.Tools = make([]Tool, len(v.Tools))
		for i, t := range v.Tools {
			c.Tools[i].Type = "function"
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
	ToolCallID  string       `json:"tool_call_id,omitzero"` // TODO: Document the role of this field.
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

// ToolCall is a provider-specific tool call.
type ToolCall struct {
	Index    int64  `json:"index,omitzero"`
	ID       string `json:"id,omitzero"`
	Type     string `json:"type,omitzero"` // "function"
	Function struct {
		Name      string `json:"name,omitzero"`
		Arguments string `json:"arguments,omitzero"`
	} `json:"function,omitzero"`
}

// From converts from the genai equivalent.
func (t *ToolCall) From(in *genai.ToolCall) error {
	if len(in.Opaque) != 0 {
		return errors.New("field ToolCall.Opaque not supported")
	}
	t.Type = "function"
	t.ID = in.ID
	t.Function.Name = in.Name
	t.Function.Arguments = in.Arguments
	return nil
}

// To converts to the genai equivalent.
func (t *ToolCall) To(out *genai.ToolCall) {
	out.ID = t.ID
	out.Name = t.Function.Name
	// The model sends an empty string when it sends no arguments.
	out.Arguments = t.Function.Arguments
	if out.Arguments == "" {
		out.Arguments = "{}"
	}
}

// Tool is a provider-specific tool definition.
type Tool struct {
	Type     string `json:"type,omitzero"` // "function"
	Function struct {
		Description string           `json:"description,omitzero"`
		Name        string           `json:"name,omitzero"`
		Parameters  genai.JSONSchema `json:"parameters,omitzero"`
		Strict      bool             `json:"strict,omitzero"`
	} `json:"function,omitzero"`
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
	Created           base.TimeS        `json:"created"`
	ID                string            `json:"id"`
	Metadata          map[string]string `json:"metadata,omitzero"`
	Model             string            `json:"model"`
	Object            string            `json:"object"`
	Usage             Usage             `json:"usage"`
	ServiceTier       string            `json:"service_tier"`
	SystemFingerprint string            `json:"system_fingerprint"`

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
	Created           base.TimeS          `json:"created"`
	ID                string              `json:"id"`
	Model             string              `json:"model"`
	Object            string              `json:"object"` // "chat.completion.chunk"
	ServiceTier       string              `json:"service_tier"`
	SystemFingerprint string              `json:"system_fingerprint"`
	Usage             Usage               `json:"usage"`
	Obfuscation       string              `json:"obfuscation"`
	Error             *ErrorResponseError `json:"error,omitzero"`
	Detail            *ErrorResponseError `json:"detail,omitzero"`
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
