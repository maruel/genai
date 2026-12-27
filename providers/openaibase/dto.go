// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenAI shared DTOs: service tier, reasoning effort, prompt cache, images, files, batches, embeddings, errors

// Package openaibase contains shared types and client operations used by the
// OpenAI Chat Completion, Responses and Realtime providers, and by compatible
// providers such as llama.cpp.
//
// # Realtime
//
// The realtime wire types and [Session] implement the OpenAI GA protocol.
// Providers with a different protocol, such as Gemini Live, do not use them.
//
// Other types map directly to the JSON objects exchanged with the OpenAI
// platform API endpoints that are shared between the APIs (models, files,
// images, batches, embeddings, errors).
//
// Source: https://platform.openai.com/docs/api-reference/
// DTOs sourced from github.com/openai/openai-go v4.3.0 (f6b76b000a04b828595c3a694345c5604b0134b6).
//
// # Embeddings
//
// The OpenAI Chat and Responses clients share the /v1/embeddings endpoint and
// native types in this package. Configure an explicit embedding model for Embed;
// automatic generation model selection does not select embedding models.
// Dimensions defaults to the full vector size; compatible models accept a
// requested size. Embed returns vectors in input order and token usage.
// [EmbeddingRequest] exposes text or token inputs, dimensions and user metadata
// for native EmbedRaw calls.
package openaibase

import (
	"encoding/json/v2"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
)

// ServiceTier is the quality of service to determine the request's priority.
type ServiceTier string

// Validate checks for invalid fields.
func (s ServiceTier) Validate() error {
	switch s {
	case "", ServiceTierAuto, ServiceTierDefault, ServiceTierFlex, ServiceTierScale, ServiceTierPriority, ServiceTierFast, ServiceTierUltrafast:
		return nil
	default:
		return fmt.Errorf("invalid service tier %q", s)
	}
}

const (
	// ServiceTierAuto will utilize scale tier credits until they are exhausted if the Project is Scale tier
	// enabled, else the request will be processed using the default service tier with a lower uptime SLA and no
	// latency guarantee.
	//
	// https://openai.com/api-scale-tier/
	ServiceTierAuto ServiceTier = "auto"
	// ServiceTierDefault has the request be processed using the default service tier with a lower uptime SLA
	// and no latency guarantee.
	ServiceTierDefault ServiceTier = "default"
	// ServiceTierFlex has the request be processed with the Flex Processing service tier.
	//
	// Flex processing is in beta with limited model availability; supported models are listed on the pricing page.
	//
	// https://platform.openai.com/docs/guides/flex-processing
	ServiceTierFlex ServiceTier = "flex"
	// ServiceTierScale uses scale tier capacity.
	ServiceTierScale ServiceTier = "scale"
	// ServiceTierPriority uses priority processing.
	ServiceTierPriority ServiceTier = "priority"
	// ServiceTierFast uses fast processing.
	ServiceTierFast ServiceTier = "fast"
	// ServiceTierUltrafast uses ultrafast processing (Responses API).
	ServiceTierUltrafast ServiceTier = "ultrafast"
)

// ReasoningEffort is the effort the model should put into reasoning. Default is Medium.
//
// https://platform.openai.com/docs/api-reference/assistants/createAssistant#assistants-createassistant-reasoning_effort
// https://platform.openai.com/docs/guides/reasoning
type ReasoningEffort string

// ThinkingEffort maps portable thinking levels to OpenAI's native effort values.
// Older reasoning models support only low, medium and high. Realtime requires
// at least minimal effort, which is selected by its session setup separately.
func ThinkingEffort(l genai.EffortLevel, model string) (ReasoningEffort, error) {
	older := strings.HasPrefix(model, "o1") || strings.HasPrefix(model, "o3") || strings.HasPrefix(model, "o4")
	gpt5 := model == "gpt-5" || strings.HasPrefix(model, "gpt-5-mini") || strings.HasPrefix(model, "gpt-5-nano") || strings.HasPrefix(model, "gpt-5-2025")
	switch l {
	case "":
		return "", nil
	case genai.EffortOff:
		if older || strings.HasPrefix(model, "gpt-6-astra") || strings.HasPrefix(model, "gpt-6.1-sol") {
			return ReasoningEffortLow, nil
		}
		if gpt5 {
			return ReasoningEffortMinimal, nil
		}
		return ReasoningEffortNone, nil
	case genai.EffortMinimal:
		if gpt5 {
			return ReasoningEffortMinimal, nil
		}
		return ReasoningEffortLow, nil
	case genai.EffortLow:
		return ReasoningEffortLow, nil
	case genai.EffortMedium:
		return ReasoningEffortMedium, nil
	case genai.EffortHigh:
		return ReasoningEffortHigh, nil
	case genai.EffortXHigh:
		if older || gpt5 || model == "gpt-5.1" || strings.HasPrefix(model, "gpt-5.1-2025") {
			return ReasoningEffortHigh, nil
		}
		return ReasoningEffortXHigh, nil
	case genai.EffortMax:
		if strings.HasPrefix(model, "gpt-6") {
			return ReasoningEffortMax, nil
		}
		if older || gpt5 || model == "gpt-5.1" || strings.HasPrefix(model, "gpt-5.1-2025") {
			return ReasoningEffortHigh, nil
		}
		return ReasoningEffortXHigh, nil
	default:
		return "", fmt.Errorf("unsupported thinking level %q", l)
	}
}

// Validate checks for invalid fields.
func (r ReasoningEffort) Validate() error {
	switch r {
	case "", ReasoningEffortNone, ReasoningEffortMinimal, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax:
		return nil
	default:
		return fmt.Errorf("invalid reasoning effort %q", r)
	}
}

// Reasoning effort values.
const (
	ReasoningEffortNone    ReasoningEffort = "none"
	ReasoningEffortMinimal ReasoningEffort = "minimal"
	ReasoningEffortLow     ReasoningEffort = "low"
	ReasoningEffortMedium  ReasoningEffort = "medium"
	ReasoningEffortHigh    ReasoningEffort = "high"
	ReasoningEffortXHigh   ReasoningEffort = "xhigh"
	ReasoningEffortMax     ReasoningEffort = "max"
)

// Background is only supported on gpt-image-1.
type Background string

// Validate checks for invalid fields.
func (b Background) Validate() error {
	switch b {
	case "", BackgroundAuto, BackgroundTransparent, BackgroundOpaque:
		return nil
	default:
		return fmt.Errorf("invalid background %q", b)
	}
}

// Background mode values.
const (
	BackgroundAuto        Background = "auto"
	BackgroundTransparent Background = "transparent"
	BackgroundOpaque      Background = "opaque"
)

// Verbosity constrains the verbosity of the model's response.
type Verbosity string

// Validate checks that the verbosity value is known.
func (v Verbosity) Validate() error {
	switch v {
	case "", VerbosityLow, VerbosityMedium, VerbosityHigh:
		return nil
	default:
		return fmt.Errorf("invalid verbosity %q", v)
	}
}

// Verbosity values.
const (
	VerbosityLow    Verbosity = "low"
	VerbosityMedium Verbosity = "medium"
	VerbosityHigh   Verbosity = "high"
)

// PromptCacheMode controls whether OpenAI creates implicit prompt cache breakpoints.
type PromptCacheMode string

// Prompt cache mode values.
const (
	PromptCacheModeImplicit PromptCacheMode = "implicit"
	PromptCacheModeExplicit PromptCacheMode = "explicit"
)

// PromptCacheTTL sets the minimum lifetime for prompt cache breakpoints.
type PromptCacheTTL string

// Prompt cache TTL values.
const (
	PromptCacheTTL30m PromptCacheTTL = "30m"
	PromptCacheTTL12h PromptCacheTTL = "12h"
)

// PromptCacheBreakpoint marks an explicit prompt cache breakpoint on a content part.
type PromptCacheBreakpoint struct {
	Mode PromptCacheMode `json:"mode,omitzero"`
	TTL  PromptCacheTTL  `json:"ttl,omitzero"`
}

// ImageComplexity controls how much effort an image model spends on prompt complexity.
type ImageComplexity string

// Validate checks for invalid fields.
func (c ImageComplexity) Validate() error {
	switch c {
	case "", ImageComplexityLow, ImageComplexityMedium, ImageComplexityHigh:
		return nil
	default:
		return fmt.Errorf("invalid image complexity %q", c)
	}
}

// Image complexity values.
const (
	ImageComplexityLow    ImageComplexity = "low"
	ImageComplexityMedium ImageComplexity = "medium"
	ImageComplexityHigh   ImageComplexity = "high"
)

// ImageQuality controls rendering quality for image generation and edits.
type ImageQuality string

// Validate checks for invalid fields.
func (q ImageQuality) Validate() error {
	switch q {
	case "", ImageQualityAuto, ImageQualityLow, ImageQualityMedium, ImageQualityHigh, ImageQualityXHigh, ImageQualityMax, ImageQualityStandard, ImageQualityHD:
		return nil
	default:
		return fmt.Errorf("invalid image quality %q", q)
	}
}

// Image quality values.
const (
	ImageQualityAuto     ImageQuality = "auto"
	ImageQualityLow      ImageQuality = "low"
	ImageQualityMedium   ImageQuality = "medium"
	ImageQualityHigh     ImageQuality = "high"
	ImageQualityXHigh    ImageQuality = "xhigh"
	ImageQualityMax      ImageQuality = "max"
	ImageQualityStandard ImageQuality = "standard"
	ImageQualityHD       ImageQuality = "hd"
)

// ImageOutputFormat selects the encoded output format for generated or edited images.
type ImageOutputFormat string

// Validate checks for invalid fields.
func (f ImageOutputFormat) Validate() error {
	switch f {
	case "", ImageOutputFormatPNG, ImageOutputFormatJPEG, ImageOutputFormatWebP, ImageOutputFormatGIF, ImageOutputFormatSVG:
		return nil
	default:
		return fmt.Errorf("invalid image output format %q", f)
	}
}

// Image output format values.
const (
	ImageOutputFormatPNG  ImageOutputFormat = "png"
	ImageOutputFormatJPEG ImageOutputFormat = "jpeg"
	ImageOutputFormatWebP ImageOutputFormat = "webp"
	ImageOutputFormatGIF  ImageOutputFormat = "gif"
	ImageOutputFormatSVG  ImageOutputFormat = "svg"
)

// ImageModeration controls content moderation for GPT image models.
type ImageModeration string

// Validate checks for invalid fields.
func (m ImageModeration) Validate() error {
	switch m {
	case "", ImageModerationAuto, ImageModerationLow:
		return nil
	default:
		return fmt.Errorf("invalid image moderation %q", m)
	}
}

// Image moderation values.
const (
	ImageModerationAuto ImageModeration = "auto"
	ImageModerationLow  ImageModeration = "low"
)

// ImageRequestSVGReasoning configures reasoning for SVG image generation.
type ImageRequestSVGReasoning struct {
	Effort ReasoningEffort `json:"effort,omitzero"`
}

// ImageRequestSVG configures the SVG author model for image generation.
type ImageRequestSVG struct {
	Model     string                    `json:"model"`
	Reasoning *ImageRequestSVGReasoning `json:"reasoning,omitzero"`
}

// ImageRequest is documented at https://platform.openai.com/docs/api-reference/images
type ImageRequest struct {
	Prompt            string           `json:"prompt"`
	Model             string           `json:"model,omitzero"`              // Default to dall-e-2, unless a gpt-image specific parameter is used.
	Background        Background       `json:"background,omitzero"`         // Default "auto"
	Complexity        ImageComplexity  `json:"complexity,omitzero"`         // "low", "medium", "high"
	FrameCount        int64            `json:"frame_count,omitzero"`        // GIF frame count
	FrameDurationMs   int64            `json:"frame_duration_ms,omitzero"`  // GIF frame duration in milliseconds
	Moderation        string           `json:"moderation,omitzero"`         // "low" or "auto"
	N                 int64            `json:"n,omitzero"`                  // Number of images to return
	OutputCompression float64          `json:"output_compression,omitzero"` // Defaults to 100. Supported with webp or jpeg
	OutputFormat      string           `json:"output_format,omitzero"`      // "png", "jpeg", "webp", "gif", or "svg". Defaults to png.
	PartialImages     int64            `json:"partial_images,omitzero"`     // 0-3 partial images during streaming
	Quality           string           `json:"quality,omitzero"`            // "auto", "low", "medium", "high", "xhigh", "max"; dall-e-3: "hd", "standard"; dall-e-2: "standard"
	ResponseFormat    string           `json:"response_format,omitzero"`    // "url" or "b64_json"; url is valid for 60 minutes; gpt-image models only return b64_json
	SafetyIdentifier  string           `json:"safety_identifier,omitzero"`  // Stable identifier for abuse detection; replaces User
	Size              string           `json:"size,omitzero"`               // "auto", "1024x1024", "1536x1024", "1024x1536", etc.
	Stream            bool             `json:"stream,omitzero"`             // Stream partial image events over SSE
	Style             string           `json:"style,omitzero"`              // dall-e-3: "vivid", "natural"
	Svg               *ImageRequestSVG `json:"svg,omitzero"`                // SVG author configuration
	User              string           `json:"user,omitzero"`               // Deprecated: use SafetyIdentifier
}

// Init initializes the request from the given parameters.
func (i *ImageRequest) Init(msg *genai.Message, model string, opts ...genai.GenOption) error {
	images, err := i.initWithImages(msg, model, opts...)
	if err != nil {
		return err
	}
	if len(images) != 0 {
		return errors.New("only text can be passed as input")
	}
	return nil
}

func (i *ImageRequest) initWithImages(msg *genai.Message, model string, opts ...genai.GenOption) ([]genai.Doc, error) {
	if err := msg.Validate(); err != nil {
		return nil, err
	}
	var images []genai.Doc
	for j := range msg.Requests {
		r := &msg.Requests[j]
		if r.Text != "" {
			continue
		}
		if r.Doc.IsZero() {
			return nil, errors.New("only text and image documents can be passed as input")
		}
		if r.Doc.Src == nil {
			return nil, errors.New("image edits require inline Doc.Src, not URL")
		}
		if !strings.HasPrefix(r.Doc.MIMEType(), "image/") {
			return nil, fmt.Errorf("unsupported document MIME type %q for image edit", r.Doc.MIMEType())
		}
		images = append(images, r.Doc)
	}
	if len(images) > 16 {
		return nil, fmt.Errorf("at most 16 input images are supported, got %d", len(images))
	}
	i.Prompt = msg.String()
	i.Model = model

	// This is unfortunate.
	switch model {
	case "gpt-image-1":
		i.Moderation = "low"
		// Other supported options: Background, OutputFormat, OutputCompression, Quality, Size.
	case "dall-e-3":
		// Other supported options: Size (e.g. 1792x1024).
		i.ResponseFormat = "b64_json"
	case "dall-e-2":
		// We assume dall-e-2 is only used for smoke testing, so use the smallest image.
		i.Size = "256x256"
		// Maximum prompt length is 1000 characters.
		// Since we assume this is only for testing, silently cut it off.
		if len(i.Prompt) > 1000 {
			i.Prompt = i.Prompt[:1000]
		}
		i.ResponseFormat = "b64_json"
	default:
		// Silently pass.
	}
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return nil, err
		}
		switch v := opt.(type) {
		case *GenOptionImage:
			if v.Background != "" {
				i.Background = v.Background
			}
			if v.Quality != "" {
				i.Quality = string(v.Quality)
			}
			if v.OutputFormat != "" {
				i.OutputFormat = string(v.OutputFormat)
			}
			if v.OutputCompression != 0 {
				i.OutputCompression = float64(v.OutputCompression)
			}
			if v.Moderation != "" {
				i.Moderation = string(v.Moderation)
			}
			if v.Complexity != "" {
				i.Complexity = v.Complexity
			}
			if v.SafetyIdentifier != "" {
				i.SafetyIdentifier = v.SafetyIdentifier
			}
			if v.PartialImages != 0 {
				i.PartialImages = v.PartialImages
			}
		case *genai.GenOptionImage:
			if v.Height != 0 && v.Width != 0 {
				i.Size = fmt.Sprintf("%dx%d", v.Width, v.Height)
			}
		default:
			return nil, &base.ErrNotSupported{Options: []string{internal.TypeName(opt)}}
		}
	}
	return images, nil
}

// ImageSVGUsage reports token usage for SVG image generation.
type ImageSVGUsage struct {
	InputTokens     int64  `json:"input_tokens"`
	Model           string `json:"model"`
	OutputTokens    int64  `json:"output_tokens"`
	ReasoningTokens int64  `json:"reasoning_tokens"`
	TotalTokens     int64  `json:"total_tokens"`
}

// ImageInputTokensDetails reports the text and image breakdown of input tokens.
type ImageInputTokensDetails struct {
	TextTokens  int64 `json:"text_tokens"`
	ImageTokens int64 `json:"image_tokens"`
}

// ImageOutputTokensDetails reports the text and image breakdown of output tokens.
type ImageOutputTokensDetails struct {
	TextTokens  int64 `json:"text_tokens"`
	ImageTokens int64 `json:"image_tokens"`
}

// ImageUsage reports token usage for image generation and edit calls.
type ImageUsage struct {
	InputTokens         int64                    `json:"input_tokens"`
	OutputTokens        int64                    `json:"output_tokens"`
	TotalTokens         int64                    `json:"total_tokens"`
	InputTokensDetails  ImageInputTokensDetails  `json:"input_tokens_details"`
	OutputTokensDetails ImageOutputTokensDetails `json:"output_tokens_details"`
}

// ImageResponse is the provider-specific image generation response.
type ImageResponse struct {
	Created          base.TimeS        `json:"created"`
	Model            string            `json:"model,omitzero"`
	Data             []ImageChoiceData `json:"data"`
	Usage            ImageUsage        `json:"usage"`
	Background       string            `json:"background"`                 // "opaque"
	Size             string            `json:"size"`                       // e.g. "1024x1024"
	Quality          string            `json:"quality"`                    // e.g. "medium"
	OutputFormat     string            `json:"output_format"`              // e.g. "png"
	SafetyIdentifier string            `json:"safety_identifier,omitzero"` // Echoed safety identifier
	SvgUsage         *ImageSVGUsage    `json:"svg_usage,omitzero"`         // Present when generating SVG output
}

// ImageStreamEventType identifies an SSE event emitted by image generation or edit streaming.
type ImageStreamEventType string

// Image stream event type values.
const (
	ImageStreamEventGenerationPartial   ImageStreamEventType = "image_generation.partial_image"
	ImageStreamEventGenerationCompleted ImageStreamEventType = "image_generation.completed"
	ImageStreamEventEditPartial         ImageStreamEventType = "image_edit.partial_image"
	ImageStreamEventEditCompleted       ImageStreamEventType = "image_edit.completed"
)

// ImageStreamEvent is an SSE event emitted by /v1/images/generations or /v1/images/edits when stream=true.
type ImageStreamEvent struct {
	Type              ImageStreamEventType `json:"type"`
	B64JSON           []byte               `json:"b64_json"`
	Background        string               `json:"background"`
	CreatedAt         base.TimeS           `json:"created_at"`
	OutputFormat      string               `json:"output_format"`
	PartialImageIndex int64                `json:"partial_image_index,omitzero"`
	Quality           string               `json:"quality"`
	Size              string               `json:"size"`
	SafetyIdentifier  string               `json:"safety_identifier,omitzero"`
	Usage             ImageUsage           `json:"usage,omitzero"`
}

// ImageChoiceData is the data for one image generation choice.
type ImageChoiceData struct {
	EncryptedEditState string `json:"encrypted_edit_state,omitzero"`
	B64JSON            []byte `json:"b64_json"`
	GenerationID       string `json:"generation_id"`
	RevisedPrompt      string `json:"revised_prompt"` // dall-e-3 only
	URL                string `json:"url"`            // Unsupported for gpt-image-1
}

// GenOptionImage defines OpenAI specific options for image generation and edits.
type GenOptionImage struct {
	// Background sets transparency for the generated image background ("auto", "transparent", or "opaque").
	Background Background
	// Quality controls rendering quality ("auto", "low", "medium", "high", "xhigh", "max", "standard", or "hd").
	Quality ImageQuality
	// OutputFormat selects the output image format ("png", "jpeg", "webp", "gif", or "svg").
	OutputFormat ImageOutputFormat
	// OutputCompression sets the compression level (0-100) for webp or jpeg output. Zero uses the server default.
	OutputCompression int64
	// Moderation sets the content-moderation level ("auto" or "low").
	Moderation ImageModeration
	// Complexity controls computation spent planning the image ("low", "medium", or "high").
	Complexity ImageComplexity
	// SafetyIdentifier is a stable end-user identifier for safety monitoring and abuse detection.
	SafetyIdentifier string
	// PartialImages sets the number of partial images (0-3) emitted during streaming.
	PartialImages int64
}

// Validate checks for invalid fields.
func (o *GenOptionImage) Validate() error {
	if err := o.Background.Validate(); err != nil {
		return err
	}
	if err := o.Quality.Validate(); err != nil {
		return err
	}
	if err := o.OutputFormat.Validate(); err != nil {
		return err
	}
	if o.OutputCompression < 0 || o.OutputCompression > 100 {
		return fmt.Errorf("output compression must be between 0 and 100, got %d", o.OutputCompression)
	}
	if err := o.Moderation.Validate(); err != nil {
		return err
	}
	if err := o.Complexity.Validate(); err != nil {
		return err
	}
	if o.PartialImages < 0 || o.PartialImages > 3 {
		return fmt.Errorf("partial images must be between 0 and 3, got %d", o.PartialImages)
	}
	return nil
}

// HasInputWithMimePrefix reports whether the messages include a document whose detected MIME type has the prefix.
func HasInputWithMimePrefix(msgs genai.Messages, prefix string) bool {
	for i := range msgs {
		for j := range msgs[i].Requests {
			if msgs[i].Requests[j].Doc.IsZero() {
				continue
			}
			if strings.HasPrefix(msgs[i].Requests[j].Doc.MIMEType(), prefix) {
				return true
			}
		}
	}
	return false
}

// Model is documented at https://platform.openai.com/docs/api-reference/models/object
//
// Sadly the modalities aren't reported. The only way I can think of to find it at run time is to fetch
// https://platform.openai.com/docs/models/gpt-4o-mini-realtime-preview, find the div containing
// "Modalities:", then extract the modalities from the text.
type Model struct {
	ID           string     `json:"id"`
	Object       string     `json:"object"`
	Created      base.TimeS `json:"created"`
	OwnedBy      string     `json:"owned_by"`
	ShutdownDate string     `json:"shutdown_date"`
}

// GetID implements [genai.Model].
func (m *Model) GetID() string {
	return m.ID
}

func (m *Model) String() string {
	return fmt.Sprintf("%s (%s)", m.ID, m.Created.AsTime().Format("2006-01-02"))
}

// Context implements [genai.Model].
func (m *Model) Context() int64 {
	return 0
}

// ModelsResponse represents the response structure for OpenAI models listing.
type ModelsResponse struct {
	Object  string  `json:"object"` // list
	Data    []Model `json:"data"`
	FirstID string  `json:"first_id,omitzero"`
	LastID  string  `json:"last_id,omitzero"`
	HasMore bool    `json:"has_more,omitzero"`
}

// ToModels converts OpenAI models to [genai.Model] interfaces.
func (r *ModelsResponse) ToModels() []genai.Model {
	models := make([]genai.Model, len(r.Data))
	for i := range r.Data {
		models[i] = &r.Data[i]
	}
	return models
}

// FilePurpose is the intended purpose of an uploaded file.
type FilePurpose string

// Validate checks that the file purpose is a known upload purpose.
func (p FilePurpose) Validate() error {
	switch p {
	case "", FilePurposeAssistants, FilePurposeBatch, FilePurposeEvals, FilePurposeFineTune, FilePurposeUserData, FilePurposeVision:
		return nil
	default:
		return fmt.Errorf("invalid file purpose %q", p)
	}
}

// File purpose values.
const (
	FilePurposeAssistants FilePurpose = "assistants"
	FilePurposeBatch      FilePurpose = "batch"
	FilePurposeEvals      FilePurpose = "evals"
	FilePurposeFineTune   FilePurpose = "fine-tune"
	FilePurposeUserData   FilePurpose = "user_data"
	FilePurposeVision     FilePurpose = "vision"
)

// ListOrder sets the sort order for paginated list endpoints.
type ListOrder string

// Validate checks that the sort order is known.
func (o ListOrder) Validate() error {
	switch o {
	case "", ListOrderAsc, ListOrderDesc:
		return nil
	default:
		return fmt.Errorf("invalid list order %q", o)
	}
}

// List sort order values.
const (
	ListOrderAsc  ListOrder = "asc"
	ListOrderDesc ListOrder = "desc"
)

// ModerationPolicyMode selects how moderation treats flagged content.
type ModerationPolicyMode string

// Moderation policy mode values.
const (
	ModerationPolicyModeBlock ModerationPolicyMode = "block"
	ModerationPolicyModeScore ModerationPolicyMode = "score"
)

// ModerationPolicyRule configures the moderation mode for one direction (input or output).
type ModerationPolicyRule struct {
	Mode ModerationPolicyMode `json:"mode,omitzero"`
}

// ModerationPolicy configures input and output moderation rules.
type ModerationPolicy struct {
	Input  *ModerationPolicyRule `json:"input,omitzero"`
	Output *ModerationPolicyRule `json:"output,omitzero"`
}

// CustomToolFormatType identifies the input format for a custom tool.
type CustomToolFormatType string

// Custom tool format types.
const (
	CustomToolFormatGrammar CustomToolFormatType = "grammar"
	CustomToolFormatText    CustomToolFormatType = "text"
)

// CustomToolGrammarSyntax identifies the syntax of a custom tool grammar.
type CustomToolGrammarSyntax string

// Custom tool grammar syntaxes.
const (
	CustomToolGrammarSyntaxLark  CustomToolGrammarSyntax = "lark"
	CustomToolGrammarSyntaxRegex CustomToolGrammarSyntax = "regex"
)

// FileExpiresAfter configures the expiration policy for an uploaded file.
type FileExpiresAfter struct {
	// Anchor is the timestamp anchor after which the expiration policy applies.
	// Defaults to "created_at" when empty.
	Anchor string `json:"anchor"`
	// Seconds is the lifetime after Anchor, between 3600 (1 hour) and 2592000 (30 days).
	Seconds int64 `json:"seconds"`
}

// Validate checks for invalid fields.
func (e *FileExpiresAfter) Validate() error {
	if e.Anchor != "" && e.Anchor != "created_at" {
		return fmt.Errorf("invalid expires_after anchor %q", e.Anchor)
	}
	if e.Seconds < 3600 || e.Seconds > 2592000 {
		return fmt.Errorf("expires_after seconds must be between 3600 and 2592000, got %d", e.Seconds)
	}
	return nil
}

// FileAddOptions configures [Client.FileAdd].
type FileAddOptions struct {
	// Purpose is the intended purpose of the uploaded file. Defaults to [FilePurposeBatch].
	Purpose FilePurpose
	// ExpiresAfter optionally overrides the file expiration policy.
	ExpiresAfter *FileExpiresAfter
}

// Validate checks for invalid fields.
func (o *FileAddOptions) Validate() error {
	if err := o.Purpose.Validate(); err != nil {
		return err
	}
	if o.ExpiresAfter != nil {
		if err := o.ExpiresAfter.Validate(); err != nil {
			return err
		}
	}
	return nil
}

// FilesListOptions configures [Client.FilesList].
type FilesListOptions struct {
	After   string
	Limit   int64
	Order   ListOrder
	Purpose FilePurpose
}

// Validate checks for invalid query parameters.
func (o *FilesListOptions) Validate() error {
	if o.Limit < 0 || o.Limit > 10000 {
		return fmt.Errorf("limit must be between 0 and 10000, got %d", o.Limit)
	}
	return o.Order.Validate()
}

// File is documented at https://platform.openai.com/docs/api-reference/files/object
type File struct {
	Bytes         int64      `json:"bytes"` // File size
	CreatedAt     base.TimeS `json:"created_at"`
	ExpiresAt     base.TimeS `json:"expires_at"`
	Filename      string     `json:"filename"`
	ID            string     `json:"id"`
	Object        string     `json:"object"`         // "file"
	Purpose       string     `json:"purpose"`        // One of: assistants, assistants_output, batch, batch_output, fine-tune, fine-tune-results, vision, user_data, evals
	Status        string     `json:"status"`         // Deprecated
	StatusDetails string     `json:"status_details"` // Deprecated
}

// GetID implements [genai.Model].
func (f *File) GetID() string {
	return f.ID
}

// GetDisplayName implements [genai.CacheEntry].
func (f *File) GetDisplayName() string {
	return f.Filename
}

// GetExpiry implements [genai.CacheEntry].
func (f *File) GetExpiry() time.Time {
	return f.ExpiresAt.AsTime()
}

// FileDeleteResponse is documented at https://platform.openai.com/docs/api-reference/files/delete
type FileDeleteResponse struct {
	ID      string `json:"id"`
	Object  string `json:"object"` // "file"
	Deleted bool   `json:"deleted"`
}

// FileListResponse is documented at https://platform.openai.com/docs/api-reference/files/list
type FileListResponse struct {
	Data    []File `json:"data"`
	Object  string `json:"object"` // "list"
	FirstID string `json:"first_id,omitzero"`
	LastID  string `json:"last_id,omitzero"`
	HasMore bool   `json:"has_more,omitzero"`
}

// UploadPurpose is the intended purpose of a chunked upload.
type UploadPurpose = FilePurpose

// UploadStatus is the lifecycle status of a chunked upload.
type UploadStatus string

// Upload status values.
const (
	UploadStatusCancelled UploadStatus = "cancelled"
	UploadStatusCompleted UploadStatus = "completed"
	UploadStatusExpired   UploadStatus = "expired"
	UploadStatusPending   UploadStatus = "pending"
)

// UploadCreateRequest is the request body for POST /v1/uploads.
type UploadCreateRequest struct {
	Bytes        int64             `json:"bytes"`
	Filename     string            `json:"filename"`
	MIMEType     string            `json:"mime_type"`
	Purpose      UploadPurpose     `json:"purpose"`
	ExpiresAfter *FileExpiresAfter `json:"expires_after,omitzero"`
}

// Validate checks for invalid fields.
func (r *UploadCreateRequest) Validate() error {
	if r.Bytes <= 0 {
		return fmt.Errorf("bytes must be positive, got %d", r.Bytes)
	}
	if r.Filename == "" {
		return errors.New("filename is required")
	}
	if r.MIMEType == "" {
		return errors.New("mime_type is required")
	}
	if r.Purpose == "" {
		return errors.New("purpose is required")
	}
	if err := r.Purpose.Validate(); err != nil {
		return err
	}
	if r.ExpiresAfter != nil {
		if err := r.ExpiresAfter.Validate(); err != nil {
			return err
		}
	}
	return nil
}

// Upload represents a chunked file upload object returned by /v1/uploads.
type Upload struct {
	ID        string       `json:"id"`
	Bytes     int64        `json:"bytes"`
	CreatedAt base.TimeS   `json:"created_at"`
	ExpiresAt base.TimeS   `json:"expires_at"`
	Filename  string       `json:"filename"`
	Object    string       `json:"object"` // "upload"
	Purpose   string       `json:"purpose"`
	Status    UploadStatus `json:"status"`
	File      *File        `json:"file,omitzero"`
}

// UploadPart represents an uploaded chunk returned by POST /v1/uploads/{id}/parts.
type UploadPart struct {
	ID        string     `json:"id"`
	CreatedAt base.TimeS `json:"created_at"`
	Object    string     `json:"object"` // "upload.part"
	UploadID  string     `json:"upload_id"`
}

// UploadCompleteRequest is the request body for POST /v1/uploads/{id}/complete.
type UploadCompleteRequest struct {
	PartIDs []string `json:"part_ids"`
	MD5     string   `json:"md5,omitzero"`
}

// Validate checks for invalid fields.
func (r *UploadCompleteRequest) Validate() error {
	if len(r.PartIDs) == 0 {
		return errors.New("part_ids is required")
	}
	return nil
}

// BatchExpiresAfter configures expiration for batch output files.
type BatchExpiresAfter struct {
	Anchor  string `json:"anchor"`  // "created_at"
	Seconds int64  `json:"seconds"` // [3600, 2592000]
}

// BatchRequest is documented at https://platform.openai.com/docs/api-reference/batch/create
type BatchRequest struct {
	CompletionWindow   string             `json:"completion_window"`             // Must be "24h"
	Endpoint           string             `json:"endpoint"`                      // One of /v1/responses, /v1/chat/completions, /v1/embeddings, /v1/completions, /v1/moderations, /v1/images/generations, /v1/images/edits
	InputFileID        string             `json:"input_file_id"`                 // File must be JSONL
	Metadata           map[string]string  `json:"metadata,omitzero"`             // Maximum 16 keys of 64 chars, values max 512 chars
	OutputExpiresAfter *BatchExpiresAfter `json:"output_expires_after,omitzero"` // Optional expiration policy for output files
}

// Batch is documented at https://platform.openai.com/docs/api-reference/batch/object
type Batch struct {
	CancelledAt      base.TimeS `json:"cancelled_at"`
	CancellingAt     base.TimeS `json:"cancelling_at"`
	CompletedAt      base.TimeS `json:"completed_at"`
	CompletionWindow string     `json:"completion_window"` // "24h"
	CreatedAt        base.TimeS `json:"created_at"`
	Endpoint         string     `json:"endpoint"`      // Same as [BatchRequest.Endpoint]
	ErrorFileID      string     `json:"error_file_id"` // File ID containing the outputs of requests with errors.
	Errors           struct {
		Object string `json:"object,omitzero"` // "list"
		Data   []struct {
			Code    string `json:"code"`
			Line    int64  `json:"line"`
			Message string `json:"message"`
			Param   string `json:"param"`
		} `json:"data"`
	} `json:"errors"`
	ExpiredAt     base.TimeS        `json:"expired_at"`
	ExpiresAt     base.TimeS        `json:"expires_at"`
	FailedAt      base.TimeS        `json:"failed_at"`
	FinalizingAt  base.TimeS        `json:"finalizing_at"`
	ID            string            `json:"id"`
	InProgressAt  base.TimeS        `json:"in_progress_at"`
	InputFileID   string            `json:"input_file_id"` // Input data
	Metadata      map[string]string `json:"metadata"`
	Model         string            `json:"model,omitzero"`
	Object        string            `json:"object"`         // "batch"
	OutputFileID  string            `json:"output_file_id"` // Output data
	RequestCounts struct {
		Completed int64 `json:"completed"`
		Failed    int64 `json:"failed"`
		Total     int64 `json:"total"`
	} `json:"request_counts"`
	Status string     `json:"status"`         // "completed", "in_progress", "validating", "finalizing"
	Usage  BatchUsage `json:"usage,omitzero"` // Token usage for the batch
}

// BatchUsage represents token usage information for a batch.
type BatchUsage struct {
	InputTokens        int64 `json:"input_tokens"`
	OutputTokens       int64 `json:"output_tokens"`
	TotalTokens        int64 `json:"total_tokens"`
	InputTokensDetails struct {
		CachedTokens int64 `json:"cached_tokens"`
	} `json:"input_tokens_details"`
	OutputTokensDetails struct {
		ReasoningTokens int64 `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
}

// BatchListResponse is documented at https://platform.openai.com/docs/api-reference/batch/list
type BatchListResponse struct {
	Data    []Batch `json:"data"`
	Object  string  `json:"object"` // "list"
	FirstID string  `json:"first_id,omitzero"`
	LastID  string  `json:"last_id,omitzero"`
	HasMore bool    `json:"has_more,omitzero"`
}

// ErrorResponse is the provider-specific error response.
//
//nolint:errname // Preserve the exported provider wire type name.
type ErrorResponse struct {
	ErrorVal ErrorResponseError `json:"error"`
	// Status is the HTTP status a WebSocket error frame reports; it carries no
	// response status of its own.
	Status int `json:"status,omitzero"`
}

func (er *ErrorResponse) Error() string {
	out := ""
	if er.ErrorVal.Type != "" {
		out += er.ErrorVal.Type
	}
	if er.ErrorVal.Code != "" {
		if out != "" {
			out += "/"
		}
		out += er.ErrorVal.Code
	}
	if er.ErrorVal.Status != "" {
		out += fmt.Sprintf("(%s)", er.ErrorVal.Status)
	}
	if er.ErrorVal.Param != "" {
		if out != "" {
			out += " "
		}
		out += fmt.Sprintf("for %q", er.ErrorVal.Param)
	}
	if er.ErrorVal.Message != "" {
		if out != "" {
			out += ": "
		}
		out += er.ErrorVal.Message
	}
	return out
}

// IsAPIError implements [base.ErrAPI].
func (er *ErrorResponse) IsAPIError() bool {
	return true
}

// IsInputValidationError reports whether the API rejected the input payload.
func (er *ErrorResponse) IsInputValidationError() bool {
	return er.ErrorVal.Type == "invalid_request_error" && er.ErrorVal.Code == "validation_error" && er.ErrorVal.Param == "input"
}

// ErrorMisalignmentSteer carries an optional continuation instruction on a
// misalignment policy error.
type ErrorMisalignmentSteer struct {
	Message string `json:"message,omitzero"`
}

// ErrorMisalignment carries structured details on a misalignment policy error.
type ErrorMisalignment struct {
	DetailedExplanation string                  `json:"detailed_explanation,omitzero"`
	ErrorType           string                  `json:"error_type,omitzero"`
	ReviewTarget        string                  `json:"review_target,omitzero"`
	Steer               *ErrorMisalignmentSteer `json:"steer,omitzero"`
}

// ErrorResponseError is the nested error in an error response.
type ErrorResponseError struct {
	Code         string             `json:"code"`
	Message      string             `json:"message"`
	Status       string             `json:"status"`
	Type         string             `json:"type"`
	Param        string             `json:"param"`
	Headers      map[string]string  `json:"headers,omitzero"`
	Misalignment *ErrorMisalignment `json:"misalignment,omitzero"`
}

// EmbeddingInput is the input union accepted by the OpenAI embedding endpoint.
// Exactly one field must be set. Tokens are tokenizer IDs, not text bytes.
//
//nolint:recvcheck // JSON marshaling needs value and pointer method sets.
type EmbeddingInput struct {
	Text           string
	Texts          []string
	Tokens         []int64
	TokenSequences [][]int64
}

// Validate checks for invalid fields.
func (i *EmbeddingInput) Validate() error {
	n := 0
	if i.Text != "" {
		n++
	}
	if i.Texts != nil {
		n++
		if len(i.Texts) == 0 {
			return errors.New("embedding text batch is empty")
		}
		for j, s := range i.Texts {
			if s == "" {
				return fmt.Errorf("embedding text #%d is empty", j)
			}
		}
	}
	if i.Tokens != nil {
		n++
		if len(i.Tokens) == 0 {
			return errors.New("embedding token input is empty")
		}
	}
	if i.TokenSequences != nil {
		n++
		if len(i.TokenSequences) == 0 {
			return errors.New("embedding token batch is empty")
		}
		for j, s := range i.TokenSequences {
			if len(s) == 0 {
				return fmt.Errorf("embedding token sequence #%d is empty", j)
			}
		}
	}
	if n != 1 {
		return errors.New("embedding input must set exactly one of Text, Texts, Tokens or TokenSequences")
	}
	for _, t := range i.Tokens {
		if t < 0 {
			return errors.New("embedding tokens must be nonnegative")
		}
	}
	for _, s := range i.TokenSequences {
		for _, t := range s {
			if t < 0 {
				return errors.New("embedding tokens must be nonnegative")
			}
		}
	}
	return nil
}

// MarshalJSON implements [json.Marshaler].
func (i EmbeddingInput) MarshalJSON() ([]byte, error) { //nolint:gocritic // hugeParam: value receiver preserves JSON encoding of non-addressable inputs.
	if err := i.Validate(); err != nil {
		return nil, err
	}
	switch {
	case i.Text != "":
		return json.Marshal(i.Text, internal.JSONMarshalOptions)
	case i.Texts != nil:
		return json.Marshal(i.Texts, internal.JSONMarshalOptions)
	case i.Tokens != nil:
		return json.Marshal(i.Tokens, internal.JSONMarshalOptions)
	default:
		return json.Marshal(i.TokenSequences, internal.JSONMarshalOptions)
	}
}

// EmbeddingRequest is the native /v1/embeddings request.
// https://developers.openai.com/api/reference/resources/embeddings/methods/create
// Model is explicit and independent of the client's generation model.
type EmbeddingRequest struct {
	Model      string         `json:"model"`
	Input      EmbeddingInput `json:"input"`
	Dimensions int64          `json:"dimensions,omitzero"`
	User       string         `json:"user,omitzero"`
}

// Validate checks for invalid fields.
func (r *EmbeddingRequest) Validate() error {
	if r.Model == "" {
		return errors.New("embedding model is required")
	}
	if r.Dimensions < 0 {
		return errors.New("embedding dimensions must be positive when specified")
	}
	return r.Input.Validate()
}

type embeddingRequest struct {
	EmbeddingRequest

	EncodingFormat string `json:"encoding_format"`
}

// Embedding is an indexed native OpenAI embedding result.
type Embedding struct {
	// EncodingFormat is reported by compatible servers such as llama.cpp.
	EncodingFormat string               `json:"encoding_format,omitzero"`
	Object         string               `json:"object"`
	Index          int64                `json:"index"`
	Embedding      base.EmbeddingVector `json:"embedding"`
}

// EmbeddingUsage reports input token consumption.
type EmbeddingUsage struct {
	PromptTokens int64 `json:"prompt_tokens"`
	TotalTokens  int64 `json:"total_tokens"`
}

// EmbeddingResponse is the native /v1/embeddings response.
type EmbeddingResponse struct {
	Object string         `json:"object"`
	Model  string         `json:"model"`
	Data   []Embedding    `json:"data"`
	Usage  EmbeddingUsage `json:"usage"`
}
