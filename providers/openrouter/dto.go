// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the OpenRouter chat completion API.
//
// These map to the OpenAI-compatible JSON structures documented at
// https://openrouter.ai/docs/api/api-reference/chat/send-chat-completion-request
// Source: https://github.com/OpenRouterTeam/typescript-sdk, commit
// e9bcbede15c7ba35a44746f175a00c0ab25230c0, src/models (reasoning controls).
// Provider sorting: https://github.com/OpenRouterTeam/go-sdk, commit
// 3c03c5e9a4757b0836bcc6e7f95c0f68f60bca36, models/components/providersort.go.

package openrouter

import (
	"bytes"
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
)

// ProviderPreferences configures how OpenRouter selects providers.
type ProviderPreferences struct {
	// Sort prioritizes providers by price, throughput, or latency.
	// Empty preserves OpenRouter's default routing.
	Sort ProviderSort `json:"sort,omitzero"`
	// AllowFallbacks enables automatic failover to other providers.
	AllowFallbacks *bool `json:"allow_fallbacks,omitzero"`
	// RequireParameters routes only to providers supporting all requested parameters.
	RequireParameters bool `json:"require_parameters,omitzero"`
	// DataCollection controls data retention. Use "deny" to restrict to non-collecting providers.
	DataCollection string `json:"data_collection,omitzero"`
	// Order specifies an ordered list of provider names to try.
	Order []string `json:"order,omitzero"`
	// Only restricts requests to these providers only.
	Only []string `json:"only,omitzero"`
	// Ignore blacklists these providers.
	Ignore []string `json:"ignore,omitzero"`
	// Quantizations filters by quantization level (int4, int8, fp8, fp16, bf16, fp32).
	Quantizations []string `json:"quantizations,omitzero"`
	// ZDR enables Zero Data Retention mode.
	ZDR bool `json:"zdr,omitzero"`
	// EnforceDistillableText requires text output compatible with distillation.
	EnforceDistillableText bool `json:"enforce_distillable_text,omitzero"`
}

// Validate checks for invalid fields.
func (p *ProviderPreferences) Validate() error {
	return p.Sort.Validate()
}

// ProviderSort selects how OpenRouter prioritizes providers.
type ProviderSort string

// Validate returns an error for an unsupported provider sorting strategy.
func (s ProviderSort) Validate() error {
	switch s {
	case "", ProviderSortLatency, ProviderSortPrice, ProviderSortThroughput:
		return nil
	default:
		return fmt.Errorf("invalid provider sort %q: must be latency, price, or throughput", s)
	}
}

const (
	// ProviderSortLatency prioritizes the lowest latency.
	ProviderSortLatency ProviderSort = "latency"
	// ProviderSortPrice prioritizes the lowest price.
	ProviderSortPrice ProviderSort = "price"
	// ProviderSortThroughput prioritizes the highest throughput.
	ProviderSortThroughput ProviderSort = "throughput"
)

// ReasoningEffort is OpenRouter's native reasoning effort.
type ReasoningEffort string

// Native reasoning effort levels.
const (
	ReasoningEffortNone    ReasoningEffort = "none"
	ReasoningEffortMinimal ReasoningEffort = "minimal"
	ReasoningEffortLow     ReasoningEffort = "low"
	ReasoningEffortMedium  ReasoningEffort = "medium"
	ReasoningEffortHigh    ReasoningEffort = "high"
	ReasoningEffortXHigh   ReasoningEffort = "xhigh"
	ReasoningEffortMax     ReasoningEffort = "max"
)

// Reasoning configures reasoning/thinking behavior for supported models.
type Reasoning struct {
	// Effort controls how much effort the model spends on reasoning.
	Effort ReasoningEffort `json:"effort,omitzero"`
	// Summary controls whether to include a summary of reasoning ("auto", "concise", "detailed").
	Summary string `json:"summary,omitzero"`
}

// ChatRequest is documented at https://openrouter.ai/docs/api/api-reference/chat/send-chat-completion-request
type ChatRequest struct {
	FrequencyPenalty    float64              `json:"frequency_penalty,omitzero"` // [-2.0, 2.0]
	Logprobs            bool                 `json:"logprobs,omitzero"`
	TopLogprobs         int64                `json:"top_logprobs,omitzero"` // [0, 20]
	MaxTokens           int64                `json:"max_tokens,omitzero"`
	MaxCompletionTokens int64                `json:"max_completion_tokens,omitzero"`
	Messages            []Message            `json:"messages"`
	Model               string               `json:"model"`
	Models              []string             `json:"models,omitzero"`
	Modalities          []string             `json:"modalities,omitzero"`
	PresencePenalty     float64              `json:"presence_penalty,omitzero"` // [-2.0, 2.0]
	ResponseFormat      ResponseFormat       `json:"response_format,omitzero"`
	Reasoning           *Reasoning           `json:"reasoning,omitzero"`
	Route               Route                `json:"route,omitzero"`
	Provider            *ProviderPreferences `json:"provider,omitzero"`
	Seed                int64                `json:"seed,omitzero"`
	Stop                []string             `json:"stop,omitzero"`
	Stream              bool                 `json:"stream"`
	StreamOptions       struct {
		IncludeUsage bool `json:"include_usage,omitzero"`
	} `json:"stream_options,omitzero"`
	Temperature       float64            `json:"temperature,omitzero"` // [0, 2]
	Tools             []Tool             `json:"tools,omitzero"`
	ToolChoice        string             `json:"tool_choice,omitzero"` // "none", "auto", "required"
	ParallelToolCalls *bool              `json:"parallel_tool_calls,omitzero"`
	TopP              float64            `json:"top_p,omitzero"` // [0, 1]
	User              string             `json:"user,omitzero"`
	Metadata          map[string]string  `json:"metadata,omitzero"`
	LogitBias         map[string]float64 `json:"logit_bias,omitzero"`
}

// Init initializes the provider specific completion request with the generic completion request.
func (c *ChatRequest) Init(msgs genai.Messages, model string, opts ...genai.GenOption) error {
	c.Model = model
	if err := msgs.Validate(); err != nil {
		return err
	}
	var errs []error
	var unsupported []string
	sp := ""
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return err
		}
		switch v := opt.(type) {
		case genai.EffortLevel:
			if v != "" {
				if c.Reasoning == nil {
					c.Reasoning = &Reasoning{}
				}
			}
			switch v {
			case "":
			case genai.EffortOff:
				c.Reasoning.Effort = ReasoningEffortNone
			case genai.EffortMinimal:
				c.Reasoning.Effort = ReasoningEffortMinimal
			case genai.EffortLow:
				c.Reasoning.Effort = ReasoningEffortLow
			case genai.EffortMedium:
				c.Reasoning.Effort = ReasoningEffortMedium
			case genai.EffortHigh:
				c.Reasoning.Effort = ReasoningEffortHigh
			case genai.EffortXHigh:
				c.Reasoning.Effort = ReasoningEffortXHigh
			case genai.EffortMax:
				c.Reasoning.Effort = ReasoningEffortMax
			default:
				unsupported = append(unsupported, "EffortLevel")
			}
		case genai.ReasoningOutput:
		case *GenOption:
			c.Models = v.Models
			c.Route = v.Route
			c.Provider = v.Provider
		case *genai.GenOptionText:
			u, err := c.initOptionsText(v)
			unsupported = append(unsupported, u...)
			if err != nil {
				errs = append(errs, err)
			}
			sp = v.SystemPrompt
		case *genai.GenOptionTools:
			if err := c.initOptionsTools(v); err != nil {
				errs = append(errs, err)
			}
		case *genai.GenOptionWeb:
			unsupported = append(unsupported, internal.TypeName(opt))
		case genai.GenOptionSeed:
			c.Seed = int64(v)
		default:
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}

	if sp != "" {
		c.Messages = append(c.Messages, Message{Role: "system", Content: []Content{{Type: ContentText, Text: sp}}})
	}
	for i := range msgs {
		if len(msgs[i].ToolCallResults) > 1 {
			for j := range msgs[i].ToolCallResults {
				msgCopy := msgs[i]
				msgCopy.ToolCallResults = []genai.ToolCallResult{msgs[i].ToolCallResults[j]}
				var newMsg Message
				if err := newMsg.From(&msgCopy); err != nil {
					errs = append(errs, fmt.Errorf("message #%d: tool call results #%d: %w", i, j, err))
				} else {
					c.Messages = append(c.Messages, newMsg)
				}
			}
		} else {
			var newMsg Message
			if err := newMsg.From(&msgs[i]); err != nil {
				errs = append(errs, fmt.Errorf("message #%d: %w", i, err))
			} else {
				c.Messages = append(c.Messages, newMsg)
			}
		}
	}
	if len(unsupported) > 0 && len(errs) == 0 {
		return &base.ErrNotSupported{Options: unsupported}
	}
	return errors.Join(errs...)
}

// SetStream sets the streaming mode.
func (c *ChatRequest) SetStream(stream bool) {
	c.Stream = stream
	c.StreamOptions.IncludeUsage = stream
}

func (c *ChatRequest) initOptionsText(v *genai.GenOptionText) ([]string, error) {
	var unsupported []string
	c.MaxTokens = v.MaxTokens
	c.Temperature = v.Temperature
	c.TopP = v.TopP
	if v.TopK != 0 {
		unsupported = append(unsupported, "GenOptionText.TopK")
	}
	if v.TopLogprobs != 0 {
		c.Logprobs = true
		c.TopLogprobs = v.TopLogprobs
	}
	c.Stop = v.Stop
	if v.DecodeAs != nil {
		c.ResponseFormat.Type = "json_schema"
		s, err := v.DecodeSchema()
		if err != nil {
			return unsupported, err
		}
		c.ResponseFormat.JSONSchema.Name = "response"
		c.ResponseFormat.JSONSchema.Schema = s
		c.ResponseFormat.JSONSchema.Strict = true
	} else if v.ReplyAsJSON {
		c.ResponseFormat.Type = "json_object"
	}
	return unsupported, nil
}

func (c *ChatRequest) initOptionsTools(v *genai.GenOptionTools) error {
	if len(v.Tools) != 0 {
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

// ResponseFormat requests structured output from the model.
type ResponseFormat struct {
	Type       string           `json:"type,omitzero"` // "json_object", "json_schema"
	JSONSchema JSONSchemaFormat `json:"json_schema,omitzero"`
}

// JSONSchemaFormat describes OpenRouter's json_schema response format.
type JSONSchemaFormat struct {
	Name   string           `json:"name,omitzero"`
	Schema genai.JSONSchema `json:"schema,omitzero"`
	Strict bool             `json:"strict,omitzero"`
}

// ReasoningDetail is a structured reasoning step from models that expose chain-of-thought.
//
// Different upstream models use different schemas: OpenAI uses Type+Content,
// Qwen uses Format+Index+Text.
type ReasoningDetail struct {
	ID        *string `json:"id,omitzero"`
	Data      string  `json:"data,omitzero"`
	Summary   string  `json:"summary,omitzero"`
	Signature *string `json:"signature,omitzero"`
	Type      string  `json:"type,omitzero"`    // "text", "summary", etc. (OpenAI format)
	Content   string  `json:"content,omitzero"` // The reasoning text (OpenAI format).
	Format    string  `json:"format,omitzero"`  // "unknown", etc. (Qwen format)
	Index     *int64  `json:"index,omitzero"`   // Segment index (Qwen format).
	Text      string  `json:"text,omitzero"`    // The reasoning text (Qwen format).
}

// Annotation is a provider-specific annotation attached to a message.
type Annotation struct {
	Type        string `json:"type,omitzero"` // "url_citation"
	URLCitation struct {
		StartIndex int64  `json:"start_index,omitzero"`
		EndIndex   int64  `json:"end_index,omitzero"`
		Title      string `json:"title,omitzero"`
		URL        string `json:"url,omitzero"`
	} `json:"url_citation,omitzero"`
}

// Message is the OpenRouter message format, compatible with OpenAI.
type Message struct {
	Role             string            `json:"role"`             // "system", "assistant", "user"
	Name             string            `json:"name,omitzero"`    // Optional sender name.
	Content          Contents          `json:"content,omitzero"` // Content is always returned as a string.
	ToolCalls        []ToolCall        `json:"tool_calls,omitzero"`
	ToolCallID       string            `json:"tool_call_id,omitzero"`
	Refusal          *string           `json:"refusal,omitzero"`
	Reasoning        *string           `json:"reasoning,omitzero"`
	ReasoningDetails []ReasoningDetail `json:"reasoning_details,omitzero"`
	Annotations      []Annotation      `json:"annotations,omitzero"`
}

// From converts from a [genai.Message] to the OpenRouter message format.
//
// Must be called with at most one ToolCallResults.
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
	if len(in.Requests) != 0 {
		m.Content = make(Contents, len(in.Requests))
		for i := range in.Requests {
			if err := m.Content[i].FromRequest(&in.Requests[i]); err != nil {
				return fmt.Errorf("request #%d: %w", i, err)
			}
		}
	}
	if len(in.Replies) != 0 {
		m.Content = make(Contents, 0, len(in.Replies))
		for i := range in.Replies {
			r := &in.Replies[i]
			if len(r.Opaque) != 0 {
				v, ok := r.Opaque["reasoning_details"]
				if !ok || len(r.Opaque) != 1 {
					return fmt.Errorf("reply #%d: field Reply.Opaque not supported", i)
				}
				b, err := json.Marshal(v, internal.JSONMarshalOptions)
				if err != nil {
					return fmt.Errorf("reply #%d: reasoning_details: %w", i, err)
				}
				var details []ReasoningDetail
				if err := json.Unmarshal(b, &details, json.RejectUnknownMembers(true)); err != nil {
					return fmt.Errorf("reply #%d: reasoning_details: %w", i, err)
				}
				m.ReasoningDetails = append(m.ReasoningDetails, details...)
			}
			if r.Reasoning != "" {
				if m.Reasoning == nil {
					m.Reasoning = new(string)
				}
				*m.Reasoning += r.Reasoning
				continue
			}
			if r.Text == "" && r.Doc.IsZero() && r.ToolCall.IsZero() && len(r.Opaque) != 0 {
				continue
			}
			if !in.Replies[i].ToolCall.IsZero() {
				m.ToolCalls = append(m.ToolCalls, ToolCall{})
				if err := m.ToolCalls[len(m.ToolCalls)-1].From(&in.Replies[i].ToolCall); err != nil {
					return fmt.Errorf("reply #%d: %w", i, err)
				}
				continue
			}
			m.Content = append(m.Content, Content{})
			if err := m.Content[len(m.Content)-1].FromReply(&genai.Reply{Text: r.Text, Doc: r.Doc}); err != nil {
				return fmt.Errorf("reply #%d: %w", i, err)
			}
		}
	}
	if len(in.ToolCallResults) != 0 {
		// TODO: Multimodal tool results: ChatToolMessage content accepts ChatContentItems:
		// image_url, input_audio, video_url and file parts (OpenRouter OpenAPI spec).
		// genai.ToolCallResult.Result is a string, so tool results are text only.
		// Map documents here once ToolCallResult can carry them. Every site sharing
		// this gap starts with "TODO: Multimodal tool results".
		m.Content = Contents{{Type: ContentText, Text: in.ToolCallResults[0].Result}}
		m.ToolCallID = in.ToolCallResults[0].ID
	}
	return nil
}

// To converts the OpenRouter message to a [genai.Message].
func (m *Message) To(out *genai.Message) error {
	if len(m.ReasoningDetails) != 0 {
		out.Replies = append(out.Replies, genai.Reply{Opaque: map[string]any{"reasoning_details": m.ReasoningDetails}})
	}
	if m.Reasoning != nil && *m.Reasoning != "" {
		out.Replies = append(out.Replies, genai.Reply{Reasoning: *m.Reasoning})
	}
	for i := range m.Content {
		c := &m.Content[i]
		switch c.Type {
		case ContentText:
			if c.Text == "" {
				return &internal.BadError{Err: errors.New("empty content text")}
			}
			out.Replies = append(out.Replies, genai.Reply{Text: c.Text})
		default:
			return &internal.BadError{Err: fmt.Errorf("implement content type %q", c.Type)}
		}
	}
	for i := range m.ToolCalls {
		out.Replies = append(out.Replies, genai.Reply{})
		m.ToolCalls[i].To(&out.Replies[len(out.Replies)-1].ToolCall)
	}
	return nil
}

// Contents exists to marshal single content text block as a string.
//
// OpenRouter (OpenAI-compatible) requires this for assistant messages.
type Contents []Content

// IsZero reports whether the value is zero.
func (c *Contents) IsZero() bool {
	return len(*c) == 0
}

// MarshalJSON implements [json.Marshaler].
func (c *Contents) MarshalJSON() ([]byte, error) {
	if len(*c) == 0 {
		return []byte("null"), nil
	}
	if len(*c) == 1 && (*c)[0].Type == ContentText {
		return json.Marshal((*c)[0].Text, internal.JSONMarshalOptions)
	}
	return json.Marshal([]Content(*c), internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (c *Contents) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	if bytes.Equal(b, []byte("null")) {
		*c = nil
		return nil
	}
	if err := json.Unmarshal(b, (*[]Content)(c), dec.Options()); err == nil {
		return nil
	} else if internal.IsUnknownJSONField(err) {
		return err
	}
	v := Content{}
	if err := json.Unmarshal(b, &v, dec.Options()); err == nil {
		*c = Contents{v}
		return nil
	} else if internal.IsUnknownJSONField(err) {
		return err
	}
	s := ""
	if err := json.Unmarshal(b, &s, dec.Options()); err != nil {
		return err
	}
	if s != "" {
		*c = Contents{{Type: ContentText, Text: s}}
	} else {
		*c = nil
	}
	return nil
}

// Content is a provider-specific content block.
type Content struct {
	Type ContentType `json:"type,omitzero"`

	// Type == "text"
	Text string `json:"text,omitzero"`

	// Type == "text", "input_audio", "file": cache breakpoints. OpenRouter converts
	// between CacheControl and [PromptCacheBreakpoint] for the serving provider.
	CacheControl          *CacheControl          `json:"cache_control,omitzero"`
	PromptCacheBreakpoint *PromptCacheBreakpoint `json:"prompt_cache_breakpoint,omitzero"`

	// Type == "image_url"
	ImageURL struct {
		Detail string `json:"detail,omitzero"` // "auto", "low", "high", "original"
		URL    string `json:"url,omitzero"`    // URL or base64 encoded image
	} `json:"image_url,omitzero"`

	// Type == "input_audio"
	InputAudio struct {
		Data   string `json:"data,omitzero"`   // Base64 encoded audio.
		Format string `json:"format,omitzero"` // "wav", "mp3", "flac", "m4a", "ogg", "aiff", "aac", "pcm16", "pcm24"; varies by provider.
	} `json:"input_audio,omitzero"`

	// Type == "video_url"
	VideoURL struct {
		URL        string `json:"url,omitzero"`        // URL or data: URL.
		Processing string `json:"processing,omitzero"` // "agentic", "static"
	} `json:"video_url,omitzero"`

	// Type == "file"
	File struct {
		FileData string `json:"file_data,omitzero"` // Base64 data URL or URL.
		FileID   string `json:"file_id,omitzero"`
		Filename string `json:"filename,omitzero"`
	} `json:"file,omitzero"`
}

// FromRequest converts from a genai request.
func (c *Content) FromRequest(in *genai.Request) error {
	if in.Text != "" {
		c.Type = ContentText
		c.Text = in.Text
		return nil
	}
	if !in.Doc.IsZero() {
		mimeType, data, err := in.Doc.Read(10 * 1024 * 1024)
		if err != nil {
			return err
		}
		switch {
		case (in.Doc.URL != "" && mimeType == "") || strings.HasPrefix(mimeType, "image/"):
			c.Type = ContentImageURL
			if in.Doc.URL == "" {
				c.ImageURL.URL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
			} else {
				c.ImageURL.URL = in.Doc.URL
			}
		case strings.HasPrefix(mimeType, "text/"):
			c.Type = ContentText
			if in.Doc.URL != "" {
				return fmt.Errorf("%s documents must be provided inline, not as a URL", mimeType)
			}
			c.Text = string(data)
		default:
			return fmt.Errorf("unsupported mime type %s", mimeType)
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
		mimeType, data, err := in.Doc.Read(10 * 1024 * 1024)
		if err != nil {
			return err
		}
		switch {
		case (in.Doc.URL != "" && mimeType == "") || strings.HasPrefix(mimeType, "image/"):
			c.Type = ContentImageURL
			if in.Doc.URL == "" {
				c.ImageURL.URL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
			} else {
				c.ImageURL.URL = in.Doc.URL
			}
		case strings.HasPrefix(mimeType, "text/"):
			c.Type = ContentText
			if in.Doc.URL != "" {
				return fmt.Errorf("%s documents must be provided inline, not as a URL", mimeType)
			}
			c.Text = string(data)
		default:
			return &internal.BadError{Err: fmt.Errorf("unsupported mime type %s", mimeType)}
		}
		return nil
	}
	return &internal.BadError{Err: errors.New("unknown Reply type")}
}

// CacheControl is an Anthropic-style cache breakpoint on a content part.
type CacheControl struct {
	Type string `json:"type,omitzero"` // "ephemeral"
	TTL  string `json:"ttl,omitzero"`  // "5m", "1h"
}

// PromptCacheBreakpoint is an OpenAI-style cache breakpoint on a content part.
type PromptCacheBreakpoint struct {
	Mode string `json:"mode,omitzero"` // "explicit"
	TTL  string `json:"ttl,omitzero"`  // "30m", "12h"; overrides the request-level TTL.
}

// ContentType is a provider-specific content type.
type ContentType string

// Content type values.
const (
	ContentFile       ContentType = "file"
	ContentImageURL   ContentType = "image_url"
	ContentInputAudio ContentType = "input_audio"
	ContentText       ContentType = "text"
	ContentVideoURL   ContentType = "video_url"
)

// Tool is a provider-specific tool definition.
type Tool struct {
	Type     string `json:"type,omitzero"` // "function"
	Function struct {
		Name        string           `json:"name,omitzero"`
		Description string           `json:"description,omitzero"`
		Parameters  genai.JSONSchema `json:"parameters,omitzero"`
	} `json:"function,omitzero"`
}

// ToolCall is a provider-specific tool call.
type ToolCall struct {
	Index    int64  `json:"index,omitzero"`
	Type     string `json:"type,omitzero"` // "function"
	ID       string `json:"id,omitzero"`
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
	out.Arguments = t.Function.Arguments
}

// CompletionTokensDetails breaks down completion token usage.
type CompletionTokensDetails struct {
	ReasoningTokens          int64 `json:"reasoning_tokens,omitzero"`
	AudioTokens              int64 `json:"audio_tokens,omitzero"`
	AcceptedPredictionTokens int64 `json:"accepted_prediction_tokens,omitzero"`
	RejectedPredictionTokens int64 `json:"rejected_prediction_tokens,omitzero"`
	ImageTokens              int64 `json:"image_tokens,omitzero"`
}

// PromptTokensDetails breaks down prompt token usage.
type PromptTokensDetails struct {
	CachedTokens     int64 `json:"cached_tokens,omitzero"`
	CacheWriteTokens int64 `json:"cache_write_tokens,omitzero"`
	AudioTokens      int64 `json:"audio_tokens,omitzero"`
	VideoTokens      int64 `json:"video_tokens,omitzero"`
}

// CostDetails breaks down cost components.
type CostDetails struct {
	UpstreamInferenceCost            float64 `json:"upstream_inference_cost,omitzero"`
	UpstreamInferencePromptCost      float64 `json:"upstream_inference_prompt_cost,omitzero"`
	UpstreamInferenceCompletionsCost float64 `json:"upstream_inference_completions_cost,omitzero"`
}

// Usage is the provider-specific token usage.
type Usage struct {
	PromptTokens            int64                   `json:"prompt_tokens"`
	CompletionTokens        int64                   `json:"completion_tokens"`
	TotalTokens             int64                   `json:"total_tokens"`
	Cost                    float64                 `json:"cost,omitzero"` // OpenRouter-specific: actual cost in USD.
	CostDetails             CostDetails             `json:"cost_details,omitzero"`
	CompletionTokensDetails CompletionTokensDetails `json:"completion_tokens_details,omitzero"`
	PromptTokensDetails     PromptTokensDetails     `json:"prompt_tokens_details,omitzero"`
	IsByok                  bool                    `json:"is_byok,omitzero"`
}

// To copies the usage into out, leaving the fields it does not report intact.
//
// prompt_tokens includes prompt_tokens_details.cached_tokens and
// cache_write_tokens. When max_tokens truncates the reply, the upstream can
// report reasoning_tokens above completion_tokens: qwen3.5-35b-a3b recordings
// report completion 16, reasoning 22. Reasoning is a subset of the output, so
// cap it.
func (u *Usage) To(out *genai.Usage) {
	out.InputTokens = u.PromptTokens
	out.InputCachedTokens = u.PromptTokensDetails.CachedTokens
	out.InputCacheWriteTokens = u.PromptTokensDetails.CacheWriteTokens
	out.ReasoningTokens = min(u.CompletionTokensDetails.ReasoningTokens, u.CompletionTokens)
	out.OutputTokens = u.CompletionTokens
	out.TotalTokens = u.TotalTokens
	out.Cost = genai.Cost{Total: u.Cost, Currency: "USD"}
}

// Logprobs is the provider-specific log probabilities.
type Logprobs struct {
	Content []TokenLogprob `json:"content"`
	Refusal []TokenLogprob `json:"refusal,omitzero"`
}

// To converts to the genai equivalent.
func (l *Logprobs) To() [][]genai.Logprob {
	if len(l.Content) == 0 {
		return nil
	}
	out := make([][]genai.Logprob, 0, len(l.Content))
	for _, p := range l.Content {
		lp := make([]genai.Logprob, 1, len(p.TopLogprobs)+1)
		lp[0] = genai.Logprob{Text: p.Token, Logprob: p.Logprob}
		for _, tlp := range p.TopLogprobs {
			lp = append(lp, genai.Logprob{Text: tlp.Token, Logprob: tlp.Logprob})
		}
		out = append(out, lp)
	}
	return out
}

// TokenLogprob is a single token's log probability with alternatives.
type TokenLogprob struct {
	Token       string       `json:"token"`
	Logprob     float64      `json:"logprob"`
	Bytes       []int        `json:"bytes"`
	TopLogprobs []TopLogprob `json:"top_logprobs"`
}

// TopLogprob is an alternative token's log probability.
type TopLogprob struct {
	Token   string  `json:"token"`
	Logprob float64 `json:"logprob"`
	Bytes   []int   `json:"bytes"`
}

// InlineError is an upstream error embedded in an otherwise successful response.
type InlineError struct {
	Message  string                    `json:"message,omitzero"`
	Code     jsontext.Value            `json:"code,omitzero"` // Can be string or number.
	Metadata map[string]jsontext.Value `json:"metadata,omitzero"`
}

// ChatResponse is the provider-specific chat completion response.
type ChatResponse struct {
	Choices []struct {
		FinishReason       FinishReason `json:"finish_reason"`
		NativeFinishReason string       `json:"native_finish_reason,omitzero"`
		Index              int64        `json:"index"`
		Message            Message      `json:"message"`
		Logprobs           *Logprobs    `json:"logprobs,omitzero"`
		Error              *InlineError `json:"error,omitzero"`
	} `json:"choices"`
	Created           base.TimeS   `json:"created"`
	ID                string       `json:"id"`
	Model             string       `json:"model"`    // The model that actually served the request.
	Object            string       `json:"object"`   // "chat.completion"
	Provider          string       `json:"provider"` // The provider that served the request.
	Usage             Usage        `json:"usage"`
	ServiceTier       string       `json:"service_tier,omitzero"`
	SystemFingerprint string       `json:"system_fingerprint"`
	Error             *InlineError `json:"error,omitzero"` // Upstream error on partial failure.
	UserID            string       `json:"user_id,omitzero"`
}

// ToResult converts the response to a [genai.Result].
func (c *ChatResponse) ToResult() (genai.Result, error) {
	out := genai.Result{}
	c.Usage.To(&out.Usage)
	out.Usage.ServiceTier = c.ServiceTier
	if c.Error != nil {
		return out, fmt.Errorf("upstream error: %s", c.Error.Message)
	}
	if len(c.Choices) != 1 {
		return out, &internal.BadError{Err: fmt.Errorf("server returned an unexpected number of choices, expected 1, got %d", len(c.Choices))}
	}
	out.Usage.FinishReason = c.Choices[0].FinishReason.ToFinishReason()
	if c.Choices[0].Logprobs != nil {
		out.Logprobs = c.Choices[0].Logprobs.To()
	}
	err := c.Choices[0].Message.To(&out.Message)
	return out, err
}

// FinishReason is a provider-specific finish reason.
type FinishReason string

// ToFinishReason converts to a [genai.FinishReason].
func (f FinishReason) ToFinishReason() genai.FinishReason {
	switch f {
	case "":
		return ""
	case FinishStop:
		return genai.FinishedStop
	case FinishLength:
		return genai.FinishedLength
	case FinishToolCalls:
		return genai.FinishedToolCalls
	case FinishContentFilter:
		return genai.FinishedContentFilter
	case FinishError:
		return genai.FinishReason("error")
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
	FinishError         FinishReason = "error"
)

// ChatStreamChunkResponse is the provider-specific streaming chat chunk.
type ChatStreamChunkResponse struct {
	ID                string     `json:"id"`
	Object            string     `json:"object"`
	Created           base.TimeS `json:"created"`
	Model             string     `json:"model"`
	Provider          string     `json:"provider,omitzero"`
	ServiceTier       string     `json:"service_tier,omitzero"`
	SystemFingerprint string     `json:"system_fingerprint"`
	Choices           []struct {
		Index              int64        `json:"index"`
		Delta              Message      `json:"delta"`
		FinishReason       FinishReason `json:"finish_reason"`
		NativeFinishReason string       `json:"native_finish_reason,omitzero"`
		Logprobs           *Logprobs    `json:"logprobs,omitzero"`
		Error              *InlineError `json:"error,omitzero"`
	} `json:"choices"`
	Usage  Usage        `json:"usage,omitzero"`
	Error  *InlineError `json:"error,omitzero"` // Upstream error on partial failure.
	UserID string       `json:"user_id,omitzero"`
}

// ModelDefaultParameters contains the default sampling parameters for a model.
type ModelDefaultParameters struct {
	Temperature       float64 `json:"temperature,omitzero"`
	TopP              float64 `json:"top_p,omitzero"`
	TopK              float64 `json:"top_k,omitzero"`
	FrequencyPenalty  float64 `json:"frequency_penalty,omitzero"`
	PresencePenalty   float64 `json:"presence_penalty,omitzero"`
	RepetitionPenalty float64 `json:"repetition_penalty,omitzero"`
}

// ModelReasoning contains reasoning capability metadata for a model.
type ModelReasoning struct {
	DefaultEffort     string   `json:"default_effort,omitzero"`
	DefaultEnabled    bool     `json:"default_enabled,omitzero"`
	Mandatory         bool     `json:"mandatory,omitzero"`
	Persistent        bool     `json:"persistent,omitzero"`
	SupportedEfforts  []string `json:"supported_efforts,omitzero"`
	SupportsMaxTokens bool     `json:"supports_max_tokens,omitzero"`
}

// Model is the provider-specific model metadata.
type Model struct {
	ID            string       `json:"id"`
	Name          string       `json:"name"`
	Created       base.TimeS   `json:"created"`
	Description   string       `json:"description"`
	ContextLength int64        `json:"context_length"`
	Pricing       ModelPricing `json:"pricing"`
	Architecture  struct {
		Tokenizer        string   `json:"tokenizer"`
		InstructType     string   `json:"instruct_type"`
		Modality         string   `json:"modality"` // "text->text", "text+image->text", etc.
		InputModalities  []string `json:"input_modalities"`
		OutputModalities []string `json:"output_modalities"`
	} `json:"architecture"`
	TopProvider struct {
		ContextLength       int64 `json:"context_length"`
		MaxCompletionTokens int64 `json:"max_completion_tokens"`
		IsModerated         bool  `json:"is_moderated"`
	} `json:"top_provider"`
	HuggingFaceID       string                  `json:"hugging_face_id,omitzero"`
	IsOpenWeight        bool                    `json:"is_open_weight,omitzero"`
	PerRequestLimits    map[string]base.Unknown `json:"per_request_limits"`
	SupportedParameters []string                `json:"supported_parameters"`
	DefaultParameters   ModelDefaultParameters  `json:"default_parameters"`
	Endpoints           []string                `json:"endpoints"` // Request API paths serving this model.
	Reasoning           ModelReasoning          `json:"reasoning,omitzero"`
	Benchmarks          ModelBenchmarks         `json:"benchmarks,omitzero"`
	CanonicalSlug       string                  `json:"canonical_slug"`
	AliasTarget         ModelAliasTarget        `json:"alias_target,omitzero"`
	KnowledgeCutoff     string                  `json:"knowledge_cutoff,omitzero"`
	ExpirationDate      string                  `json:"expiration_date"`
	Links               ModelLinks              `json:"links,omitzero"` // Provider-specific links
	SupportedVoices     []string                `json:"supported_voices,omitzero"`
}

// GetID implements [genai.Model].
func (m *Model) GetID() string {
	return m.ID
}

// String returns a concise model description including capabilities and pricing.
func (m *Model) String() string {
	id := m.ID
	if m.Created > 1000 {
		id += " (" + m.Created.AsTime().Format("2006-01-02") + ")"
	}
	details := m.Name
	if m.Architecture.Modality != "" {
		if details != "" {
			details += " (" + m.Architecture.Modality + ")"
		} else {
			details = m.Architecture.Modality
		}
	}
	if details != "" {
		id += ": " + details
	}
	ctx := strconv.FormatInt(m.ContextLength, 10)
	if m.TopProvider.MaxCompletionTokens != 0 {
		ctx += "/" + strconv.FormatInt(m.TopProvider.MaxCompletionTokens, 10)
	}
	pricing := ""
	if p := formatModelPrice(m.Pricing.Prompt); p != "" {
		pricing = "; in: " + p
	}
	if p := formatModelPrice(m.Pricing.Completion); p != "" {
		if pricing == "" {
			pricing = "; out: " + p
		} else {
			pricing += " out: " + p
		}
	}
	return fmt.Sprintf("%s Context: %s%s", id, ctx, pricing)
}

// Context implements [genai.Model].
func (m *Model) Context() int64 {
	return m.ContextLength
}

// ModelAliasTarget identifies the canonical model an alias redirects to.
//
// OpenRouter serves "latest" aliases (e.g. "~anthropic/claude-opus-latest") whose
// id starts with "~" and that redirect to a canonical model.
type ModelAliasTarget struct {
	Name string `json:"name,omitzero"`
	Slug string `json:"slug,omitzero"`
}

// ModelBenchmarks contains OpenRouter benchmark metadata for a model.
type ModelBenchmarks struct {
	ArtificialAnalysis ModelArtificialAnalysisBenchmark `json:"artificial_analysis,omitzero"`
	DesignArena        []ModelDesignArenaBenchmark      `json:"design_arena,omitzero"`
}

// ModelArtificialAnalysisBenchmark contains Artificial Analysis scores.
type ModelArtificialAnalysisBenchmark struct {
	IntelligenceIndex         float64 `json:"intelligence_index,omitzero"`
	CodingIndex               float64 `json:"coding_index,omitzero"`
	CodingAgentIndex          float64 `json:"coding_agent_index,omitzero"`
	AgenticIndex              float64 `json:"agentic_index,omitzero"`
	LegalIndex                float64 `json:"legal_index,omitzero"`
	HealthcareAndMedicalIndex float64 `json:"healthcare_and_medical_index,omitzero"`
	EngineeringIndex          float64 `json:"engineering_index,omitzero"`
	CyberIndex                float64 `json:"cyber_index,omitzero"`
	DecisionIndex             float64 `json:"decision_index,omitzero"`
	FinanceAndAccountingIndex float64 `json:"finance_and_accounting_index,omitzero"`
	StrategyAndOpsIndex       float64 `json:"strategy_and_ops_index,omitzero"`
	EconomicsIndex            float64 `json:"economics_index,omitzero"`
	OpennessIndex             float64 `json:"openness_index,omitzero"`
	MultilingualIndex         float64 `json:"multilingual_index,omitzero"`
}

// ModelDesignArenaBenchmark contains Design Arena scores.
type ModelDesignArenaBenchmark struct {
	Arena    string  `json:"arena"`
	Category string  `json:"category"`
	ELO      float64 `json:"elo,omitzero"`
	WinRate  float64 `json:"win_rate,omitzero"`
	Rank     int64   `json:"rank,omitzero"`
}

// ModelLinks contains provider-specific links for a model.
type ModelLinks struct {
	Details string `json:"details,omitzero"`
}

// ModelPricing contains the per-token pricing information.
type ModelPricing struct {
	Prompt            string                 `json:"prompt"`                        // USD per input token.
	Completion        string                 `json:"completion"`                    // USD per output token.
	Audio             string                 `json:"audio,omitzero"`                // USD per audio input token.
	AudioOutput       string                 `json:"audio_output,omitzero"`         // USD per audio output token.
	Discount          float64                `json:"discount,omitzero"`             // Fractional discount applied to prices.
	Image             string                 `json:"image"`                         // USD per input image.
	ImageOutput       string                 `json:"image_output,omitzero"`         // USD per output image.
	ImageToken        string                 `json:"image_token,omitzero"`          // USD per image token.
	InputAudioCache   string                 `json:"input_audio_cache,omitzero"`    // USD per cached audio input token.
	InputCacheRead    string                 `json:"input_cache_read,omitzero"`     // USD per cached input token read.
	InputCacheWrite   string                 `json:"input_cache_write,omitzero"`    // USD per cached input token write.
	InputCacheWrite1h string                 `json:"input_cache_write_1h,omitzero"` // USD per cached input token write (1h).
	InternalReasoning string                 `json:"internal_reasoning,omitzero"`   // USD per reasoning token.
	Overrides         []ModelPricingOverride `json:"overrides,omitzero"`            // Conditional pricing overrides.
	Request           string                 `json:"request"`                       // USD per request.
	WebSearch         string                 `json:"web_search,omitzero"`           // USD per web search.
}

// ModelPricingOverride contains a conditional override of base model pricing.
type ModelPricingOverride struct {
	Audio             string   `json:"audio,omitzero"`
	Completion        string   `json:"completion,omitzero"`
	InputAudioCache   string   `json:"input_audio_cache,omitzero"`
	InputCacheRead    string   `json:"input_cache_read,omitzero"`
	InputCacheWrite   string   `json:"input_cache_write,omitzero"`
	InputCacheWrite1h string   `json:"input_cache_write_1h,omitzero"`
	MinPromptTokens   float64  `json:"min_prompt_tokens,omitzero"`
	Prompt            string   `json:"prompt,omitzero"`
	UTCDays           []string `json:"utc_days,omitzero"`
	UTCEnd            float64  `json:"utc_end,omitzero"`
	UTCStart          float64  `json:"utc_start,omitzero"`
}

// ModelsLinks contains pagination links for a model listing.
type ModelsLinks struct {
	Next string `json:"next"`
}

// ModelsResponse represents the response structure for OpenRouter models listing.
type ModelsResponse struct {
	Data       []Model     `json:"data"`
	Links      ModelsLinks `json:"links"`
	TotalCount int64       `json:"total_count"`
}

// ToModels converts OpenRouter models to [genai.Model] interfaces.
func (r *ModelsResponse) ToModels() []genai.Model {
	models := make([]genai.Model, len(r.Data))
	for i := range r.Data {
		models[i] = &r.Data[i]
	}
	return models
}

// ErrorResponse is the provider-specific error response.
//
//nolint:errname // Preserve the exported provider wire type name.
type ErrorResponse struct {
	ErrorVal struct {
		Message  string                    `json:"message"`
		Type     string                    `json:"type"`
		Code     jsontext.Value            `json:"code"` // Can be string or number.
		Metadata map[string]jsontext.Value `json:"metadata,omitzero"`
	} `json:"error"`
	UserID string `json:"user_id,omitzero"`
}

// Error implements error.
func (er *ErrorResponse) Error() string {
	return fmt.Sprintf("%s (%s): %s", rawMessageString(er.ErrorVal.Code), er.ErrorVal.Type, er.ErrorVal.Message)
}

// IsAPIError implements [base.ErrAPI].
func (er *ErrorResponse) IsAPIError() bool {
	return true
}
func formatModelPrice(s string) string {
	if s == "" {
		return ""
	}
	p, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return s + "$/t"
	}
	return fmt.Sprintf("%.2f$/Mt", p*1_000_000)
}

func rawMessageString(v jsontext.Value) string {
	v = bytes.TrimSpace(v)
	if len(v) == 0 || bytes.Equal(v, []byte("null")) {
		return "<nil>"
	}
	var s string
	if err := json.Unmarshal(v, &s); err == nil {
		return s
	}
	return string(v)
}
