// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the DeepSeek chat completion API.
//
// See https://api-docs.deepseek.com/api/create-chat-completion

package deepseek

import (
	"bytes"
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
)

// ReasoningEffort controls the amount of effort the model puts into reasoning.
type ReasoningEffort string

const (
	// ReasoningEffortLow minimizes reasoning effort.
	ReasoningEffortLow ReasoningEffort = "low"
	// ReasoningEffortHigh is the default effort for regular requests.
	ReasoningEffortHigh ReasoningEffort = "high"
	// ReasoningEffortMax maximizes reasoning quality.
	ReasoningEffortMax ReasoningEffort = "max"
)

// ChatRequest is documented at https://api-docs.deepseek.com/api/create-chat-completion
type ChatRequest struct {
	Model    string    `json:"model"`
	Messages []Message `json:"messages"`
	Stream   bool      `json:"stream"`
	// Thinking controls the switch between thinking and non-thinking mode.
	// Set type to "disabled" for non-thinking mode. Default is "enabled".
	ReasoningEffort ReasoningEffort `json:"reasoning_effort,omitzero"`
	Thinking        struct {
		Type string `json:"type,omitzero"` // "enabled", "disabled"
	} `json:"thinking,omitzero"`
	Temperature    float64 `json:"temperature,omitzero"` // [0, 2]
	MaxToks        int64   `json:"max_tokens,omitzero"`  // Up to 384K for deepseek-flash
	ResponseFormat struct {
		Type string `json:"type,omitzero"` // "text", "json_object"
	} `json:"response_format,omitzero"`
	Stop          []string `json:"stop,omitzero"`
	StreamOptions struct {
		IncludeUsage bool `json:"include_usage,omitzero"`
	} `json:"stream_options,omitzero"`
	TopP       float64 `json:"top_p,omitzero"`       // [0, 1]
	ToolChoice string  `json:"tool_choice,omitzero"` // "none", "auto", "required"
	Tools      []Tool  `json:"tools,omitzero"`
	Logprobs   bool    `json:"logprobs,omitzero"`
	TopLogprob int64   `json:"top_logprobs,omitzero"`
	// UserID is a custom user identifier for rate limit isolation.
	// Allowed charset: [a-zA-Z0-9\-_], max 512 chars.
	// See https://api-docs.deepseek.com/quick_start/rate_limit
	UserID string `json:"user_id,omitzero"`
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
		// https://api-docs.deepseek.com/guides/reasoning_model Soon "reasoning_effort"
		switch v := opt.(type) {
		case genai.EffortLevel:
			switch v {
			case "":
			case genai.EffortOff:
				c.Thinking.Type = "disabled"
			case genai.EffortMinimal, genai.EffortLow:
				c.Thinking.Type = "enabled"
				c.ReasoningEffort = ReasoningEffortLow
			case genai.EffortMedium, genai.EffortHigh, genai.EffortXHigh:
				c.Thinking.Type = "enabled"
				c.ReasoningEffort = ReasoningEffortHigh
			case genai.EffortMax:
				c.Thinking.Type = "enabled"
				c.ReasoningEffort = ReasoningEffortMax
			default:
				unsupported = append(unsupported, "EffortLevel")
			}
		case genai.ReasoningOutput:
		case *genai.GenOptionText:
			c.MaxToks = v.MaxTokens
			c.Temperature = v.Temperature
			c.TopP = v.TopP
			sp = v.SystemPrompt
			if v.TopLogprobs > 0 {
				c.TopLogprob = v.TopLogprobs
				c.Logprobs = true
			}
			if v.TopK != 0 {
				unsupported = append(unsupported, "GenOptionText.TopK")
			}
			c.Stop = v.Stop
			if v.ReplyAsJSON {
				c.ResponseFormat.Type = "json_object"
			}
			if v.DecodeAs != nil {
				errs = append(errs, errors.New("unsupported option DecodeAs"))
			}
		case *genai.GenOptionTools:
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
					c.Tools[i].Function.Strict = true
					s, err := t.GetInputSchema()
					if err != nil {
						errs = append(errs, err)
					}
					c.Tools[i].Function.Parameters = s
				}
			}
		default:
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}

	if sp != "" {
		c.Messages = append(c.Messages, Message{Role: "system", Content: Contents{{Type: ContentText, Text: sp}}})
	}
	for i := range msgs {
		// Split messages into multiple messages as needed.
		switch {
		case len(msgs[i].ToolCallResults) > 1:
			// Handle messages with multiple tool call results by creating multiple messages
			for j := range msgs[i].ToolCallResults {
				// Create a copy of the message with only one tool call result
				msgCopy := msgs[i]
				msgCopy.ToolCallResults = []genai.ToolCallResult{msgs[i].ToolCallResults[j]}
				var newMsg Message
				if err := newMsg.From(&msgCopy); err != nil {
					errs = append(errs, fmt.Errorf("message #%d, tool call results #%d: %w", i, j, err))
				} else {
					c.Messages = append(c.Messages, newMsg)
				}
			}
		case len(msgs[i].Requests) > 1:
			// Handle messages with multiple Request by creating multiple messages
			for j := range msgs[i].Requests {
				// Create a copy of the message with only one request
				msgCopy := msgs[i]
				msgCopy.Requests = []genai.Request{msgs[i].Requests[j]}
				var newMsg Message
				if err := newMsg.From(&msgCopy); err != nil {
					errs = append(errs, fmt.Errorf("message #%d, request #%d: %w", i, j, err))
				} else {
					c.Messages = append(c.Messages, newMsg)
				}
			}
		default:
			var newMsg Message
			if err := newMsg.From(&msgs[i]); err != nil {
				errs = append(errs, fmt.Errorf("message #%d: %w", i, err))
			} else {
				c.Messages = append(c.Messages, newMsg)
			}
		}
	}
	// If we have unsupported features but no other errors, return a structured error.
	if len(unsupported) > 0 && len(errs) == 0 {
		return &base.ErrNotSupported{Options: unsupported}
	}
	return errors.Join(errs...)
}

// SetStream sets the streaming mode.
func (c *ChatRequest) SetStream(stream bool) {
	c.Stream = stream
}

// Message is documented at https://api-docs.deepseek.com/api/create-chat-completion
type Message struct {
	Role             string     `json:"role,omitzero"`    // "system", "assistant", "user"
	Name             string     `json:"name,omitzero"`    // An optional name for the participant. Provides the model information to differentiate between participants of the same role.
	Content          Contents   `json:"content,omitzero"` // Parts only in "user" and "tool" messages.
	Prefix           bool       `json:"prefix,omitzero"`  // Force the model to start its answer by the content of the supplied prefix in this assistant message.
	ReasoningContent string     `json:"reasoning_content,omitzero"`
	ToolCalls        []ToolCall `json:"tool_calls,omitzero"`
	ToolCallID       string     `json:"tool_call_id,omitzero"` // Tool call that this message is responding to, with response in Content field.
}

// From must be called with at most one Request or one ToolCallResults.
func (m *Message) From(in *genai.Message) error {
	if len(in.Requests) > 1 || len(in.ToolCallResults) > 1 {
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
	if m.Role != "tool" {
		// The API reference documents name on system, user and assistant
		// messages only.
		m.Name = in.User
	}
	if len(in.Requests) == 1 {
		m.Content = Contents{{}}
		return m.Content[0].FromRequest(&in.Requests[0])
	}
	// Assistant content is a string.
	var text strings.Builder
	for i := range in.Replies {
		if len(in.Replies[i].Opaque) != 0 {
			return fmt.Errorf("reply #%d: field Reply.Opaque not supported", i)
		}
		switch {
		case in.Replies[i].Text != "":
			text.WriteString(in.Replies[i].Text)
		case !in.Replies[i].Doc.IsZero():
			mimeType, data, err := in.Replies[i].Doc.Read(10 * 1024 * 1024)
			if err != nil {
				return fmt.Errorf("reply #%d: failed to read document: %w", i, err)
			}
			if in.Replies[i].Doc.URL != "" {
				return fmt.Errorf("reply #%d: deepseek doesn't support document content blocks with URLs", i)
			}
			if !strings.HasPrefix(mimeType, "text/") {
				return fmt.Errorf("reply #%d: deepseek only supports text documents, got %s", i, mimeType)
			}
			text.Write(data)
		case in.Replies[i].Reasoning != "":
			// DeepSeek requires reasoning_content to be passed back in
			// multi-turn conversations when thinking mode is enabled.
			// Otherwise the API rejects with "reasoning_content must
			// be passed back to the API".
			m.ReasoningContent += in.Replies[i].Reasoning
		case !in.Replies[i].ToolCall.IsZero():
			m.ToolCalls = append(m.ToolCalls, ToolCall{})
			if err := m.ToolCalls[len(m.ToolCalls)-1].From(&in.Replies[i].ToolCall); err != nil {
				return fmt.Errorf("reply #%d: %w", i, err)
			}
		default:
			return errors.New("unknown Reply type")
		}
	}
	if text.Len() != 0 {
		m.Content = Contents{{Type: ContentText, Text: text.String()}}
	}
	if len(in.ToolCallResults) != 0 {
		// Process only the first tool call result in this method.
		// The Init method handles multiple tool call results by creating multiple messages.
		// TODO: Multimodal tool results: tool message content accepts image_url and
		// file parts, see https://api-docs.deepseek.com/api/create-chat-completion
		// genai.ToolCallResult.Result is a string, so tool results are text only.
		// Map documents here once ToolCallResult can carry them. Every site sharing
		// this gap starts with "TODO: Multimodal tool results".
		m.Content = Contents{{Type: ContentText, Text: in.ToolCallResults[0].Result}}
		m.ToolCallID = in.ToolCallResults[0].ID
	}
	return nil
}

// To converts to the genai equivalent.
func (m *Message) To(out *genai.Message) {
	// Both ReasoningContent and Content can be set on the same reply.
	if m.ReasoningContent != "" {
		out.Replies = append(out.Replies, genai.Reply{Reasoning: m.ReasoningContent})
	}
	if t := m.Content.Text(); t != "" {
		out.Replies = append(out.Replies, genai.Reply{Text: t})
	}
	for i := range m.ToolCalls {
		out.Replies = append(out.Replies, genai.Reply{})
		m.ToolCalls[i].To(&out.Replies[len(out.Replies)-1].ToolCall)
	}
}

// Contents is a message content: a string, or content parts in "user" and
// "tool" messages. Responses always hold a string.
type Contents []Content

// IsZero reports whether the value is zero.
func (c *Contents) IsZero() bool {
	return len(*c) == 0
}

// Text returns the concatenated text parts.
func (c *Contents) Text() string {
	if len(*c) == 1 {
		return (*c)[0].Text
	}
	var b strings.Builder
	for i := range *c {
		b.WriteString((*c)[i].Text)
	}
	return b.String()
}

// MarshalJSON implements [json.Marshaler]. A single text part is sent as a
// string, the only form "system" and "assistant" messages accept.
func (c *Contents) MarshalJSON() ([]byte, error) {
	if len(*c) == 1 && (*c)[0].Type == ContentText {
		return json.Marshal((*c)[0].Text, internal.JSONMarshalOptions)
	}
	return json.Marshal([]Content(*c), internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (c *Contents) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, err := dec.ReadValue()
	if err != nil {
		return err
	}
	switch {
	case bytes.Equal(b, []byte("null")):
		*c = nil
		return nil
	case b.Kind() == '[':
		return json.Unmarshal(b, (*[]Content)(c), dec.Options())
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

// Content is a content part, documented at
// https://api-docs.deepseek.com/api/create-chat-completion
type Content struct {
	Type ContentType `json:"type,omitzero"`

	// Type == [ContentText]
	Text string `json:"text,omitzero"`

	// Type == [ContentImageURL]
	ImageURL struct {
		URL    string `json:"url,omitzero"`    // http(s) URL up to 8192 characters, or base64 data URL.
		Detail string `json:"detail,omitzero"` // "low", "high", "original", "auto"
	} `json:"image_url,omitzero"`

	// Type == [ContentFile]: exactly one of FileID or FileData.
	FileID   string `json:"file_id,omitzero"`   // From the Files API, "file-api-...".
	FileData string `json:"file_data,omitzero"` // Base64 data URL.
	Filename string `json:"filename,omitzero"`  // Only with FileData.
}

// FromRequest converts from a genai request.
func (c *Content) FromRequest(in *genai.Request) error {
	if in.Text != "" {
		c.Type = ContentText
		c.Text = in.Text
		return nil
	}
	if in.Doc.IsZero() {
		return errors.New("unknown Request type")
	}
	mimeType, data, err := in.Doc.Read(10 * 1024 * 1024)
	if err != nil {
		return fmt.Errorf("failed to read document: %w", err)
	}
	switch {
	case (in.Doc.URL != "" && mimeType == "") || strings.HasPrefix(mimeType, "image/"):
		c.Type = ContentImageURL
		if in.Doc.URL != "" {
			c.ImageURL.URL = in.Doc.URL
		} else {
			c.ImageURL.URL = "data:" + mimeType + ";base64," + base64.StdEncoding.EncodeToString(data)
		}
	case strings.HasPrefix(mimeType, "text/"):
		if in.Doc.URL != "" {
			return fmt.Errorf("%s documents must be provided inline, not as a URL", mimeType)
		}
		c.Type = ContentText
		c.Text = string(data)
	default:
		// TODO: Build ContentFile parts. The API reference describes file_data as
		// an image data URL and file_id as a Files API upload, so whether a PDF
		// or other document is accepted is unverified. Probe it with the smoke
		// Document-pdf-Inline test and map application/pdf here if it passes.
		return fmt.Errorf("deepseek only supports text and image documents, got %s", mimeType)
	}
	return nil
}

// ContentType is a content part type.
type ContentType string

// Content part types.
const (
	ContentFile     ContentType = "file"
	ContentImageURL ContentType = "image_url"
	ContentText     ContentType = "text"
)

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
	Type     string `json:"type"` // "function"
	Function struct {
		Name        string           `json:"name,omitzero"`
		Description string           `json:"description,omitzero"`
		Parameters  genai.JSONSchema `json:"parameters,omitzero"`
		Strict      bool             `json:"strict,omitzero"` // Beta: strict JSON schema validation
	} `json:"function"`
}

// ChatResponse is the provider-specific chat completion response.
type ChatResponse struct {
	ID      string `json:"id"`
	Choices []struct {
		FinishReason FinishReason `json:"finish_reason"`
		Index        int64        `json:"index"`
		Message      Message      `json:"message"`
		Logprobs     Logprobs     `json:"logprobs"`
	} `json:"choices"`
	Created           int64  `json:"created"` // Unix timestamp
	Model             string `json:"model"`
	SystemFingerPrint string `json:"system_fingerprint"`
	Object            string `json:"object"` // chat.completion
	Usage             Usage  `json:"usage"`
}

// ToResult converts the response to a [genai.Result].
func (c *ChatResponse) ToResult() (genai.Result, error) {
	out := genai.Result{}
	c.Usage.To(&out.Usage)
	if !internal.BeLenient {
		if err := c.Usage.Validate(); err != nil {
			return out, err
		}
	}
	if len(c.Choices) != 1 {
		return out, fmt.Errorf("expected 1 choice, got %#v", c.Choices)
	}
	out.Usage.FinishReason = c.Choices[0].FinishReason.ToFinishReason()
	c.Choices[0].Message.To(&out.Message)
	out.Logprobs = c.Choices[0].Logprobs.To()
	return out, nil
}

// FinishReason is a provider-specific finish reason.
type FinishReason string

// ToFinishReason converts to a [genai.FinishReason].
func (f FinishReason) ToFinishReason() genai.FinishReason {
	switch f {
	case FinishStop:
		return genai.FinishedStop
	case FinishToolCalls:
		return genai.FinishedToolCalls
	case FinishLength:
		return genai.FinishedLength
	case FinishContentFilter:
		return genai.FinishedContentFilter
	case FinishInsufficient:
		if !internal.BeLenient {
			panic(f)
		}
		return genai.FinishReason(f)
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
	FinishToolCalls     FinishReason = "tool_calls"
	FinishLength        FinishReason = "length"
	FinishContentFilter FinishReason = "content_filter"
	FinishInsufficient  FinishReason = "insufficient_system_resource"
)

// Usage is the provider-specific token usage.
type Usage struct {
	CompletionTokens      int64 `json:"completion_tokens"`
	PromptTokens          int64 `json:"prompt_tokens"`
	PromptCacheHitTokens  int64 `json:"prompt_cache_hit_tokens"`
	PromptCacheMissTokens int64 `json:"prompt_cache_miss_tokens"`
	TotalTokens           int64 `json:"total_tokens"`
	PromptTokensDetails   struct {
		CachedTokens int64 `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	ChatTokensDetails struct {
		ReasoningTokens int64 `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
}

// To copies the token counts into out, leaving the other fields intact.
//
// prompt_tokens = prompt_cache_hit_tokens + prompt_cache_miss_tokens.
func (u *Usage) To(out *genai.Usage) {
	out.InputTokens = u.PromptTokens
	out.InputCachedTokens = u.PromptCacheHitTokens
	out.ReasoningTokens = u.ChatTokensDetails.ReasoningTokens
	out.OutputTokens = u.CompletionTokens
}

// Validate verifies that the cache hits and misses partition the prompt.
// [genai.Usage.InputCacheMissTokens] derives the misses from this invariant.
func (u *Usage) Validate() error {
	if u.PromptCacheHitTokens+u.PromptCacheMissTokens != u.PromptTokens {
		return fmt.Errorf("prompt_cache_hit_tokens %d + prompt_cache_miss_tokens %d != prompt_tokens %d",
			u.PromptCacheHitTokens, u.PromptCacheMissTokens, u.PromptTokens)
	}
	return nil
}

// Logprobs is the provider-specific log probabilities.
type Logprobs struct {
	Content          []LogprobEntry `json:"content,omitzero"`
	ReasoningContent []LogprobEntry `json:"reasoning_content,omitzero"`
}

// To converts to the genai equivalent.
func (l *Logprobs) To() [][]genai.Logprob {
	if len(l.Content) == 0 {
		// TODO: Handle ReasoningContent logprobs.
		return nil
	}
	out := make([][]genai.Logprob, 0, len(l.Content))
	for _, c := range l.Content {
		lp := make([]genai.Logprob, 1, len(c.TopLogprobs)+1)
		// Intentionally discard Bytes.
		lp[0] = genai.Logprob{Text: c.Token, Logprob: c.Logprob}
		for _, tlp := range c.TopLogprobs {
			lp = append(lp, genai.Logprob{Text: tlp.Token, Logprob: tlp.Logprob})
		}
		out = append(out, lp)
	}
	return out
}

// LogprobEntry is a single log probability entry.
type LogprobEntry struct {
	Token       string       `json:"token"`
	Bytes       []base.Uint8 `json:"bytes"`
	Logprob     float64      `json:"logprob"`
	TopLogprobs []struct {
		Token   string       `json:"token"`
		Bytes   []base.Uint8 `json:"bytes"`
		Logprob float64      `json:"logprob"`
	} `json:"top_logprobs"`
}

// ChatStreamChunkResponse is the provider-specific streaming chat chunk.
type ChatStreamChunkResponse struct {
	ID                string `json:"id"`
	Object            string `json:"object"`  // chat.completion.chunk
	Created           int64  `json:"created"` // Unix timestamp
	Model             string `json:"model"`
	SystemFingerprint string `json:"system_fingerprint"`
	Choices           []struct {
		Index        int64        `json:"index"`
		Delta        Message      `json:"delta"`
		Logprobs     Logprobs     `json:"logprobs"`
		FinishReason FinishReason `json:"finish_reason"`
	} `json:"choices"`
	Usage Usage `json:"usage"`
}

// EffortConfig controls the reasoning effort configuration for a model.
type EffortConfig struct {
	DefaultLevel    string   `json:"default_level,omitzero"`
	SupportedLevels []string `json:"supported_levels,omitzero"`
}

// AnthropicMessagesConfig describes the anthropic messages capability.
type AnthropicMessagesConfig struct {
	SystemPromptUpdate string `json:"system_prompt_update,omitzero"`
	ToolUpdate         string `json:"tool_update,omitzero"`
}

// APICapabilities describes the API capabilities of a model.
type APICapabilities struct {
	AnthropicMessages AnthropicMessagesConfig `json:"anthropic_messages,omitzero"`
}

// ClientBadge describes a model badge shown by a client.
type ClientBadge struct {
	Text string `json:"text,omitzero"`
	Tone string `json:"tone,omitzero"`
}

// ClientMetadata describes model presentation for a client.
type ClientMetadata struct {
	Badge ClientBadge `json:"badge,omitzero"`
}

// Model is the provider-specific model metadata.
type Model struct {
	ID               string                    `json:"id"`
	Object           string                    `json:"object"` // model
	OwnedBy          string                    `json:"owned_by"`
	Name             string                    `json:"name,omitzero"`
	InputModalities  []string                  `json:"input_modalities,omitzero"`
	OutputModalities []string                  `json:"output_modalities,omitzero"`
	ContextWindow    int64                     `json:"context_window,omitzero"`
	MaxOutputTokens  int64                     `json:"max_output_tokens,omitzero"`
	Effort           EffortConfig              `json:"effort,omitzero"`
	APICapabilities  APICapabilities           `json:"api_capabilities,omitzero"`
	ClientMetadata   map[string]ClientMetadata `json:"client_metadata,omitzero"`
}

// GetID implements [genai.Model].
func (m *Model) GetID() string {
	return m.ID
}

func (m *Model) String() string {
	return m.ID
}

// Context implements [genai.Model].
func (m *Model) Context() int64 {
	return m.ContextWindow
}

// ModelsResponse represents the response structure for DeepSeek models listing.
type ModelsResponse struct {
	Object string  `json:"object"` // list
	Data   []Model `json:"data"`
}

// ToModels converts DeepSeek models to [genai.Model] interfaces.
func (r *ModelsResponse) ToModels() []genai.Model {
	models := make([]genai.Model, len(r.Data))
	for i := range r.Data {
		models[i] = &r.Data[i]
	}
	return models
}

// ErrorResponse is the provider-specific error response.
//
//nolint:errname // Preserve the exported API and provider wire type name.
type ErrorResponse struct {
	// Type  string `json:"type"`
	ErrorVal struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Param   string `json:"param"`
		Code    string `json:"code"`
	} `json:"error"`
}

func (er *ErrorResponse) Error() string {
	return fmt.Sprintf("%s: %s", er.ErrorVal.Type, er.ErrorVal.Message)
}

// IsAPIError implements [base.ErrAPI].
func (er *ErrorResponse) IsAPIError() bool {
	return true
}
