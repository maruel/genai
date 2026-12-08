// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the Alibaba Cloud DashScope OpenAI-compatible chat API.
//
// Request and response structs map to the JSON payloads documented at
// https://docs.qwencloud.com/developer-guides/text-generation/web-search

package alibaba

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

// ChatRequest is the OpenAI-compatible chat completion request with DashScope extensions.
type ChatRequest struct {
	Model          string    `json:"model"`
	Messages       []Message `json:"messages"`
	Stream         bool      `json:"stream"`
	Temperature    float64   `json:"temperature,omitzero"` // [0, 2]
	TopP           float64   `json:"top_p,omitzero"`       // [0, 1]
	TopK           int64     `json:"top_k,omitzero"`       // DashScope extension
	MaxToks        int64     `json:"max_tokens,omitzero"`  // Max output tokens
	Stop           []string  `json:"stop,omitzero"`        // Stop sequences
	ResponseFormat struct {
		Type string `json:"type,omitzero"` // "text", "json_object"
	} `json:"response_format,omitzero"`
	StreamOptions struct {
		IncludeUsage bool `json:"include_usage,omitzero"`
	} `json:"stream_options,omitzero"`
	ToolChoice string `json:"tool_choice,omitzero"` // "none", "auto", "required"
	Tools      []Tool `json:"tools,omitzero"`
	Seed       int64  `json:"seed,omitzero"`
	// DashScope extension: enable web search.
	EnableSearch bool `json:"enable_search,omitzero"`
	// DashScope extension: controls how the model searches the web.
	SearchOptions SearchOptions `json:"search_options,omitzero"`
	// DashScope extension: enable thinking mode. Nil leaves the API default.
	EnableThinking *bool `json:"enable_thinking,omitzero"`
	// DashScope extension: maximum number of reasoning tokens. 0 means no limit.
	ThinkingBudget int64 `json:"thinking_budget,omitzero"`
}

// Init initializes the request from genai types.
func (c *ChatRequest) Init(msgs genai.Messages, model string, opts ...genai.GenOption) error {
	c.Model = model
	c.EnableThinking = new(false)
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
		case *GenOption:
			if v.SearchStrategy != "" {
				c.EnableSearch = true
				c.SearchOptions.Strategy = v.SearchStrategy
			}
		case genai.EffortLevel:
			switch v {
			case "":
			case genai.EffortOff:
				c.EnableThinking = new(false)
			case genai.EffortMinimal, genai.EffortLow:
				c.EnableThinking = new(true)
				c.ThinkingBudget = 1024
			case genai.EffortMedium:
				c.EnableThinking = new(true)
				c.ThinkingBudget = 8192
			case genai.EffortHigh:
				c.EnableThinking = new(true)
				c.ThinkingBudget = 16384
			case genai.EffortXHigh:
				c.EnableThinking = new(true)
				c.ThinkingBudget = 32768
			case genai.EffortMax:
				c.EnableThinking = new(true)
			default:
				unsupported = append(unsupported, "EffortLevel")
			}
		case genai.ReasoningOutput:
		case *genai.GenOptionText:
			c.MaxToks = v.MaxTokens
			c.Temperature = v.Temperature
			c.TopP = v.TopP
			c.TopK = v.TopK
			sp = v.SystemPrompt
			if v.TopLogprobs > 0 {
				unsupported = append(unsupported, "GenOption.TopLogprobs")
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
				for i := range v.Tools {
					if err := c.Tools[i].from(&v.Tools[i]); err != nil {
						errs = append(errs, err)
					}
				}
			}
		case *genai.GenOptionWeb:
			if v.Search {
				c.EnableSearch = true
			}
			if v.Fetch {
				unsupported = append(unsupported, "GenOptionWeb.Fetch")
			}
		case genai.GenOptionSeed:
			c.Seed = int64(v)
		default:
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}

	if sp != "" {
		c.Messages = append(c.Messages, Message{Role: "system", Content: Contents{{Type: ContentText, Text: sp}}})
	}
	for i := range msgs {
		switch {
		case len(msgs[i].ToolCallResults) > 1:
			for j := range msgs[i].ToolCallResults {
				msgCopy := msgs[i]
				msgCopy.ToolCallResults = []genai.ToolCallResult{msgs[i].ToolCallResults[j]}
				var newMsg Message
				if err := newMsg.From(&msgCopy); err != nil {
					errs = append(errs, fmt.Errorf("message #%d, tool call results #%d: %w", i, j, err))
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

// SearchOptions controls Alibaba's server-side web search.
type SearchOptions struct {
	// Strategy controls how aggressively the model searches.
	Strategy SearchStrategy `json:"search_strategy,omitzero"`
}

// IsZero reports whether no search options are set.
func (s SearchOptions) IsZero() bool {
	return s.Strategy == ""
}

// SearchStrategy selects how Alibaba's backend searches the web.
type SearchStrategy string

// Validate ensures the strategy is supported by Alibaba's Chat Completions API.
func (s SearchStrategy) Validate() error {
	switch s {
	case "", SearchStrategyAgent, SearchStrategyAgentMax:
		return nil
	default:
		return fmt.Errorf("unknown web search strategy %q", s)
	}
}

const (
	// SearchStrategyAgent lets the model decide when and how often to search.
	SearchStrategyAgent SearchStrategy = "agent"
	// SearchStrategyAgentMax enables more thorough search and supported full-page reading.
	SearchStrategyAgentMax SearchStrategy = "agent_max"
)

// Message is an OpenAI-compatible message with DashScope extensions.
type Message struct {
	Role             string     `json:"role,omitzero"` // "system", "assistant", "user"
	Name             string     `json:"name,omitzero"`
	Content          Contents   `json:"content,omitzero"`
	ReasoningContent string     `json:"reasoning_content,omitzero"` // Qwen3 thinking mode
	ToolCalls        []ToolCall `json:"tool_calls,omitzero"`
	ToolCallID       string     `json:"tool_call_id,omitzero"`
}

// From converts a [genai.Message]. Must be called with at most one ToolCallResults.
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
			if in.Replies[i].Reasoning != "" {
				// Qwen recommends against passing reasoning back.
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
			if err := m.Content[len(m.Content)-1].FromReply(&in.Replies[i]); err != nil {
				return fmt.Errorf("reply #%d: %w", i, err)
			}
		}
	}
	if len(in.ToolCallResults) != 0 {
		m.Content = Contents{{Type: ContentText, Text: in.ToolCallResults[0].Result}}
		m.ToolCallID = in.ToolCallResults[0].ID
	}
	return nil
}

// To converts to the genai equivalent.
func (m *Message) To(out *genai.Message) error {
	if m.ReasoningContent != "" {
		out.Replies = append(out.Replies, genai.Reply{Reasoning: m.ReasoningContent})
	}
	for _, c := range m.Content {
		switch c.Type {
		case ContentText:
			if c.Text == "" {
				return &internal.BadError{Err: errors.New("empty content text")}
			}
			out.Replies = append(out.Replies, genai.Reply{Text: c.Text})
		case ContentImageURL:
			return &internal.BadError{Err: fmt.Errorf("unsupported output content type %q", c.Type)}
		default:
			return &internal.BadError{Err: fmt.Errorf("unsupported output content type %q", c.Type)}
		}
	}
	for i := range m.ToolCalls {
		out.Replies = append(out.Replies, genai.Reply{})
		m.ToolCalls[i].To(&out.Replies[len(out.Replies)-1].ToolCall)
	}
	return nil
}

// Contents marshals single text blocks as a string for compatibility.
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

// Content is a content block supporting text and image_url types.
type Content struct {
	Type ContentType `json:"type,omitzero"`

	// Type == "text"
	Text string `json:"text,omitzero"`

	// Type == "image_url"
	ImageURL struct {
		URL    string `json:"url,omitzero"`
		Detail string `json:"detail,omitzero"` // "auto", "low", "high"
	} `json:"image_url,omitzero"`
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

// ContentType is a content type discriminator.
type ContentType string

// Content type values.
const (
	ContentText     ContentType = "text"
	ContentImageURL ContentType = "image_url"
)

// Tool is an OpenAI-compatible tool definition.
type Tool struct {
	Type     string `json:"type"` // "function"
	Function struct {
		Name        string           `json:"name,omitzero"`
		Description string           `json:"description,omitzero"`
		Parameters  genai.JSONSchema `json:"parameters,omitzero"`
	} `json:"function"`
}

func (t *Tool) from(d *genai.ToolDef) error {
	t.Type = "function"
	t.Function.Name = d.Name
	t.Function.Description = d.Description
	var err error
	t.Function.Parameters, err = d.GetInputSchema()
	return err
}

// ToolCall is a tool call in a response.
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
	out.Arguments = t.Function.Arguments
}

// ChatResponse is the chat completion response.
type ChatResponse struct {
	ID                string `json:"id"`
	SystemFingerprint string `json:"system_fingerprint"`
	RequestID         string `json:"request_id"` // DashScope-specific
	Choices           []struct {
		FinishReason FinishReason `json:"finish_reason"`
		Index        int64        `json:"index"`
		Message      Message      `json:"message"`
		Logprobs     base.Unknown `json:"logprobs"`
	} `json:"choices"`
	Created int64  `json:"created"`
	Model   string `json:"model"`
	Object  string `json:"object"` // "chat.completion"
	Usage   Usage  `json:"usage"`
}

// ToResult converts to a [genai.Result].
func (c *ChatResponse) ToResult() (genai.Result, error) {
	out := genai.Result{}
	c.Usage.To(&out.Usage)
	if len(c.Choices) != 1 {
		return out, fmt.Errorf("expected 1 choice, got %d", len(c.Choices))
	}
	out.Usage.FinishReason = c.Choices[0].FinishReason.ToFinishReason()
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
	case FinishToolCalls:
		return genai.FinishedToolCalls
	case FinishLength:
		return genai.FinishedLength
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
	FinishToolCalls     FinishReason = "tool_calls"
	FinishLength        FinishReason = "length"
	FinishContentFilter FinishReason = "content_filter"
)

// Usage is the token usage in a response.
type Usage struct {
	CompletionTokens    int64 `json:"completion_tokens"`
	PromptTokens        int64 `json:"prompt_tokens"`
	TotalTokens         int64 `json:"total_tokens"`
	PromptTokensDetails struct {
		CachedTokens int64 `json:"cached_tokens"`
		TextTokens   int64 `json:"text_tokens"`  // VL models
		ImageTokens  int64 `json:"image_tokens"` // VL models
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		ReasoningTokens int64 `json:"reasoning_tokens"`
		TextTokens      int64 `json:"text_tokens"` // VL models
	} `json:"completion_tokens_details"`
}

// To copies the token counts into out, leaving the other fields intact.
//
// prompt_tokens includes prompt_tokens_details.cached_tokens.
func (u *Usage) To(out *genai.Usage) {
	out.InputTokens = u.PromptTokens
	out.InputCachedTokens = u.PromptTokensDetails.CachedTokens
	out.OutputTokens = u.CompletionTokens
}

// ChatStreamChunkResponse is a streaming chat chunk.
type ChatStreamChunkResponse struct {
	ID                string `json:"id"`
	SystemFingerprint string `json:"system_fingerprint"`
	RequestID         string `json:"request_id"` // DashScope-specific
	Object            string `json:"object"`     // "chat.completion.chunk"
	Created           int64  `json:"created"`    // Unix timestamp
	Model             string `json:"model"`
	Choices           []struct {
		Index        int64        `json:"index"`
		Delta        Message      `json:"delta"`
		Logprobs     base.Unknown `json:"logprobs"`
		FinishReason FinishReason `json:"finish_reason"`
	} `json:"choices"`
	Usage Usage `json:"usage"`
}

// Model is a model returned by the DashScope models API.
type Model struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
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
	// DashScope models API does not return context window size.
	return 0
}

// ModelsResponse is the response from the DashScope models listing endpoint.
type ModelsResponse struct {
	Object  string  `json:"object"` // "list"
	Data    []Model `json:"data"`
	FirstID string  `json:"first_id"`
	LastID  string  `json:"last_id"`
	HasMore bool    `json:"has_more"`
}

// ToModels converts to [genai.Model] interfaces.
func (r *ModelsResponse) ToModels() []genai.Model {
	models := make([]genai.Model, len(r.Data))
	for i := range r.Data {
		models[i] = &r.Data[i]
	}
	return models
}

// ErrorResponse is the DashScope error response.
//
//nolint:errname // Preserve the exported provider wire type name.
type ErrorResponse struct {
	ID        string `json:"id"`         // DashScope includes id in error responses
	RequestID string `json:"request_id"` // DashScope-specific
	ErrorVal  struct {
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
