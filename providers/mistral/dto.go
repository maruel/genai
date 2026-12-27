// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the Mistral chat completions API.
//
// Documented at https://docs.mistral.ai/api/#tag/chat/operation/chat_completion_v1_chat_completions_post

package mistral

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

// ReasoningEffort controls native Mistral reasoning effort.
// Source: mistralai/client-python models/reasoningeffort.py, d3da3bd.
type ReasoningEffort string

// Native reasoning effort values.
const (
	ReasoningEffortNone    ReasoningEffort = "none"
	ReasoningEffortMinimal ReasoningEffort = "minimal"
	ReasoningEffortLow     ReasoningEffort = "low"
	ReasoningEffortMedium  ReasoningEffort = "medium"
	ReasoningEffortHigh    ReasoningEffort = "high"
	ReasoningEffortXHigh   ReasoningEffort = "xhigh"
	ReasoningEffortMax     ReasoningEffort = "max"
)

// ChatRequest is documented at https://docs.mistral.ai/api/#tag/chat/operation/chat_completion_v1_chat_completions_post
type ChatRequest struct {
	Model           string          `json:"model"`
	ReasoningEffort ReasoningEffort `json:"reasoning_effort,omitzero"`
	Temperature     float64         `json:"temperature,omitzero"` // [0, 2]
	TopP            float64         `json:"top_p,omitzero"`       // [0, 1]
	MaxTokens       int64           `json:"max_tokens,omitzero"`
	Stream          bool            `json:"stream"`
	Stop            []string        `json:"stop,omitzero"` // keywords to stop completion
	RandomSeed      int64           `json:"random_seed,omitzero"`
	Messages        []Message       `json:"messages"`
	ResponseFormat  struct {
		Type       string `json:"type,omitzero"` // "text", "json_object", "json_schema"
		JSONSchema struct {
			Name        string           `json:"name,omitzero"`
			Description string           `json:"description,omitzero"`
			Strict      bool             `json:"strict,omitzero"`
			Schema      genai.JSONSchema `json:"schema,omitzero"`
		} `json:"json_schema,omitzero"`
	} `json:"response_format,omitzero"`
	Tools []Tool `json:"tools,omitzero"`
	// Alternative when forcing a specific function. This can probably be achieved
	// by providing a single tool and ToolChoice == "required".
	// ToolChoice struct {
	// 	Type     string `json:"type,omitzero"` // "function"
	// 	Function struct {
	// 		Name string `json:"name,omitzero"`
	// 	} `json:"function,omitzero"`
	// } `json:"tool_choice,omitzero"`
	ToolChoice       string  `json:"tool_choice,omitzero"`       // "auto", "none", "any", "required"
	PresencePenalty  float64 `json:"presence_penalty,omitzero"`  // [-2.0, 2.0]
	FrequencyPenalty float64 `json:"frequency_penalty,omitzero"` // [-2.0, 2.0]
	N                int64   `json:"n,omitzero"`                 // Number of choices; input tokens are only billed once
	Prediction       struct {
		// Enable users to specify expected results, optimizing response times by
		// leveraging known or predictable content. This approach is especially
		// effective for updating text documents or code files with minimal
		// changes, reducing latency while maintaining high-quality results.
		Type    string `json:"type,omitzero"` // "content"
		Content string `json:"content,omitzero"`
	} `json:"prediction,omitzero"`
	ParallelToolCalls bool   `json:"parallel_tool_calls,omitzero"` // defaults to true anyway
	PromptMode        string `json:"prompt_mode,omitzero"`         // "reasoning"
	SafePrompt        bool   `json:"safe_prompt,omitzero"`         // Injects a safety prompt

	// See https://docs.mistral.ai/capabilities/document/
	DocumentImageLimit int64 `json:"document_image_limit,omitzero"`
	DocumentPageLimit  int64 `json:"document_page_limit,omitzero"`
	IncludeImageBase64 bool  `json:"include_image_base64,omitzero"`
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
			switch v {
			case "":
			case genai.EffortOff:
				c.ReasoningEffort = ReasoningEffortNone
			case genai.EffortMinimal:
				c.ReasoningEffort = ReasoningEffortMinimal
			case genai.EffortLow:
				c.ReasoningEffort = ReasoningEffortLow
			case genai.EffortMedium:
				c.ReasoningEffort = ReasoningEffortMedium
			case genai.EffortHigh:
				c.ReasoningEffort = ReasoningEffortHigh
			case genai.EffortXHigh:
				c.ReasoningEffort = ReasoningEffortXHigh
			case genai.EffortMax:
				c.ReasoningEffort = ReasoningEffortMax
			default:
				unsupported = append(unsupported, "EffortLevel")
			}
			if v != "" {
				switch {
				case strings.HasPrefix(model, "mistral-small"), strings.HasPrefix(model, "mistral-medium"):
					if v != genai.EffortOff {
						c.ReasoningEffort = ReasoningEffortHigh
					}
				case strings.HasPrefix(model, "mistral-large"):
					switch v {
					case genai.EffortOff, genai.EffortMinimal, genai.EffortLow:
						c.ReasoningEffort = ReasoningEffortLow
					case genai.EffortMedium:
						c.ReasoningEffort = ReasoningEffortMedium
					case genai.EffortHigh, genai.EffortXHigh, genai.EffortMax:
						c.ReasoningEffort = ReasoningEffortHigh
					}
				case strings.Contains(model, "glm-5-3"), strings.Contains(model, "glm-5.3"):
					switch v {
					case genai.EffortOff, genai.EffortMinimal, genai.EffortLow:
						c.ReasoningEffort = ReasoningEffortLow
					case genai.EffortMedium, genai.EffortHigh:
						c.ReasoningEffort = ReasoningEffortHigh
					case genai.EffortXHigh, genai.EffortMax:
						c.ReasoningEffort = ReasoningEffortMax
					}
				}
			}
		case genai.ReasoningOutput:
		case *genai.GenOptionText:
			c.MaxTokens = v.MaxTokens
			c.Temperature = v.Temperature
			c.TopP = v.TopP
			sp = v.SystemPrompt
			if v.TopK != 0 {
				unsupported = append(unsupported, "GenOptionText.TopK")
			}
			if v.TopLogprobs > 0 {
				unsupported = append(unsupported, "GenOptionText.TopLogprobs")
			}
			c.Stop = v.Stop
			if v.DecodeAs != nil {
				c.ResponseFormat.Type = "json_schema"
				// Mistral requires a name.
				c.ResponseFormat.JSONSchema.Name = "response"
				c.ResponseFormat.JSONSchema.Strict = true
				s, err := v.DecodeSchema()
				if err != nil {
					errs = append(errs, err)
				} else {
					c.ResponseFormat.JSONSchema.Schema = s
				}
			} else if v.ReplyAsJSON {
				c.ResponseFormat.Type = "json_object"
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
					s, err := t.GetInputSchema()
					if err != nil {
						errs = append(errs, err)
					}
					c.Tools[i].Function.Parameters = s
					// This costs a lot more.
					c.Tools[i].Function.Strict = true
				}
			}
		// GenOptionWeb is not supported. Web search is only available via the Agents API, not chat completions.
		// https://docs.mistral.ai/agents/tools/built-in/websearch
		case genai.GenOptionSeed:
			c.RandomSeed = int64(v)
		default:
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}

	if sp != "" {
		c.Messages = append(c.Messages, Message{Role: "system", Content: []Content{{Type: ContentText, Text: sp}}})
	}
	for i := range msgs {
		if len(msgs[i].ToolCallResults) > 1 {
			// Handle messages with multiple tool call results by creating multiple messages
			for j := range msgs[i].ToolCallResults {
				// Create a copy of the message with only one tool call result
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

// Message is documented at https://docs.mistral.ai/api/#tag/chat/operation/chat_completion_v1_chat_completions_post
//
// See the python implementation at
// https://github.com/mistralai/mistral-common/blob/main/src/mistral_common/protocol/instruct/messages.py
type Message struct {
	Role       string     `json:"role"`             // "system", "assistant", "user", "tool"
	Content    []Content  `json:"content,omitzero"` // For system and assistant, must be at most a single string.
	Prefix     bool       `json:"prefix,omitzero"`  // Whether the message is a prefix
	ToolCalls  []ToolCall `json:"tool_calls,omitzero"`
	ToolCallID string     `json:"tool_call_id,omitzero"`
	Name       string     `json:"name,omitzero"`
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
	if len(in.Requests) != 0 {
		m.Content = make([]Content, len(in.Requests))
		for i := range in.Requests {
			if err := m.Content[i].FromRequest(&in.Requests[i]); err != nil {
				return fmt.Errorf("request #%d: %w", i, err)
			}
		}
	}
	if len(in.Replies) != 0 {
		for i := range in.Replies {
			if !in.Replies[i].ToolCall.IsZero() {
				m.ToolCalls = append(m.ToolCalls, ToolCall{})
				if err := m.ToolCalls[len(m.ToolCalls)-1].From(&in.Replies[i].ToolCall); err != nil {
					return fmt.Errorf("reply #%d: %w", i, err)
				}
				continue
			}
			// Mistral encodes content before tool_calls; the separate arrays cannot express interleaving.
			// https://github.com/mistralai/mistral-common/blob/main/src/mistral_common/tokens/tokenizers/instruct.py
			if len(m.ToolCalls) != 0 {
				return fmt.Errorf("reply #%d: mistral cannot represent content after a tool call in the same assistant message", i)
			}
			m.Content = append(m.Content, Content{})
			if err := m.Content[len(m.Content)-1].FromReply(&in.Replies[i]); err != nil {
				return fmt.Errorf("reply #%d: %w", i, err)
			}
		}
	}
	if len(in.ToolCallResults) != 0 {
		// Process only the first tool call result in this method.
		// The Init method handles multiple tool call results by creating multiple messages.
		m.ToolCallID = in.ToolCallResults[0].ID
		m.Name = in.ToolCallResults[0].Name
		// TODO: Multimodal tool results: ToolMessage content accepts ContentChunk:
		// image_url, document_url, file and input_audio chunks (mistralai/client-python
		// models/toolmessage.py at 5af31d9b22a1).
		// genai.ToolCallResult.Result is a string, so tool results are text only.
		// Map documents here once ToolCallResult can carry them. Every site sharing
		// this gap starts with "TODO: Multimodal tool results".
		m.Content = []Content{{Type: ContentText, Text: in.ToolCallResults[0].Result}}
	}
	return nil
}

// Content is a piece of information sent back and forth.
//
// Only the user can send non-textual information.
type Content struct {
	Type ContentType `json:"type"`

	// Type == [ContentThinking].
	Thinking  []ThinkingContent `json:"thinking,omitzero"`
	Signature string            `json:"signature,omitzero"`
	Closed    *bool             `json:"closed,omitzero"`

	// Type == [ContentText].
	Text string `json:"text,omitzero"`

	// Type == [ContentImageURL].
	ImageURL struct {
		URL    string `json:"url,omitzero"`    // Can be inline.
		Detail string `json:"detail,omitzero"` // undocumented, likely "auto" like OpenAI
	} `json:"image_url,omitzero"`
	ModelConfig base.Unknown `json:"model_config,omitzero"`

	// Type == [ContentDocumentURL].
	DocumentURL  string `json:"document_url,omitzero"`
	DocumentName string `json:"document_name,omitzero"`

	// Type == [ContentReference].
	ReferenceIDs []int64 `json:"reference_ids,omitzero"`

	// Type == [ContentInputAudio].
	InputAudio []byte `json:"input_audio,omitzero"`
}

// ToReply converts a text or reasoning content chunk, retaining replay metadata.
func (c *Content) ToReply(out *genai.Reply) error {
	switch c.Type {
	case ContentText:
		out.Text = c.Text
	case ContentThinking:
		for _, t := range c.Thinking {
			if t.Type != ContentText {
				return fmt.Errorf("unsupported thinking content type %q", t.Type)
			}
			out.Reasoning += t.Text
		}
		if c.Signature != "" || c.Closed != nil {
			out.Opaque = map[string]any{}
			if c.Signature != "" {
				out.Opaque["mistral_signature"] = c.Signature
			}
			if c.Closed != nil {
				out.Opaque["mistral_closed"] = *c.Closed
			}
		}
	default:
		return fmt.Errorf("unsupported response content type %q", c.Type)
	}
	return nil
}

// FromRequest converts a [genai.Request] to a Content.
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
		case strings.HasPrefix(mimeType, "audio/"):
			if in.Doc.URL != "" {
				return errors.New("unsupported URL audio reference")
			}
			c.Type = ContentInputAudio
			c.InputAudio = data
		case strings.HasPrefix(mimeType, "image/"):
			c.Type = ContentImageURL
			if in.Doc.URL == "" {
				c.ImageURL.URL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
			} else {
				c.ImageURL.URL = in.Doc.URL
			}
		case mimeType == "application/pdf":
			c.Type = ContentDocumentURL
			if in.Doc.URL == "" {
				// Inexplicably, Mistral supports inline images but not PDF.
				return errors.New("unsupported inline document")
			}
			c.DocumentName = in.Doc.GetFilename()
			c.DocumentURL = in.Doc.URL
			// text/plain, text/markdown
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

// FromReply converts a [genai.Reply] to a Content.
func (c *Content) FromReply(in *genai.Reply) error {
	if in.Reasoning != "" || len(in.Opaque) != 0 {
		c.Type = ContentThinking
		if in.Reasoning != "" {
			c.Thinking = []ThinkingContent{{Type: ContentText, Text: in.Reasoning}}
		}
		for k, v := range in.Opaque {
			switch k {
			case "mistral_signature":
				var ok bool
				if c.Signature, ok = v.(string); !ok {
					return fmt.Errorf("invalid reasoning signature type %T", v)
				}
			case "mistral_closed":
				b, ok := v.(bool)
				if !ok {
					return fmt.Errorf("invalid reasoning closed type %T", v)
				}
				c.Closed = &b
			default:
				return fmt.Errorf("unsupported Reply.Opaque field %q", k)
			}
		}
		return nil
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
		case strings.HasPrefix(mimeType, "audio/"):
			if in.Doc.URL != "" {
				return errors.New("unsupported URL audio reference")
			}
			c.Type = ContentInputAudio
			c.InputAudio = data
		case strings.HasPrefix(mimeType, "image/"):
			c.Type = ContentImageURL
			if in.Doc.URL == "" {
				c.ImageURL.URL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
			} else {
				c.ImageURL.URL = in.Doc.URL
			}
		case mimeType == "application/pdf":
			c.Type = ContentDocumentURL
			if in.Doc.URL == "" {
				// Inexplicably, Mistral supports inline images but not PDF.
				return errors.New("unsupported inline document")
			}
			c.DocumentName = in.Doc.GetFilename()
			c.DocumentURL = in.Doc.URL
			// text/plain, text/markdown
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

// ThinkingContent is a text block within a reasoning chunk.
type ThinkingContent struct {
	Type ContentType `json:"type"`
	Text string      `json:"text"`
}

// ContentType is the type of a content block in a message.
//
// I got the whole list from an error message by sending a bad content type.
type ContentType string

// Content type values.
const (
	ContentText        ContentType = "text"
	ContentImageURL    ContentType = "image_url"
	ContentDocumentURL ContentType = "document_url"
	ContentReference   ContentType = "reference"
	ContentBBox        ContentType = "bbox"
	ContentFileURL     ContentType = "file_url"
	ContentInputAudio  ContentType = "input_audio"
	ContentFile        ContentType = "file"
	ContentThinking    ContentType = "thinking"
	ContentAudioURL    ContentType = "audio_url"
)

// Tool represents a tool definition.
type Tool struct {
	Type     string `json:"type,omitzero"` // "function"
	Function struct {
		Name        string           `json:"name,omitzero"`
		Description string           `json:"description,omitzero"`
		Strict      bool             `json:"strict,omitzero"`
		Parameters  genai.JSONSchema `json:"parameters,omitzero"`
	} `json:"function,omitzero"`
}

// ChatResponse is the response from the chat API.
type ChatResponse struct {
	ID      string     `json:"id"`
	Object  string     `json:"object"` // "chat.completion"
	Model   string     `json:"model"`
	Created base.TimeS `json:"created"`
	Choices []struct {
		FinishReason   FinishReason    `json:"finish_reason"`
		Index          int64           `json:"index"`
		Message        MessageResponse `json:"message"`
		Logprobs       base.Unknown    `json:"logprobs"`
		PromptLogprobs base.Unknown    `json:"prompt_logprobs,omitzero"`
	} `json:"choices"`
	Usage Usage `json:"usage"`
}

// ToResult converts the ChatResponse to a [genai.Result].
func (c *ChatResponse) ToResult() (genai.Result, error) {
	out := genai.Result{}
	c.Usage.To(&out.Usage)
	if len(c.Choices) != 1 {
		return out, fmt.Errorf("server returned an unexpected number of choices, expected 1, got %d", len(c.Choices))
	}
	out.Usage.FinishReason = c.Choices[0].FinishReason.ToFinishReason()
	err := c.Choices[0].Message.To(&out.Message)
	return out, err
}

// FinishReason represents the reason a generation finished.
type FinishReason string

// ToFinishReason converts to a [genai.FinishReason].
func (f FinishReason) ToFinishReason() genai.FinishReason {
	switch f {
	case FinishStop:
		return genai.FinishedStop
	case FinishLength:
		return genai.FinishedLength
	case FinishToolCalls:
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
)

// Usage represents token usage information.
type Usage struct {
	PromptTokens        int64          `json:"prompt_tokens"`
	CompletionTokens    int64          `json:"completion_tokens"`
	TotalTokens         int64          `json:"total_tokens"`
	PromptAudio         base.DurationS `json:"prompt_audio_seconds"`
	ServiceTier         string         `json:"service_tier"` // "standard", "batch"
	PromptTokensDetails struct {
		CachedTokens int64 `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		ReasoningTokens int64 `json:"reasoning_tokens"`
	} `json:"completion_tokens_details,omitzero"`
}

// To copies the usage into out, leaving the fields it does not report intact.
//
// prompt_tokens includes prompt_tokens_details.cached_tokens. With audio input,
// prompt_tokens omits the audio tokens that total_tokens counts: voxtral
// recordings report prompt 16, completion 2, total 393. Derive the input from
// the total in that case.
func (u *Usage) To(out *genai.Usage) {
	in := max(u.PromptTokens, u.TotalTokens-u.CompletionTokens)
	out.InputTokens = in
	out.InputCachedTokens = u.PromptTokensDetails.CachedTokens
	out.OutputTokens = u.CompletionTokens
	out.ReasoningTokens = u.CompletionTokensDetails.ReasoningTokens
	out.TotalTokens = u.TotalTokens
	out.ServiceTier = u.ServiceTier
}

// responseContent decodes either legacy text or typed content chunks.
func responseContent(b jsontext.Value, opts json.Options) (string, []Content, error) {
	if len(b) == 0 || bytes.Equal(bytes.TrimSpace(b), []byte("null")) {
		return "", nil, nil
	}
	if bytes.TrimSpace(b)[0] == '"' {
		var text string
		err := json.Unmarshal(b, &text)
		return text, nil, err
	}
	var chunks []Content
	err := json.Unmarshal(b, &chunks, opts)
	return "", chunks, err
}

type messageResponseWire struct {
	Role      string         `json:"role"`
	Content   jsontext.Value `json:"content"`
	Prefix    bool           `json:"prefix"`
	ToolCalls []ToolCall     `json:"tool_calls"`
}

// MessageResponse represents a message in the API response.
//
//nolint:recvcheck // JSON marshaling needs value and pointer method sets.
type MessageResponse struct {
	Role    string `json:"role"`
	Content string `json:"content"`
	// ContentChunks holds structured content and takes precedence over Content when non-nil.
	ContentChunks []Content  `json:"-"`
	Prefix        bool       `json:"prefix"`
	ToolCalls     []ToolCall `json:"tool_calls"`
}

// MarshalJSON preserves the decoded content representation.
func (m MessageResponse) MarshalJSON() ([]byte, error) { //nolint:gocritic // hugeParam: value receiver preserves JSON encoding of non-addressable responses.
	var content []byte
	var err error
	if m.ContentChunks != nil {
		content, err = json.Marshal(m.ContentChunks, internal.JSONMarshalOptions)
	} else {
		content, err = json.Marshal(m.Content, internal.JSONMarshalOptions)
	}
	if err != nil {
		return nil, err
	}
	return json.Marshal(messageResponseWire{Role: m.Role, Content: content, Prefix: m.Prefix, ToolCalls: m.ToolCalls}, internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom accepts text or content chunks without changing the legacy Content field.
func (m *MessageResponse) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	opts := internal.JSONDecoderOptions(dec)
	var raw messageResponseWire
	if err := json.Unmarshal(b, &raw, opts); err != nil {
		return err
	}
	text, chunks, err := responseContent(raw.Content, opts)
	if err != nil {
		return err
	}
	*m = MessageResponse{Role: raw.Role, Content: text, ContentChunks: chunks, Prefix: raw.Prefix, ToolCalls: raw.ToolCalls}
	return nil
}

// To converts a MessageResponse to a [genai.Message].
func (m *MessageResponse) To(out *genai.Message) error {
	if m.Content != "" {
		out.Replies = []genai.Reply{{Text: m.Content}}
	}
	for i := range m.ContentChunks {
		var r genai.Reply
		if err := m.ContentChunks[i].ToReply(&r); err != nil {
			return fmt.Errorf("content #%d: %w", i, err)
		}
		if !r.IsZero() {
			out.Replies = append(out.Replies, r)
		}
	}
	for i := range m.ToolCalls {
		out.Replies = append(out.Replies, genai.Reply{})
		m.ToolCalls[i].To(&out.Replies[len(out.Replies)-1].ToolCall)
	}
	return nil
}

// ToolCall represents a tool call.
type ToolCall struct {
	ID       string `json:"id,omitzero"`
	Type     string `json:"type,omitzero"`
	Function struct {
		Name      string `json:"name,omitzero"`
		Arguments string `json:"arguments,omitzero"`
	} `json:"function,omitzero"`
	Index int64 `json:"index,omitzero"`
}

// From converts a [genai.ToolCall] to a ToolCall.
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

// To converts a ToolCall to a [genai.ToolCall].
func (t *ToolCall) To(out *genai.ToolCall) {
	out.ID = t.ID
	out.Name = t.Function.Name
	out.Arguments = t.Function.Arguments
}

// MessageDelta is an assistant streaming update with text or typed content chunks.
type MessageDelta struct {
	Role    string `json:"role"`
	Content string `json:"content"`
	// ContentChunks holds structured content and takes precedence over Content when non-nil.
	ContentChunks []Content  `json:"-"`
	ToolCalls     []ToolCall `json:"tool_calls"`
}

// MarshalJSON preserves the decoded streaming content representation.
func (m MessageDelta) MarshalJSON() ([]byte, error) { //nolint:gocritic // hugeParam: value receiver preserves JSON encoding of non-addressable responses.
	var content []byte
	var err error
	if m.ContentChunks != nil {
		content, err = json.Marshal(m.ContentChunks, internal.JSONMarshalOptions)
	} else {
		content, err = json.Marshal(m.Content, internal.JSONMarshalOptions)
	}
	if err != nil {
		return nil, err
	}
	return json.Marshal(messageDeltaWire{Role: m.Role, Content: content, ToolCalls: m.ToolCalls}, internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom accepts both streaming content representations and rejects unknown fields.
func (m *MessageDelta) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	opts := internal.JSONDecoderOptions(dec)
	var raw messageDeltaWire
	if err := json.Unmarshal(b, &raw, opts); err != nil {
		return err
	}
	text, chunks, err := responseContent(raw.Content, opts)
	if err != nil {
		return err
	}
	*m = MessageDelta{Role: raw.Role, Content: text, ContentChunks: chunks, ToolCalls: raw.ToolCalls}
	return nil
}

type messageDeltaWire struct {
	Role      string         `json:"role"`
	Content   jsontext.Value `json:"content"`
	ToolCalls []ToolCall     `json:"tool_calls"`
}

// ChatStreamChunkResponse represents a streaming chunk from the chat API.
type ChatStreamChunkResponse struct {
	ID      string     `json:"id"`
	Object  string     `json:"object"` // "chat.completion.chunk"
	Created base.TimeS `json:"created"`
	Model   string     `json:"model"`
	Choices []struct {
		Index          int64        `json:"index"`
		Delta          MessageDelta `json:"delta"`
		FinishReason   FinishReason `json:"finish_reason"`
		Logprobs       base.Unknown `json:"logprobs"`
		PromptLogprobs base.Unknown `json:"prompt_logprobs,omitzero"`
	} `json:"choices"`
	Usage Usage  `json:"usage"`
	P     string `json:"p"` // "abcdefghijklmnopqrstu" WTF?
}

// StreamingDelay represents a delay range for streaming audio.
type StreamingDelay struct {
	Max int64 `json:"max"`
	Min int64 `json:"min"`
}

// AudioTranscriptionCapabilities describes audio transcription capabilities.
type AudioTranscriptionCapabilities struct {
	ContextBias            bool             `json:"context_bias"`
	Diarization            bool             `json:"diarization"`
	Languages              []string         `json:"languages"`
	Modes                  []string         `json:"modes"`
	MultiLanguage          bool             `json:"multi_language,omitzero"`
	SpeakerReferences      bool             `json:"speaker_references"`
	StreamingDelaysMS      []StreamingDelay `json:"streaming_delays_ms"`
	TimestampGranularities []string         `json:"timestamp_granularities"`
	TurnDetection          bool             `json:"turn_detection"`
}

// AudioSpeechCapabilities describes audio speech capabilities.
type AudioSpeechCapabilities struct {
	ConversationHistory bool     `json:"conversation_history"`
	Expressiveness      bool     `json:"expressiveness,omitzero"`
	Instruction         bool     `json:"instruction"`
	Languages           []string `json:"languages,omitzero"`
	Modes               []string `json:"modes"`
	PhonemeHints        bool     `json:"phoneme_hints,omitzero"`
	ResponseFormats     []string `json:"response_formats"`
	SpeakerIDVocabSize  int64    `json:"speaker_id_vocab_size,omitzero"`
}

// Model is documented at https://docs.mistral.ai/api/#tag/models/operation/retrieve_model_v1_models__model_id__get
type Model struct {
	ID           string     `json:"id"`
	Object       string     `json:"object"`
	Created      base.TimeS `json:"created"`
	OwnedBy      string     `json:"owned_by"`
	Capabilities struct {
		Audio                      bool `json:"audio"`
		AudioSpeech                bool `json:"audio_speech"`
		AudioTranscription         bool `json:"audio_transcription"`
		AudioTranscriptionRealtime bool `json:"audio_transcription_realtime"`
		Classification             bool `json:"classification"`
		CompletionChat             bool `json:"completion_chat"`
		CompletionFim              bool `json:"completion_fim"`
		Embedding                  bool `json:"embedding"`
		FineTuning                 bool `json:"fine_tuning"`
		FunctionCalling            bool `json:"function_calling"`
		Moderation                 bool `json:"moderation"`
		OCR                        bool `json:"ocr"`
		Reasoning                  bool `json:"reasoning"`
		UnifiedResources           bool `json:"unified_resources"`
		Vision                     bool `json:"vision"`
	} `json:"capabilities"`
	Name                           string                          `json:"name"`
	Description                    string                          `json:"description"`
	MaxContextLength               int64                           `json:"max_context_length"`
	MaxImages                      int64                           `json:"max_images,omitzero"`
	Aliases                        []string                        `json:"aliases"`
	Deprecation                    string                          `json:"deprecation"`
	ReleasedAt                     string                          `json:"released_at,omitzero"`
	DeprecationReplacementModel    string                          `json:"deprecation_replacement_model,omitzero"`
	DefaultModelTemperature        float64                         `json:"default_model_temperature"`
	BillingModelName               string                          `json:"billing_model_name,omitzero"`
	Type                           string                          `json:"type"` // "base"
	ReasoningEfforts               []ReasoningEffort               `json:"reasoning_efforts,omitzero"`
	AudioTranscriptionCapabilities *AudioTranscriptionCapabilities `json:"audio_transcription_capabilities,omitzero"`
	AudioSpeechCapabilities        *AudioSpeechCapabilities        `json:"audio_speech_capabilities,omitzero"`
}

// GetID returns the model ID.
func (m *Model) GetID() string {
	return m.ID
}

func (m *Model) String() string {
	var caps []string
	if m.Capabilities.CompletionChat {
		caps = append(caps, "chat")
	}
	if m.Capabilities.CompletionFim {
		caps = append(caps, "fim")
	}
	if m.Capabilities.FunctionCalling {
		caps = append(caps, "function")
	}
	if m.Capabilities.FineTuning {
		caps = append(caps, "fine-tuning")
	}
	if m.Capabilities.Vision {
		caps = append(caps, "vision")
	}
	suffix := ""
	if m.Deprecation != "" {
		suffix += " (deprecated)"
	}
	prefix := m.ID
	if m.ID != m.Name {
		prefix += " (" + m.Name + ")"
	}
	// Not including Created and Description because Created is not set and Description is not useful.
	return fmt.Sprintf("%s: %s Context: %d%s", prefix, strings.Join(caps, "/"), m.MaxContextLength, suffix)
}

// Context returns the context window size.
func (m *Model) Context() int64 {
	return m.MaxContextLength
}

// ModelsResponse represents the response structure for Mistral models listing.
type ModelsResponse struct {
	Object string  `json:"object"` // list
	Data   []Model `json:"data"`
}

// ToModels converts Mistral models to [genai.Model] interfaces.
func (r *ModelsResponse) ToModels() []genai.Model {
	// As of 2025-08, Mistral returns duplicate models voxtral-mini-latest and voxtral-mini-2507. Filter them
	// out so the client is not confused.
	seen := make(map[string]struct{}, len(r.Data))
	models := make([]genai.Model, 0, len(r.Data))
	for i := range r.Data {
		id := r.Data[i].ID
		if _, ok := seen[id]; ok {
			continue
		}
		seen[id] = struct{}{}
		models = append(models, &r.Data[i])
	}
	return models
}

//

// ErrorResponse is the most goddam unstructured way to process errors. Basically what happens is that any
// point in the Mistral stack can return an error and each python library generates a different structure.
//
//nolint:errname // Preserve the exported provider wire type name.
type ErrorResponse struct {
	// When simple issue like auth failure.
	// Message   string `json:"message"`
	RequestID     string `json:"request_id"`
	RawStatusCode int    `json:"raw_status_code,omitzero"`

	// First error type
	Object string `json:"object"` // "error"
	// Message string `json:"message"`
	Type  string `json:"type"`
	Param string `json:"param"`
	Code  string `json:"code"`

	// Second error type
	Detail ErrorDetails `json:"detail"`

	// Third error type
	// Object  string `json:"object"` // error
	Message ErrorMessage `json:"message"`
	// Type  string `json:"type"`
	// Param string `json:"param"`
	// Code  int64  `json:"code"`
}

func (er *ErrorResponse) Error() string {
	out := er.Type
	if out != "" {
		out += ": "
	}
	if s := er.Detail.String(); s != "" {
		return out + s
	}
	return out + string(er.Message)
}

// IsAPIError returns true.
func (er *ErrorResponse) IsAPIError() bool {
	return true
}

// ErrorDetail can be either a struct or a string. When a string, it decodes into Msg.
type ErrorDetail struct {
	Type string           `json:"type"` // "string_type", "missing"
	Msg  string           `json:"msg"`
	Loc  []jsontext.Value `json:"loc"` // to be joined, a mix of string and number
	// Input is either a list or an instance of struct { Type string `json:"type"` }.
	Input jsontext.Value `json:"input"`
	Ctx   jsontext.Value `json:"ctx"`
	URL   string         `json:"url"`
}

func (ed *ErrorDetail) String() string {
	if ed.Type == "" && len(ed.Loc) == 0 {
		// This was actually a string
		return ed.Msg
	}
	return fmt.Sprintf("%s: %s at %s", ed.Type, ed.Msg, formatErrorLoc(ed.Loc))
}

func formatErrorLoc(loc []jsontext.Value) string {
	parts := make([]string, len(loc))
	for i, raw := range loc {
		var s string
		if err := json.Unmarshal(raw, &s); err == nil {
			parts[i] = s
		} else {
			parts[i] = string(raw)
		}
	}
	return "[" + strings.Join(parts, " ") + "]"
}

// ErrorDetails represents a collection of error details.
type ErrorDetails []ErrorDetail

func (ed *ErrorDetails) String() string {
	var out strings.Builder
	for _, e := range *ed {
		out.WriteString(e.String())
	}
	return out.String()
}

// UnmarshalJSONFrom decodes a value using the enclosing decoder's options.
func (ed *ErrorDetails) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	opts := internal.JSONDecoderOptions(dec)
	if err := json.Unmarshal(b, (*[]ErrorDetail)(ed), opts); err == nil {
		return nil
	} else if internal.IsUnknownJSONField(err) {
		return err
	}
	s := ""
	if err := json.Unmarshal(b, &s); err != nil {
		return err
	}
	*ed = []ErrorDetail{{Msg: s}}
	return nil
}

// ErrorMessage decodes string and detail-object error messages into diagnostic text.
// Its string representation also accepts both wire forms in httpjson's field scan;
// UnmarshalJSONFrom validates the object form before extracting its text.
type ErrorMessage string

// UnmarshalJSONFrom decodes a value using the enclosing decoder's options.
func (er *ErrorMessage) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	opts := internal.JSONDecoderOptions(dec)
	s := ""
	if err := json.Unmarshal(b, &s); err == nil {
		*er = ErrorMessage(s)
		return nil
	}
	var x struct {
		Detail ErrorDetails `json:"detail"`
	}
	if err := json.Unmarshal(b, &x, opts); err != nil {
		return err
	}
	*er = ErrorMessage(x.Detail.String())
	return nil
}
