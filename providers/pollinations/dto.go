// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the Pollinations chat completion API.
//
// See https://github.com/pollinations/pollinations/blob/master/APIDOCS.md
// Model metadata: shared/registry/model-info.ts at pollinations/pollinations
// commit d237ffc66a5dc17fa3dc3662a0b4d1f0702a6663.

package pollinations

import (
	"bytes"
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"sort"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/bb"
)

// ChatRequest is barely documented at
// https://github.com/pollinations/pollinations/blob/master/APIDOCS.md#text--multimodal-openai-compatible-post-%EF%B8%8F%EF%B8%8F
//
// The structure is severely underdocumented.
type ChatRequest struct {
	Messages       []Message `json:"messages"`
	MaxTokens      int64     `json:"max_tokens,omitzero"`
	Model          string    `json:"model"`
	Seed           int64     `json:"seed,omitzero"`
	Stream         bool      `json:"stream"`
	ResponseFormat struct {
		Type string `json:"type,omitzero"` // "json_object"
	} `json:"response_format,omitzero"`
	Tools           []Tool          `json:"tools,omitzero"`
	ToolChoice      string          `json:"tool_choice,omitzero"` // "none", "auto", "required", or struct {"type": "function", "function": {"name": "my_function"}}
	Private         bool            `json:"private,omitzero"`     // Set to true to prevent the response from appearing in the public feed.
	ReasoningEffort ReasoningEffort `json:"reasoning_effort,omitzero"`

	// https://github.com/pollinations/pollinations/blob/master/APIDOCS.md
	Modalities []string `json:"modalities,omitzero"`
	Audio      struct {
		Voice  string `json:"voice,omitzero"`
		Format string `json:"format,omitzero"` // "pcm16"
	} `json:"audio,omitzero"`

	// These are not documented at all.
	Temperature   float64  `json:"temperature,omitzero"`
	TopP          float64  `json:"top_p,omitzero"` // [0, 1.0]
	Stop          []string `json:"stop,omitzero"`  // Up to 4 sequences
	StreamOptions struct {
		IncludeUsage bool `json:"include_usage,omitzero"`
	} `json:"stream_options,omitzero"`
	Logprobs    bool  `json:"logprobs,omitzero"`
	TopLogprobs int64 `json:"top_logprobs,omitzero"`
}

// Init initializes the provider specific completion request with the generic completion request.
func (c *ChatRequest) Init(msgs genai.Messages, model string, opts ...genai.GenOption) error {
	c.Model = model
	c.Private = true // Not sure why we'd want to broadcast?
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
		case genai.ReasoningOutput:
		case *genai.GenOptionText:
			u, e := c.initOptionsText(v)
			unsupported = append(unsupported, u...)
			errs = append(errs, e...)
			sp = v.SystemPrompt
		case *genai.GenOptionTools:
			if err := c.initOptionsTools(v); err != nil {
				errs = append(errs, err)
			}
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
			// Handle messages with multiple tool call results by creating multiple messages
			for j := range msgs[i].ToolCallResults {
				// Create a copy of the message with only one tool call result
				msgCopy := msgs[i]
				msgCopy.ToolCallResults = []genai.ToolCallResult{msgs[i].ToolCallResults[j]}
				var newMsg Message
				if err := newMsg.From(&msgCopy); err != nil {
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
	return errors.Join(errs...)
}

// SetStream sets the streaming mode.
func (c *ChatRequest) SetStream(stream bool) {
	c.Stream = stream
	c.StreamOptions.IncludeUsage = true
}

func (c *ChatRequest) initOptionsText(v *genai.GenOptionText) ([]string, []error) {
	var errs []error
	var unsupported []string
	c.MaxTokens = v.MaxTokens
	c.Temperature = v.Temperature
	c.TopP = v.TopP
	if v.TopK != 0 {
		unsupported = append(unsupported, "GenOptionText.TopK")
	}
	if v.TopLogprobs > 0 {
		// Try to request it but it's known to not work, so add it anyway to the unsupported flag.
		c.TopLogprobs = v.TopLogprobs
		c.Logprobs = true
		unsupported = append(unsupported, "GenOptionText.TopLogprobs")
	}
	c.Stop = v.Stop
	if v.DecodeAs != nil {
		errs = append(errs, errors.New("unsupported option DecodeAs"))
	}
	if v.ReplyAsJSON {
		c.ResponseFormat.Type = "json_object"
	}
	return unsupported, errs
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

// ReasoningEffort is the effort the model should put into reasoning. Default is Medium.
type ReasoningEffort string

// Reasoning effort values.
const (
	ReasoningEffortNone    ReasoningEffort = "none"
	ReasoningEffortMinimal ReasoningEffort = "minimal"
	ReasoningEffortXHigh   ReasoningEffort = "xhigh"
	ReasoningEffortMax     ReasoningEffort = "max"
	ReasoningEffortLow     ReasoningEffort = "low"
	ReasoningEffortMedium  ReasoningEffort = "medium"
	ReasoningEffortHigh    ReasoningEffort = "high"
)

// Message is a provider-specific message.
type Message struct {
	Role         string        `json:"role"` // "system", "assistant", "user", "tool"
	Name         string        `json:"name,omitzero"`
	Content      Contents      `json:"content,omitzero"`
	ToolCalls    []ToolCall    `json:"tool_calls,omitzero"`
	ToolCallID   string        `json:"tool_call_id,omitzero"`
	CacheControl *CacheControl `json:"cache_control,omitzero"`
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
		m.Content = make(Contents, len(in.Requests))
		for i := range in.Requests {
			if err := m.Content[i].FromRequest(&in.Requests[i]); err != nil {
				return fmt.Errorf("request %d: %w", i, err)
			}
		}
	}
	if len(in.Replies) != 0 {
		for i := range in.Replies {
			if in.Replies[i].Reasoning != "" {
				continue
			}
			if !in.Replies[i].ToolCall.IsZero() {
				m.ToolCalls = append(m.ToolCalls, ToolCall{})
				m.ToolCalls[len(m.ToolCalls)-1].From(&in.Replies[i].ToolCall)
				continue
			}
			m.Content = append(m.Content, Content{})
			if err := m.Content[len(m.Content)-1].FromReply(&in.Replies[i]); err != nil {
				return fmt.Errorf("reply %d: %w", i, err)
			}
		}
	}
	if len(in.ToolCallResults) != 0 {
		// Process only the first tool call result in this method.
		// The Init method handles multiple tool call results by creating multiple messages.
		// TODO: Multimodal tool results: ChatCompletionRequestToolMessageSchema accepts
		// image_url, video_url, input_audio and file parts (pollinations
		// shared/schemas/openai.ts at 99c028845d75).
		// genai.ToolCallResult.Result is a string, so tool results are text only.
		// Map documents here once ToolCallResult can carry them. Every site sharing
		// this gap starts with "TODO: Multimodal tool results".
		// TODO: Send m.Name = in.ToolCallResults[0].Name; the same schema accepts name.
		// Re-recording the tool cassettes for the paid openai/gpt-6* models returned
		// a "paid balance" reply instead of a model answer, so the change was
		// dropped. Top up the account, set the name, then delete and re-record the
		// Tools-SquareRoot-1/-2 cassettes with RECORD=failure_only.
		m.Content = Contents{{Type: ContentText, Text: in.ToolCallResults[0].Result}}
		m.ToolCallID = in.ToolCallResults[0].ID
	}
	return nil
}

// Contents exists to marshal single content text block as a string.
type Contents []Content

// IsZero reports whether the value is zero.
func (c *Contents) IsZero() bool {
	return len(*c) == 0
}

// MarshalJSON implements [json.Marshaler].
func (c *Contents) MarshalJSON() ([]byte, error) {
	if len(*c) == 1 && (*c)[0].Type == ContentText {
		return json.Marshal((*c)[0].Text, internal.JSONMarshalOptions)
	}
	return json.Marshal([]Content(*c), internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements custom unmarshalling for Contents type
// to handle cases where content could be a string or a raw JSON object.
func (c *Contents) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	if bytes.Equal(b, []byte("null")) {
		*c = nil
		return nil
	}
	s := ""
	if err := json.Unmarshal(b, &s, dec.Options()); err == nil {
		*c = Contents{{Type: ContentText, Text: s}}
		return nil
	}

	// Otherwise, it's likely a raw JSON object. Convert it back to a string.
	data := map[string]jsontext.Value{}
	if err := json.Unmarshal(b, &data, dec.Options()); err != nil {
		return err
	}
	raw, err := json.Marshal(data, internal.JSONMarshalOptions)
	if err != nil {
		return err
	}
	*c = Contents{{Type: ContentText, Text: string(raw)}}
	return nil
}

// Content is a provider-specific content block.
type Content struct {
	Type ContentType `json:"type,omitzero"`

	// Type == "text"
	Text string `json:"text,omitzero"`

	// Type == "text", "input_audio", "file": cache breakpoints for Gemini, Claude
	// and Nova models.
	CacheControl *CacheControl `json:"cache_control,omitzero"`
	// Type == "text", "image_url", "input_audio", "file": breakpoint when
	// prompt_cache_options.mode is "explicit".
	PromptCacheBreakpoint *PromptCacheBreakpoint `json:"prompt_cache_breakpoint,omitzero"`

	// Type == "image_url"
	ImageURL struct {
		URL      string `json:"url,omitzero"`       // URL or base64 encoded image
		Detail   string `json:"detail,omitzero"`    // "auto", "low", "high"
		MimeType string `json:"mime_type,omitzero"` // e.g. "image/jpeg"
	} `json:"image_url,omitzero"`

	// Type == "video_url"
	VideoURL struct {
		URL      string `json:"url,omitzero"`       // YouTube, gs://, https:// or data: URL.
		MimeType string `json:"mime_type,omitzero"` // Detected as "video/mp4" for YouTube.
	} `json:"video_url,omitzero"`

	// Type == "input_audio"
	InputAudio struct {
		Data   []byte `json:"data,omitzero"`   // base64 encoded audio
		Format string `json:"format,omitzero"` // "wav"
	} `json:"input_audio,omitzero"`

	// Type == "file"
	File FileContent `json:"file,omitzero"`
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
		case strings.HasPrefix(mimeType, "audio/"):
			// https://github.com/pollinations/pollinations/blob/master/APIDOCS.md#speech-to-text-capabilities-audio-input-%EF%B8%8F
			c.Type = ContentAudio
			c.InputAudio.Data = data
			switch mimeType {
			case "audio/mpeg":
				c.InputAudio.Format = "mp3"
			default:
				return fmt.Errorf("implement mime type %s conversion", mimeType)
			}
		case mimeType == "application/pdf":
			c.Type = ContentFile
			c.File.Filename = in.Doc.GetFilename()
			if c.File.Filename == "" {
				c.File.Filename = "document.pdf"
			}
			if in.Doc.URL != "" {
				c.File.URL = in.Doc.URL
			} else {
				c.File.Data = "data:application/pdf;base64," + base64.StdEncoding.EncodeToString(data)
			}
		case strings.HasPrefix(mimeType, "image/") || mimeType == "" && in.Doc.URL != "":
			c.Type = ContentImageURL
			if in.Doc.URL == "" {
				c.ImageURL.URL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
			} else {
				c.ImageURL.URL = in.Doc.URL
			}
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

// FromReply converts from a genai reply.
func (c *Content) FromReply(in *genai.Reply) error {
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
			// https://github.com/pollinations/pollinations/blob/master/APIDOCS.md#speech-to-text-capabilities-audio-input-%EF%B8%8F
			c.Type = ContentAudio
			c.InputAudio.Data = data
			switch mimeType {
			case "audio/mpeg":
				c.InputAudio.Format = "mp3"
			default:
				return fmt.Errorf("implement mime type %s conversion", mimeType)
			}
		case strings.HasPrefix(mimeType, "image/") || mimeType == "" && in.Doc.URL != "":
			c.Type = ContentImageURL
			if in.Doc.URL == "" {
				c.ImageURL.URL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
			} else {
				c.ImageURL.URL = in.Doc.URL
			}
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

// FileContent is a PDF attachment supplied inline or by URL.
type FileContent struct {
	Filename string `json:"filename,omitzero"`
	Data     string `json:"file_data,omitzero"` // PDF data URI.
	URL      string `json:"file_url,omitzero"`
	ID       string `json:"file_id,omitzero"`
	MimeType string `json:"mime_type,omitzero"`
}

// CacheControl marks the end of a static prompt prefix to cache.
type CacheControl struct {
	Type string `json:"type,omitzero"` // "ephemeral"
}

// PromptCacheBreakpoint marks the end of a static prompt prefix when
// prompt_cache_options.mode is "explicit".
type PromptCacheBreakpoint struct {
	Mode string `json:"mode,omitzero"` // "explicit"
}

// ContentType is a provider-specific content type.
type ContentType string

// Content type values.
const (
	ContentText     ContentType = "text"
	ContentImageURL ContentType = "image_url"
	ContentAudio    ContentType = "input_audio"
	ContentFile     ContentType = "file"
	ContentVideoURL ContentType = "video_url"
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
	Type     string `json:"type,omitzero"` // "function"
	ID       string `json:"id,omitzero"`
	Index    int64  `json:"index,omitzero"`
	Function struct {
		Name      string `json:"name,omitzero"`
		Arguments string `json:"arguments,omitzero"`
	} `json:"function,omitzero"`
}

// From converts from the genai equivalent.
func (t *ToolCall) From(in *genai.ToolCall) {
	t.Type = "function"
	t.ID = in.ID
	t.Function.Name = in.Name
	t.Function.Arguments = in.Arguments
}

// To converts to the genai equivalent.
func (t *ToolCall) To(out *genai.ToolCall) {
	out.ID = t.ID
	out.Name = t.Function.Name
	out.Arguments = t.Function.Arguments
}

// ChatResponse is the provider-specific chat completion response.
type ChatResponse struct {
	ID      string     `json:"id"`
	Object  string     `json:"object"` // "chat.completion"
	Created base.TimeS `json:"created"`
	Model   string     `json:"model"` // The actual model name, which is likely different from the alias.
	Choices []struct {
		Index                int64               `json:"index"`
		Message              MessageResponse     `json:"message"`
		FinishReason         FinishReason        `json:"finish_reason"`
		StopReason           base.Unknown        `json:"stop_reason"`
		Logprobs             base.Unknown        `json:"logprobs"`
		ContentFilterResults ContentFilterResult `json:"content_filter_results"`
	} `json:"choices"`
	Usage               Usage                `json:"usage"`
	PromptFilterResults []PromptFilterResult `json:"prompt_filter_results"`
	SystemFingerprint   string               `json:"system_fingerprint"`
	PromptLogprobs      base.Unknown         `json:"prompt_logprobs"`
	KVTransferParams    base.Unknown         `json:"kv_transfer_params"`
	Routing             struct {
		ServingPipeReplica string `json:"serving_pipereplica"`
	} `json:"routing"`
	ServiceTier string `json:"service_tier"`
	UserTier    string `json:"user_tier"`
}

// ToResult converts the response to a [genai.Result].
func (c *ChatResponse) ToResult() (genai.Result, error) {
	// There's a "X-Cache" HTTP response header that says when the whole request was cached.
	out := genai.Result{}
	c.Usage.To(&out.Usage)
	if len(c.Choices) != 1 {
		return out, fmt.Errorf("server returned an unexpected number of choices, expected 1, got %d", len(c.Choices))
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
	case FinishStop:
		return genai.FinishedStop
	case FinishLength:
		return genai.FinishedLength
	case FinishToolCalls:
		return genai.FinishedToolCalls
	default:
		if !internal.BeLenient {
			panic(f)
		}
		return genai.FinishReason(f)
	}
}

// Finish reason values.
const (
	FinishStop      FinishReason = "stop"
	FinishLength    FinishReason = "length"
	FinishToolCalls FinishReason = "tool_calls"
)

// PromptFilterResult is the result of content filtering on a prompt.
type PromptFilterResult struct {
	PromptIndex int64 `json:"prompt_index"`
	// One of the following is set.
	ContentFilterResults ContentFilterResult `json:"content_filter_results"`
	ContentFilterResult  ContentFilterResult `json:"content_filter_result"`
}

// Usage is the provider-specific token usage.
type Usage struct {
	LatencyCheckpoint struct {
		EngineTBTMS       base.Float64 `json:"engine_tbt_ms"`
		EngineTTFTMS      base.Float64 `json:"engine_ttft_ms"`
		EngineTTLTMS      base.Float64 `json:"engine_ttlt_ms"`
		PreInferenceMS    base.Float64 `json:"pre_inference_ms"`
		ServiceTBTMS      base.Float64 `json:"service_tbt_ms"`
		ServiceTTFTMS     base.Float64 `json:"service_ttft_ms"`
		ServiceTTLTMS     base.Float64 `json:"service_ttlt_ms"`
		UserVisibleTTFTMS base.Float64 `json:"user_visible_ttft_ms"`
	} `json:"latency_checkpoint"`
	PromptTokens            int64 `json:"prompt_tokens"`
	AudioPromptTokens       int64 `json:"audio_prompt_tokens"`
	CompletionTokens        int64 `json:"completion_tokens"`
	TotalTokens             int64 `json:"total_tokens"`
	CompletionTokensDetails struct {
		AcceptedPredictionTokens int64 `json:"accepted_prediction_tokens"`
		AudioTokens              int64 `json:"audio_tokens"`
		ReasoningTokens          int64 `json:"reasoning_tokens"`
		RejectedPredictionTokens int64 `json:"rejected_prediction_tokens"`
		TextTokens               int64 `json:"text_tokens"`
	} `json:"completion_tokens_details"`
	PromptTokensDetails struct {
		AudioTokens      int64 `json:"audio_tokens"`
		CacheWriteTokens int64 `json:"cache_write_tokens,omitzero"`
		CachedTokens     int64 `json:"cached_tokens"`
		ImageTokens      int64 `json:"image_tokens"`
		TextTokens       int64 `json:"text_tokens"`
	} `json:"prompt_tokens_details"`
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

// MessageResponse is a message in a provider-specific response.
type MessageResponse struct {
	Role             string         `json:"role"`
	ReasoningContent string         `json:"reasoning_content"`
	Content          jsontext.Value `json:"content"`
	ToolCalls        []ToolCall     `json:"tool_calls"`
	Annotations      []base.Unknown `json:"annotations"`
	Refusal          base.Unknown   `json:"refusal"`
	Audio            struct {
		Data []byte `json:"data"`
	} `json:"audio"`
}

// To converts to the genai equivalent.
func (m *MessageResponse) To(out *genai.Message) error {
	var content Contents
	if err := json.Unmarshal(m.Content, &content); err != nil {
		return fmt.Errorf("parse content: %w", err)
	}
	for i := range content {
		if content[i].Text != "" {
			out.Replies = append(out.Replies, genai.Reply{Text: content[i].Text})
		} else {
			return &internal.BadError{Err: fmt.Errorf("unsupported content #%d type %q", i, content[i].Type)}
		}
	}
	if m.ReasoningContent != "" {
		// Paper over broken "deepseek".
		if len(out.Replies) == 1 && out.Replies[0].Text != "" {
			out.Replies = append(out.Replies, genai.Reply{Reasoning: m.ReasoningContent})
		} else {
			out.Replies = append(out.Replies, genai.Reply{Text: m.ReasoningContent})
		}
	}
	if len(m.Audio.Data) != 0 {
		out.Replies = append(out.Replies, genai.Reply{
			Doc: genai.Doc{Filename: "sound.wav", Src: &bb.BytesBuffer{D: m.Audio.Data}},
		})
	}
	for i := range m.ToolCalls {
		out.Replies = append(out.Replies, genai.Reply{})
		m.ToolCalls[i].To(&out.Replies[len(out.Replies)-1].ToolCall)
	}
	return nil
}

// ChatStreamChunkResponse is the provider-specific streaming chat chunk.
type ChatStreamChunkResponse struct {
	ID      string     `json:"id"`      //
	Object  string     `json:"object"`  // "chat.completion.chunk"
	Created base.TimeS `json:"created"` //
	Model   string     `json:"model"`   // Original model full name
	// Obfuscation is an opaque provider routing identifier.
	Obfuscation string `json:"obfuscation"`
	// ServiceTier is the processing tier that handled this chunk.
	ServiceTier       string `json:"service_tier"`
	LatencyCheckpoint struct {
		EngineTBTMS       base.Float64 `json:"engine_tbt_ms"`
		EngineTTFTMS      base.Float64 `json:"engine_ttft_ms"`
		EngineTTLTMS      base.Float64 `json:"engine_ttlt_ms"`
		PreInferenceMS    base.Float64 `json:"pre_inference_ms"`
		ServiceTBTMS      base.Float64 `json:"service_tbt_ms"`
		ServiceTTFTMS     base.Float64 `json:"service_ttft_ms"`
		ServiceTTLTMS     base.Float64 `json:"service_ttlt_ms"`
		UserVisibleTTFTMS base.Float64 `json:"user_visible_ttft_ms"`
	} `json:"latency_checkpoint"`
	Routing struct {
		ServingPipeReplica string `json:"serving_pipereplica"`
	} `json:"routing"`
	Choices []struct {
		ContentFilterResults ContentFilterResult `json:"content_filter_results"`
		Index                int64               `json:"index"`
		Logprobs             base.Unknown        `json:"logprobs"`
		FinishReason         FinishReason        `json:"finish_reason"`
		StopReason           base.Unknown        `json:"stop_reason"`
		MatchedStop          int64               `json:"matched_stop"`
		Delta                struct {
			Role             string       `json:"role"`
			Content          string       `json:"content"`
			ReasoningContent string       `json:"reasoning_content"`
			ToolCalls        []ToolCall   `json:"tool_calls"`
			Refusal          base.Unknown `json:"refusal"`
		} `json:"delta"`
	} `json:"choices"`
	PromptFilterResults []PromptFilterResult `json:"prompt_filter_results"`
	SystemFingerprint   string               `json:"system_fingerprint"`
	Usage               Usage                `json:"usage"`
}

// ContentFilterResult is the result of content filtering.
type ContentFilterResult struct {
	CustomBlocklists struct {
		Filtered bool `json:"filtered"`
		Details  []struct {
			BlocklistName string `json:"blocklist_name"`
		} `json:"details"`
	} `json:"custom_blocklists"`
	Hate struct {
		Filtered bool   `json:"filtered"`
		Severity string `json:"severity"` // "safe"
	} `json:"hate"`
	Jailbreak struct {
		Filtered bool `json:"filtered"`
		Detected bool `json:"detected"`
	} `json:"jailbreak"`
	ProtectedMaterialCode struct {
		Filtered bool `json:"filtered"`
		Detected bool `json:"detected"`
	} `json:"protected_material_code"`
	ProtectedMaterialText struct {
		Filtered bool `json:"filtered"`
		Detected bool `json:"detected"`
	} `json:"protected_material_text"`
	SelfHarm struct {
		Filtered bool   `json:"filtered"`
		Severity string `json:"severity"`
	} `json:"self_harm"`
	Sexual struct {
		Filtered bool   `json:"filtered"`
		Severity string `json:"severity"`
	} `json:"sexual"`
	Violence struct {
		Filtered bool   `json:"filtered"`
		Severity string `json:"severity"`
	} `json:"violence"`
}

// PricingAdjustment is an additional per-use price, e.g. for search requests.
type PricingAdjustment struct {
	Name     string        `json:"name"`
	Label    string        `json:"label"`
	Kind     string        `json:"kind"`
	Price    base.Float64  `json:"price,omitzero"`
	Currency string        `json:"currency,omitzero"`
	Quantity int64         `json:"quantity,omitzero"`
	Unit     string        `json:"unit,omitzero"`
	Suffix   string        `json:"suffix,omitzero"`
	Option   PricingOption `json:"option,omitzero"`
}

// PricingOption is an optional selection that affects a pricing adjustment.
type PricingOption struct {
	Group   string `json:"group,omitzero"`
	Value   string `json:"value,omitzero"`
	Label   string `json:"label,omitzero"`
	Default bool   `json:"default,omitzero"`
}

// PricingDimension describes an aspect of a model's pricing, such as image size tiers.
type PricingDimension struct {
	Key    string            `json:"key,omitzero"`
	Label  string            `json:"label,omitzero"`
	Unit   string            `json:"unit,omitzero"`
	Values map[string]string `json:"values,omitzero"`
}

// PricingVariant is an alternative pricing schedule for a model.
type PricingVariant struct {
	Name        string       `json:"name"`
	Label       string       `json:"label"`
	Description string       `json:"description,omitzero"`
	Pricing     VariantPrice `json:"pricing,omitzero"`
}

// VariantPrice is the pricing breakdown for a pricing variant.
type VariantPrice struct {
	AudioInputPrice        base.Float64 `json:"audio_input_price,omitzero"`
	AudioOutputPrice       base.Float64 `json:"audio_output_price,omitzero"`
	AudioTokenPrice        base.Float64 `json:"audio_token_price,omitzero"`
	CachedTokenPrice       base.Float64 `json:"cached_token_price,omitzero"`
	CompletionAudioSeconds base.Float64 `json:"completionAudioSeconds,omitzero"`
	CompletionAudioTokens  base.Float64 `json:"completionAudioTokens,omitzero"`
	CompletionImageTokens  base.Float64 `json:"completionImageTokens,omitzero"`
	CompletionTextTokens   base.Float64 `json:"completionTextTokens,omitzero"`
	CompletionVideoSeconds base.Float64 `json:"completionVideoSeconds,omitzero"`
	CompletionVideoTokens  base.Float64 `json:"completionVideoTokens,omitzero"`
	CompletionTokens       base.Float64 `json:"completion_tokens,omitzero"`
	Currency               string       `json:"currency,omitzero"`
	ImagePrice             base.Float64 `json:"image_price,omitzero"`
	InputTokenPrice        base.Float64 `json:"input_token_price,omitzero"`
	OutputTokenPrice       base.Float64 `json:"output_token_price,omitzero"`
	PromptAudioTokens      base.Float64 `json:"promptAudioTokens,omitzero"`
	PromptCachedTokens     base.Float64 `json:"promptCachedTokens,omitzero"`
	PromptCacheWriteTokens base.Float64 `json:"promptCacheWriteTokens,omitzero"`
	PromptImageTokens      base.Float64 `json:"promptImageTokens,omitzero"`
	PromptTextTokens       base.Float64 `json:"promptTextTokens,omitzero"`
	PromptTokens           base.Float64 `json:"prompt_tokens,omitzero"`
	PromptVideoTokens      base.Float64 `json:"promptVideoTokens,omitzero"`
	PromptVideoSeconds     base.Float64 `json:"promptVideoSeconds,omitzero"`
}

// PendingChange represents a pending change to a model's configuration.
type PendingChange struct {
	EffectiveAt string               `json:"effective_at,omitzero"`
	PaidOnly    bool                 `json:"paid_only,omitzero"`
	Pricing     PendingChangePricing `json:"pricing,omitzero"`
}

// PendingChangePricing represents the pricing part of a pending change.
type PendingChangePricing struct {
	CompletionImageTokens     string `json:"completionImageTokens,omitzero"`
	CompletionReasoningTokens string `json:"completionReasoningTokens,omitzero"`
	CompletionTextTokens      string `json:"completionTextTokens,omitzero"`
	Currency                  string `json:"currency,omitzero"`
	PromptCachedTokens        string `json:"promptCachedTokens,omitzero"`
	PromptImageTokens         string `json:"promptImageTokens,omitzero"`
	PromptTextTokens          string `json:"promptTextTokens,omitzero"`
}

// Health is the current operational state of a model endpoint.
type Health struct {
	Listed bool `json:"listed,omitzero"`
	// Status is one of "healthy", "degraded", "down" or "unknown".
	Status string `json:"status,omitzero"`
	// SuccessRate is the fraction of requests that succeeded.
	SuccessRate base.Float64 `json:"success_rate,omitzero"`
	// Requests is the number of requests observed in the current window.
	Requests int64 `json:"requests,omitzero"`
}

// PricingUnit describes the unit of a pricing metric, e.g. "megapixel" for image tokens.
type PricingUnit struct {
	Unit     string `json:"unit,omitzero"`
	Quantity int64  `json:"quantity,omitzero"`
}

// AudioInputConstraints describes duration and visual reference requirements for audio inputs.
type AudioInputConstraints struct {
	MaxSeconds              base.DurationS `json:"max_seconds,omitzero"`
	MaxTotalSeconds         base.DurationS `json:"max_total_seconds,omitzero"`
	MinSeconds              base.DurationS `json:"min_seconds,omitzero"`
	RequiresReferenceVisual bool           `json:"requires_reference_visual,omitzero"`
}

// FrameDefaults describes the default frame count and duration for animated output.
type FrameDefaults struct {
	FrameCount      int64 `json:"frame_count,omitzero"`
	FrameDurationMS int64 `json:"frame_duration_ms,omitzero"`
}

// ImageOutputFormat describes the inputs and defaults for an image format.
type ImageOutputFormat struct {
	FrameDefaults   FrameDefaults `json:"frame_defaults,omitzero"`
	InputModalities []string      `json:"input_modalities,omitzero"`
	Mode            string        `json:"mode,omitzero"`
}

// ImageModel is the provider-specific image model metadata.
type ImageModel struct {
	AddedDate             int64                        `json:"added_date,omitzero"`
	Aliases               Strings                      `json:"aliases"`
	Alpha                 bool                         `json:"alpha,omitzero"`
	AllowedDurations      []base.DurationS             `json:"allowed_durations,omitzero"`
	AspectRatios          []string                     `json:"aspect_ratios,omitzero"`
	AudioInputConstraints AudioInputConstraints        `json:"audio_input_constraints,omitzero"`
	Brand                 string                       `json:"brand"`
	Publisher             string                       `json:"publisher"`
	BrandURL              string                       `json:"brand_url,omitzero"`
	BrandIconURL          string                       `json:"brand_icon_url,omitzero"`
	Capabilities          []string                     `json:"capabilities,omitzero"`
	Category              string                       `json:"category"`
	Community             bool                         `json:"community,omitzero"`
	Description           string                       `json:"description"`
	FlatRate              bool                         `json:"flat_rate,omitzero"`
	FrameConflicts        string                       `json:"frame_conflicts,omitzero"`
	InputModalities       []string                     `json:"input_modalities"`
	MaxReferenceImages    int64                        `json:"max_reference_images,omitzero"`
	MaxReferenceAudios    int64                        `json:"max_reference_audios,omitzero"`
	MaxReferenceVideos    int64                        `json:"max_reference_videos,omitzero"`
	Name                  string                       `json:"name"`
	OutputFormats         map[string]ImageOutputFormat `json:"output_formats,omitzero"`
	OutputModalities      []string                     `json:"output_modalities"`
	PendingChange         *PendingChange               `json:"pending_change,omitzero"`
	PaidOnly              bool                         `json:"paid_only"`
	PerUserRPM            base.Float64                 `json:"per_user_rpm,omitzero"`
	PricingAdjustments    []PricingAdjustment          `json:"pricing_adjustments,omitzero"`
	PricingDefaultLabel   string                       `json:"pricing_default_label,omitzero"`
	PricingDimensions     []PricingDimension           `json:"pricing_dimensions,omitzero"`
	PricingUnits          map[string]PricingUnit       `json:"pricing_units,omitzero"`
	PricingVariants       []PricingVariant             `json:"pricing_variants,omitzero"`
	Title                 string                       `json:"title"`
	VideoCapabilities     []string                     `json:"video_capabilities,omitzero"`
	VideoTasks            []string                     `json:"video_tasks,omitzero"`
	RequiredSafety        []string                     `json:"required_safety,omitzero"`
	Resolutions           []string                     `json:"resolutions,omitzero"`
	Sizes                 []string                     `json:"sizes,omitzero"`
	SupportedEndpoints    []string                     `json:"supported_endpoints,omitzero"`
	Health                Health                       `json:"health,omitzero"`
	// Video generation duration limits. Only set on video models.
	MaxDuration     base.DurationS `json:"max_duration,omitzero"`
	MinDuration     base.DurationS `json:"min_duration,omitzero"`
	DefaultDuration base.DurationS `json:"default_duration,omitzero"`
	DurationStep    base.DurationS `json:"duration_step,omitzero"`
	Pricing         struct {
		AudioInputPrice        base.Float64 `json:"audio_input_price,omitzero"`
		AudioOutputPrice       base.Float64 `json:"audio_output_price,omitzero"`
		AudioTokenPrice        base.Float64 `json:"audio_token_price,omitzero"`
		CachedTokenPrice       base.Float64 `json:"cached_token_price,omitzero"`
		CompletionAudioSeconds base.Float64 `json:"completionAudioSeconds,omitzero"`
		CompletionImageTokens  base.Float64 `json:"completionImageTokens,omitzero"`
		CompletionTextTokens   string       `json:"completionTextTokens,omitzero"`
		CompletionVideoSeconds base.Float64 `json:"completionVideoSeconds,omitzero"`
		CompletionVideoTokens  base.Float64 `json:"completionVideoTokens,omitzero"`
		Currency               string       `json:"currency"`
		ImagePrice             base.Float64 `json:"image_price"`
		InputTokenPrice        base.Float64 `json:"input_token_price,omitzero"`
		OutputTokenPrice       base.Float64 `json:"output_token_price,omitzero"`
		PromptAudioTokens      base.Float64 `json:"promptAudioTokens,omitzero"`
		PromptCachedTokens     base.Float64 `json:"promptCachedTokens,omitzero"`
		PromptImageTokens      base.Float64 `json:"promptImageTokens,omitzero"`
		PromptTextTokens       base.Float64 `json:"promptTextTokens,omitzero"`
		PromptVideoSeconds     base.Float64 `json:"promptVideoSeconds,omitzero"`
		PromptVideoTokens      base.Float64 `json:"promptVideoTokens,omitzero"`
	} `json:"pricing,omitzero"`
}

// GetID implements [genai.Model].
func (i *ImageModel) GetID() string {
	return i.Name
}

func (i *ImageModel) String() string {
	return fmt.Sprintf("%s in:%s out:%s", i.Name, strings.Join(i.Inputs(), ","), strings.Join(i.Outputs(), ","))
}

// Context implements [genai.Model].
func (i *ImageModel) Context() int64 {
	return 0
}

// Inputs returns the supported input modalities.
func (i *ImageModel) Inputs() []string {
	if len(i.InputModalities) != 0 {
		return i.InputModalities
	}
	if i.MaxReferenceImages > 0 {
		return []string{"image", "text"}
	}
	return []string{"text"}
}

// Outputs returns the supported output modalities.
func (i *ImageModel) Outputs() []string {
	if len(i.OutputModalities) != 0 {
		return i.OutputModalities
	}
	if i.Category == "video" {
		return []string{"video"}
	}
	return []string{"image"}
}

// ImageModelsResponse is a list of image model metadata.
type ImageModelsResponse []ImageModel

// ToModels converts to a slice of [genai.Model].
func (r *ImageModelsResponse) ToModels() []genai.Model {
	models := make([]genai.Model, len(*r))
	for i := range *r {
		models[i] = &(*r)[i]
	}
	return models
}

// TextModel is the provider-specific text model metadata.
type TextModel struct {
	AddedDate           int64                  `json:"added_date,omitzero"`
	Agent               bool                   `json:"agent,omitzero"`
	Aliases             Strings                `json:"aliases"`
	Alpha               bool                   `json:"alpha,omitzero"`
	Audio               bool                   `json:"audio"`
	BaseModel           string                 `json:"base_model,omitzero"`
	Brand               string                 `json:"brand"`
	BrandURL            string                 `json:"brand_url,omitzero"`
	BrandIconURL        string                 `json:"brand_icon_url,omitzero"`
	Capabilities        []string               `json:"capabilities,omitzero"`
	Category            string                 `json:"category"`
	Community           bool                   `json:"community"`
	ContextLength       int64                  `json:"context_length,omitzero"`
	ContextWindow       int64                  `json:"context_window,omitzero"`
	Description         string                 `json:"description"`
	InputModalities     []string               `json:"input_modalities"` // "text", "image", "audio"
	IsSpecialized       bool                   `json:"is_specialized,omitzero"`
	MaxCompletionTokens int64                  `json:"max_completion_tokens,omitzero"`
	MaxInputChars       int64                  `json:"maxInputChars"`
	MaxReferenceImages  int64                  `json:"max_reference_images,omitzero"`
	MaxReferenceVideos  int64                  `json:"max_reference_videos,omitzero"`
	McpServers          []string               `json:"mcp_servers,omitzero"`
	Name                string                 `json:"name"`
	OriginalName        string                 `json:"original_name"`
	OutputModalities    []string               `json:"output_modalities"` // "text", "image", "audio"
	PendingChange       *PendingChange         `json:"pending_change,omitzero"`
	PaidOnly            bool                   `json:"paid_only"`
	PerUserRPM          base.Float64           `json:"per_user_rpm,omitzero"`
	PricingAdjustments  []PricingAdjustment    `json:"pricing_adjustments,omitzero"`
	PricingDefaultLabel string                 `json:"pricing_default_label,omitzero"`
	PricingDimensions   []PricingDimension     `json:"pricing_dimensions,omitzero"`
	PricingUnits        map[string]PricingUnit `json:"pricing_units,omitzero"`
	PricingVariants     []PricingVariant       `json:"pricing_variants,omitzero"`
	Pricing             struct {
		AudioInputPrice           base.Float64 `json:"audio_input_price,omitzero"`
		AudioOutputPrice          base.Float64 `json:"audio_output_price,omitzero"`
		AudioTokenPrice           base.Float64 `json:"audio_token_price,omitzero"`
		CachedTokenPrice          base.Float64 `json:"cached_token_price,omitzero"`
		CompletionAudioTokens     base.Float64 `json:"completionAudioTokens,omitzero"`
		CompletionTextTokens      base.Float64 `json:"completionTextTokens,omitzero"`
		CompletionTokens          base.Float64 `json:"completion_tokens,omitzero"`
		Currency                  string       `json:"currency,omitzero"`
		InputTokenPrice           base.Float64 `json:"input_token_price,omitzero"`
		OutputTokenPrice          base.Float64 `json:"output_token_price,omitzero"`
		PromptAudioTokens         base.Float64 `json:"promptAudioTokens,omitzero"`
		PromptCachedTokens        base.Float64 `json:"promptCachedTokens,omitzero"`
		PromptImageTokens         base.Float64 `json:"promptImageTokens,omitzero"`
		PromptTextTokens          base.Float64 `json:"promptTextTokens,omitzero"`
		PromptVideoTokens         base.Float64 `json:"promptVideoTokens,omitzero"`
		PromptTokens              base.Float64 `json:"prompt_tokens,omitzero"`
		CompletionReasoningTokens base.Float64 `json:"completionReasoningTokens,omitzero"`
		PromptCacheWriteTokens    base.Float64 `json:"promptCacheWriteTokens,omitzero"`
	} `json:"pricing,omitzero"`
	Provider                 string   `json:"provider"` // "api.navy", "azure", "bedrock", "scaleway"
	Publisher                string   `json:"publisher"`
	Reasoning                bool     `json:"reasoning"`
	Search                   bool     `json:"search"`
	SupportsStreaming        *bool    `json:"supports_streaming,omitzero"` // Omitted when the model streams.
	SupportsStructuredOutput bool     `json:"supports_structured_output,omitzero"`
	SupportsSystemMessages   bool     `json:"supportsSystemMessages"`
	Tier                     string   `json:"tier"` // "anonymous", "seed", "flower"
	Title                    string   `json:"title"`
	Tools                    bool     `json:"tools"`
	Uncensored               bool     `json:"uncensored"`
	Verified                 bool     `json:"verified,omitzero"` // Agent published by an official Pollinations account.
	Vision                   bool     `json:"vision"`
	Voices                   []string `json:"voices"`
	RequiredSafety           []string `json:"required_safety,omitzero"`
	SupportedEndpoints       []string `json:"supported_endpoints,omitzero"`
	SupportedParameters      []string `json:"supported_parameters,omitzero"`
	Health                   Health   `json:"health,omitzero"`
}

// GetID implements [genai.Model].
func (t *TextModel) GetID() string {
	return t.Name
}

func (t *TextModel) String() string {
	in := append([]string(nil), t.Inputs()...)
	sort.Strings(in)
	if t.Tools {
		in = append(in, "tools")
	}
	out := append([]string(nil), t.Outputs()...)
	sort.Strings(out)
	s := fmt.Sprintf("%s in:%s; out:%s", t.Name, strings.Join(in, ","), strings.Join(out, ","))
	if t.Provider != "" {
		s += "; provider:" + t.Provider
	}
	if t.Description != "" {
		s += "; " + t.Description
	}
	return s
}

// Context implements [genai.Model].
func (t *TextModel) Context() int64 {
	return t.ContextWindow
}

// Inputs returns the supported input modalities.
func (t *TextModel) Inputs() []string {
	if len(t.InputModalities) == 0 && t.MaxReferenceImages > 0 {
		return []string{"image", "text"}
	}
	return t.InputModalities
}

// Outputs returns the supported output modalities.
func (t *TextModel) Outputs() []string {
	if len(t.OutputModalities) == 0 && t.Category == "text" {
		return []string{"text"}
	}
	return t.OutputModalities
}

// TextModelsResponse is a list of text model metadata.
type TextModelsResponse []TextModel

// ToModels converts to a slice of [genai.Model].
func (r *TextModelsResponse) ToModels() []genai.Model {
	models := make([]genai.Model, len(*r))
	for i := range *r {
		models[i] = &(*r)[i]
	}
	return models
}

// Strings is generally a list of strings but can be a single string.
type Strings []string

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (s *Strings) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	var ss string
	if err := json.Unmarshal(b, &ss, dec.Options()); err == nil {
		*s = Strings{ss}
		return nil
	}
	return json.Unmarshal(b, (*[]string)(s), dec.Options())
}

//

// ErrorResponse is the provider-specific error response.
//
//nolint:errname // Preserve the exported provider wire type name.
type ErrorResponse struct {
	Success  bool       `json:"success,omitzero"`
	ErrorVal ErrorValue `json:"error"`
	Status   int64      `json:"status"`
	Details  struct {
		Detail string `json:"detail"`
		Error  struct {
			Message string `json:"message"`
			Type    string `json:"type"`
			Param   string `json:"param"`
			Code    string `json:"code"`
		} `json:"error"`
		Message   string            `json:"message"`
		QueueInfo map[string]string `json:"queueInfo"`
		Timestamp string            `json:"timestamp"`
		Provider  string            `json:"provider"`
		Errors    []struct {
			Path        []string     `json:"path"`
			Message     string       `json:"message"`
			Code        string       `json:"code"`
			UnionErrors []UnionError `json:"unionErrors"`
		} `json:"errors"`
		Success  bool           `json:"success,omitzero"`
		Result   base.Unknown   `json:"result"`
		Messages []base.Unknown `json:"messages"`
	} `json:"details"`

	Message            string       `json:"message"`
	Debug              base.Unknown `json:"debug"`
	DeprecatedEndpoint string       `json:"deprecated_endpoint,omitzero"`
	NewEndpoint        string       `json:"new_endpoint,omitzero"`
	Documentation      string       `json:"documentation,omitzero"`
	TimingInfo         []struct {
		Step      string `json:"step"`
		Timestamp int64  `json:"timestamp"`
	} `json:"timingInfo"`
	RequestID         string                    `json:"requestId"`
	RequestParameters map[string]jsontext.Value `json:"requestParameters"`
}

func (er *ErrorResponse) Error() string {
	suffix := ""
	if er.Details.Provider != "" {
		suffix = "; provider:" + er.Details.Provider
	}
	if len(er.Details.Errors) != 0 {
		return fmt.Sprintf("%s%s", er.Details.Errors[0].Message, suffix)
	}
	if er.Details.Error.Message != "" {
		// It already contains the Provider name.
		return fmt.Sprintf("%s/%s%s: %s%s", er.Details.Error.Type, er.Details.Error.Param, er.Details.Error.Code, er.Details.Error.Message, suffix)
	}
	if er.Details.Message != "" {
		return fmt.Sprintf("%s%s", er.Details.Message, suffix)
	}
	if er.Details.Detail != "" {
		return fmt.Sprintf("%s%s", er.Details.Detail, suffix)
	}
	if er.Message != "" {
		return fmt.Sprintf("%s %s%s", er.ErrorVal.String(), er.Message, suffix)
	}
	if er.ErrorVal.Message != "" {
		return fmt.Sprintf("%s%s", er.ErrorVal.String(), suffix)
	}
	return ""
}

// IsAPIError implements [base.ErrAPI].
func (er *ErrorResponse) IsAPIError() bool {
	return true
}

// UnionError represents an error with multiple possible types.
type UnionError struct {
	Issues []struct {
		Code        string       `json:"code"`
		Expected    string       `json:"expected"`
		Received    string       `json:"received"`
		Path        []string     `json:"path"`
		Message     string       `json:"message"`
		UnionErrors []UnionError `json:"unionErrors"`
	} `json:"issues"`
	Name string `json:"name"`
}

// ErrorValue handles the "error" field which can be either a string or an object.
type ErrorValue struct {
	Message   string        `json:"message"`
	Code      string        `json:"code"`
	Timestamp string        `json:"timestamp"`
	Details   *ErrorDetails `json:"details,omitzero"`
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (e *ErrorValue) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	// Try as a string first.
	var s string
	if err := json.Unmarshal(b, &s, dec.Options()); err == nil {
		e.Message = s
		return nil
	}
	// Otherwise, try as an object.
	type ev ErrorValue
	return json.Unmarshal(b, (*ev)(e), dec.Options())
}

func (e *ErrorValue) String() string {
	if e.Code != "" {
		return e.Code + ": " + e.Message
	}
	return e.Message
}

// ErrorDetails describes an error relayed from the upstream provider.
type ErrorDetails struct {
	Name           string `json:"name"`
	UpstreamHost   string `json:"upstreamHost,omitzero"`
	UpstreamStatus int    `json:"upstreamStatus,omitzero"`
	UpstreamBody   string `json:"upstreamBody,omitzero"`
}
