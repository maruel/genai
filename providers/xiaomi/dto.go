// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the Xiaomi MiMo OpenAI-compatible chat completion API.
//
// See https://platform.xiaomimimo.com/docs/en-US/api/chat/openai-api

package xiaomi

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
	"github.com/maruel/genai/internal/bb"
)

// GenOptionAudio specifies audio generation options for TTS models.
//
// See https://platform.xiaomimimo.com/docs/en-US/usage-guide/speech-synthesis-v2.5
type GenOptionAudio struct {
	// Voice is the voice to use for speech synthesis.
	//
	// For mimo-v2.5-tts: a built-in voice ID.
	// For mimo-v2.5-tts-voiceclone: a data URL with base64-encoded audio sample ("data:{mime};base64,{data}").
	//
	// Available built-in voices: https://platform.xiaomimimo.com/docs/en-US/usage-guide/speech-synthesis-v2.5#built-in-voice-list
	Voice string
	// Format is the output audio format. Defaults to "mp3".
	//
	// Supported: "mp3", "wav", "pcm16", "aac".
	Format string
	// OptimizeTextPreview controls whether the mimo-v2.5-tts-voicedesign model auto-polishes the
	// assistant message text before synthesis. When true, the assistant message can be omitted and
	// the model will generate it from the voice description in the user message.
	//
	// Only supported by mimo-v2.5-tts-voicedesign.
	OptimizeTextPreview bool
}

// Validate checks for invalid fields.
func (g *GenOptionAudio) Validate() error {
	return nil
}

// ChatRequest is documented at https://platform.xiaomimimo.com/docs/en-US/api/chat/openai-api
type ChatRequest struct {
	Model    string    `json:"model"`
	Messages []Message `json:"messages"`
	Stream   bool      `json:"stream"`
	Thinking struct {
		Type string `json:"type,omitzero"` // "enabled", "disabled"
	} `json:"thinking,omitzero"`
	Temperature    float64 `json:"temperature,omitzero"`
	MaxTokens      int64   `json:"max_completion_tokens,omitzero"`
	ResponseFormat struct {
		Type string `json:"type,omitzero"` // "text", "json_object"
	} `json:"response_format,omitzero"`
	Stop          []string `json:"stop,omitzero"`
	StreamOptions struct {
		IncludeUsage bool `json:"include_usage,omitzero"`
	} `json:"stream_options,omitzero"`
	TopP        float64        `json:"top_p,omitzero"`
	FreqPenalty float64        `json:"frequency_penalty,omitzero"`
	PresPenalty float64        `json:"presence_penalty,omitzero"`
	ToolChoice  string         `json:"tool_choice,omitzero"` // "auto"
	Tools       []ToolOrSearch `json:"tools,omitzero"`
	Audio       struct {
		// Format is the output audio format. Defaults to "mp3".
		// Supported: "mp3", "wav", "pcm16", "aac".
		Format string `json:"format,omitzero"`
		// Voice is the voice ID for built-in voices, or a data URL for voice cloning.
		// Built-in voices: https://platform.xiaomimimo.com/docs/en-US/usage-guide/speech-synthesis-v2.5#built-in-voice-list
		Voice string `json:"voice,omitzero"`
		// OptimizeTextPreview auto-polishes text before synthesis (mimo-v2.5-tts-voicedesign only).
		OptimizeTextPreview bool `json:"optimize_text_preview,omitzero"`
	} `json:"audio,omitzero"`
}

// Init initializes the provider specific completion request with the generic completion request.
func (c *ChatRequest) Init(msgs genai.Messages, model string, opts ...genai.GenOption) error {
	c.Model = model
	if err := msgs.Validate(); err != nil {
		return err
	}
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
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
				c.Thinking.Type = "disabled"
			case genai.EffortMinimal, genai.EffortLow, genai.EffortMedium, genai.EffortHigh, genai.EffortXHigh, genai.EffortMax:
				c.Thinking.Type = "enabled"
			default:
				unsupported = append(unsupported, "EffortLevel")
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
					c.ToolChoice = "auto" // MiMo only supports "auto"
				case genai.ToolCallNone:
					c.ToolChoice = "auto"
				}
				c.Tools = make([]ToolOrSearch, len(v.Tools))
				for i, t := range v.Tools {
					fn := Tool{Type: "function"}
					fn.Function.Name = t.Name
					fn.Function.Description = t.Description
					fn.Function.Strict = true
					s, err := t.GetInputSchema()
					if err != nil {
						errs = append(errs, err)
					}
					fn.Function.Parameters = s
					c.Tools[i] = ToolOrSearch{Tool: &fn}
				}
			}
		case *genai.GenOptionWeb:
			if v.Search {
				ws := &WebSearchTool{Type: "web_search", ForceSearch: true}
				c.Tools = append(c.Tools, ToolOrSearch{WebSearch: ws})
			}
			if v.Fetch {
				errs = append(errs, errors.New("unsupported GenOptionWeb.Fetch"))
			}
		case *GenOptionAudio:
			if v.Format != "" {
				c.Audio.Format = v.Format
			} else {
				c.Audio.Format = "mp3"
			}
			c.Audio.Voice = v.Voice
			c.Audio.OptimizeTextPreview = v.OptimizeTextPreview
		case *genai.GenOptionAudio:
			// No provider-specific settings.
			if c.Audio.Format == "" {
				c.Audio.Format = "mp3"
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
		case len(msgs[i].Requests) > 1:
			for j := range msgs[i].Requests {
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
	if len(unsupported) > 0 && len(errs) == 0 {
		return &base.ErrNotSupported{Options: unsupported}
	}
	return errors.Join(errs...)
}

// SetStream sets the streaming mode.
func (c *ChatRequest) SetStream(stream bool) {
	c.Stream = stream
}

// Contents is a collection of content blocks with custom marshaling.
//
// When marshaling, if the contents is a single text block, it's marshaled as a string.
// When unmarshaling, it handles both string and array formats.
//
//nolint:recvcheck // Preserve the legacy value-receiver MarshalJSON method.
type Contents []Content

// MarshalJSON implements [json.Marshaler].
func (c Contents) MarshalJSON() ([]byte, error) {
	if len(c) == 1 && c[0].Type == ContentText {
		return json.Marshal(c[0].Text, internal.JSONMarshalOptions)
	}
	return json.Marshal([]Content(c), internal.JSONMarshalOptions)
}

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

// Message is documented at https://platform.xiaomimimo.com/docs/en-US/api/chat/openai-api
type Message struct {
	Role             string       `json:"role,omitzero"` // "system", "assistant", "user"
	Name             string       `json:"name,omitzero"`
	Content          Contents     `json:"content,omitzero"`
	ReasoningContent string       `json:"reasoning_content,omitzero"`
	ToolCalls        []ToolCall   `json:"tool_calls,omitzero"`
	ToolCallID       string       `json:"tool_call_id,omitzero"`
	Annotations      []Annotation `json:"annotations,omitzero"`
	FinalTextPreview string       `json:"final_text_preview,omitzero"` // TTS: the final text after polishing.
	Audio            struct {
		ID         string `json:"id,omitzero"`         // For TTS responses, the audio ID.
		Data       string `json:"data,omitzero"`       // Base64-encoded audio data.
		ExpiresAt  int64  `json:"expires_at,omitzero"` // Unix timestamp when the audio expires.
		Transcript string `json:"transcript,omitzero"` // Transcript of the generated audio.
	} `json:"audio,omitzero"`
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
	m.Name = in.User
	if len(in.Requests) == 1 {
		if in.Requests[0].Text != "" {
			m.Content = Contents{{Type: ContentText, Text: in.Requests[0].Text}}
			return nil
		}
		if !in.Requests[0].Doc.IsZero() {
			return m.fromDoc(&in.Requests[0].Doc)
		}
		return errors.New("unknown Request type")
	}
	for i := range in.Replies {
		if len(in.Replies[i].Opaque) != 0 {
			return fmt.Errorf("reply #%d: field Reply.Opaque not supported", i)
		}
		switch {
		case in.Replies[i].Text != "":
			m.Content = append(m.Content, Content{Type: ContentText, Text: in.Replies[i].Text})
		case !in.Replies[i].Doc.IsZero():
			mimeType, data, err := in.Replies[i].Doc.Read(10 * 1024 * 1024)
			if err != nil {
				return fmt.Errorf("reply #%d: failed to read document: %w", i, err)
			}
			if in.Replies[i].Doc.URL != "" {
				return fmt.Errorf("reply #%d: xiaomi doesn't support document content blocks with URLs", i)
			}
			if !strings.HasPrefix(mimeType, "text/") {
				return fmt.Errorf("reply #%d: xiaomi only supports text documents, got %s", i, mimeType)
			}
			m.Content = append(m.Content, Content{Type: ContentText, Text: string(data)})
		case in.Replies[i].Reasoning != "":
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
	if len(in.ToolCallResults) != 0 {
		// TODO: Multimodal tool results: tool message content accepts image_url,
		// input_audio and video_url parts on mimo-v2.6 flash and pro, see
		// https://mimo.mi.com/static/docs/api/chat/openai-api-post.md
		// genai.ToolCallResult.Result is a string, so tool results are text only.
		// Map documents here once ToolCallResult can carry them. Every site sharing
		// this gap starts with "TODO: Multimodal tool results".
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
		if c.Type == ContentText && c.Text != "" {
			out.Replies = append(out.Replies, genai.Reply{Text: c.Text})
		}
	}
	// Handle TTS audio output.
	if m.Audio.Data != "" {
		audioData, err := base64.StdEncoding.DecodeString(m.Audio.Data)
		if err != nil {
			return fmt.Errorf("failed to decode audio data: %w", err)
		}
		out.Replies = append(out.Replies, genai.Reply{
			Doc: genai.Doc{
				Filename: "audio.wav",
				Src:      &bb.BytesBuffer{D: audioData},
			},
		})
	}
	for i := range m.ToolCalls {
		out.Replies = append(out.Replies, genai.Reply{})
		m.ToolCalls[i].To(&out.Replies[len(out.Replies)-1].ToolCall)
	}
	for _, a := range m.Annotations {
		if a.Type != "url_citation" {
			if !internal.BeLenient {
				return fmt.Errorf("unsupported annotation type %q", a.Type)
			}
			continue
		}
		c := genai.Citation{
			Sources: []genai.CitationSource{{
				Type:  genai.CitationWeb,
				Title: a.Title,
				URL:   a.URL,
			}},
		}
		out.Replies = append(out.Replies, genai.Reply{Citation: c})
	}
	return nil
}

// fromDoc converts a genai.Doc to the appropriate MiMo content format.
func (m *Message) fromDoc(doc *genai.Doc) error {
	mimeType, data, err := doc.Read(10 * 1024 * 1024)
	if err != nil {
		return fmt.Errorf("failed to read document: %w", err)
	}
	if mimeType == "" {
		return fmt.Errorf("unspecified mime type for URL %q", doc.URL)
	}
	switch {
	case strings.HasPrefix(mimeType, "image/"):
		c := Content{Type: ContentImageURL}
		if doc.URL == "" {
			c.ImageURL.URL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
		} else {
			c.ImageURL.URL = doc.URL
		}
		m.Content = Contents{c}
	case strings.HasPrefix(mimeType, "audio/"):
		if doc.URL != "" {
			return errors.New("URL to audio file not supported")
		}
		c := Content{Type: ContentInputAudio}
		c.InputAudio.Data = base64.StdEncoding.EncodeToString(data)
		switch mimeType {
		case "audio/mpeg":
			c.InputAudio.Format = "mp3"
		case "audio/wav":
			c.InputAudio.Format = "wav"
		default:
			c.InputAudio.Format = "mp3"
		}
		m.Content = Contents{c}
	case strings.HasPrefix(mimeType, "video/"):
		c := Content{Type: ContentVideoURL}
		if doc.URL == "" {
			c.VideoURL.URL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
		} else {
			c.VideoURL.URL = doc.URL
		}
		m.Content = Contents{c}
	case strings.HasPrefix(mimeType, "text/"):
		if doc.URL != "" {
			return fmt.Errorf("%s documents must be provided inline, not as a URL", mimeType)
		}
		m.Content = Contents{{Type: ContentText, Text: string(data)}}
	default:
		return fmt.Errorf("unsupported mime type: %s", mimeType)
	}
	return nil
}

// Annotation is a provider-specific annotation.
type Annotation struct {
	Type        string `json:"type,omitzero"` // "url_citation"
	URL         string `json:"url,omitzero"`
	Title       string `json:"title,omitzero"`
	Summary     string `json:"summary,omitzero"`
	SiteName    string `json:"site_name,omitzero"`
	LogoURL     string `json:"logo_url,omitzero"`
	PublishTime string `json:"publish_time,omitzero"`
}

// Content is a provider-specific content block.
type Content struct {
	Type ContentType `json:"type,omitzero"`

	// Type == "text"
	Text string `json:"text,omitzero"`

	// Type == "image_url"
	ImageURL struct {
		URL string `json:"url,omitzero"`
	} `json:"image_url,omitzero"`

	// Type == "input_audio"
	InputAudio struct {
		Data   string `json:"data,omitzero"`   // base64 encoded or URL
		Format string `json:"format,omitzero"` // "mp3", "wav"
	} `json:"input_audio,omitzero"`

	// Type == "video_url"
	VideoURL struct {
		URL             string  `json:"url,omitzero"`
		FPS             float64 `json:"fps,omitzero"`
		MediaResolution string  `json:"media_resolution,omitzero"` // "default", "max"
	} `json:"video_url,omitzero"`
}

// ContentType is a provider-specific content type.
type ContentType string

// Content type values.
const (
	ContentText       ContentType = "text"
	ContentImageURL   ContentType = "image_url"
	ContentInputAudio ContentType = "input_audio"
	ContentVideoURL   ContentType = "video_url"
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
		Strict      bool             `json:"strict,omitzero"`
	} `json:"function"`
}

// WebSearchTool represents the built-in web search tool.
type WebSearchTool struct {
	Type        string `json:"type"` // "web_search"
	MaxKeyword  int64  `json:"max_keyword,omitzero"`
	ForceSearch bool   `json:"force_search,omitzero"`
	Limit       int64  `json:"limit,omitzero"`
}

// ToolOrSearch is an entry in the tools array that can be either a function tool or a web search tool.
type ToolOrSearch struct {
	Tool      *Tool          `json:"-"`
	WebSearch *WebSearchTool `json:"-"`
}

// MarshalJSON implements [json.Marshaler].
func (t ToolOrSearch) MarshalJSON() ([]byte, error) {
	if t.WebSearch != nil {
		return json.Marshal(t.WebSearch, internal.JSONMarshalOptions)
	}
	return json.Marshal(t.Tool, internal.JSONMarshalOptions)
}

// ChatResponse is the provider-specific chat completion response.
type ChatResponse struct {
	ID      string `json:"id"`
	Choices []struct {
		FinishReason FinishReason `json:"finish_reason"`
		Index        int64        `json:"index"`
		Message      Message      `json:"message"`
	} `json:"choices"`
	Created int64  `json:"created"`
	Model   string `json:"model"`
	Object  string `json:"object"`
	Usage   Usage  `json:"usage"`

	audioFormat string // Set by GenSync after Init; used by toResult for Doc filenames.
}

// ToResult converts the response to a [genai.Result].
func (c *ChatResponse) ToResult() (genai.Result, error) {
	out := genai.Result{}
	c.Usage.To(&out.Usage)
	if len(c.Choices) != 1 {
		return out, fmt.Errorf("expected 1 choice, got %#v", c.Choices)
	}
	out.Usage.FinishReason = c.Choices[0].FinishReason.ToFinishReason()
	if err := c.Choices[0].Message.To(&out.Message); err != nil {
		return out, err
	}
	// Fix audio Doc filenames to match requested format.
	if c.audioFormat != "" {
		for i := range out.Replies {
			if out.Replies[i].Doc.Filename == "audio.wav" {
				out.Replies[i].Doc.Filename = "audio." + c.audioFormat
			}
		}
	}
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
	case FinishRepetition:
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
	FinishRepetition    FinishReason = "repetition_truncation"
)

// Usage is the provider-specific token usage.
type Usage struct {
	CompletionTokens        int64 `json:"completion_tokens"`
	PromptTokens            int64 `json:"prompt_tokens"`
	TotalTokens             int64 `json:"total_tokens"`
	CompletionTokensDetails struct {
		ReasoningTokens int64 `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
	PromptTokensDetails struct {
		CachedTokens int64 `json:"cached_tokens"`
		ImageTokens  int64 `json:"image_tokens"`
		AudioTokens  int64 `json:"audio_tokens"`
		VideoTokens  int64 `json:"video_tokens"`
	} `json:"prompt_tokens_details"`
	WebSearchUsage struct {
		ToolUsage int64 `json:"tool_usage"`
		PageUsage int64 `json:"page_usage"`
	} `json:"web_search_usage,omitzero"`
}

// To copies the token counts into out, leaving the other fields intact.
//
// prompt_tokens includes prompt_tokens_details.cached_tokens.
func (u *Usage) To(out *genai.Usage) {
	out.InputTokens = u.PromptTokens
	out.InputCachedTokens = u.PromptTokensDetails.CachedTokens
	out.ReasoningTokens = u.CompletionTokensDetails.ReasoningTokens
	out.OutputTokens = u.CompletionTokens
}

// ChatStreamChunkResponse is the provider-specific streaming chat chunk.
type ChatStreamChunkResponse struct {
	ID                string `json:"id"`
	Object            string `json:"object"`
	Created           int64  `json:"created"`
	Model             string `json:"model"`
	SystemFingerprint string `json:"system_fingerprint"`
	Choices           []struct {
		Index        int64        `json:"index"`
		Delta        Message      `json:"delta"`
		FinishReason FinishReason `json:"finish_reason"`
	} `json:"choices"`
	Usage Usage `json:"usage"`
}

// Model is the provider-specific model metadata.
type Model struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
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
	switch {
	case strings.HasPrefix(m.ID, "mimo-v2.5"):
		return 1048576 // 1M tokens
	case strings.HasPrefix(m.ID, "mimo-v2"):
		return 262144 // 256K tokens
	default:
		return 0
	}
}

// ModelsResponse represents the response structure for MiMo models listing.
type ModelsResponse struct {
	Object string  `json:"object"`
	Data   []Model `json:"data"`
}

// ToModels converts MiMo models to [genai.Model] interfaces.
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
