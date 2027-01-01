// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the Anthropic Messages API.
//
// SDK reference: https://github.com/anthropics/anthropic-sdk-go/tree/v2.18.0
// Commit: 06b58418d568dbb9b59bdd7a8b9fef740c584d61
// API index: https://github.com/anthropics/anthropic-sdk-go/blob/06b58418d568dbb9b59bdd7a8b9fef740c584d61/api.md
//
// Type names match the upstream API documentation:
//
//	https://docs.anthropic.com/en/api/messages
//	https://docs.anthropic.com/en/api/messages-streaming
//	https://docs.anthropic.com/en/api/creating-message-batches
//	https://docs.anthropic.com/en/api/files
//	https://docs.anthropic.com/en/api/models-list

package anthropic

import (
	"bytes"
	_ "embed"
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
)

// TODO: Add beta clear-thinking and clear-tool-use edits, standalone summarize
// compaction, signed compaction blocks and deltas, applied edits, input
// transformations, and iteration usage. Preserve signed history across sync,
// streaming, and batches. Verify resume, cancellation, and token counting.
// TODO: Design server-managed thread create/send and continuation separately
// from caller-supplied history. Survey passive fallback and billing/usage DTOs.
// TODO: Let raw callers send explicit zero for applicable sampling controls while
// preserving fields that existing callers set by value.

// ChatRequest is documented at https://docs.anthropic.com/en/api/messages
type ChatRequest struct {
	Model      string      `json:"model,omitzero"`
	MaxTokens  int64       `json:"max_tokens"`
	Messages   []Message   `json:"messages"`
	Container  string      `json:"container,omitzero"` // identifier for reuse across requests
	MCPServers []MCPServer `json:"mcp_servers,omitzero"`
	Metadata   struct {
		UserID string `json:"user_id,omitzero"` // Should be a hash or UUID, opaque, to detect abuse, no PII
	} `json:"metadata,omitzero"`
	InferenceGeo  string          `json:"inference_geo,omitzero"`
	ServiceTier   string          `json:"service_tier,omitzero"` // "auto", "standard_only"
	StopSequences []string        `json:"stop_sequences,omitzero"`
	Stream        bool            `json:"stream,omitzero"`
	System        []SystemMessage `json:"system,omitzero"`      // Must be type "text"
	Temperature   float64         `json:"temperature,omitzero"` // [0, 1]
	Thinking      Thinking        `json:"thinking,omitzero"`
	ToolChoice    ToolChoice      `json:"tool_choice,omitzero"`
	Tools         []Tool          `json:"tools,omitzero"`
	TopK          int64           `json:"top_k,omitzero"` // [1, ]
	TopP          float64         `json:"top_p,omitzero"` // [0, 1]
	OutputConfig  OutputConfig    `json:"output_config,omitzero"`
	// CacheControl enables automatic caching at the last cacheable block.
	CacheControl CacheControl `json:"cache_control,omitzero"`
	// Diagnostics opts into cache-miss reporting.
	Diagnostics *DiagnosticsRequest `json:"diagnostics,omitzero"`
	// Speed configures inference speed. Some models require the fast-mode beta.
	Speed UsageSpeed `json:"speed,omitzero"`
}

// Init initializes the provider specific completion request with the generic completion request.
func (c *ChatRequest) Init(msgs genai.Messages, model string, opts ...genai.GenOption) error {
	return c.initImpl(msgs, model, true, opts...)
}

// SetStream sets the streaming mode.
func (c *ChatRequest) SetStream(stream bool) {
	c.Stream = stream
}

func (c *ChatRequest) initOptionsText(v *genai.GenOptionText) ([]string, error) {
	var unsupported []string
	if v.TopLogprobs > 0 {
		unsupported = append(unsupported, "GenOptionText.TopLogprobs")
	}
	if v.MaxTokens != 0 {
		c.MaxTokens = v.MaxTokens
	}
	c.Temperature = v.Temperature
	if v.SystemPrompt != "" {
		c.System = []SystemMessage{{Type: "text", Text: v.SystemPrompt}}
	}
	c.TopP = v.TopP
	c.TopK = v.TopK
	c.StopSequences = v.Stop
	if v.DecodeAs != nil {
		s, err := v.DecodeSchema()
		if err != nil {
			return unsupported, err
		}
		c.OutputConfig.Format = OutputFormat{
			Type:   "json_schema",
			Schema: s,
		}
	} else if v.ReplyAsJSON {
		c.OutputConfig.Format = OutputFormat{
			Type:   "json_schema",
			Schema: jsontext.Value(`{"type":"object"}`),
		}
	}
	return unsupported, nil
}

func (c *ChatRequest) initOptionsTools(v *genai.GenOptionTools) error {
	// TODO: Qualify raw strictness, examples, caller restrictions, deferred
	// loading and eager streaming with recorded turns and schema errors
	// before defining portable options for behavior shared across providers.
	if len(v.Tools) != 0 {
		switch v.Force {
		case genai.ToolCallAny:
			c.ToolChoice.Type = ToolChoiceAuto
		case genai.ToolCallRequired:
			c.ToolChoice.Type = ToolChoiceAny
		case genai.ToolCallNone:
			c.ToolChoice.Type = ToolChoiceNone
		}
		c.Tools = make([]Tool, len(v.Tools))
		for i, t := range v.Tools {
			// Weirdly enough, we must not set the type. See example at
			// https://docs.anthropic.com/en/docs/build-with-claude/tool-use/overview
			// c.Tools[i].Type = ToolCustom
			c.Tools[i].Name = t.Name
			c.Tools[i].Description = t.Description
			s, err := t.GetInputSchema()
			if err != nil {
				return err
			}
			c.Tools[i].InputSchema = s
		}
	}
	return nil
}

func (c *ChatRequest) initOptionsWeb(v *genai.GenOptionWeb) {
	// TODO: Qualify newer web search and fetch versions, URL-source constraints,
	// citations, response inclusion and fetch caching before changing defaults.
	if v.Search {
		// https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/web-search-tool
		c.Tools = append(c.Tools, Tool{
			Type: ToolWebSearch20250305,
			Name: "web_search",
			// MaxUses: 10,
		})
	}
	if v.Fetch {
		// https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/web-fetch-tool
		c.Tools = append(c.Tools, Tool{
			Type: ToolWebFetch20250910,
			Name: "web_fetch",
		})
	}
}

func (c *ChatRequest) initThinking(l genai.EffortLevel, md *modelData, known bool) error {
	if l != "" {
		switch {
		case l == genai.EffortOff && (!known || md.Thinking.Disabled):
			c.Thinking = Thinking{Type: ThinkingDisabled}
		case l == genai.EffortOff && md.Thinking.BetweenTools:
			c.Thinking = Thinking{Type: ThinkingBetweenTools}
		case !known || md.Thinking.Adaptive:
			c.Thinking = Thinking{Type: ThinkingAdaptive, Display: ThinkingDisplaySummarized}
			var e Effort
			switch l {
			case genai.EffortOff, genai.EffortMinimal, genai.EffortLow:
				e = EffortLow
			case genai.EffortMedium:
				e = EffortMedium
			case genai.EffortHigh:
				e = EffortHigh
			case genai.EffortXHigh:
				e = EffortXHigh
			case genai.EffortMax:
				e = EffortMax
			default:
				return &base.ErrNotSupported{Options: []string{"EffortLevel"}}
			}
			if known && !md.supportsEffort(e) {
				// Clamp effort to the model's supported range.
				if l == genai.EffortMax || l == genai.EffortXHigh {
					for _, candidate := range []Effort{EffortMax, EffortXHigh, EffortHigh, EffortMedium, EffortLow} {
						if md.supportsEffort(candidate) {
							e = candidate
							break
						}
					}
				} else {
					for _, candidate := range []Effort{EffortLow, EffortMedium, EffortHigh, EffortXHigh, EffortMax} {
						if md.supportsEffort(candidate) {
							e = candidate
							break
						}
					}
				}
			}
			c.OutputConfig.Effort = e
		case md.Thinking.Enabled:
			var n int64
			switch l {
			case genai.EffortOff, genai.EffortMinimal, genai.EffortLow:
				n = 1024
			case genai.EffortMedium:
				n = 8192
			case genai.EffortHigh:
				n = 16384
			case genai.EffortXHigh:
				n = 24576
			case genai.EffortMax:
				n = 32768
			default:
				return &base.ErrNotSupported{Options: []string{"EffortLevel"}}
			}
			if c.MaxTokens != 0 {
				n = min(n, c.MaxTokens-1)
			}
			if n < 1024 {
				return fmt.Errorf("thinking needs MaxTokens greater than 1024, got %d", c.MaxTokens)
			}
			c.Thinking = Thinking{Type: ThinkingEnabled, BudgetTokens: n}
		case l != genai.EffortOff:
			return &base.ErrNotSupported{Options: []string{"EffortLevel"}}
		default:
		}
	}
	return nil
}

// unknownModelMaxTokens is the output limit for a model without known capabilities, since Anthropic rejects
// requests without one. Every current model accepts it.
const unknownModelMaxTokens = 32000

func (c *ChatRequest) initImpl(msgs genai.Messages, model string, cache bool, opts ...genai.GenOption) error {
	c.Model = model
	if err := msgs.Validate(); err != nil {
		return err
	}
	var errs []error
	var unsupported []string
	msgToCache := 0
	var thinking genai.EffortLevel
	md, hasModelData := embeddedModels[model]
	for _, opt := range opts {
		if v, ok := opt.(*modelData); ok {
			md = *v
			hasModelData = true
		}
	}
	if hasModelData {
		c.Thinking = md.defaultThinking()
		// Anthropic requires a non-zero max_tokens.
		c.MaxTokens = md.MaxOutputTokens
	} else {
		c.Thinking = Thinking{Type: ThinkingAdaptive, Display: ThinkingDisplaySummarized}
		c.MaxTokens = unknownModelMaxTokens
	}
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return err
		}
		switch v := opt.(type) {
		case *modelData:
			// Applied above.
		case *GenOptionText:
			if cache {
				msgToCache = v.MessagesToCache
			} else if v.MessagesToCache != 0 {
				unsupported = append(unsupported, "GenOptionText.MessagesToCache")
			}
			c.InferenceGeo = v.InferenceGeo
			c.CacheControl = v.CacheControl
		case genai.EffortLevel:
			thinking = v
		case genai.ReasoningOutput:
		case *genai.GenOptionText:
			u, err := c.initOptionsText(v)
			unsupported = append(unsupported, u...)
			if err != nil {
				errs = append(errs, err)
			}
		case *genai.GenOptionTools:
			if err := c.initOptionsTools(v); err != nil {
				errs = append(errs, err)
			}
		case *genai.GenOptionWeb:
			c.initOptionsWeb(v)
		default:
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}

	if thinking != "" {
		if err := c.initThinking(thinking, &md, hasModelData); err != nil {
			errs = append(errs, err)
		}
	}

	// Post process to take into account limitations by the provider.
	// Forced tool use is incompatible with thinking.
	// https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking
	if c.Thinking.Type != "" && c.Thinking.Type != ThinkingDisabled && c.ToolChoice.Type == ToolChoiceAny {
		unsupported = append(unsupported, "GenOptionTools.Force")
		c.ToolChoice.Type = ToolChoiceAuto
	}

	c.Messages = make([]Message, 0, len(msgs))
	for i := range msgs {
		c.Messages = append(c.Messages, Message{})
		if err := c.Messages[len(c.Messages)-1].From(&msgs[i]); err != nil {
			errs = append(errs, fmt.Errorf("message #%d: %w", i, err))
		}
		if i == msgToCache-1 {
			c.Messages[i].CacheControl.Type = CacheControlEphemeral
		}
		if len(errs) == 0 {
			if err := c.Messages[len(c.Messages)-1].Validate(); err != nil {
				errs = append(errs, fmt.Errorf("message #%d: %w", i, err))
			}
		}
	}
	// If we have unsupported features but no other errors, return a structured error.
	if len(unsupported) > 0 && len(errs) == 0 {
		return &base.ErrNotSupported{Options: unsupported}
	}
	return errors.Join(errs...)
}

// TODO: Support TTL on explicit block markers without breaking callers that
// assign the existing anonymous structs. Qualify mixed automatic and explicit
// markers at the provider limits.

// CacheControl enables automatic prompt caching. Set Type to [CacheControlEphemeral].
type CacheControl struct {
	Type CacheControlType `json:"type"`
	TTL  CacheTTL         `json:"ttl,omitzero"`
}

// CacheControlType selects a prompt-cache policy.
type CacheControlType string

// CacheControlEphemeral enables temporary prompt caching.
const CacheControlEphemeral CacheControlType = "ephemeral"

// CacheTTL is the lifetime of a prompt-cache entry.
type CacheTTL string

const (
	// CacheTTL5Minutes is the default cache lifetime.
	CacheTTL5Minutes CacheTTL = "5m"
	// CacheTTL1Hour requests a one-hour cache lifetime.
	CacheTTL1Hour CacheTTL = "1h"
)

// DiagnosticsRequest opts into cache-miss reporting. A non-nil request with no
// previous message ID sends JSON null to opt in on the first turn.
type DiagnosticsRequest struct {
	PreviousMessageID *string `json:"previous_message_id"`
}

// TODO: Model the beta task budget and legacy beta output format on the
// create/count endpoints that accept them.

// OutputConfig is documented at https://docs.anthropic.com/en/api/messages#body-output-config
type OutputConfig struct {
	Effort Effort       `json:"effort,omitzero"`
	Format OutputFormat `json:"format,omitzero"`
}

// OutputFormat is documented at https://docs.anthropic.com/en/api/messages#body-output-config-format
type OutputFormat struct {
	Type   string           `json:"type,omitzero"`
	Schema genai.JSONSchema `json:"schema,omitzero"`
}

// TODO: Add MCP v2 listing DTOs.

// MCPServer is documented at https://docs.anthropic.com/en/api/messages#body-mcp-servers
//
// https://docs.anthropic.com/en/docs/agents-and-tools/mcp-connector
// states that HTTP header "anthropic-beta": "mcp-client-2025-11-20"
// is required. Both SSE and Streamable HTTP transports are supported.
type MCPServer struct {
	Name               string `json:"name"` //
	Type               string `json:"type"` // "url"
	URL                string `json:"url"`
	AuthorizationToken string `json:"authorization_token,omitzero"`
	// Deprecated: mcp-client-2025-11-20 replaces it with a [Tool] of Type
	// [ToolMCPToolset].
	ToolConfiguration ToolConfiguration `json:"tool_configuration,omitzero"`
}

// ToolConfiguration configures tool calling behavior.
//
// Deprecated: mcp-client-2025-11-20 replaces it with a [Tool] of Type
// [ToolMCPToolset].
type ToolConfiguration struct {
	AllowedTools []string `json:"allowed_tools,omitzero"`
	Enabled      bool     `json:"enabled,omitzero"`
}

// MCPToolConfig configures the tools of a [Tool] of Type [ToolMCPToolset].
type MCPToolConfig struct {
	Enabled      *bool `json:"enabled,omitzero"`       // Default is true.
	DeferLoading *bool `json:"defer_loading,omitzero"` // Default is false.
}

// SystemMessage is used in the system prompt.
type SystemMessage struct {
	Type         string `json:"type,omitzero"` // "text"
	Text         string `json:"text,omitzero"`
	CacheControl struct {
		Type CacheControlType `json:"type,omitzero"`
	} `json:"cache_control,omitzero"`
	Citations []Citation `json:"citations,omitzero"`
}

// Message is documented at https://docs.anthropic.com/en/api/messages
type Message struct {
	Type string `json:"type,omitzero"` // "message"
	Role string `json:"role"`          // "assistant", "user"
	// Anthropic's Content doesn't distinguish between actual content (text,
	// documents) and tool use.
	Content      []Content `json:"content"`
	CacheControl struct {
		Type CacheControlType `json:"type,omitzero"`
	} `json:"cache_control,omitzero"`
}

// Validate checks for invalid fields.
func (m *Message) Validate() error {
	return m.validate(true)
}

// From converts from the genai equivalent.
func (m *Message) From(in *genai.Message) error {
	switch r := in.Role(); r {
	case "assistant", "user":
		m.Role = r
	case "computer":
		m.Role = "user"
	default:
		return &internal.BadError{Err: fmt.Errorf("unsupported role %q", r)}
	}
	m.Content = make([]Content, 0, len(in.Requests)+len(in.Replies)+len(in.ToolCallResults))
	for i := range in.Requests {
		m.Content = append(m.Content, Content{})
		if err := m.Content[len(m.Content)-1].FromRequest(&in.Requests[i]); err != nil {
			return fmt.Errorf("request #%d: %w", i, err)
		}
	}
	for i := range in.Replies {
		c := Content{}
		if skip, err := c.FromReply(&in.Replies[i]); err != nil {
			return fmt.Errorf("reply #%d: %w", i, err)
		} else if !skip {
			m.Content = append(m.Content, c)
		}
	}
	for i := range in.ToolCallResults {
		m.Content = append(m.Content, Content{})
		m.Content[len(m.Content)-1].FromToolCallResult(&in.ToolCallResults[i])
	}
	return nil
}

// To converts to the genai equivalent.
func (m *Message) To(out *genai.Message) error {
	// Make sure the message was initialized properly before converting.
	// Ask for a "non-strict" check because sometimes the server replies with an invalid message (!)
	if err := m.validate(false); err != nil {
		return err
	}
	// We need to split actual content and tool calls.
	for i := range m.Content {
		replies, err := m.Content[i].To()
		if err != nil {
			return fmt.Errorf("reply #%d: %w", i, err)
		}
		out.Replies = append(out.Replies, replies...)
	}
	return nil
}

func (m *Message) validate(strict bool) error {
	if m.Type != "" && m.Type != "message" {
		// Allow empty type, it is not required.
		return &internal.BadError{Err: fmt.Errorf("implement message type %q", m.Type)}
	}
	switch m.Role {
	case "assistant", "user":
		// Valid.
	case "":
		return &internal.BadError{Err: errors.New("message doesn't have role defined")}
	default:
		return &internal.BadError{Err: fmt.Errorf("unsupported role %q", m.Role)}
	}
	if len(m.Content) == 0 {
		return &internal.BadError{Err: errors.New("message doesn't have content defined")}
	}
	for i := range m.Content {
		if err := m.Content[i].validate(strict); err != nil {
			return fmt.Errorf("content block %d: %w", i, err)
		}
	}
	return nil
}

// Contents is a []Content with custom JSON unmarshaling that accepts both a single object and an array.
//
// The web_fetch_tool_result API returns "content": {...} (single object) unlike web_search_tool_result which
// returns "content": [...] (array).
type Contents []Content

// UnmarshalJSONFrom handles both single object and array JSON content.
func (c *Contents) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	data, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	data = bytes.TrimSpace(data)
	if len(data) == 0 {
		return nil
	}
	if data[0] == '[' {
		return json.Unmarshal(data, (*[]Content)(c), dec.Options())
	}
	var single Content
	if err := json.Unmarshal(data, &single, dec.Options()); err != nil {
		return err
	}
	*c = []Content{single}
	return nil
}

// TODO: Model search-result inputs, file/container uploads, tool references,
// toolset calls and versioned result unions. Replay them through
// [Content.FromReply] and [ProcessStream], retaining call and toolset metadata,
// encrypted web search content, and successful and errored web tool results.

// Content is a recursive data type of content.
type Content struct {
	// Type is what this content is, which defines which fields are valid. Some types are only valid at the root
	// level and some types are only valid in embedded content.
	Type ContentType `json:"type"`
	// Type == [ContentText].
	Text string `json:"text,omitzero"`

	// Type == [ContentThinking].
	Thinking  string `json:"thinking,omitzero"`
	Signature []byte `json:"signature,omitzero"`

	// Type == [ContentRedactedThinking].
	Data string `json:"data,omitzero"`

	// Type == [ContentText], [ContentImage], [ContentDocument], [ContentToolUse], [ContentToolResult].
	CacheControl struct {
		Type CacheControlType `json:"type,omitzero"`
	} `json:"cache_control,omitzero"`

	// Type == [ContentText], [ContentDocument].
	Citations Citations `json:"citations,omitzero"`

	// Type == [ContentImage], [ContentDocument].
	Source Source `json:"source,omitzero"`

	// Type == [ContentToolUse], [ContentServerToolUse], [ContentMCPToolUse].
	ID string `json:"id,omitzero"`
	// For [ContentServerToolUse], it will be {"query": "..."}. For [ContentMCPToolUse], it depends on the MCP
	// server.
	Input map[string]jsontext.Value `json:"input,omitzero"`
	// Type == [ContentToolUse], [ContentServerToolUse], [ContentMCPToolUse].
	Name string `json:"name,omitzero"`
	// Type == [ContentToolUse]; indicates what invoked the tool call.
	Caller Caller `json:"caller,omitzero"`

	// Type == [ContentToolResult], [ContentMCPToolResult].
	ToolUseID string `json:"tool_use_id,omitzero"`
	IsError   bool   `json:"is_error,omitzero"`

	// Type == [ContentToolResult], [ContentWebSearchToolResult], [ContentWebFetchToolResult], [ContentMCPToolResult].
	// - [ContentToolResult]: Only [ContentText], [ContentImage] and [ContentToolReference] are allowed.
	// - [ContentWebSearchToolResult]: Only [ContentWebSearchResult] is allowed.
	// - [ContentWebFetchToolResult]: Only [ContentWebFetchResult] and [ContentWebFetchToolError] are allowed.
	Content Contents `json:"content,omitzero"`

	// Type == [ContentMCPToolUse].
	ServerName string `json:"server_name,omitzero"`

	// Type == [ContentDocument].
	Context string `json:"context,omitzero"` // Context about the document that will not be cited from

	// Type == [ContentWebSearchResult].
	URL              string `json:"url,omitzero"`
	EncryptedContent string `json:"encrypted_content,omitzero"`
	PageAge          string `json:"page_age,omitzero"` // "12 hours ago", "4 days ago", "1 week ago", "April 29, 2025", null

	// Type == [ContentWebFetchResult].
	RetrievedAt string `json:"retrieved_at,omitzero"`

	// Type == [ContentWebFetchToolError].
	ErrorCode string `json:"error_code,omitzero"`

	// Type == [ContentDocument], [ContentWebSearchResult], [ContentWebFetchResult].
	Title string `json:"title,omitzero"` // Document title when using Source, web page title

	// Type == [ContentToolReference].
	ToolName string `json:"tool_name,omitzero"`
}

// Validate checks that the expected fields are set.
func (c *Content) Validate() error {
	return c.validate(true)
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
		// Anthropic require a mime-type to determine if image or PDF.
		if mimeType == "" {
			return fmt.Errorf("unspecified mime type for URL %q", in.Doc.URL)
		}
		c.CacheControl.Type = CacheControlEphemeral
		switch {
		case strings.HasPrefix(mimeType, "image/"):
			c.Type = ContentImage
			if in.Doc.URL != "" {
				c.Source.Type = SourceURL
				c.Source.URL = in.Doc.URL
			} else {
				c.Source.MediaType = mimeType
				c.Source.Type = SourceBase64
				c.Source.Data = base64.StdEncoding.EncodeToString(data)
			}
		case mimeType == "application/pdf":
			c.Type = ContentDocument
			if in.Doc.URL != "" {
				c.Source.Type = SourceURL
				c.Source.URL = in.Doc.URL
			} else {
				c.Source.MediaType = mimeType
				c.Source.Type = SourceBase64
				c.Source.Data = base64.StdEncoding.EncodeToString(data)
			}
			// text/plain, text/markdown
		case strings.HasPrefix(mimeType, "text/"):
			c.Type = ContentDocument
			if in.Doc.URL != "" {
				return fmt.Errorf("%s documents must be provided inline, not as a URL", mimeType)
			}
			// The API only accepts "text/plain". It refuses "text/plain; charset=utf-8" and "text/markdown", as tested on
			// 2027-01-01.
			c.Source.MediaType = "text/plain"
			c.Source.Type = SourceText
			c.Source.Data = string(data)
			// Enable citations for text documents
			c.Citations = Citations{Enabled: true}
		default:
			return fmt.Errorf("unsupported content mime-type %s", mimeType)
		}
		return nil
	}
	return errors.New("unknown Request type")
}

// FromReply converts from a genai reply.
func (c *Content) FromReply(in *genai.Reply) (bool, error) {
	if in.Text != "" {
		c.Type = ContentText
		c.Text = in.Text
		return false, nil
	}
	_, signed := in.Opaque["signature"]
	if in.Reasoning != "" || signed {
		c.Type = ContentThinking
		c.Thinking = in.Reasoning
		if v, ok := in.Opaque["signature"]; ok {
			switch v := v.(type) {
			case []byte:
				c.Signature = v
			case string:
				var err error
				if c.Signature, err = base64.StdEncoding.DecodeString(v); err != nil {
					return false, fmt.Errorf("invalid thinking signature: %w", err)
				}
			default:
				return false, fmt.Errorf("invalid thinking signature type %T", v)
			}
		}
		return false, nil
	}
	if in.Opaque != nil {
		if s, ok := in.Opaque["redacted_thinking"].(string); ok {
			c.Type = ContentRedactedThinking
			c.Data = s
			return false, nil
		}
		if v, ok := in.Opaque["mcp_tool_use"].(map[string]any); ok {
			c.Type = ContentMCPToolUse
			var ok bool
			if c.ID, ok = v["id"].(string); !ok {
				return false, errors.New("field Opaque.mcp_tool_use.id not found")
			}
			if c.Name, ok = v["name"].(string); !ok {
				return false, errors.New("field Opaque.mcp_tool_use.name not found")
			}
			if c.ServerName, ok = v["server_name"].(string); !ok {
				return false, errors.New("field Opaque.mcp_tool_use.server_name not found")
			}
			input, ok := v["input"]
			if !ok {
				return false, errors.New("field Opaque.mcp_tool_use.input not found")
			}
			b, err := json.Marshal(input, internal.JSONMarshalOptions)
			if err != nil {
				return false, fmt.Errorf("failed to marshal Opaque.mcp_tool_use.input: %w", err)
			}
			if err := json.Unmarshal(b, &c.Input); err != nil {
				return false, fmt.Errorf("failed to unmarshal Opaque.mcp_tool_use.input: %w", err)
			}
			return false, nil
		}
		if v, ok := in.Opaque["mcp_tool_result"].(map[string]any); ok {
			c.Type = ContentMCPToolResult
			var ok bool
			if c.ToolUseID, ok = v["tool_use_id"].(string); !ok {
				return false, errors.New("field Opaque.mcp_tool_result.tool_use_id not found")
			}
			if c.IsError, ok = v["is_error"].(bool); !ok {
				return false, errors.New("field Opaque.mcp_tool_result.is_error not found")
			}
			content, ok := v["content"]
			if !ok {
				return false, errors.New("field Opaque.mcp_tool_result.content not found")
			}
			// The value is [Contents] from a response, or generic JSON after the
			// caller serialized the message.
			b, err := json.Marshal(content, internal.JSONMarshalOptions)
			if err != nil {
				return false, fmt.Errorf("failed to marshal Opaque.mcp_tool_result.content: %w", err)
			}
			if err := json.Unmarshal(b, &c.Content); err != nil {
				return false, fmt.Errorf("failed to unmarshal Opaque.mcp_tool_result.content: %w", err)
			}
			if c.ServerName, ok = v["server_name"].(string); !ok {
				return false, errors.New("field Opaque.mcp_tool_result.server_name not found")
			}
			return false, nil
		}
		return false, fmt.Errorf("unexpected Opaque %v", in.Opaque)
	}
	if !in.ToolCall.IsZero() {
		if len(in.ToolCall.Opaque) != 0 {
			return false, errors.New("field ToolCall.Opaque not supported")
		}
		c.Type = ContentToolUse
		c.ID = in.ToolCall.ID
		c.Name = in.ToolCall.Name
		if err := json.Unmarshal([]byte(in.ToolCall.Arguments), &c.Input); err != nil {
			return false, fmt.Errorf("failed to unmarshal input: %w; for tool call: %#v", err, in)
		}
		return false, nil
	}
	if !in.Doc.IsZero() {
		mimeType, data, err := in.Doc.Read(10 * 1024 * 1024)
		if err != nil {
			return false, err
		}
		// Anthropic require a mime-type to determine if image or PDF.
		if mimeType == "" {
			return false, fmt.Errorf("unspecified mime type for URL %q", in.Doc.URL)
		}
		c.CacheControl.Type = CacheControlEphemeral
		switch {
		case strings.HasPrefix(mimeType, "image/"):
			c.Type = ContentImage
			if in.Doc.URL != "" {
				c.Source.Type = SourceURL
				c.Source.URL = in.Doc.URL
			} else {
				c.Source.MediaType = mimeType
				c.Source.Type = SourceBase64
				c.Source.Data = base64.StdEncoding.EncodeToString(data)
			}
		case mimeType == "application/pdf":
			c.Type = ContentDocument
			if in.Doc.URL != "" {
				c.Source.Type = SourceURL
				c.Source.URL = in.Doc.URL
			} else {
				c.Source.MediaType = mimeType
				c.Source.Type = SourceBase64
				c.Source.Data = base64.StdEncoding.EncodeToString(data)
			}
			// text/plain, text/markdown
		case strings.HasPrefix(mimeType, "text/"):
			c.Type = ContentDocument
			if in.Doc.URL != "" {
				return false, fmt.Errorf("%s documents must be provided inline, not as a URL", mimeType)
			}
			// The API only accepts "text/plain". It refuses "text/plain; charset=utf-8" and "text/markdown", as tested on
			// 2027-01-01.
			c.Source.MediaType = "text/plain"
			c.Source.Type = SourceText
			c.Source.Data = string(data)
			// Enable citations for text documents
			c.Citations = Citations{Enabled: true}
		default:
			return false, fmt.Errorf("unsupported content mime-type %s", mimeType)
		}
		return false, nil
	}
	if !in.Citation.IsZero() {
		// Skip.
		return true, nil
	}
	return false, &internal.BadError{Err: errors.New("unknown Reply type")}
}

// FromToolCallResult converts from a genai tool call result.
func (c *Content) FromToolCallResult(in *genai.ToolCallResult) {
	// TODO: Multimodal tool results: tool_result content accepts image blocks
	// besides text; see the [ContentToolResult] note on Content.Content.
	// genai.ToolCallResult.Result is a string, so tool results are text only.
	// Map documents here once ToolCallResult can carry them. Every site sharing
	// this gap starts with "TODO: Multimodal tool results".
	c.Type = ContentToolResult
	c.ToolUseID = in.ID
	c.IsError = false
	c.Content = []Content{{Type: ContentText, Text: in.Result}}
}

// To converts to the genai equivalent.
func (c *Content) To() ([]genai.Reply, error) {
	var out []genai.Reply
	switch c.Type {
	case ContentText:
		if c.Text != "" {
			r := genai.Reply{Text: c.Text}
			if len(c.Citations.Citations) > 0 {
				// Signal that if we ever send the citations back, we want to merge them with the text.
				r.Opaque = map[string]any{"merge": true}
			}
			out = append(out, r)
		}
		for i := range c.Citations.Citations {
			r := genai.Reply{}
			if err := c.Citations.Citations[i].To(&r.Citation); err != nil {
				return out, fmt.Errorf("citation %d: %w", i, err)
			}
			out = append(out, r)
		}
	case ContentThinking:
		out = append(out, genai.Reply{Reasoning: c.Thinking, Opaque: map[string]any{"signature": c.Signature}})
	case ContentRedactedThinking:
		out = append(out, genai.Reply{Opaque: map[string]any{"redacted_thinking": c.Data}})
	case ContentToolUse:
		raw, err := json.Marshal(c.Input, internal.JSONMarshalOptions)
		if err != nil {
			return out, &internal.BadError{Err: fmt.Errorf("failed to marshal input: %w; for tool call: %#v", err, c)}
		}
		out = append(out, genai.Reply{ToolCall: genai.ToolCall{ID: c.ID, Name: c.Name, Arguments: string(raw)}})
	case ContentWebSearchToolResult:
		src := make([]genai.CitationSource, len(c.Content))
		for i := range c.Content {
			cc := &c.Content[i]
			if cc.Type != ContentWebSearchResult {
				return out, &internal.BadError{Err: fmt.Errorf("implement content type %q while processing %q", cc.Type, c.Type)}
			}
			src[i].Type = genai.CitationWeb
			src[i].URL = cc.URL
			src[i].Title = cc.Title
			src[i].Date = cc.PageAge
			// TODO: Keep cc.EncryptedContent to be able to continue the thread.
		}
		out = append(out, genai.Reply{Citation: genai.Citation{Sources: src}})
	case ContentServerToolUse:
		// TODO: We drop the value, which makes the next request unusable.
		switch c.Name {
		case "web_search":
			q := WebSearch{}
			// We marshal then unmarshal to normalize the input.
			b, err := json.Marshal(c.Input, internal.JSONMarshalOptions)
			if err != nil {
				return out, &internal.BadError{Err: fmt.Errorf("failed to marshal server tool call %s: %w", c.Name, err)}
			}
			if err := json.Unmarshal(b, &q, json.RejectUnknownMembers(!internal.BeLenient)); err != nil {
				return out, &internal.BadError{Err: fmt.Errorf("failed to decode server tool call %s: %w", c.Name, err)}
			}
			out = append(out, genai.Reply{
				Citation: genai.Citation{Sources: []genai.CitationSource{{Type: genai.CitationWebQuery, Snippet: q.Query}}},
			})
		case "web_fetch":
			q := WebFetch{}
			b, err := json.Marshal(c.Input, internal.JSONMarshalOptions)
			if err != nil {
				return out, &internal.BadError{Err: fmt.Errorf("failed to marshal server tool call %s: %w", c.Name, err)}
			}
			if err := json.Unmarshal(b, &q, json.RejectUnknownMembers(!internal.BeLenient)); err != nil {
				return out, &internal.BadError{Err: fmt.Errorf("failed to decode server tool call %s: %w", c.Name, err)}
			}
			out = append(out, genai.Reply{
				Citation: genai.Citation{Sources: []genai.CitationSource{{Type: genai.CitationWeb, URL: q.URL}}},
			})
		default:
			// Oops, more work to do!
			if !internal.BeLenient {
				return out, &internal.BadError{Err: fmt.Errorf("implement server tool call %q", c.Name)}
			}
		}
	case ContentMCPToolUse:
		opaque := map[string]any{"mcp_tool_use": map[string]any{
			"id":          c.ID,
			"input":       c.Input,
			"name":        c.Name,
			"server_name": c.ServerName,
		}}
		out = append(out, genai.Reply{Opaque: opaque})
	case ContentMCPToolResult:
		opaque := map[string]any{"mcp_tool_result": map[string]any{
			"tool_use_id": c.ToolUseID,
			"is_error":    c.IsError,
			"content":     c.Content,
			"server_name": c.ServerName,
		}}
		out = append(out, genai.Reply{Opaque: opaque})
	case ContentWebFetchToolResult:
		for i := range c.Content {
			cc := &c.Content[i]
			switch cc.Type {
			case ContentWebFetchResult:
				title := cc.Title
				if title == "" && len(cc.Content) > 0 {
					title = cc.Content[0].Title
				}
				out = append(out, genai.Reply{
					Citation: genai.Citation{Sources: []genai.CitationSource{{
						Type:  genai.CitationWeb,
						URL:   cc.URL,
						Title: title,
					}}},
				})
			case ContentWebFetchToolError:
				out = append(out, genai.Reply{
					Opaque: map[string]any{"web_fetch_error": cc.ErrorCode},
				})
			default:
				return out, &internal.BadError{Err: fmt.Errorf("implement content type %q while processing %q", cc.Type, c.Type)}
			}
		}
	case ContentWebSearchResult, ContentWebFetchResult, ContentWebFetchToolError, ContentImage, ContentDocument, ContentToolResult, ContentToolReference:
		return out, &internal.BadError{Err: fmt.Errorf("implement content type %q", c.Type)}
	default:
		return out, &internal.BadError{Err: fmt.Errorf("implement content type %q", c.Type)}
	}
	return out, nil
}

// validate checks that the expected fields are set.
func (c *Content) validate(strict bool) error {
	switch c.Type {
	case ContentText:
		// It happens with citations.
		if c.Text == "" && len(c.Citations.Citations) == 0 {
			// The server sometimes return invalid messages with no text or citations (!). This is present in
			// testdata/TestClient/Scoreboard/claude-sonnet-4-20250514_thinking/GenSync-Citations-text-plain.yaml
			if strict {
				return &internal.BadError{Err: fmt.Errorf("%s: fields Text or Citations must be set", c.Type)}
			}
		}
		if c.Thinking != "" || len(c.Signature) > 0 || c.Data != "" || !c.Source.IsZero() || c.ID != "" || c.Name != "" || c.Input != nil ||
			c.ToolUseID != "" || c.IsError || len(c.Content) > 0 || c.ServerName != "" || c.Context != "" || c.URL != "" || c.EncryptedContent != "" || c.PageAge != "" || c.Title != "" ||
			c.RetrievedAt != "" || c.ErrorCode != "" || c.ToolName != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	case ContentThinking:
		if c.Thinking == "" && len(c.Signature) == 0 {
			// Omitted thinking still carries a signature for replay.
			return &internal.BadError{Err: fmt.Errorf("%s: fields Thinking must be set", c.Type)}
		}
		if c.Text != "" || c.Data != "" || len(c.Citations.Citations) > 0 || !c.Source.IsZero() || c.ID != "" || c.Name != "" || c.Input != nil ||
			c.ToolUseID != "" || c.IsError || len(c.Content) > 0 || c.ServerName != "" || c.Context != "" || c.URL != "" || c.EncryptedContent != "" || c.PageAge != "" || c.Title != "" ||
			c.RetrievedAt != "" || c.ErrorCode != "" || c.ToolName != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	case ContentRedactedThinking:
		if c.Data == "" {
			return &internal.BadError{Err: fmt.Errorf("%s: fields Data must be set", c.Type)}
		}
		if c.Text != "" || c.Thinking != "" || len(c.Signature) > 0 || len(c.Citations.Citations) > 0 || !c.Source.IsZero() || c.ID != "" || c.Name != "" || c.Input != nil ||
			c.ToolUseID != "" || c.IsError || len(c.Content) > 0 || c.ServerName != "" || c.Context != "" || c.URL != "" || c.EncryptedContent != "" || c.PageAge != "" || c.Title != "" ||
			c.RetrievedAt != "" || c.ErrorCode != "" || c.ToolName != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	case ContentImage, ContentDocument:
		if c.Source.Type == "" && c.Source.URL == "" && c.Source.Data == "" {
			return &internal.BadError{Err: fmt.Errorf("%s: fields Source must be set", c.Type)}
		}
		if c.Text != "" || c.Thinking != "" || len(c.Signature) > 0 || c.Data != "" || len(c.Citations.Citations) > 0 || c.ID != "" || c.Name != "" || c.Input != nil ||
			c.ToolUseID != "" || c.IsError || len(c.Content) > 0 || c.ServerName != "" || c.Context != "" || c.URL != "" || c.EncryptedContent != "" || c.PageAge != "" || c.Title != "" ||
			c.RetrievedAt != "" || c.ErrorCode != "" || c.ToolName != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	case ContentToolUse:
		if c.ID == "" || c.Name == "" || c.Input == nil {
			return &internal.BadError{Err: fmt.Errorf("%s: fields ID, Name, Input must be set", c.Type)}
		}
		if c.Text != "" || c.Thinking != "" || len(c.Signature) > 0 || c.Data != "" || len(c.Citations.Citations) > 0 || !c.Source.IsZero() ||
			c.ToolUseID != "" || c.IsError || len(c.Content) > 0 || c.ServerName != "" || c.Context != "" || c.URL != "" || c.EncryptedContent != "" || c.PageAge != "" || c.Title != "" ||
			c.RetrievedAt != "" || c.ErrorCode != "" || c.ToolName != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	case ContentToolResult:
		if c.ToolUseID == "" || len(c.Content) == 0 {
			return &internal.BadError{Err: fmt.Errorf("%s: fields ToolUseID, Content, must be set", c.Type)}
		}
		if c.Text != "" || c.Thinking != "" || len(c.Signature) > 0 || c.Data != "" || len(c.Citations.Citations) > 0 || !c.Source.IsZero() || c.ID != "" || c.Name != "" || c.Input != nil ||
			c.IsError || c.ServerName != "" || c.Context != "" || c.URL != "" || c.EncryptedContent != "" || c.PageAge != "" || c.Title != "" ||
			c.RetrievedAt != "" || c.ErrorCode != "" || c.ToolName != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	case ContentMCPToolUse:
		if c.ID == "" || c.Name == "" || c.Input == nil || c.ServerName == "" {
			return &internal.BadError{Err: fmt.Errorf("%s: fields ID, Name, Input, ServerName must be set", c.Type)}
		}
		if c.Text != "" || c.Thinking != "" || len(c.Signature) > 0 || c.Data != "" || len(c.Citations.Citations) > 0 || !c.Source.IsZero() ||
			c.ToolUseID != "" || c.IsError || len(c.Content) > 0 || c.Context != "" || c.URL != "" || c.EncryptedContent != "" || c.PageAge != "" || c.Title != "" ||
			c.RetrievedAt != "" || c.ErrorCode != "" || c.ToolName != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	case ContentMCPToolResult:
		if c.ToolUseID == "" || len(c.Content) == 0 {
			return &internal.BadError{Err: fmt.Errorf("%s: fields ToolUseID, Content must be set", c.Type)}
		}
		if c.Text != "" || c.Thinking != "" || len(c.Signature) > 0 || c.Data != "" || len(c.Citations.Citations) > 0 || !c.Source.IsZero() || c.ID != "" || c.Name != "" || c.Input != nil ||
			c.ServerName != "" || c.Context != "" || c.URL != "" || c.EncryptedContent != "" || c.PageAge != "" || c.Title != "" ||
			c.RetrievedAt != "" || c.ErrorCode != "" || c.ToolName != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	case ContentServerToolUse:
		if c.ID == "" || c.Name == "" || c.Input == nil {
			return &internal.BadError{Err: fmt.Errorf("%s: fields ID, Name, Input must be set", c.Type)}
		}
		if c.Text != "" || c.Thinking != "" || len(c.Signature) > 0 || c.Data != "" || len(c.Citations.Citations) > 0 || !c.Source.IsZero() ||
			c.ToolUseID != "" || c.IsError || len(c.Content) > 0 || c.ServerName != "" || c.Context != "" || c.URL != "" || c.EncryptedContent != "" || c.PageAge != "" || c.Title != "" ||
			c.RetrievedAt != "" || c.ErrorCode != "" || c.ToolName != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	case ContentWebSearchToolResult:
		if c.ToolUseID == "" || len(c.Content) == 0 {
			return &internal.BadError{Err: fmt.Errorf("%s: fields ToolUseID, Content must be set", c.Type)}
		}
		if c.Text != "" || c.Thinking != "" || len(c.Signature) > 0 || c.Data != "" || len(c.Citations.Citations) > 0 || !c.Source.IsZero() || c.ID != "" || c.Name != "" || c.Input != nil ||
			c.ServerName != "" || c.Context != "" || c.URL != "" || c.EncryptedContent != "" || c.PageAge != "" || c.Title != "" ||
			c.RetrievedAt != "" || c.ErrorCode != "" || c.ToolName != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	case ContentWebSearchResult:
		if c.URL == "" {
			return &internal.BadError{Err: fmt.Errorf("%s: fields URL must be set", c.Type)}
		}
		if c.Text != "" || c.Thinking != "" || len(c.Signature) > 0 || c.Data != "" || len(c.Citations.Citations) > 0 || !c.Source.IsZero() || c.ID != "" || c.Name != "" || c.Input != nil ||
			c.ToolUseID != "" || c.IsError || len(c.Content) > 0 || c.ServerName != "" || c.Context != "" || c.EncryptedContent != "" || c.PageAge != "" || c.Title != "" ||
			c.RetrievedAt != "" || c.ErrorCode != "" || c.ToolName != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	case ContentWebFetchToolResult:
		if c.ToolUseID == "" || len(c.Content) == 0 {
			return &internal.BadError{Err: fmt.Errorf("%s: fields ToolUseID, Content must be set", c.Type)}
		}
		if c.Text != "" || c.Thinking != "" || len(c.Signature) > 0 || c.Data != "" || len(c.Citations.Citations) > 0 || !c.Source.IsZero() || c.ID != "" || c.Name != "" || c.Input != nil ||
			c.ServerName != "" || c.Context != "" || c.URL != "" || c.EncryptedContent != "" || c.PageAge != "" || c.Title != "" ||
			c.RetrievedAt != "" || c.ErrorCode != "" || c.ToolName != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	case ContentWebFetchResult:
		if c.URL == "" {
			return &internal.BadError{Err: fmt.Errorf("%s: fields URL must be set", c.Type)}
		}
		// web_fetch_result has: url, content (nested document), retrieved_at, title (optional).
		if c.Thinking != "" || len(c.Signature) > 0 || c.Data != "" || len(c.Citations.Citations) > 0 || !c.Source.IsZero() || c.ID != "" || c.Name != "" || c.Input != nil ||
			c.ToolUseID != "" || c.IsError || c.ServerName != "" || c.Context != "" || c.EncryptedContent != "" || c.PageAge != "" ||
			c.ErrorCode != "" || c.ToolName != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	case ContentWebFetchToolError:
		if c.ErrorCode == "" {
			return &internal.BadError{Err: fmt.Errorf("%s: fields ErrorCode must be set", c.Type)}
		}
		if c.Text != "" || c.Thinking != "" || len(c.Signature) > 0 || c.Data != "" || len(c.Citations.Citations) > 0 || !c.Source.IsZero() || c.ID != "" || c.Name != "" || c.Input != nil ||
			c.ToolUseID != "" || c.IsError || len(c.Content) > 0 || c.ServerName != "" || c.Context != "" || c.EncryptedContent != "" || c.PageAge != "" || c.Title != "" ||
			c.RetrievedAt != "" || c.URL != "" || c.ToolName != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	case ContentToolReference:
		if c.ToolName == "" {
			return &internal.BadError{Err: fmt.Errorf("%s: fields ToolName must be set", c.Type)}
		}
		if c.Text != "" || c.Thinking != "" || len(c.Signature) > 0 || c.Data != "" || len(c.Citations.Citations) > 0 || !c.Source.IsZero() || c.ID != "" || c.Name != "" || c.Input != nil ||
			c.ToolUseID != "" || c.IsError || len(c.Content) > 0 || c.ServerName != "" || c.Context != "" || c.URL != "" || c.EncryptedContent != "" || c.PageAge != "" || c.Title != "" ||
			c.RetrievedAt != "" || c.ErrorCode != "" {
			return &internal.BadError{Err: fmt.Errorf("%s: unexpected fields set", c.Type)}
		}
	default:
		return &internal.BadError{Err: fmt.Errorf("implement ContentType %q", c.Type)}
	}
	return nil
}

// Caller indicates what invoked a tool call.
type Caller struct {
	Type ToolCaller `json:"type"`
	// ToolID is set when the tool was invoked by another tool.
	ToolID string `json:"tool_id,omitzero"`
}

// WebSearch is the server tool use input for web_search.
type WebSearch struct {
	Query string `json:"query"`
}

// WebFetch is the server tool use input for web_fetch.
type WebFetch struct {
	URL string `json:"url"`
}

// SourceType is described at https://docs.anthropic.com/en/api/messages#body-messages-content-source
type SourceType string

// Source type values.
const (
	SourceBase64  SourceType = "base64"
	SourceURL     SourceType = "url"
	SourceText    SourceType = "text"
	SourceContent SourceType = "content"
	SourceFileID  SourceType = "file"
)

// TODO: Complete plain-text and content-block document source mappings.

// Source is a provider-specific content source.
type Source struct {
	Type SourceType `json:"type,omitzero"`

	// Type == [SourceBase64], [SourceURL], [SourceText].
	//
	// [Content.Type] == [ContentImage]: "image/gif", "image/jpeg", "image/png", "image/webp"
	// [Content.Type] == [ContentDocument]: "application/pdf", "text/plain"
	MediaType string `json:"media_type,omitzero"`

	// Type == [SourceBase64], [SourceURL], [SourceText].
	Data string `json:"data,omitzero"` // base64 encoded if base64, else as is, e.g. text plain data.

	// Type == [SourceURL].
	URL string `json:"url,omitzero"`

	// Type == [SourceContent].
	// Only [ContentText] and [ContentImage] are allowed.
	Content []Content `json:"content,omitzero"`

	// Type == [SourceFileID].
	FileID string `json:"file_id,omitzero"` // File ID for the content, used for file uploads.
}

// IsZero reports whether the value is zero.
func (s *Source) IsZero() bool {
	return s.Type == "" && s.MediaType == "" && s.Data == "" && s.URL == "" && len(s.Content) == 0 && s.FileID == ""
}

// Citations is a mess.
//
// It can be a configuration. It is described in messages.content object[], type Document, citations.
// It is explained at https://docs.anthropic.com/en/api/messages#body-messages-content-citations-enabled
//
// It can be actual citations. It is described in messages.content object[], type Text, citations []object.
// https://docs.anthropic.com/en/api/messages#body-messages-content-citations
//
// https://docs.anthropic.com/en/docs/build-with-claude/citations
type Citations struct {
	Citations []Citation
	Enabled   bool
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom] for Citations.
// It attempts to unmarshal the input as either a slice of Citations or a struct with an Enabled field.
func (c *Citations) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	opts := internal.JSONDecoderOptions(dec)
	if bytes.Equal(b, []byte("null")) {
		c.Citations = nil
		c.Enabled = false
		return nil
	}
	var cc []Citation
	if err := json.Unmarshal(b, &cc, opts); err == nil {
		c.Citations = cc
		c.Enabled = false
		return nil
	} else if internal.IsUnknownJSONField(err) {
		return err
	}

	o := citationsObject{}
	if err := json.Unmarshal(b, &o, opts); err != nil {
		return err
	}
	c.Enabled = o.Enabled
	c.Citations = nil
	return nil
}

// MarshalJSON implements [json.Marshaler] for Citations.
// It marshals the struct as a slice if Citations field is not empty, otherwise as a struct with the Enabled field.
func (c Citations) MarshalJSON() ([]byte, error) {
	if len(c.Citations) > 0 {
		return json.Marshal(c.Citations, internal.JSONMarshalOptions)
	}
	if c.Enabled {
		objectCitations := citationsObject{Enabled: c.Enabled}
		return json.Marshal(objectCitations, internal.JSONMarshalOptions)
	}
	return []byte("null"), nil
}

type citationsObject struct {
	Enabled bool `json:"enabled"`
}

// ContentType is a provider-specific content type.
type ContentType string

// Content type values.
const (
	ContentText                ContentType = "text"
	ContentImage               ContentType = "image"
	ContentToolUse             ContentType = "tool_use"
	ContentToolResult          ContentType = "tool_result"
	ContentMCPToolUse          ContentType = "mcp_tool_use"
	ContentMCPToolResult       ContentType = "mcp_tool_result"
	ContentDocument            ContentType = "document"
	ContentThinking            ContentType = "thinking"
	ContentRedactedThinking    ContentType = "redacted_thinking"
	ContentServerToolUse       ContentType = "server_tool_use"
	ContentWebSearchResult     ContentType = "web_search_result"
	ContentWebSearchToolResult ContentType = "web_search_tool_result"
	ContentWebFetchResult      ContentType = "web_fetch_result"
	ContentWebFetchToolResult  ContentType = "web_fetch_tool_result"
	ContentWebFetchToolError   ContentType = "web_fetch_tool_error"
	// ContentToolReference names a tool that a tool search result loads. It is
	// only valid in [ContentToolResult] content.
	ContentToolReference ContentType = "tool_reference"
)

// CitationType is a provider-specific citation type.
type CitationType string

// Citation type values.
const (
	CitationText                    CitationType = "text"
	CitationCharLocation            CitationType = "char_location"
	CitationPageLocation            CitationType = "page_location"
	CitationContentBlockLocation    CitationType = "content_block_location"
	CitationWebSearchResultLocation CitationType = "web_search_result_location"
)

// TODO: Add search-result citations with their input blocks. Preserve required
// empty/null fields and zero-valued offsets when replaying native citations.

// Citation is used both for system message and user message.
//
// https://docs.anthropic.com/en/api/messages#body-messages-content-citations
// https://docs.anthropic.com/en/api/messages#body-system-citations
type Citation struct {
	Type CitationType `json:"type,omitzero"`

	// [Content.Type] == [CitationText], [CitationCharLocation], [CitationWebSearchResultLocation].
	CitedText string `json:"cited_text,omitzero"`

	// [Content.Type] == [CitationText].
	DocumentIndex int64  `json:"document_index,omitzero"`
	DocumentTitle string `json:"document_title,omitzero"`

	// Type == [CitationCharLocation].
	EndCharIndex   int64 `json:"end_char_index,omitzero"`
	StartCharIndex int64 `json:"start_char_index,omitzero"`

	// Type == [CitationPageLocation].
	EndPageNumber   int64 `json:"end_page_number,omitzero"`
	StartPageNumber int64 `json:"start_page_number,omitzero"`

	// Type == [CitationContentBlockLocation].
	EndBlockIndex   int64 `json:"end_block_index,omitzero"`
	StartBlockIndex int64 `json:"start_block_index,omitzero"`

	// Type == [CitationWebSearchResultLocation].
	EncryptedIndex string `json:"encrypted_index,omitzero"`
	Title          string `json:"title,omitzero"`
	URL            string `json:"url,omitzero"`

	// [Content.Type] == [ContentDocument]
	Enabled bool `json:"enabled,omitzero"`
}

// To converts to the genai equivalent.
func (c *Citation) To(dst *genai.Citation) error {
	switch c.Type {
	case CitationText, CitationCharLocation, CitationPageLocation, CitationContentBlockLocation:
		// TODO: Trigger CitationPageLocation, CitationContentBlockLocation in the smoke test.
		dst.Sources = []genai.CitationSource{{
			Type:            genai.CitationDocument,
			Title:           c.DocumentTitle,
			ID:              strconv.FormatInt(c.DocumentIndex, 10),
			Snippet:         c.CitedText,
			StartCharIndex:  c.StartCharIndex,
			EndCharIndex:    c.EndCharIndex,
			StartPageNumber: c.StartPageNumber,
			EndPageNumber:   c.EndPageNumber,
			StartBlockIndex: c.StartBlockIndex,
			EndBlockIndex:   c.EndBlockIndex,
		}}
	case CitationWebSearchResultLocation:
		// To confirm.
		dst.Sources = []genai.CitationSource{{
			Type:    genai.CitationWeb,
			URL:     c.URL,
			Title:   c.Title,
			Snippet: c.CitedText,
		}}
	default:
		return &internal.BadError{Err: fmt.Errorf("implement handling citation type: %s", c.Type)}
	}
	return nil
}

// ThinkingType controls how the model uses extended thinking.
//
// https://platform.claude.com/docs/en/build-with-claude/extended-thinking
type ThinkingType string

// Validate checks for invalid fields.
func (t ThinkingType) Validate() error {
	switch t {
	case "", ThinkingEnabled, ThinkingDisabled, ThinkingAdaptive, ThinkingBetweenTools:
		return nil
	default:
		return fmt.Errorf("invalid ThinkingType %q", t)
	}
}

const (
	// ThinkingEnabled enables extended thinking with an explicit budget set via [Thinking.BudgetTokens].
	ThinkingEnabled ThinkingType = "enabled"
	// ThinkingDisabled disables extended thinking.
	ThinkingDisabled ThinkingType = "disabled"
	// ThinkingAdaptive lets the model decide autonomously whether and how much to think.
	// [Thinking.BudgetTokens] is ignored. Use [OutputConfig.Effort] to control thinking depth.
	ThinkingAdaptive ThinkingType = "adaptive"
	// ThinkingBetweenTools stops the model from thinking before it responds. The short updates it writes between
	// tool calls are returned as thinking blocks. It replaces [ThinkingDisabled] on models that reject it and
	// does not accept [Thinking.Display].
	ThinkingBetweenTools ThinkingType = "between_tools"
)

// ThinkingDisplay controls adaptive thinking visibility.
type ThinkingDisplay string

// Validate checks for invalid fields.
func (d ThinkingDisplay) Validate() error {
	switch d {
	case "", ThinkingDisplaySummarized, ThinkingDisplayOmitted:
		return nil
	default:
		return fmt.Errorf("invalid ThinkingDisplay %q", d)
	}
}

const (
	// ThinkingDisplaySummarized returns summarized thinking text.
	ThinkingDisplaySummarized ThinkingDisplay = "summarized"
	// ThinkingDisplayOmitted hides thinking text.
	ThinkingDisplayOmitted ThinkingDisplay = "omitted"
)

// Thinking is a provider-specific thinking block.
type Thinking struct {
	BudgetTokens int64           `json:"budget_tokens,omitzero"` // >1024 and less than max_tokens; unused for adaptive
	Display      ThinkingDisplay `json:"display,omitzero"`       // "summarized", "omitted"; omitted is default on opus-4-8/4-7
	Type         ThinkingType    `json:"type,omitzero"`          // "enabled", "disabled", "adaptive"
}

// ToolChoiceType is documented at https://docs.anthropic.com/en/api/messages#body-tool-choice
type ToolChoiceType string

const (
	// ToolChoiceAuto tells the LLM it is free to use a tool if desired.
	ToolChoiceAuto ToolChoiceType = "auto"
	// ToolChoiceAny tells the LLM must use a tool.
	ToolChoiceAny ToolChoiceType = "any"
	// ToolChoiceTool tells the LLM it must use the tool named in [ToolChoice.Name].
	ToolChoiceTool ToolChoiceType = "tool"
	// ToolChoiceNone tells the LLM no tool must be used.
	ToolChoiceNone ToolChoiceType = "none"
)

// ToolChoice configures tool selection behavior.
type ToolChoice struct {
	Type ToolChoiceType `json:"type,omitzero"`

	// Type == [ToolChoiceAuto], [ToolChoiceAny], [ToolChoiceTool]
	// Defaults to allow multiple tool calls simultaneously.
	DisableParallelToolUse bool `json:"disable_parallel_tool_use,omitzero"`

	// Type == [ToolChoiceTool]
	Name string `json:"name,omitzero"`
}

// TODO: Model the versioned code execution, Bash, editor, browser, and computer
// configs alongside the existing flat fields, including display actions and
// browser state. Cover result variants with nested stdout/stderr, artifacts,
// tool errors, and signed content that can be replayed on later turns.
// TODO: Add BM25 and regex tool search, memory and advisor tools, and beta tool
// addition/removal blocks. Verify replay of discovered tools across turns.

// Tool is documented at https://docs.anthropic.com/en/api/messages#body-tools
type Tool struct {
	// Type is empty for a custom tool.
	Type ToolType `json:"type,omitzero"`
	// Type == [ToolCustom]
	Description string           `json:"description,omitzero"`
	InputSchema genai.JSONSchema `json:"input_schema,omitzero"`
	// EagerInputStreaming streams tool arguments before their validation is complete.
	EagerInputStreaming *bool `json:"eager_input_streaming,omitzero"`
	// DeferLoading loads the tool only when returned by tool search.
	DeferLoading bool `json:"defer_loading,omitzero"`
	// Strict requires tool inputs to match the tool schema.
	Strict bool `json:"strict,omitzero"`
	// AllowedCallers limits which callers may invoke the tool.
	AllowedCallers []ToolCaller `json:"allowed_callers,omitzero"`
	// InputExamples gives example argument objects for the tool.
	InputExamples []map[string]any `json:"input_examples,omitzero"`

	// Type == [ToolCustom]: tool name
	// Type == [ToolComputer20241022], [ToolComputer20250124]: "computer"
	// Type == [ToolBash20241022], [ToolBash20250124]: "bash"
	// Type == [ToolTextEditor20241022], [ToolTextEditor20250124], [ToolTextEditor20250429], [ToolTextEditor20250728]: "str_replace_editor"
	Name string `json:"name,omitzero"`

	// Type == [ToolCustom], [ToolComputer20241022], [ToolComputer20250124], [ToolBash20241022], [ToolBash20250124], [ToolTextEditor20241022], [ToolTextEditor20250124], [ToolTextEditor20250429], [ToolTextEditor20250728]
	CacheControl struct {
		Type CacheControlType `json:"type,omitzero"`
	} `json:"cache_control,omitzero"`

	// Type == [ToolTextEditor20250728]
	MaxCharacters int64 `json:"max_characters,omitzero"`

	// Type == [ToolComputer20241022], [ToolComputer20250124]
	DisplayNumber   int64 `json:"display_number,omitzero"`
	DisplayHeightPX int64 `json:"display_height_px,omitzero"`
	DisplayWidthPX  int64 `json:"display_width_px,omitzero"`

	// Type == [ToolWebSearch20250305], [ToolWebFetch20250910]
	AllowedDomains []string `json:"allowed_domains,omitzero"`
	BlockedDomains []string `json:"blocked_domains,omitzero"`
	UserLocation   struct {
		Type     string `json:"type,omitzero"`     // "approximate"
		City     string `json:"city,omitzero"`     // "San Francisco"
		Region   string `json:"region,omitzero"`   // "California"
		Country  string `json:"country,omitzero"`  // "US"
		Timezone string `json:"timezone,omitzero"` // "America/Los_Angeles"; https://en.wikipedia.org/wiki/List_of_tz_database_time_zones
	} `json:"user_location,omitzero"`

	// Type == [ToolWebFetch20250910]
	MaxContentTokens int64 `json:"max_content_tokens,omitzero"` // Max tokens of fetched content to return. Default is 10000.
	MaxUses          int64 `json:"max_uses,omitzero"`           // Max number of fetches per request. Default is 5.

	// Type == [ToolMCPToolset], with HTTP header "anthropic-beta": "mcp-client-2025-11-20".
	MCPServerName string                   `json:"mcp_server_name,omitzero"` // Name of the [MCPServer] to expose.
	DefaultConfig MCPToolConfig            `json:"default_config,omitzero"`  // Applies to every tool of the server.
	Configs       map[string]MCPToolConfig `json:"configs,omitzero"`         // Overrides DefaultConfig per tool name.
}

// ToolCaller identifies who can call a tool.
type ToolCaller string

const (
	// ToolCallerCodeExecution20250825 permits code_execution_20250825 to call the tool.
	ToolCallerCodeExecution20250825 ToolCaller = "code_execution_20250825"
	// ToolCallerCodeExecution20260120 permits code_execution_20260120 to call the tool.
	ToolCallerCodeExecution20260120 ToolCaller = "code_execution_20260120"
	// ToolCallerCodeExecution20260521 permits code_execution_20260521 to call the tool.
	ToolCallerCodeExecution20260521 ToolCaller = "code_execution_20260521"
	// ToolCallerDirect permits the model to call the tool directly.
	ToolCallerDirect ToolCaller = "direct"
)

// ToolType identifies a [Tool] variant.
//
// Values are the union of the GA and beta tool unions of anthropic-sdk-go
// v2.19.0.
type ToolType string

// Tool type values.
const (
	ToolAdvisor20260301         ToolType = "advisor_20260301"
	ToolBash20241022            ToolType = "bash_20241022"
	ToolBash20250124            ToolType = "bash_20250124"
	ToolBrowserToolset20260801  ToolType = "browser_toolset_20260801"
	ToolCodeExecution20250522   ToolType = "code_execution_20250522"
	ToolCodeExecution20250825   ToolType = "code_execution_20250825"
	ToolCodeExecution20260120   ToolType = "code_execution_20260120"
	ToolCodeExecution20260521   ToolType = "code_execution_20260521"
	ToolComputer20241022        ToolType = "computer_20241022"
	ToolComputer20250124        ToolType = "computer_20250124"
	ToolComputer20251124        ToolType = "computer_20251124"
	ToolComputerToolset20260801 ToolType = "computer_toolset_20260801"
	ToolCustom                  ToolType = "custom"
	ToolMCPToolset              ToolType = "mcp_toolset"
	ToolMemory20250818          ToolType = "memory_20250818"
	ToolSearchBM25              ToolType = "tool_search_tool_bm25"
	ToolSearchBM2520251119      ToolType = "tool_search_tool_bm25_20251119"
	ToolSearchRegex             ToolType = "tool_search_tool_regex"
	ToolSearchRegex20251119     ToolType = "tool_search_tool_regex_20251119"
	ToolTextEditor20241022      ToolType = "text_editor_20241022"
	ToolTextEditor20250124      ToolType = "text_editor_20250124"
	ToolTextEditor20250429      ToolType = "text_editor_20250429"
	ToolTextEditor20250728      ToolType = "text_editor_20250728"
	ToolWebFetch20250910        ToolType = "web_fetch_20250910"
	ToolWebFetch20260209        ToolType = "web_fetch_20260209"
	ToolWebFetch20260309        ToolType = "web_fetch_20260309"
	ToolWebFetch20260318        ToolType = "web_fetch_20260318"
	ToolWebSearch20250305       ToolType = "web_search_20250305"
	ToolWebSearch20260209       ToolType = "web_search_20260209"
	ToolWebSearch20260318       ToolType = "web_search_20260318"
)

// TODO: Add object-form requests with skill versions alongside the existing
// container ID string. Decode resolved skills while keeping Container comparable.
// Decide where Skills and Versions CRUD belongs, including multipart uploads
// and scoped credentials.

// Container describes the container a response was generated in, for example
// when using server-side code execution.
type Container struct {
	ExpiresAt time.Time `json:"expires_at"`
	ID        string    `json:"id"`
}

// Diagnostics describes prompt-cache divergence from a previous request.
type Diagnostics struct {
	CacheMissReason *CacheMissReason `json:"cache_miss_reason"`
}

// CacheMissReason describes why the prompt-cache prefix did not match.
type CacheMissReason struct {
	CacheMissedInputTokens int64               `json:"cache_missed_input_tokens,omitzero"`
	Type                   CacheMissReasonType `json:"type"`
}

// CacheMissReasonType identifies why the prompt-cache prefix did not match.
type CacheMissReasonType string

// Cache miss reason values.
const (
	CacheMissMessagesChanged         CacheMissReasonType = "messages_changed"
	CacheMissModelChanged            CacheMissReasonType = "model_changed"
	CacheMissPreviousMessageNotFound CacheMissReasonType = "previous_message_not_found"
	CacheMissSystemChanged           CacheMissReasonType = "system_changed"
	CacheMissToolsChanged            CacheMissReasonType = "tools_changed"
	CacheMissUnavailable             CacheMissReasonType = "unavailable"
)

// ChatResponse is the provider-specific chat completion response.
type ChatResponse struct {
	Message // Role is always "assistant"

	Diagnostics  *Diagnostics       `json:"diagnostics,omitzero"`
	ID           string             `json:"id"`
	Model        string             `json:"model"`
	StopReason   StopReason         `json:"stop_reason"`
	StopSequence string             `json:"stop_sequence"`
	StopDetails  RefusalStopDetails `json:"stop_details"`
	Type         string             `json:"type"` // "message"
	Usage        Usage              `json:"usage"`
	Container    Container          `json:"container"`
}

// ToResult converts the response to a [genai.Result].
func (c *ChatResponse) ToResult() (genai.Result, error) {
	out := genai.Result{}
	c.Usage.To(&out.Usage)
	out.Usage.FinishReason = c.StopReason.ToFinishReason()
	err := c.To(&out.Message)
	return out, err
}

// StopReason is documented at https://docs.anthropic.com/en/api/messages#response-stop-reason
type StopReason string

// ToFinishReason converts to a [genai.FinishReason].
func (s StopReason) ToFinishReason() genai.FinishReason {
	switch s {
	case StopEndTurn:
		return genai.FinishedStop
	case StopToolUse:
		return genai.FinishedToolCalls
	case StopSequence:
		return genai.FinishedStopSequence
	case StopMaxTokens, StopModelContextWindowExceeded:
		return genai.FinishedLength
	case StopRefusal:
		return genai.FinishedContentFilter
	case StopPauseTurn:
		return genai.Pending
	default:
		if !internal.BeLenient {
			panic(s)
		}
		return genai.FinishReason(s)
	}
}

// Stop reason values.
const (
	StopEndTurn   StopReason = "end_turn"
	StopToolUse   StopReason = "tool_use"
	StopSequence  StopReason = "stop_sequence"
	StopMaxTokens StopReason = "max_tokens"
	StopPauseTurn StopReason = "pause_turn" //  We paused a long-running turn. You may provide the response back as-is in a subsequent request to let the model continue.
	StopRefusal   StopReason = "refusal"
	// StopModelContextWindowExceeded indicates the model filled its context window.
	StopModelContextWindowExceeded StopReason = "model_context_window_exceeded"
)

// RefusalStopDetails is documented at https://docs.anthropic.com/en/docs/build-with-claude/handling-stop-reasons
type RefusalStopDetails struct {
	Type                    string `json:"type"`        // Always "refusal"
	Category                string `json:"category"`    // "cyber", "bio", or null
	Explanation             string `json:"explanation"` // Human-readable or null
	FallbackHasPrefillClaim *bool  `json:"fallback_has_prefill_claim,omitzero"`
	RecommendedModel        string `json:"recommended_model,omitzero"`
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom] to handle null stop_details.
func (r *RefusalStopDetails) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	if string(b) == "null" {
		return nil
	}
	type alias RefusalStopDetails
	return json.Unmarshal(b, (*alias)(r), dec.Options())
}

// ChatStreamChunkResponse is documented at https://docs.anthropic.com/en/api/messages-streaming
//
// Each stream uses the following event flow:
//   - message_start: contains a Message object with empty content.
//   - A series of content blocks, each of which have a content_block_start, one
//     or more content_block_delta events, and a content_block_stop event. Each
//     content block will have an index that corresponds to its index in the final
//     Message content array.
//   - One or more message_delta events, indicating top-level changes to the
//     final Message object.
//   - A final message_stop event.
type ChatStreamChunkResponse struct {
	Type ChunkType `json:"type"`

	// Type == [ChunkMessageStart]
	Message StreamMessage `json:"message"`

	Index int64 `json:"index"`

	// Type == [ChunkContentBlockStart].
	ContentBlock StreamContentBlock `json:"content_block"`

	// Type == [ChunkContentBlockDelta].
	Delta StreamDelta `json:"delta"`

	Usage Usage `json:"usage"`
}

// streamChunk enables Anthropic's error-event decoding for the wire stream.
type streamChunk ChatStreamChunkResponse

// DecodeNamedSSEErrors opts into decoding named error events as [ErrorResponse].
func (*streamChunk) DecodeNamedSSEErrors() {}

// StreamMessage is the message payload in a message_start streaming chunk.
type StreamMessage struct {
	Diagnostics  *Diagnostics       `json:"diagnostics,omitzero"`
	ID           string             `json:"id"`
	Type         string             `json:"type"` // "message", "thinking"
	Role         string             `json:"role"`
	Model        string             `json:"model"`
	Content      []string           `json:"content"`
	StopReason   StopReason         `json:"stop_reason"`
	StopSequence string             `json:"stop_sequence"`
	StopDetails  RefusalStopDetails `json:"stop_details"`
	Usage        Usage              `json:"usage"`
	Container    Container          `json:"container"`
}

// StreamContentBlock is the content_block payload in a content_block_start streaming chunk.
type StreamContentBlock struct {
	Type ContentType `json:"type"`

	// Type == [ContentRedactedThinking].
	Data string `json:"data,omitzero"`

	// Type == [ContentText].
	Text string `json:"text"`

	// Type == [ContentThinking].
	Thinking string `json:"thinking"`
	// Never actually filled but present on content_block_start.
	Signature []byte `json:"signature"`

	// Type == [ContentToolUse], [ContentMCPToolUse].
	ID     string                    `json:"id"`
	Name   string                    `json:"name"`
	Input  map[string]jsontext.Value `json:"input"`
	Caller Caller                    `json:"caller"`

	// Always empty on content_block_start; actual citations arrive as citations_delta in subsequent deltas.
	Citations Citations `json:"citations"`

	// Type == [ContentWebSearchToolResult], [ContentWebFetchToolResult], [ContentMCPToolResult].
	ToolUseID string   `json:"tool_use_id"`
	Content   Contents `json:"content"`

	// Type == [ContentMCPToolResult].
	IsError bool `json:"is_error,omitzero"`

	// Type == [ContentMCPToolUse], [ContentMCPToolResult].
	ServerName string `json:"server_name,omitzero"`
}

// StreamDelta is the delta payload in a content_block_delta or message_delta streaming chunk.
type StreamDelta struct {
	Type DeltaType `json:"type"`

	// Type == [DeltaText].
	Text string `json:"text"`

	// Type == [DeltaInputJSON].
	PartialJSON string `json:"partial_json"`

	// Type == [DeltaThinking].
	Thinking string `json:"thinking"`

	// Type == [DeltaSignature].
	Signature []byte `json:"signature"`

	// Type == [DeltaCitations].
	Citation Citation `json:"citation"`

	// Type == ""
	StopReason   StopReason         `json:"stop_reason"`
	StopSequence string             `json:"stop_sequence"`
	StopDetails  RefusalStopDetails `json:"stop_details"`
	Container    Container          `json:"container"`
}

// ChunkType is the type of a streaming chunk.
type ChunkType string

// Chunk type values.
const (
	ChunkMessageStart      ChunkType = "message_start"
	ChunkMessageDelta      ChunkType = "message_delta"
	ChunkMessageStop       ChunkType = "message_stop"
	ChunkContentBlockStart ChunkType = "content_block_start"
	ChunkContentBlockDelta ChunkType = "content_block_delta"
	ChunkContentBlockStop  ChunkType = "content_block_stop"
	ChunkPing              ChunkType = "ping"
	ChunkError             ChunkType = "error"
)

// DeltaType is the type of a streaming delta.
type DeltaType string

// Delta type values.
const (
	DeltaText      DeltaType = "text_delta"
	DeltaInputJSON DeltaType = "input_json_delta"
	DeltaThinking  DeltaType = "thinking_delta"
	DeltaSignature DeltaType = "signature_delta"
	DeltaCitations DeltaType = "citations_delta"
)

// Usage is the provider-specific token usage.
type Usage struct {
	InputTokens              int64 `json:"input_tokens"`
	OutputTokens             int64 `json:"output_tokens"`
	CacheCreationInputTokens int64 `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     int64 `json:"cache_read_input_tokens"`
	CacheCreation            struct {
		Ephemeral1hInputTokens int64 `json:"ephemeral_1h_input_tokens"`
		Ephemeral5mInputTokens int64 `json:"ephemeral_5m_input_tokens"`
	} `json:"cache_creation"`
	ServiceTier   string     `json:"service_tier"`  // "standard", "batch"
	InferenceGeo  string     `json:"inference_geo"` // "not_available", "us", "eu"
	Speed         UsageSpeed `json:"speed"`
	ServerToolUse struct {
		WebSearchRequests int64 `json:"web_search_requests"`
		WebFetchRequests  int64 `json:"web_fetch_requests"`
	} `json:"server_tool_use"`
	OutputTokensDetails struct {
		ThinkingTokens int64 `json:"thinking_tokens"`
	} `json:"output_tokens_details"`
}

// To copies the usage into out, leaving the fields it does not report intact.
//
// Anthropic's input_tokens excludes the prompt tokens read from or written to
// the cache: the whole prompt is input_tokens + cache_read_input_tokens +
// cache_creation_input_tokens. [genai.Usage.InputTokens] is the whole prompt.
func (u *Usage) To(out *genai.Usage) {
	in := u.InputTokens + u.CacheReadInputTokens + u.CacheCreationInputTokens
	out.InputTokens = in
	out.InputCachedTokens = u.CacheReadInputTokens
	out.InputCacheWriteTokens = u.CacheCreationInputTokens
	out.ReasoningTokens = u.OutputTokensDetails.ThinkingTokens
	out.OutputTokens = u.OutputTokens
	out.TotalTokens = in + u.OutputTokens
	if u.ServiceTier != "" {
		out.ServiceTier = u.ServiceTier
	}
}

// UsageSpeed is the inference speed mode used for a request.
type UsageSpeed string

// Inference speed modes.
const (
	UsageSpeedFast     UsageSpeed = "fast"
	UsageSpeedStandard UsageSpeed = "standard"
)

//

// BatchRequest is documented at https://docs.anthropic.com/en/api/creating-message-batches
type BatchRequest struct {
	Requests []BatchRequestItem `json:"requests"`
}

// BatchRequestItem is documented at https://docs.anthropic.com/en/api/creating-message-batches
type BatchRequestItem struct {
	CustomID string      `json:"custom_id"`
	Params   ChatRequest `json:"params"`
}

// Init initializes the request from the given parameters.
func (b *BatchRequestItem) Init(msgs genai.Messages, model string, opts ...genai.GenOption) error {
	// TODO: Require caller-provided or unique custom IDs when initializing
	// multiple items. Keep single-item HTTP recordings deterministic.
	b.CustomID = "TODO"
	return b.Params.initImpl(msgs, model, false, opts...)
}

// BatchResponse is documented at https://docs.anthropic.com/en/api/creating-message-batches
type BatchResponse struct {
	ID                string    `json:"id"`   // Starts with "msgbatch_"
	Type              string    `json:"type"` // "message_batch"
	ArchivedAt        time.Time `json:"archived_at"`
	CancelInitiatedAt time.Time `json:"cancel_initiated_at"`
	CreatedAt         time.Time `json:"created_at"`
	EndedAt           time.Time `json:"ended_at"`
	ExpiresAt         time.Time `json:"expires_at"`
	ProcessingStatus  string    `json:"processing_status"` // "in_progress", "canceling", "ended"
	RequestCounts     struct {
		Canceled   int64 `json:"canceled"`
		Errored    int64 `json:"errored"`
		Expired    int64 `json:"expired"`
		Processing int64 `json:"processing"`
		Succeeded  int64 `json:"succeeded"`
	} `json:"request_counts"`
	ResultsURL string `json:"results_url"`
}

// BatchResultType is the outcome of one request in a message batch.
type BatchResultType string

// Batch result values.
const (
	BatchResultCanceled  BatchResultType = "canceled"
	BatchResultErrored   BatchResultType = "errored"
	BatchResultExpired   BatchResultType = "expired"
	BatchResultSucceeded BatchResultType = "succeeded"
	// BatchResultNotFound is synthetic: [Client.PokeResultRaw] sets it when
	// the batch results are not available yet.
	BatchResultNotFound BatchResultType = "not_found_error"
)

// BatchQueryResponse is documented at https://docs.anthropic.com/en/api/retrieving-message-batch-results
type BatchQueryResponse struct {
	CustomID string `json:"custom_id"`
	Result   struct {
		Type BatchResultType `json:"type"`

		// Type == [BatchResultSucceeded]
		// Message is not a standard message, it's closer to streaming's version.
		Message struct {
			Type         string             `json:"type"` // "message"
			Role         string             `json:"role"` // "assistant"
			Content      []Content          `json:"content"`
			ID           string             `json:"id"`
			Model        string             `json:"model"`
			StopReason   StopReason         `json:"stop_reason"`
			StopSequence string             `json:"stop_sequence"`
			StopDetails  RefusalStopDetails `json:"stop_details"`
			Usage        Usage              `json:"usage"`
			Container    Container          `json:"container,omitzero"`
			Diagnostics  *Diagnostics       `json:"diagnostics,omitzero"`
		} `json:"message"`

		// Type == [BatchResultErrored]
		Error struct {
			Type  string `json:"type"` // "error"
			Error struct {
				Type    ErrorType    `json:"type"`
				Message string       `json:"message"` // e.g. "metadata.thinking: Extra inputs are not permitted"
				Details base.Unknown `json:"details"`
			} `json:"error"`
		} `json:"error"`
	} `json:"result"`
}

// To converts to the genai equivalent.
func (b *BatchQueryResponse) To(out *genai.Message) error {
	// We need to split actual content and tool calls.
	for i := range b.Result.Message.Content {
		replies, err := b.Result.Message.Content[i].To()
		if err != nil {
			return fmt.Errorf("block %d: %w", i, err)
		}
		out.Replies = append(out.Replies, replies...)
	}
	return nil
}

// BatchListResponse is documented at https://docs.anthropic.com/en/api/listing-message-batches
type BatchListResponse struct {
	Data    []BatchResponse `json:"data"`
	FirstID string          `json:"first_id"`
	HasMore bool            `json:"has_more"`
	LastID  string          `json:"last_id"`
}

// BatchDeleteResponse is documented at https://docs.anthropic.com/en/api/deleting-message-batches
type BatchDeleteResponse struct {
	ID   string `json:"id"`
	Type string `json:"type"` // "message_batch_deleted"
}

// FileMetadata is described at https://docs.anthropic.com/en/api/files
type FileMetadata struct {
	ID           string    `json:"id"`
	CreatedAt    time.Time `json:"created_at"`
	Filename     string    `json:"filename"`
	MimeType     string    `json:"mime_type"`
	SizeBytes    int64     `json:"size_bytes"`
	Type         string    `json:"type"` // "file"
	Downloadable bool      `json:"downloadable"`
	ExpiresAt    time.Time `json:"expires_at,omitzero"`
	Scope        FileScope `json:"scope,omitzero"`
}

// FileScope identifies the session that owns a scoped file.
type FileScope struct {
	ID   string        `json:"id"`
	Type FileScopeType `json:"type"`
}

// FileScopeType identifies the kind of resource that owns a file.
type FileScopeType string

// FileScopeSession identifies a file owned by a session.
const FileScopeSession FileScopeType = "session"

// FileListResponse is the response for listing files.
//
// https://docs.anthropic.com/en/api/files
type FileListResponse struct {
	Data     []FileMetadata `json:"data"`
	FirstID  string         `json:"first_id"`
	HasMore  bool           `json:"has_more"`
	LastID   string         `json:"last_id"`
	NextPage string         `json:"next_page,omitzero"`
}

// FileDeleteResponse is the response for deleting a file.
//
// https://docs.anthropic.com/en/api/files
type FileDeleteResponse struct {
	ID   string `json:"id"`
	Type string `json:"type"` // "file_deleted"
}

//

// CapabilitySupport indicates whether a capability is supported.
type CapabilitySupport struct {
	Supported bool `json:"supported"`
}

// ThinkingTypes describes supported thinking type configurations.
type ThinkingTypes struct {
	Adaptive     CapabilitySupport `json:"adaptive"`
	BetweenTools CapabilitySupport `json:"between_tools"`
	Disabled     CapabilitySupport `json:"disabled"`
	Enabled      CapabilitySupport `json:"enabled"`
}

// ThinkingCapability describes thinking support and type configurations.
type ThinkingCapability struct {
	Supported bool          `json:"supported"`
	Types     ThinkingTypes `json:"types"`
}

// ContextManagementCapability describes context management support and available strategies.
type ContextManagementCapability struct {
	ClearThinking20251015 CapabilitySupport `json:"clear_thinking_20251015"`
	ClearToolUses20250919 CapabilitySupport `json:"clear_tool_uses_20250919"`
	Compact20260112       CapabilitySupport `json:"compact_20260112"`
	Supported             bool              `json:"supported"`
}

// EffortCapability describes effort (reasoning_effort) support and available levels.
type EffortCapability struct {
	High      CapabilitySupport `json:"high"`
	Low       CapabilitySupport `json:"low"`
	Max       CapabilitySupport `json:"max"`
	Medium    CapabilitySupport `json:"medium"`
	Supported bool              `json:"supported"`
	XHigh     CapabilitySupport `json:"xhigh"`
}

// ServerToolsCapability describes server tools capability information.
type ServerToolsCapability struct {
	Supported     bool              `json:"supported"`
	CodeExecution CapabilitySupport `json:"code_execution"`
	WebSearch     CapabilitySupport `json:"web_search"`
}

// ModelCapabilities describes model capability information.
type ModelCapabilities struct {
	AsyncTools        CapabilitySupport           `json:"async_tools,omitzero"`
	Batch             CapabilitySupport           `json:"batch"`
	Citations         CapabilitySupport           `json:"citations"`
	CodeExecution     CapabilitySupport           `json:"code_execution"`
	ContextManagement ContextManagementCapability `json:"context_management"`
	Effort            EffortCapability            `json:"effort"`
	ImageInput        CapabilitySupport           `json:"image_input"`
	PDFInput          CapabilitySupport           `json:"pdf_input"`
	ServerTools       ServerToolsCapability       `json:"server_tools"`
	StructuredOutputs CapabilitySupport           `json:"structured_outputs"`
	Thinking          ThinkingCapability          `json:"thinking"`
}

// TODO: Add beta compaction support and allowed fallback IDs while preserving
// comparability.

// Model is the provider-specific model metadata.
type Model struct {
	Capabilities   ModelCapabilities `json:"capabilities"`
	CreatedAt      time.Time         `json:"created_at"`
	DeprecatedAt   string            `json:"deprecated_at,omitzero"`
	DisplayName    string            `json:"display_name"`
	ID             string            `json:"id"`
	Lifecycle      string            `json:"lifecycle,omitzero"`
	Line           string            `json:"line,omitzero"`
	MaxInputTokens int64             `json:"max_input_tokens"`
	MaxTokens      int64             `json:"max_tokens"`
	RetiresAt      string            `json:"retires_at,omitzero"`
	Type           string            `json:"type"`
}

// GetID implements [genai.Model].
func (m *Model) GetID() string {
	return m.ID
}

func (m *Model) String() string {
	return fmt.Sprintf("%s: %s (%s)", m.ID, m.DisplayName, m.CreatedAt.Format("2006-01-02"))
}

// Context implements [genai.Model].
func (m *Model) Context() int64 {
	return m.MaxInputTokens
}

func (m *Model) data() modelData {
	return modelData{
		MaxInputTokens:  m.MaxInputTokens,
		MaxOutputTokens: m.MaxTokens,
		Thinking: modelThinkingData{
			Enabled:      m.Capabilities.Thinking.Types.Enabled.Supported,
			Adaptive:     m.Capabilities.Thinking.Types.Adaptive.Supported,
			Disabled:     m.Capabilities.Thinking.Types.Disabled.Supported,
			BetweenTools: m.Capabilities.Thinking.Types.BetweenTools.Supported,
		},
		Effort: modelEffortData{
			Low:    m.Capabilities.Effort.Low.Supported,
			Medium: m.Capabilities.Effort.Medium.Supported,
			High:   m.Capabilities.Effort.High.Supported,
			XHigh:  m.Capabilities.Effort.XHigh.Supported,
			Max:    m.Capabilities.Effort.Max.Supported,
		},
	}
}

// ModelsResponse represents the response structure for Anthropic models listing.
type ModelsResponse struct {
	Data    []Model `json:"data"`
	FirstID string  `json:"first_id"`
	HasMore bool    `json:"has_more"`
	LastID  string  `json:"last_id"`
}

// ToModels converts Anthropic models to [genai.Model] interfaces.
func (r *ModelsResponse) ToModels() []genai.Model {
	models := make([]genai.Model, len(r.Data))
	for i := range r.Data {
		models[i] = &r.Data[i]
	}
	return models
}

// CountTokensRequest is the request to the count_tokens API. It contains only the fields accepted by the
// endpoint, which is a subset of [ChatRequest].
//
// https://docs.anthropic.com/en/api/messages-count-tokens
type CountTokensRequest struct {
	Model        string          `json:"model,omitzero"`
	Messages     []Message       `json:"messages"`
	System       []SystemMessage `json:"system,omitzero"`
	Thinking     Thinking        `json:"thinking,omitzero"`
	ToolChoice   ToolChoice      `json:"tool_choice,omitzero"`
	Tools        []Tool          `json:"tools,omitzero"`
	OutputConfig OutputConfig    `json:"output_config,omitzero"`
	CacheControl CacheControl    `json:"cache_control,omitzero"`
	Speed        UsageSpeed      `json:"speed,omitzero"`
}

// CountTokensResponse is the response from the count_tokens API.
//
// https://docs.anthropic.com/en/api/messages-count-tokens
type CountTokensResponse struct {
	InputTokens int64 `json:"input_tokens"`
}

//

// TODO: Model named SDK error-detail variants while preserving open details.

// ErrorResponse is documented at https://docs.anthropic.com/en/api/messages#response-error
//
//nolint:errname // Preserve the exported API and provider wire type name.
type ErrorResponse struct {
	Type     string `json:"type"` // "error"
	ErrorVal struct {
		Details base.Unknown `json:"details"`
		Type    ErrorType    `json:"type"`
		Message string       `json:"message"`
	} `json:"error"`
	RequestID string `json:"request_id"`
}

func (er *ErrorResponse) Error() string {
	return fmt.Sprintf("%s: %s", er.ErrorVal.Type, er.ErrorVal.Message)
}

// IsAPIError implements [base.ErrAPI].
func (er *ErrorResponse) IsAPIError() bool {
	return true
}

// ErrorType is the category of an API error.
type ErrorType string

// Error type values.
const (
	ErrorAPI            ErrorType = "api_error"
	ErrorAuthentication ErrorType = "authentication_error"
	ErrorBilling        ErrorType = "billing_error"
	ErrorInvalidRequest ErrorType = "invalid_request_error"
	ErrorNotFound       ErrorType = "not_found_error"
	ErrorOverloaded     ErrorType = "overloaded_error"
	ErrorPermission     ErrorType = "permission_error"
	ErrorRateLimit      ErrorType = "rate_limit_error"
	ErrorTimeout        ErrorType = "timeout_error"
)

// Effort controls the amount of effort the model puts into its response.
//
// https://platform.claude.com/docs/en/api/messages#body-output-config
type Effort string

const (
	// EffortLow minimizes latency at the cost of quality.
	EffortLow Effort = "low"
	// EffortMedium balances quality and latency.
	EffortMedium Effort = "medium"
	// EffortHigh favors quality over latency.
	EffortHigh Effort = "high"
	// EffortXHigh favors coding and agentic work at higher token usage.
	EffortXHigh Effort = "xhigh"
	// EffortMax maximizes quality.
	EffortMax Effort = "max"
)
