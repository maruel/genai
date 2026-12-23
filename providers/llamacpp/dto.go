// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the llama-server native API.
//
// Modeled from https://github.com/ggml-org/llama.cpp at v1.1.1, commit
// 1579b02545274244eb159d204218d8dfab37baf0.
//
// Endpoint documentation:
// https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/server/README.md#api-endpoints
//
// Implementation:
// https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/server/server-context.cpp

package llamacpp

import (
	"bytes"
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
)

// EmbeddingInput is one text, token sequence, or multimodal input to embed.
// Set exactly one field. Content uses the same parts as chat completions and
// requires a compatible model and projector loaded by llama-server.
//
//nolint:recvcheck // JSON marshaling needs value and pointer method sets.
type EmbeddingInput struct {
	Text    string
	Tokens  []int
	Content Contents
}

// Validate checks for invalid fields.
func (e *EmbeddingInput) Validate() error {
	n := 0
	if e.Text != "" {
		n++
	}
	if len(e.Tokens) != 0 {
		n++
		for _, t := range e.Tokens {
			if t < 0 {
				return errors.New("embedding token IDs must be non-negative")
			}
		}
	}
	if len(e.Content) != 0 {
		n++
	}
	if n != 1 {
		return errors.New("embedding input must set exactly one of Text, Tokens or Content")
	}
	return nil
}

// MarshalJSON encodes the native input union as a string, token array or content object.
func (e EmbeddingInput) MarshalJSON() ([]byte, error) {
	if err := e.Validate(); err != nil {
		return nil, err
	}
	if e.Text != "" {
		return json.Marshal(e.Text, internal.JSONMarshalOptions)
	}
	if len(e.Tokens) != 0 {
		return json.Marshal(e.Tokens, internal.JSONMarshalOptions)
	}
	return json.Marshal(embeddingInputContent{Content: e.Content}, internal.JSONMarshalOptions)
}

// EmbeddingRequest supplies pooled inputs to /v1/embeddings.
// Task prefixes are passed verbatim; llama-server does not apply chat templates.
type EmbeddingRequest struct {
	Input []EmbeddingInput `json:"input"`
	Model string           `json:"model,omitzero"`
	// Normalize overrides the server's normalization: -1 disables it, 0 uses
	// the maximum absolute value scaled to int16 range, 1 uses L1, 2 uses L2,
	// and larger values use p-norm.
	// Nil uses the server's --embd-normalize setting (default 2, L2).

	Normalize *int `json:"embd_normalize,omitzero"`
}

// Validate checks for invalid fields.
func (e *EmbeddingRequest) Validate() error {
	if len(e.Input) == 0 {
		return errors.New("embedding input must not be empty")
	}
	if e.Normalize != nil && *e.Normalize < -1 {
		return errors.New("embedding normalization must be at least -1")
	}
	for i := range e.Input {
		if err := e.Input[i].Validate(); err != nil {
			return fmt.Errorf("embedding input #%d: %w", i, err)
		}
	}
	return nil
}

// embeddingRequest fixes the response encoding without modifying caller inputs.
type embeddingRequest struct {
	Model          string           `json:"model,omitzero"`
	Input          []EmbeddingInput `json:"input"`
	EncodingFormat string           `json:"encoding_format"`
	Normalize      *int             `json:"embd_normalize,omitzero"`
}

// EmbeddingResponse is the pooled /v1/embeddings response.
type EmbeddingResponse struct {
	Model  string         `json:"model"`
	Object string         `json:"object"`
	Usage  EmbeddingUsage `json:"usage"`
	Data   []Embedding    `json:"data"`
}

// EmbeddingUsage reports input token consumption.
type EmbeddingUsage struct {
	PromptTokens int64 `json:"prompt_tokens"`
	TotalTokens  int64 `json:"total_tokens"`
}

// Embedding is one indexed pooled vector.
type Embedding struct {
	Object         string               `json:"object"`
	Index          int                  `json:"index"`
	EncodingFormat string               `json:"encoding_format,omitzero"`
	Embedding      base.EmbeddingVector `json:"embedding"`
}

// ChatRequest is not documented.
//
// Better take a look at oaicompat_chat_params_parse() in
// https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/server/server-common.cpp
//
//nolint:recvcheck // Request values marshal and pointers unmarshal.
type ChatRequest struct {
	Stream         bool      `json:"stream,omitzero"`
	Model          string    `json:"model,omitzero"`
	MaxTokens      int64     `json:"max_tokens,omitzero"`
	Messages       []Message `json:"messages"`
	ResponseFormat struct {
		Type       string `json:"type,omitzero"` // Default: "text"; "json_object", "json_schema"
		JSONSchema struct {
			Schema genai.JSONSchema `json:"schema,omitzero"`
		} `json:"json_schema,omitzero"`
	} `json:"response_format,omitzero"`
	Grammar         string `json:"grammar,omitzero"`
	TimingsPerToken bool   `json:"timings_per_token,omitzero"`

	Tools      []Tool `json:"tools,omitzero"`
	ToolChoice string `json:"tool_choice,omitzero"` // Default: "auto"; "none", "required"
	// ToolChoiceObject selects a function or an allowlist. Leave [ToolChoice] empty when set.
	ToolChoiceObject    *ChatToolChoice `json:"-"`
	Stop                []string        `json:"stop,omitzero"`
	ParallelToolCalls   bool            `json:"parallel_tool_calls,omitzero"`
	AddGenerationPrompt bool            `json:"add_generation_prompt,omitzero"`
	ReasoningFormat     ReasoningFormat `json:"reasoning_format,omitzero"`
	// ReasoningEffort selects a template-defined level. "none" and "off" disable reasoning.
	ReasoningEffort    string                    `json:"reasoning_effort,omitzero"`
	ChatTemplateKWArgs map[string]jsontext.Value `json:"chat_template_kwargs,omitzero"`
	N                  int64                     `json:"n,omitzero"` // Must be 1 anyway.
	Logprobs           bool                      `json:"logprobs,omitzero"`
	TopLogprobs        int64                     `json:"top_logprobs,omitzero"` // Requires Logprobs:true

	// Prompt              string             `json:"prompt"`
	Temperature         float64          `json:"temperature,omitzero"`
	DynaTempRange       float64          `json:"dynatemp_range,omitzero"`
	DynaTempExponent    float64          `json:"dynatemp_exponent,omitzero"`
	TopK                int64            `json:"top_k,omitzero"`
	TopP                float64          `json:"top_p,omitzero"`
	MinP                float64          `json:"min_p,omitzero"`
	NPredict            int64            `json:"n_predict,omitzero"` // Maximum number of tokens to predict
	NIndent             int64            `json:"n_indent,omitzero"`
	NKeep               int64            `json:"n_keep,omitzero"`
	TypicalP            float64          `json:"typical_p,omitzero"`
	RepeatPenalty       float64          `json:"repeat_penalty,omitzero"`
	RepeatLastN         int64            `json:"repeat_last_n,omitzero"`
	PresencePenalty     float64          `json:"presence_penalty,omitzero"`
	FrequencyPenalty    float64          `json:"frequency_penalty,omitzero"`
	DryMultiplier       float64          `json:"dry_multiplier,omitzero"`
	DryBase             float64          `json:"dry_base,omitzero"`
	DryAllowedLength    int64            `json:"dry_allowed_length,omitzero"`
	DryPenaltyLastN     int64            `json:"dry_penalty_last_n,omitzero"`
	DrySequenceBreakers []string         `json:"dry_sequence_breakers,omitzero"`
	XTCProbability      float64          `json:"xtc_probability,omitzero"`
	XTCThreshold        float64          `json:"xtc_threshold,omitzero"`
	Mirostat            int32            `json:"mirostat,omitzero"`
	MirostatTau         float64          `json:"mirostat_tau,omitzero"`
	MirostatEta         float64          `json:"mirostat_eta,omitzero"`
	AdaptiveTarget      float64          `json:"adaptive_target,omitzero"`
	AdaptiveDecay       float64          `json:"adaptive_decay,omitzero"`
	TopNSigma           float64          `json:"top_n_sigma,omitzero"`
	Seed                int64            `json:"seed,omitzero"`
	IgnoreEos           bool             `json:"ignore_eos,omitzero"`
	LogitBias           []jsontext.Value `json:"logit_bias,omitzero"`
	Nprobs              int64            `json:"n_probs,omitzero"`
	MinKeep             int64            `json:"min_keep,omitzero"`
	TMaxPredict         base.DurationMS  `json:"t_max_predict_ms,omitzero"`
	ImageData           []base.Unknown   `json:"image_data,omitzero"`
	IDSlot              int64            `json:"id_slot,omitzero"`
	CachePrompt         bool             `json:"cache_prompt,omitzero"`
	ReturnTokens        bool             `json:"return_tokens,omitzero"`
	ReturnProgress      bool             `json:"return_progress,omitzero"`
	Samplers            []string         `json:"samplers,omitzero"`
	PostSamplingProbs   bool             `json:"post_sampling_probs,omitzero"`
	ResponseFields      []string         `json:"response_fields,omitzero"`
	Lora                []Lora           `json:"lora,omitzero"`
}

// MarshalJSONTo encodes the tool choice as a string or an object.
//
//nolint:gocritic // Both ChatRequest values and pointers can be marshaled.
func (c ChatRequest) MarshalJSONTo(enc *jsontext.Encoder) error {
	fields := (*chatRequestFields)(&c)
	if c.ToolChoiceObject == nil {
		return json.MarshalEncode(enc, fields)
	}
	if c.ToolChoice != "" {
		return errors.New("tool_choice string and object are mutually exclusive")
	}
	return json.MarshalEncode(enc, chatRequestWithToolChoice{chatRequestFields: fields, ToolChoice: c.ToolChoiceObject})
}

// UnmarshalJSONFrom decodes the string and object forms of tool_choice.
func (c *ChatRequest) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	wire := chatRequestWithRawToolChoice{chatRequestFields: (*chatRequestFields)(c)}
	if err := json.UnmarshalDecode(dec, &wire); err != nil {
		return err
	}
	if len(wire.ToolChoice) == 0 {
		return nil
	}
	c.ToolChoice = ""
	c.ToolChoiceObject = nil
	if wire.ToolChoice.Kind() == jsontext.KindBeginObject {
		return json.Unmarshal(wire.ToolChoice, &c.ToolChoiceObject, internal.JSONDecoderOptions(dec))
	}
	return json.Unmarshal(wire.ToolChoice, &c.ToolChoice)
}

// Init initializes the provider specific completion request with the generic completion request.
func (c *ChatRequest) Init(msgs genai.Messages, model string, opts ...genai.GenOption) error {
	if err := msgs.Validate(); err != nil {
		return err
	}
	var errs []error
	var unsupported []string
	sp := ""
	c.CachePrompt = true
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return err
		}
		switch v := opt.(type) {
		case *genai.GenOptionText:
			sp = v.SystemPrompt
			c.NPredict = v.MaxTokens
			if v.TopLogprobs > 0 {
				c.TopLogprobs = v.TopLogprobs
				c.Logprobs = true
			}
			c.Temperature = v.Temperature
			c.TopP = v.TopP
			c.TopK = v.TopK
			c.Stop = v.Stop
			if v.ReplyAsJSON {
				c.ResponseFormat.Type = "json_object"
			}
			if v.DecodeAs != nil {
				c.ResponseFormat.Type = "json_schema"
				s, err := v.DecodeSchema()
				if err != nil {
					errs = append(errs, err)
				} else {
					c.ResponseFormat.JSONSchema.Schema = s
				}
			}
		case *genai.GenOptionTools:
			if len(v.Tools) != 0 {
				c.Tools = make([]Tool, len(v.Tools))
				c.ParallelToolCalls = true
				switch v.Force {
				case genai.ToolCallAny:
					c.ToolChoice = "auto"
				case genai.ToolCallRequired:
					c.ToolChoice = "required"
				case genai.ToolCallNone:
					c.ToolChoice = "none"
				}
				for i := range c.Tools {
					c.Tools[i].Type = "function"
					c.Tools[i].Function.Name = v.Tools[i].Name
					c.Tools[i].Function.Description = v.Tools[i].Description
					s, err := v.Tools[i].GetInputSchema()
					if err != nil {
						errs = append(errs, err)
					}
					c.Tools[i].Function.Parameters = s
				}
			}
		case genai.GenOptionSeed:
			c.Seed = int64(v)
		case genai.EffortLevel:
			if v != "" && c.ChatTemplateKWArgs == nil {
				c.ChatTemplateKWArgs = map[string]jsontext.Value{}
			}
			switch v {
			case "":
			case genai.EffortOff:
				c.ChatTemplateKWArgs["enable_thinking"] = jsontext.Value("false")
			case genai.EffortMinimal, genai.EffortLow, genai.EffortMedium, genai.EffortHigh, genai.EffortXHigh, genai.EffortMax:
				c.ChatTemplateKWArgs["enable_thinking"] = jsontext.Value("true")
			default:
				unsupported = append(unsupported, "EffortLevel")
			}
		case genai.ReasoningOutput:
			c.ReasoningFormat = ReasoningFormatDeepSeek
		default:
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}

	if sp != "" {
		c.Messages = append(c.Messages, Message{
			Role:    "system",
			Content: Contents{{Type: "text", Text: sp}},
		})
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

// SetStream sets the streaming mode on the request.
func (c *ChatRequest) SetStream(stream bool) {
	c.Stream = stream
}

type chatRequestFields ChatRequest

type chatRequestWithToolChoice struct {
	*chatRequestFields

	ToolChoice *ChatToolChoice `json:"tool_choice"`
}

type chatRequestWithRawToolChoice struct {
	*chatRequestFields

	ToolChoice jsontext.Value `json:"tool_choice"`
}

// ChatToolChoiceType selects a named function or a function allowlist.
type ChatToolChoiceType string

const (
	// ChatToolChoiceFunction forces the named function.
	ChatToolChoiceFunction ChatToolChoiceType = "function"
	// ChatToolChoiceAllowedTools limits tool calls to the specified set.
	ChatToolChoiceAllowedTools ChatToolChoiceType = "allowed_tools"
)

// ChatToolChoice is the object form of tool_choice in a chat request.
type ChatToolChoice struct {
	Type         ChatToolChoiceType `json:"type"`
	Function     *ChatToolName      `json:"function,omitzero"`
	AllowedTools *ChatAllowedTools  `json:"allowed_tools,omitzero"`
}

// ChatToolName identifies a function declared in [ChatRequest.Tools].
type ChatToolName struct {
	Name string `json:"name"`
}

// ChatAllowedTools constrains which declared functions a model may call.
type ChatAllowedTools struct {
	Mode  ToolChoice        `json:"mode"` // [ToolChoiceAuto] or [ToolChoiceRequired].
	Tools []ChatAllowedTool `json:"tools"`
}

// ChatAllowedTool identifies a function in a tool allowlist.
type ChatAllowedTool struct {
	Type     ToolKind     `json:"type"` // [ToolFunction].
	Function ChatToolName `json:"function"`
}

// ChatResponse is the response from the chat completions endpoint.
type ChatResponse struct {
	Created           base.TimeS `json:"created"`
	SystemFingerprint string     `json:"system_fingerprint"`
	Object            string     `json:"object"` // "chat.completion"
	ID                string     `json:"id"`
	Timings           Timings    `json:"timings"`
	Usage             Usage      `json:"usage"`
	Choices           []struct {
		FinishReason FinishReason `json:"finish_reason"`
		Index        int64        `json:"index"`
		Message      Message      `json:"message"`
		Logprobs     Logprobs     `json:"logprobs"`
	} `json:"choices"`
	Model string `json:"model"` // "gpt-3.5-turbo"
}

// ToResult converts the chat response to a [genai.Result].
func (c *ChatResponse) ToResult() (genai.Result, error) {
	out := genai.Result{}
	c.Usage.To(&out.Usage)
	if len(c.Choices) == 1 {
		out.Usage.FinishReason = c.Choices[0].FinishReason.ToFinishReason()
		if err := c.Choices[0].Message.To(&out.Message); err != nil {
			return out, err
		}
		out.Logprobs = c.Choices[0].Logprobs.To()
	}
	return out, nil
}

// Logprobs contains per-token log-probability information.
type Logprobs struct {
	Content []struct {
		ID          int64        `json:"id"`
		Token       string       `json:"token"`
		Bytes       []base.Uint8 `json:"bytes"`
		Logprob     float64      `json:"logprob"`
		TopLogprobs []struct {
			ID      int64        `json:"id"`
			Token   string       `json:"token"`
			Bytes   []base.Uint8 `json:"bytes"`
			Logprob float64      `json:"logprob"`
		} `json:"top_logprobs"`
	} `json:"content"`
}

// To converts Logprobs to the genai log-probability format.
func (l *Logprobs) To() [][]genai.Logprob {
	if len(l.Content) == 0 {
		return nil
	}
	out := make([][]genai.Logprob, 0, len(l.Content))
	for _, p := range l.Content {
		lp := make([]genai.Logprob, 1, len(p.TopLogprobs)+1)
		// Intentionally discard Bytes.
		lp[0] = genai.Logprob{ID: p.ID, Text: p.Token, Logprob: p.Logprob}
		for _, tlp := range p.TopLogprobs {
			lp = append(lp, genai.Logprob{ID: tlp.ID, Text: tlp.Token, Logprob: tlp.Logprob})
		}
		out = append(out, lp)
	}
	return out
}

// Tool is not documented.
//
// It's purely handled by the chat templates, thus its real structure varies from model to model.
// See https://github.com/ggml-org/llama.cpp/blob/master/common/chat.cpp
type Tool struct {
	Type     string `json:"type"` // "function"
	Function struct {
		Name        string           `json:"name"`
		Description string           `json:"description"`
		Parameters  genai.JSONSchema `json:"parameters"`
	} `json:"function"`
}

// Usage contains token usage statistics.
type Usage struct {
	CompletionTokens    int64 `json:"completion_tokens"`
	PromptTokens        int64 `json:"prompt_tokens"`
	TotalTokens         int64 `json:"total_tokens"`
	PromptTokensDetails struct {
		CachedTokens int64 `json:"cached_tokens"`
	} `json:"prompt_tokens_details,omitzero"`
}

// To copies the token counts into out, leaving the other fields intact.
//
// prompt_tokens includes prompt_tokens_details.cached_tokens.
func (u *Usage) To(out *genai.Usage) {
	out.InputTokens = u.PromptTokens
	out.InputCachedTokens = u.PromptTokensDetails.CachedTokens
	out.OutputTokens = u.CompletionTokens
	out.TotalTokens = u.TotalTokens
}

// FinishReason describes why the model stopped generating tokens.
type FinishReason string

// ToFinishReason converts to the genai finish reason type.
func (f FinishReason) ToFinishReason() genai.FinishReason {
	switch f {
	case FinishedStop:
		return genai.FinishedStop
	case FinishedLength:
		return genai.FinishedLength
	case FinishedToolCalls:
		return genai.FinishedToolCalls
	default:
		if !internal.BeLenient {
			panic(f)
		}
		return genai.FinishReason(f)
	}
}

// Valid [FinishReason] values.
const (
	FinishedStop      FinishReason = "stop"
	FinishedLength    FinishReason = "length"
	FinishedToolCalls FinishReason = "tool_calls"
)

// ReasoningFormat defines the reasoning format supported by llama.cpp.
//
// See https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/server/README.md
type ReasoningFormat string

// Valid [ReasoningFormat] values.
const (
	ReasoningFormatAuto           ReasoningFormat = "auto"
	ReasoningFormatDeepSeek       ReasoningFormat = "deepseek"
	ReasoningFormatDeepSeekLegacy ReasoningFormat = "deepseek-legacy"
	ReasoningFormatNone           ReasoningFormat = "none"
)

// ChatStreamChunkResponse is a single chunk in a streaming chat response.
type ChatStreamChunkResponse struct {
	Created           base.TimeS `json:"created"`
	ID                string     `json:"id"`
	Model             string     `json:"model"` // "gpt-3.5-turbo"
	SystemFingerprint string     `json:"system_fingerprint"`
	Object            string     `json:"object"` // "chat.completion.chunk"
	Choices           []struct {
		FinishReason FinishReason `json:"finish_reason"`
		Index        int64        `json:"index"`
		Delta        struct {
			Role             string     `json:"role"`
			Content          string     `json:"content"`
			ReasoningContent string     `json:"reasoning_content"`
			ToolCalls        []ToolCall `json:"tool_calls"`
		} `json:"delta"`
		Logprobs Logprobs `json:"logprobs"`
	} `json:"choices"`
	Usage          Usage          `json:"usage"`
	Timings        Timings        `json:"timings"`
	PromptProgress PromptProgress `json:"prompt_progress"`
}

// HealthResponse is documented at
// https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/server/README.md#get-health-returns-heath-check-result
type HealthResponse struct {
	Status          string `json:"status"`
	SlotsIdle       int64  `json:"slots_idle"`
	SlotsProcessing int64  `json:"slots_processing"`
}

// TokenizeRequest is documented at
// https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/server/README.md#post-tokenize-tokenize-a-given-text
type TokenizeRequest struct {
	Content    string `json:"content"`
	AddSpecial bool   `json:"add_special,omitzero"`
	// ParseSpecial false tokenizes the text of special tokens as plain text.
	// nil keeps the server default, true.
	ParseSpecial *bool `json:"parse_special,omitzero"`
	WithPieces   bool  `json:"with_pieces,omitzero"`
}

// TokenizeResponse is documented at
// https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/server/README.md#post-tokenize-tokenize-a-given-text
type TokenizeResponse struct {
	Tokens []Token `json:"tokens"`
}

// Token is a vocabulary entry. Piece is set only when
// [TokenizeRequest.WithPieces] is set; the server sends a piece that is not
// valid UTF-8 as its bytes.
type Token struct {
	ID    int64
	Piece string
}

// UnmarshalJSONFrom accepts a bare token ID or an object with its piece.
func (t *Token) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	opts := internal.JSONDecoderOptions(dec)
	if len(b) == 0 || b[0] != '{' {
		*t = Token{}
		return json.Unmarshal(b, &t.ID)
	}
	var w tokenWithPiece
	if err := json.Unmarshal(b, &w, opts); err != nil {
		return err
	}
	*t = Token{ID: w.ID}
	if len(w.Piece) != 0 && w.Piece[0] == '[' {
		var raw []base.Uint8
		if err := json.Unmarshal(w.Piece, &raw); err != nil {
			return fmt.Errorf("token %d piece: %w", w.ID, err)
		}
		b := make([]byte, len(raw))
		for i, c := range raw {
			b[i] = byte(c)
		}
		t.Piece = string(b)
		return nil
	}
	return json.Unmarshal(w.Piece, &t.Piece)
}

// tokenWithPiece is a Token as sent when TokenizeRequest.WithPieces is set.
// Piece is a string or a byte array.
type tokenWithPiece struct {
	ID    int64          `json:"id"`
	Piece jsontext.Value `json:"piece"`
}

// TODO: CompletionRequest.Prompt can be a string, a list of tokens or a mix.

// CompletionRequest is documented at
// https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/server/README.md#post-completion-given-a-prompt-it-returns-the-predicted-completion
type CompletionRequest struct {
	Prompt              string           `json:"prompt"`
	Temperature         float64          `json:"temperature,omitzero"`
	DynaTempRange       float64          `json:"dynatemp_range,omitzero"`
	DynaTempExponent    float64          `json:"dynatemp_exponent,omitzero"`
	TopK                int64            `json:"top_k,omitzero"`
	TopP                float64          `json:"top_p,omitzero"`
	MinP                float64          `json:"min_p,omitzero"`
	NPredict            int64            `json:"n_predict,omitzero"` // Maximum number of tokens to predict
	NIndent             int64            `json:"n_indent,omitzero"`
	NKeep               int64            `json:"n_keep,omitzero"`
	Stream              bool             `json:"stream"`
	Stop                []string         `json:"stop,omitzero"`
	TypicalP            float64          `json:"typical_p,omitzero"`
	RepeatPenalty       float64          `json:"repeat_penalty,omitzero"`
	RepeatLastN         int64            `json:"repeat_last_n,omitzero"`
	PresencePenalty     float64          `json:"presence_penalty,omitzero"`
	FrequencyPenalty    float64          `json:"frequency_penalty,omitzero"`
	DryMultiplier       float64          `json:"dry_multiplier,omitzero"`
	DryBase             float64          `json:"dry_base,omitzero"`
	DryAllowedLength    int64            `json:"dry_allowed_length,omitzero"`
	DryPenaltyLastN     int64            `json:"dry_penalty_last_n,omitzero"`
	DrySequenceBreakers []string         `json:"dry_sequence_breakers,omitzero"`
	XTCProbability      float64          `json:"xtc_probability,omitzero"`
	XTCThreshold        float64          `json:"xtc_threshold,omitzero"`
	Mirostat            int32            `json:"mirostat,omitzero"`
	MirostatTau         float64          `json:"mirostat_tau,omitzero"`
	MirostatEta         float64          `json:"mirostat_eta,omitzero"`
	AdaptiveTarget      float64          `json:"adaptive_target,omitzero"`
	AdaptiveDecay       float64          `json:"adaptive_decay,omitzero"`
	TopNSigma           float64          `json:"top_n_sigma,omitzero"`
	Grammar             string           `json:"grammar,omitzero"`
	JSONSchema          genai.JSONSchema `json:"json_schema,omitzero"`
	Seed                int64            `json:"seed,omitzero"`
	IgnoreEos           bool             `json:"ignore_eos,omitzero"`
	LogitBias           []jsontext.Value `json:"logit_bias,omitzero"`
	Nprobs              int64            `json:"n_probs,omitzero"`
	MinKeep             int64            `json:"min_keep,omitzero"`
	TMaxPredict         base.DurationMS  `json:"t_max_predict_ms,omitzero"`
	ImageData           []base.Unknown   `json:"image_data,omitzero"`
	IDSlot              int64            `json:"id_slot,omitzero"`
	CachePrompt         bool             `json:"cache_prompt,omitzero"`
	ReturnTokens        bool             `json:"return_tokens,omitzero"`
	ReturnProgress      bool             `json:"return_progress,omitzero"`
	Samplers            []string         `json:"samplers,omitzero"`
	TimingsPerToken     bool             `json:"timings_per_token,omitzero"`
	PostSamplingProbs   bool             `json:"post_sampling_probs,omitzero"`
	ResponseFields      []string         `json:"response_fields,omitzero"`
	Lora                []Lora           `json:"lora,omitzero"`
}

// Init initializes the provider specific completion request with the generic completion request.
func (c *CompletionRequest) Init(msgs genai.Messages, model string, opts ...genai.GenOption) error {
	var errs []error
	var unsupported []string
	c.CachePrompt = true
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return err
		}
		switch v := opt.(type) {
		case genai.EffortLevel:
			if v != "" {
				unsupported = append(unsupported, "EffortLevel")
			}
		case genai.ReasoningOutput:
		case *genai.GenOptionText:
			c.NPredict = v.MaxTokens
			if v.TopLogprobs > 0 {
				// TODO: This should be supported.
				unsupported = append(unsupported, "GenOptionText.TopLogprobs")
			}
			c.Temperature = v.Temperature
			c.TopP = v.TopP
			c.TopK = v.TopK
			c.Stop = v.Stop
			if v.ReplyAsJSON {
				errs = append(errs, errors.New("implement option ReplyAsJSON"))
			}
			if v.DecodeAs != nil {
				errs = append(errs, errors.New("implement option DecodeAs"))
			}
		case genai.GenOptionSeed:
			c.Seed = int64(v)
		default:
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}
	// If we have unsupported features but no other errors, return a structured error.
	if len(unsupported) > 0 && len(errs) == 0 {
		return &base.ErrNotSupported{Options: unsupported}
	}
	return errors.Join(errs...)
}

// Lora is a LoRA adapter configuration.
type Lora struct {
	ID    int64   `json:"id,omitzero"`
	Scale float64 `json:"scale,omitzero"`
}

// GenerationSettings contains the generation settings returned by the server in completion responses.
type GenerationSettings struct {
	NPredict            int64            `json:"n_predict"`
	Seed                int64            `json:"seed"`
	Temperature         float64          `json:"temperature"`
	DynaTempRange       float64          `json:"dynatemp_range"`
	DynaTempExponent    float64          `json:"dynatemp_exponent"`
	TopK                int64            `json:"top_k"`
	TopP                float64          `json:"top_p"`
	MinP                float64          `json:"min_p"`
	XTCProbability      float64          `json:"xtc_probability"`
	XTCThreshold        float64          `json:"xtc_threshold"`
	TypicalP            float64          `json:"typical_p"`
	RepeatLastN         int64            `json:"repeat_last_n"`
	RepeatPenalty       float64          `json:"repeat_penalty"`
	PresencePenalty     float64          `json:"presence_penalty"`
	FrequencyPenalty    float64          `json:"frequency_penalty"`
	DryMultiplier       float64          `json:"dry_multiplier"`
	DryBase             float64          `json:"dry_base"`
	DryAllowedLength    int64            `json:"dry_allowed_length"`
	DryPenaltyLastN     int64            `json:"dry_penalty_last_n"`
	DrySequenceBreakers []string         `json:"dry_sequence_breakers"`
	Mirostat            int32            `json:"mirostat"`
	MirostatTau         float64          `json:"mirostat_tau"`
	MirostatEta         float64          `json:"mirostat_eta"`
	AdaptiveTarget      float64          `json:"adaptive_target"`
	AdaptiveDecay       float64          `json:"adaptive_decay"`
	Stop                []string         `json:"stop"`
	MaxTokens           int64            `json:"max_tokens"`
	NKeep               int64            `json:"n_keep"`
	NDiscard            int64            `json:"n_discard"`
	IgnoreEos           bool             `json:"ignore_eos"`
	Stream              bool             `json:"stream"`
	LogitBias           []jsontext.Value `json:"logit_bias"`
	NProbs              int64            `json:"n_probs"`
	MinKeep             int64            `json:"min_keep"`
	Grammar             string           `json:"grammar"`
	GrammarLazy         bool             `json:"grammar_lazy"`
	GrammarTriggers     []string         `json:"grammar_triggers"`
	PreservedTokens     []string         `json:"preserved_tokens"`
	ChatFormat          string           `json:"chat_format"`
	ReasoningFormat     string           `json:"reasoning_format"`
	ReasoningInContent  bool             `json:"reasoning_in_content"`
	GenerationPrompt    string           `json:"generation_prompt"`
	BackendSampling     bool             `json:"backend_sampling"`
	SpeculativeTypes    string           `json:"speculative.types"`
	ThinkingForcedOpen  bool             `json:"thinking_forced_open"`
	Samplers            []string         `json:"samplers"`
	SpeculativeNMax     int64            `json:"speculative.n_max"`
	SpeculativeNMin     int64            `json:"speculative.n_min"`
	SpeculativePMin     float64          `json:"speculative.p_min"`
	TimingsPerToken     bool             `json:"timings_per_token"`
	PostSamplingProbs   bool             `json:"post_sampling_probs"`
	Lora                []Lora           `json:"lora"`
	TopNSigma           float64          `json:"top_n_sigma"`
}

// CompletionResponse is the response from the completion endpoint.
type CompletionResponse struct {
	Index              int64              `json:"index"`
	Content            string             `json:"content"`
	Tokens             []int64            `json:"tokens"`
	IDSlot             int64              `json:"id_slot"`
	Stop               bool               `json:"stop"`
	Model              string             `json:"model"`
	TokensPredicted    int64              `json:"tokens_predicted"`
	TokensEvaluated    int64              `json:"tokens_evaluated"`
	GenerationSettings GenerationSettings `json:"generation_settings"`
	Prompt             string             `json:"prompt"`
	HasNewLine         bool               `json:"has_new_line"`
	Truncated          bool               `json:"truncated"`
	StopType           StopType           `json:"stop_type"`
	StoppingWord       string             `json:"stopping_word"`
	TokensCached       int64              `json:"tokens_cached"`
	Timings            Timings            `json:"timings"`
}

// ToResult converts the completion response to a [genai.Result].
func (c *CompletionResponse) ToResult() (genai.Result, error) {
	out := genai.Result{Replies: []genai.Reply{{Text: c.Content}}}
	// timings carries the same counts as tokens_evaluated and
	// tokens_predicted, with the cache hits. tokens_cached is the slot's KV
	// cache size after generation, not a cache hit count.
	c.Timings.To(&out.Usage)
	out.Usage.FinishReason = c.StopType.ToFinishReason()
	return out, nil
}

// StopType describes the reason a completion stopped.
type StopType string

// ToFinishReason converts to the genai finish reason type.
func (s StopType) ToFinishReason() genai.FinishReason {
	switch s {
	case StopEOS:
		return genai.FinishedStop
	case StopLimit:
		return genai.FinishedLength
	case StopWord:
		return genai.FinishedStopSequence
	default:
		if !internal.BeLenient {
			panic(s)
		}
		return genai.FinishReason(s)
	}
}

// Valid [StopType] values.
const (
	StopEOS   StopType = "eos"
	StopLimit StopType = "limit"
	StopWord  StopType = "word"
)

// Timings contains timing information for prompt processing and prediction.
type Timings struct {
	CacheN             int64           `json:"cache_n"`
	PromptN            int64           `json:"prompt_n"`
	Prompt             base.DurationMS `json:"prompt_ms"`
	PromptPerToken     base.DurationMS `json:"prompt_per_token_ms"`
	PromptPerSecond    float64         `json:"prompt_per_second"`
	PredictedN         int64           `json:"predicted_n"`
	Predicted          base.DurationMS `json:"predicted_ms"`
	PredictedPerToken  base.DurationMS `json:"predicted_per_token_ms"`
	PredictedPerSecond float64         `json:"predicted_per_second"`
	DraftN             int64           `json:"draft_n"`
	DraftNAccepted     int64           `json:"draft_n_accepted"`
}

// To copies the token counts into out, leaving the other fields intact.
//
// prompt_n counts only the evaluated prompt tokens; cache_n counts those
// reused from the KV cache.
func (t *Timings) To(out *genai.Usage) {
	out.InputTokens = t.PromptN + t.CacheN
	out.InputCachedTokens = t.CacheN
	out.OutputTokens = t.PredictedN
}

// PromptProgress reports streaming prompt processing progress.
type PromptProgress struct {
	Total     int64           `json:"total"`
	Cache     int64           `json:"cache"`
	Processed int64           `json:"processed"`
	Time      base.DurationMS `json:"time_ms"`
}

// CompletionStreamChunkResponse is a single chunk in a streaming completion response.
type CompletionStreamChunkResponse struct {
	// Always
	Index           int64          `json:"index"`
	Content         string         `json:"content"`
	Tokens          []int64        `json:"tokens"`
	Stop            bool           `json:"stop"`
	IDSlot          int64          `json:"id_slot"`
	TokensPredicted int64          `json:"tokens_predicted"`
	TokensEvaluated int64          `json:"tokens_evaluated"`
	PromptProgress  PromptProgress `json:"prompt_progress"`

	// Last message
	Model              string       `json:"model"`
	GenerationSettings base.Unknown `json:"generation_settings"`
	Prompt             string       `json:"prompt"`
	HasNewLine         bool         `json:"has_new_line"`
	Truncated          bool         `json:"truncated"`
	StopType           StopType     `json:"stop_type"`
	StoppingWord       string       `json:"stopping_word"`
	TokensCached       int64        `json:"tokens_cached"`
	Timings            Timings      `json:"timings"`
}

type applyTemplateRequest struct {
	Messages []Message `json:"messages"`
}

func (a *applyTemplateRequest) Init(msgs genai.Messages, opts ...genai.GenOption) error {
	sp := ""
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return err
		}
		if v, ok := opt.(*genai.GenOptionText); ok {
			sp = v.SystemPrompt
		}
	}
	var errs []error
	var unsupported []string

	if sp != "" {
		a.Messages = append(a.Messages, Message{Role: "system", Content: Contents{{Type: "text", Text: sp}}})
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
					a.Messages = append(a.Messages, newMsg)
				}
			}
		} else {
			var newMsg Message
			if err := newMsg.From(&msgs[i]); err != nil {
				errs = append(errs, fmt.Errorf("message %d: %w", i, err))
			} else {
				a.Messages = append(a.Messages, newMsg)
			}
		}
	}
	// If we have unsupported features but no other errors, return a structured error.
	if len(unsupported) > 0 && len(errs) == 0 {
		return &base.ErrNotSupported{Options: unsupported}
	}
	return errors.Join(errs...)
}

// Message is not documented.
//
// You can look at how it's used in oaicompat_chat_params_parse() in
// https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/server/server-common.cpp
// and common_chat_msgs_parse_oaicompat() in
// https://github.com/ggml-org/llama.cpp/blob/master/common/chat.cpp
type Message struct {
	Role             string     `json:"role"` // "system", "assistant", "user", "tool"
	Content          Contents   `json:"content,omitzero"`
	ToolCalls        []ToolCall `json:"tool_calls,omitzero"`
	ReasoningContent string     `json:"reasoning_content,omitzero"`
	Name             string     `json:"name,omitzero"`
	ToolCallID       string     `json:"tool_call_id,omitzero"`
}

// From must be called with at most one ToolCallResults.
func (m *Message) From(in *genai.Message) error {
	if len(in.ToolCallResults) > 1 {
		return errors.New("internal error")
	}
	switch r := in.Role(); r {
	case "assistant", "user":
		m.Role = r
	case "computer":
		m.Role = "tool"
	default:
		return fmt.Errorf("unsupported role %q", r)
	}
	if len(in.Requests) != 0 {
		for i := range in.Requests {
			c := Content{}
			if skip, err := c.FromRequest(&in.Requests[i]); err != nil {
				return fmt.Errorf("request %d: %w", i, err)
			} else if !skip {
				m.Content = append(m.Content, c)
			}
		}
	}
	if len(in.Replies) != 0 {
		for i := range in.Replies {
			if in.Replies[i].Reasoning != "" {
				if len(in.Replies[i].Opaque) != 0 {
					return fmt.Errorf("reply %d: field Reply.Opaque not supported", i)
				}
				m.ReasoningContent += in.Replies[i].Reasoning
				continue
			}
			if !in.Replies[i].ToolCall.IsZero() {
				m.ToolCalls = append(m.ToolCalls, ToolCall{})
				if err := m.ToolCalls[len(m.ToolCalls)-1].From(&in.Replies[i].ToolCall); err != nil {
					return err
				}
				continue
			}
			c := Content{}
			if err := c.FromReply(&in.Replies[i]); err != nil {
				return fmt.Errorf("reply %d: %w", i, err)
			}
			m.Content = append(m.Content, c)
		}
		if m.Content == nil && m.ToolCalls == nil && m.ReasoningContent != "" {
			// llama-server rejects an assistant message without content or tool
			// calls. As the final message, empty content and nonempty reasoning
			// continue the reasoning block (common_chat_templates_apply_jinja() in
			// https://github.com/ggml-org/llama.cpp/blob/v1.1.1/common/chat.cpp).
			m.Content = Contents{}
		}
	}
	if len(in.ToolCallResults) != 0 {
		// Process only the first tool call result in this method.
		// The Init method handles multiple tool call results by creating multiple messages.
		m.ToolCallID = in.ToolCallResults[0].ID
		// Chat templates render name as the tool name.
		m.Name = in.ToolCallResults[0].Name
		// llama-server has no error flag on tool messages. Its Anthropic-compatible
		// endpoint reads tool_result tool_use_id and content but never is_error
		// (tools/server/server-chat.cpp:496 in https://github.com/ggml-org/llama.cpp
		// at aa16847d7c49), so that endpoint would not carry one either.
		// TODO: Multimodal tool results: llama-server loads image_url, input_audio
		// and input_video/video_url parts in every message role, tool included,
		// and the template renders them inline in the tool content; the model
		// needs an mmproj (tools/server/server-common.cpp:1493 and :1648 at
		// aa16847d7c49).
		// genai.ToolCallResult.Result is a string, so tool results are text only.
		// Map documents here once ToolCallResult can carry them. Every site sharing
		// this gap starts with "TODO: Multimodal tool results".
		m.Content = []Content{{Type: "text", Text: in.ToolCallResults[0].Result}}
	}
	return nil
}

// To converts a Message to a [genai.Message].
func (m *Message) To(out *genai.Message) error {
	if m.ReasoningContent != "" {
		out.Replies = append(out.Replies, genai.Reply{Reasoning: m.ReasoningContent})
	}
	out.Replies = slices.Grow(out.Replies, len(m.Content))
	for i := range m.Content {
		out.Replies = append(out.Replies, genai.Reply{})
		if err := m.Content[i].To(&out.Replies[len(out.Replies)-1]); err != nil {
			return fmt.Errorf("reply %d: %w", i, err)
		}
	}
	for i := range m.ToolCalls {
		out.Replies = append(out.Replies, genai.Reply{})
		m.ToolCalls[i].To(&out.Replies[len(out.Replies)-1].ToolCall)
	}
	return nil
}

// Contents is a list of Content items that may be unmarshalled from a string or array.
type Contents []Content

// UnmarshalJSONFrom implements custom unmarshalling for Contents type
// to handle cases where content could be a string or []Content.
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
	if s != "" {
		*c = Contents{{Type: "text", Text: s}}
	}
	return nil
}

// maxDocBytes bounds one document read into a request. Base64 inflates the
// request body by one third.
const maxDocBytes = 128 << 20

// Content is not documented.
//
// You can look at how it's used in oaicompat_chat_params_parse() in
// https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/server/server-common.cpp
type Content struct {
	Type string `json:"type"` // "text", "image_url", "input_audio", "input_video", "video_url"

	// Type == "text"
	Text string `json:"text,omitzero"`

	// Type == "image_url"
	ImageURL struct {
		URL string `json:"url,omitzero"`
	} `json:"image_url,omitzero"`

	InputVideo VideoInput `json:"input_video,omitzero"`
	VideoURL   VideoInput `json:"video_url,omitzero"`

	InputAudio struct {
		Data   []byte `json:"data,omitzero"`
		Format string `json:"format,omitzero"` // "mp3", "wav"
	} `json:"input_audio,omitzero"`
}

// FromRequest populates a Content from a [genai.Request].
func (c *Content) FromRequest(in *genai.Request) (bool, error) {
	if in.Text != "" {
		c.Type = "text"
		c.Text = in.Text
		return false, nil
	}
	if !in.Doc.IsZero() {
		mimeType, data, err := in.Doc.Read(maxDocBytes)
		if err != nil {
			return false, fmt.Errorf("failed to read document: %w", err)
		}
		switch {
		// text/plain, text/markdown
		case strings.HasPrefix(mimeType, "text/"):
			if in.Doc.URL != "" {
				return false, fmt.Errorf("%s documents must be provided inline, not as a URL", mimeType)
			}
			c.Type = "text"
			c.Text = string(data)
		case mimeType == "audio/mpeg":
			c.Type = "input_audio"
			if in.Doc.URL != "" {
				return false, errors.New("audio doesn't support URLs")
			}
			c.InputAudio.Data = data
			c.InputAudio.Format = "mp3"
		case mimeType == "audio/wav":
			c.Type = "input_audio"
			if in.Doc.URL != "" {
				return false, errors.New("audio doesn't support URLs")
			}
			c.InputAudio.Data = data
			c.InputAudio.Format = "wav"
		case strings.HasPrefix(mimeType, "image/"):
			c.Type = "image_url"
			if in.Doc.URL != "" {
				c.ImageURL.URL = in.Doc.URL
			} else {
				c.ImageURL.URL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
			}
		case strings.HasPrefix(mimeType, "video/"):
			c.Type = "input_video"
			if in.Doc.URL != "" {
				c.InputVideo.URL = in.Doc.URL
			} else {
				c.InputVideo.URL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
			}
		default:
			return false, fmt.Errorf("mime type %s is unsupported", mimeType)
		}
		return false, nil
	}
	return false, errors.New("unknown Request type")
}

// FromReply populates a Content from a [genai.Reply].
func (c *Content) FromReply(in *genai.Reply) error {
	if !in.Citation.IsZero() {
		return &internal.BadError{Err: errors.New("field Reply.Citation not supported")}
	}
	if len(in.Opaque) != 0 {
		return &internal.BadError{Err: errors.New("field Reply.Opaque not supported")}
	}
	if in.Text != "" {
		c.Type = "text"
		c.Text = in.Text
		return nil
	}
	if !in.Doc.IsZero() {
		mimeType, data, err := in.Doc.Read(maxDocBytes)
		if err != nil {
			return fmt.Errorf("failed to read document: %w", err)
		}
		switch {
		// text/plain, text/markdown
		case strings.HasPrefix(mimeType, "text/"):
			if in.Doc.URL != "" {
				return fmt.Errorf("%s documents must be provided inline, not as a URL", mimeType)
			}
			c.Type = "text"
			c.Text = string(data)
		case mimeType == "audio/mpeg":
			c.Type = "input_audio"
			if in.Doc.URL != "" {
				return errors.New("audio doesn't support URLs")
			}
			c.InputAudio.Data = data
			c.InputAudio.Format = "mp3"
		case mimeType == "audio/wav":
			c.Type = "input_audio"
			if in.Doc.URL != "" {
				return errors.New("audio doesn't support URLs")
			}
			c.InputAudio.Data = data
			c.InputAudio.Format = "wav"
		case strings.HasPrefix(mimeType, "image/"):
			c.Type = "image_url"
			if in.Doc.URL != "" {
				c.ImageURL.URL = in.Doc.URL
			} else {
				c.ImageURL.URL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
			}
		default:
			return &internal.BadError{Err: fmt.Errorf("mime type %s is unsupported", mimeType)}
		}
		return nil
	}
	return &internal.BadError{Err: errors.New("unknown Reply type")}
}

// To converts a Content to a [genai.Reply].
func (c *Content) To(out *genai.Reply) error {
	switch c.Type {
	case "text":
		// Allow empty text content. Some thinking models return an empty text
		// content alongside reasoning_content in non-streaming mode; the
		// reasoning is handled separately in Message.To().
		if c.Text == "" {
			return nil
		}
		out.Text = c.Text
		return nil
	case "image_url":
		return errors.New("implement support for generated images")
	case "input_audio":
		return errors.New("implement support for generated audio")
	default:
		return fmt.Errorf("unexpected content type %q", c.Type)
	}
}

// VideoInput identifies a video by URL or a data URI containing base64 media.
type VideoInput struct {
	URL  string `json:"url,omitzero"`
	Data string `json:"data,omitzero"`
}

// ToolCall is not documented.
//
// You can look at how it's used in common_chat_msgs_parse_oaicompat() in
// https://github.com/ggml-org/llama.cpp/blob/master/common/chat.cpp
type ToolCall struct {
	Type     string `json:"type"` // "function"
	Index    int64  `json:"index"`
	ID       string `json:"id,omitzero"`
	Function struct {
		Name      string `json:"name,omitzero"`
		Arguments string `json:"arguments,omitzero"`
	} `json:"function"`
}

// From populates a ToolCall from a [genai.ToolCall].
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

// ModelHF is the HuggingFace-style model metadata from the llama-server.
type ModelHF struct {
	Name         string   `json:"name"`         // Path to the file
	Model        string   `json:"model"`        // Path to the file
	ModifiedAt   string   `json:"modified_at"`  // Dummy
	Size         string   `json:"size"`         // Dummy
	Digest       string   `json:"digest"`       // Dummy
	Type         string   `json:"type"`         // "model"
	Description  string   `json:"description"`  // Dummy
	Tags         []string `json:"tags"`         // Dummy
	Capabilities []string `json:"capabilities"` // "completion" (hardcoded)
	Parameters   string   `json:"parameters"`   // Dummy
	Details      struct {
		ParentModel       string   `json:"parent_model"`       // Dummy
		Format            string   `json:"format"`             // "gguf" (hardcoded)
		Family            string   `json:"family"`             // Dummy
		Families          []string `json:"families"`           // Dummy
		ParameterSize     string   `json:"parameter_size"`     // Dummy
		QuantizationLevel string   `json:"quantization_level"` // Dummy
	} `json:"details"`
}

// ModelOpenAI is the OpenAI-compatible model metadata from the llama-server.
type ModelOpenAI struct {
	ID      string     `json:"id"`       // Path to the file
	Object  string     `json:"object"`   // "model"
	Created base.TimeS `json:"created"`  // Dummy
	OwnedBy string     `json:"owned_by"` // "llamacpp"
	// Architecture reports the loaded model's modalities on recent servers.
	Architecture ModelArchitecture `json:"architecture,omitzero"`
	Meta         struct {
		VocabType int64  `json:"vocab_type"` // 1
		NVocab    int64  `json:"n_vocab"`
		NCtx      int64  `json:"n_ctx"`
		NCtxTrain int64  `json:"n_ctx_train"`
		NEmbd     int64  `json:"n_embd"`
		NParams   int64  `json:"n_params"`
		FType     string `json:"ftype"` // "Q4_K - Medium"
		Size      int64  `json:"size"`
	} `json:"meta"`
	Aliases []string `json:"aliases,omitzero"`
	Tags    []string `json:"tags,omitzero"`
}

// ModelArchitecture contains the input and output modalities reported by /v1/models.
type ModelArchitecture struct {
	InputModalities  []genai.Modality `json:"input_modalities"`
	OutputModalities []genai.Modality `json:"output_modalities"`
}

// ModelsResponse is not documented.
//
// See handle_models() in
// https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/server/server-context.cpp
type ModelsResponse struct {
	Models []ModelHF     `json:"models"`
	Object string        `json:"object"` // "list"
	Data   []ModelOpenAI `json:"data"`
}

// Validate checks that both lists describe the same models. Other servers with an OpenAI-compatible
// endpoint, such as Ollama, only set Data.
func (m *ModelsResponse) Validate() error {
	if len(m.Models) != len(m.Data) {
		return fmt.Errorf("not a llama-server model list: got %d models and %d data entries", len(m.Models), len(m.Data))
	}
	return nil
}

// ToModels converts a valid response to a list of [genai.Model].
func (m *ModelsResponse) ToModels() []genai.Model {
	out := make([]genai.Model, 0, len(m.Models))
	for i := range m.Models {
		out = append(out, &Model{HF: m.Models[i], OpenAI: m.Data[i]})
	}
	return out
}

type applyTemplateResponse struct {
	Prompt string `json:"prompt"`
}

// ErrorResponse is the error response from the llama-server API.
//
//nolint:errname // Preserve the exported provider wire type name.
type ErrorResponse struct {
	ErrorVal struct {
		Code    int64  `json:"code"`
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error"`
}

func (er *ErrorResponse) Error() string {
	return fmt.Sprintf("%d (%s): %s", er.ErrorVal.Code, er.ErrorVal.Type, er.ErrorVal.Message)
}

// IsAPIError implements [base.ErrAPI].
func (er *ErrorResponse) IsAPIError() bool {
	return true
}

// SystemOneResponse is the native /v1/systemone response.
type SystemOneResponse struct {
	// Model identifies the loaded decision model that answered.
	Model                   string `json:"model"`
	genai.SystemOneResponse        //nolint:embeddedstructfieldcheck // Preserve the JSON field order.
}

// To converts native decision output to shared decision output.
func (r *SystemOneResponse) To(out *genai.SystemOneResponse) error {
	*out = r.SystemOneResponse
	return nil
}

// SystemOneRequest is a native /v1/systemone request.
// llama.cpp requires instructions and 2 to 10 score levels.
type SystemOneRequest struct {
	State     genai.DecisionContent `json:"state"`
	Model     string                `json:"model,omitzero"`
	Questions genai.Questions       `json:"questions"`
	// Images contains inline data URLs, as required by the native endpoint.
	Images []string `json:"images,omitzero"`
	// Files contains inline image, audio or video data URLs supported by the loaded model.
	Files []string `json:"files,omitzero"`
	// Audio contains inline audio data URLs. llama.cpp accepts it as an alias of Files.
	Audio []string `json:"audio,omitzero"`
}

// From converts shared decision input, preserving Model.
// One JSON document can supply the state. Images are encoded as data URLs.
// Each document read is bounded to 128 MiB.
func (r *SystemOneRequest) From(in *genai.SystemOneRequest) error {
	state, docs, err := in.ReadState(maxDocBytes)
	if err != nil {
		return err
	}
	var images []string
	if len(docs) != 0 {
		images = make([]string, len(docs))
	}
	for j := range docs {
		d := docs[j]
		if err := d.Validate(); err != nil {
			return fmt.Errorf("document #%d: %w", j, err)
		}
		if d.URL != "" || d.Src == nil {
			return fmt.Errorf("document #%d: must be an inline document", j)
		}
		mt := d.MIMEType()
		if !strings.HasPrefix(mt, "image/") {
			return fmt.Errorf("document #%d: unsupported document type %q", j, mt)
		}
	}
	for j := range docs {
		d := docs[j]
		mt, data, err := d.Read(maxDocBytes)
		if err != nil {
			return fmt.Errorf("image #%d: %w", j, err)
		}
		images[j] = "data:" + mt + ";base64," + base64.StdEncoding.EncodeToString(data)
	}
	r.State = state
	r.Questions = in.Questions
	r.Images = images
	r.Files = nil
	r.Audio = nil
	return nil
}

// Validate checks the native endpoint's state, question and media requirements.
func (r *SystemOneRequest) Validate() error {
	var errs []error
	in := genai.SystemOneRequest{State: r.State, Questions: r.Questions}
	if err := in.Validate(); err != nil {
		errs = append(errs, err)
	}
	for j, img := range r.Images {
		if !strings.HasPrefix(img, "data:image/") || !strings.Contains(img, ";base64,") {
			errs = append(errs, fmt.Errorf("image #%d: must be an inline image data URL", j))
		}
	}
	for j, file := range r.Files {
		if (!strings.HasPrefix(file, "data:image/") && !strings.HasPrefix(file, "data:audio/") && !strings.HasPrefix(file, "data:video/")) || !strings.Contains(file, ";base64,") {
			errs = append(errs, fmt.Errorf("file #%d: must be an inline image, audio or video data URL", j))
		}
	}
	for j, audio := range r.Audio {
		if !strings.HasPrefix(audio, "data:audio/") || !strings.Contains(audio, ";base64,") {
			errs = append(errs, fmt.Errorf("audio #%d: must be an inline audio data URL", j))
		}
	}
	for _, id := range slices.Sorted(maps.Keys(r.Questions)) {
		q := r.Questions[id]
		if q == nil {
			continue
		}
		if q.Instructions == nil {
			errs = append(errs, fmt.Errorf("question %q: field Instructions: is required", id))
		}
		if q.Type == genai.QuestionScore && (len(q.Score) < 2 || len(q.Score) > 10) {
			errs = append(errs, fmt.Errorf("question %q: field Score: 2 to 10 levels are required", id))
		}
	}
	return errors.Join(errs...)
}

type embeddingInputContent struct {
	Content Contents `json:"content"`
}
