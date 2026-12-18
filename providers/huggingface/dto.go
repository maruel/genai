// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the HuggingFace serverless inference chat completion API.
//
// Reference: https://huggingface.co/docs/api-inference/tasks/chat-completion
// Source: https://github.com/huggingface/hub-docs, commit
// 216316ea5b7ed859751d27d106b26401a3c05419,
// docs/inference-providers/tasks/chat-completion.md (reasoning_effort).

package huggingface

import (
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
)

// ReasoningEffort is the provider-native reasoning effort.
type ReasoningEffort string

// Native reasoning effort levels.
const (
	ReasoningEffortNone    ReasoningEffort = "none"
	ReasoningEffortMinimal ReasoningEffort = "minimal"
	ReasoningEffortLow     ReasoningEffort = "low"
	ReasoningEffortMedium  ReasoningEffort = "medium"
	ReasoningEffortHigh    ReasoningEffort = "high"
	ReasoningEffortXHigh   ReasoningEffort = "xhigh"
)

// ChatRequest is underspecified at
// https://huggingface.co/docs/api-inference/tasks/chat-completion#api-specification
type ChatRequest struct {
	ReasoningEffort  ReasoningEffort `json:"reasoning_effort,omitzero"`
	Model            string          `json:"model"`
	Stream           bool            `json:"stream"`
	Messages         []Message       `json:"messages"`
	FrequencyPenalty float64         `json:"frequency_penalty,omitzero"` // [-2.0, 2.0]
	Logprobs         bool            `json:"logprobs,omitzero"`
	MaxTokens        int64           `json:"max_tokens,omitzero"`
	PresencePenalty  float64         `json:"presence_penalty,omitzero"` // [-2.0, 2.0]
	ResponseFormat   struct {
		Type       string           `json:"type,omitzero"` // "text", "json_object" or "json_schema".
		JSONSchema genai.JSONSchema `json:"json_schema,omitzero"`
	} `json:"response_format,omitzero"`
	Seed          int64    `json:"seed,omitzero"`
	Stop          []string `json:"stop,omitzero"` // Up to 4
	StreamOptions struct {
		IncludeUsage bool `json:"include_usage,omitzero"`
	} `json:"stream_options,omitzero"`
	Temperature float64 `json:"temperature,omitzero"` // [0, 2.0]
	// Alternative when forcing a specific function. This can probably be achieved
	// by providing a single tool and ToolChoice == "required".
	// ToolChoice struct {
	// 	Type     string `json:"type,omitzero"` // "function"
	// 	Function struct {
	// 		Name string `json:"name,omitzero"`
	// 	} `json:"function,omitzero"`
	// } `json:"tool_choice,omitzero"`
	ToolChoice  string  `json:"tool_choice,omitzero"` // "auto", "none", "required"
	ToolPrompt  string  `json:"tool_prompt,omitzero"`
	Tools       []Tool  `json:"tools,omitzero"`
	TopLogprobs int64   `json:"top_logprobs,omitzero"`
	TopP        float64 `json:"top_p,omitzero"` // [0, 1]
	// logit_bias, n are documented as ignored.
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
				c.ReasoningEffort = ReasoningEffortXHigh
			default:
				unsupported = append(unsupported, "EffortLevel")
			}
			if strings.Contains(strings.ToLower(model), "gpt-oss") {
				switch v {
				case genai.EffortOff, genai.EffortMinimal:
					c.ReasoningEffort = ReasoningEffortLow
				case genai.EffortXHigh, genai.EffortMax:
					c.ReasoningEffort = ReasoningEffortHigh
				case "", genai.EffortLow, genai.EffortMedium, genai.EffortHigh:
				default:
					unsupported = append(unsupported, "EffortLevel")
				}
			}
		case genai.ReasoningOutput:
		case *genai.GenOptionText:
			c.MaxTokens = v.MaxTokens
			c.Temperature = v.Temperature
			c.TopP = v.TopP
			sp = v.SystemPrompt
			if v.TopLogprobs > 0 {
				c.TopLogprobs = v.TopLogprobs
				c.Logprobs = true
			}
			if v.TopK != 0 {
				unsupported = append(unsupported, "GenOptionText.TopK")
			}
			c.Stop = v.Stop
			if v.DecodeAs != nil {
				c.ResponseFormat.Type = "json_schema"
				s, err := v.DecodeSchema()
				if err != nil {
					errs = append(errs, err)
				} else {
					c.ResponseFormat.JSONSchema, err = json.Marshal(JSONSchemaFormat{Name: "response", Schema: s}, internal.JSONMarshalOptions)
					if err != nil {
						errs = append(errs, err)
					}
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
					c.Tools[i].Function.Arguments = s
				}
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
	c.StreamOptions.IncludeUsage = stream
}

// JSONSchemaFormat wraps a structured response schema in the OpenAI-compatible format.
type JSONSchemaFormat struct {
	Name   string           `json:"name"`
	Schema genai.JSONSchema `json:"schema"`
}

// Message is incorrectly documented at
// https://huggingface.co/docs/api-inference/tasks/chat-completion#api-specification
type Message struct {
	Role       string     `json:"role"` // "system", "assistant", "user", "tool"
	Content    Contents   `json:"content,omitzero"`
	ToolCalls  []ToolCall `json:"tool_calls,omitzero"`
	Name       string     `json:"name,omitzero"` // Not really documented
	ToolCallID string     `json:"tool_call_id,omitzero"`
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
			if in.Replies[i].Reasoning != "" {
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
		// Process only the first tool call result in this method.
		// The Init method handles multiple tool call results by creating multiple messages.
		m.Content = Contents{{Type: ContentText, Text: in.ToolCallResults[0].Result}}
		m.Name = in.ToolCallResults[0].Name
		// Text Generation Inference, one of the router's backends, drops
		// tool_call_id: its input Message has no such field and its conversion to
		// TextMessage leaves it unset, so the model cannot match a result to its
		// call. See router/src/lib.rs:1234 and :1294 in
		// https://github.com/huggingface/text-generation-inference at b4adbf2f6e2e.
		m.ToolCallID = in.ToolCallResults[0].ID
	}
	return nil
}

// Content is a provider-specific content block.
type Content struct {
	Type     ContentType `json:"type"`
	Text     string      `json:"text,omitzero"`
	ImageURL struct {
		URL string `json:"url,omitzero"`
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

// Contents represents a slice of Content with custom unmarshalling to handle
// both string and Content struct types.
type Contents []Content

// MarshalJSON implements [json.Marshaler].
func (c *Contents) MarshalJSON() ([]byte, error) {
	if len(*c) == 1 && (*c)[0].Type == ContentText {
		return json.Marshal((*c)[0].Text, internal.JSONMarshalOptions)
	}
	return json.Marshal([]Content(*c), internal.JSONMarshalOptions)
}

// ContentType is a provider-specific content type.
type ContentType string

// Content type values.
const (
	ContentText     ContentType = "text"
	ContentImageURL ContentType = "image_url"
)

// ToolCall is a provider-specific tool call.
type ToolCall struct {
	Index    int64  `json:"index,omitzero"`
	ID       string `json:"id,omitzero"`
	Type     string `json:"type,omitzero"` // "function"
	Function struct {
		Name        string       `json:"name,omitzero"`
		Description base.Unknown `json:"description,omitzero"` // Passed in as null in response
		Arguments   string       `json:"arguments,omitzero"`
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
	// Arguments are already a string, no marshaling needed.
	out.Arguments = t.Function.Arguments
}

// Tool is a provider-specific tool definition.
type Tool struct {
	Type     string `json:"type,omitzero"` // "function"
	Function struct {
		Name        string           `json:"name,omitzero"`
		Description string           `json:"description,omitzero"`
		Arguments   genai.JSONSchema `json:"parameters,omitzero"`
	} `json:"function,omitzero"`
}

// ChatResponse is the provider-specific chat completion response.
type ChatResponse struct {
	Object            string         `json:"object"` // "chat.completion"
	ID                string         `json:"id"`
	Created           base.TimeS     `json:"created"`
	Model             string         `json:"model"`
	Provider          string         `json:"provider,omitzero"`
	SystemFingerprint string         `json:"system_fingerprint"`
	Prompt            []base.Unknown `json:"prompt,omitzero"` // Some models return empty prompt field

	Choices []struct {
		FinishReason         FinishReason         `json:"finish_reason"`
		NativeFinishReason   string               `json:"native_finish_reason,omitzero"`
		Index                int64                `json:"index"`
		Message              MessageResponse      `json:"message"`
		ContentFilterResults ContentFilterResults `json:"content_filter_results"`
		StopReason           string               `json:"stop_reason"`
		Logprobs             Logprobs             `json:"logprobs,omitzero"`
		Seed                 int64                `json:"seed,omitzero"`
		TokenIDs             []int64              `json:"token_ids,omitzero"`
		RoutedExperts        string               `json:"routed_experts,omitzero"` // Base64-encoded NumPy routing data.
	} `json:"choices"`
	Usage          Usage        `json:"usage"`
	PromptLogprobs base.Unknown `json:"prompt_logprobs"`
	ServiceTier    string       `json:"service_tier,omitzero"`
	// ECTransferParams contains backend-specific encoder-cache transfer metadata.
	ECTransferParams map[string]jsontext.Value `json:"ec_transfer_params,omitzero"`
	Metrics          *RequestMetrics           `json:"metrics,omitzero"`
	NVExt            NVExt                     `json:"nvext,omitzero"`
}

// ToResult converts the response to a [genai.Result].
func (c *ChatResponse) ToResult() (genai.Result, error) {
	out := genai.Result{
		// TODO: prompt_tokens_details also has cache_creation_input_tokens,
		// cache_read_input_tokens and created_cache_tokens. No recording has a
		// nonzero value, so whether prompt_tokens includes them is unverified.
		// Map cache writes to InputCacheWriteTokens once a recording shows it.
	}
	c.Usage.To(&out.Usage)
	if len(c.Choices) != 1 {
		return out, fmt.Errorf("server returned an unexpected number of choices, expected 1, got %d", len(c.Choices))
	}
	out.Usage.FinishReason = c.Choices[0].FinishReason.ToFinishReason()
	err := c.Choices[0].Message.To(&out.Message)
	if out.Usage.FinishReason == genai.FinishedStop && slices.ContainsFunc(out.Replies, func(r genai.Reply) bool { return !r.ToolCall.IsZero() }) {
		// Lie for the benefit of everyone.
		out.Usage.FinishReason = genai.FinishedToolCalls
	}
	out.Logprobs = c.Choices[0].Logprobs.To()
	return out, err
}

// NVExt is the NVIDIA extension some routed backends add to a response.
type NVExt struct {
	// MatchedStop is the stop condition that ended generation: the stop string
	// in recordings ("is"); a token ID for an EOS stop (hypothesis, from SGLang).
	MatchedStop jsontext.Value `json:"matched_stop,omitzero"`
}

// RequestMetrics reports vLLM per-request timing and throughput measurements.
type RequestMetrics struct {
	TimeToFirstTokenMS  base.DurationMS             `json:"time_to_first_token_ms,omitzero"`
	GenerationTimeMS    base.DurationMS             `json:"generation_time_ms,omitzero"`
	QueueTimeMS         base.DurationMS             `json:"queue_time_ms,omitzero"`
	MeanITLMS           base.DurationMS             `json:"mean_itl_ms,omitzero"`
	TokensPerSecond     float64                     `json:"tokens_per_second,omitzero"`
	SpeculativeDecoding *SpeculativeDecodingMetrics `json:"speculative_decoding,omitzero"`
}

// SpeculativeDecodingMetrics reports vLLM draft-token acceptance measurements.
type SpeculativeDecodingMetrics struct {
	MeanAcceptanceLength   float64 `json:"mean_acceptance_length"`
	DraftAcceptanceRate    float64 `json:"draft_acceptance_rate"`
	AcceptanceHistogram    []int64 `json:"acceptance_histogram"`
	NumSpecSteps           int64   `json:"num_spec_steps"`
	NumAcceptedDraftTokens int64   `json:"num_accepted_draft_tokens"`
	NumDraftTokens         int64   `json:"num_draft_tokens"`
	NumSpecTokens          int64   `json:"num_spec_tokens"`
	PerStepAccepted        []int64 `json:"per_step_accepted,omitzero"`
	PerStepDrafted         []int64 `json:"per_step_drafted,omitzero"`
}

// Logprobs is the provider-specific log probabilities.
type Logprobs struct {
	Content []struct {
		Token                 string       `json:"token"`
		Bytes                 []base.Uint8 `json:"bytes"`
		Logprob               float64      `json:"logprob"`
		TokenID               int64        `json:"token_id,omitzero"`
		TextOffset            int64        `json:"text_offset,omitzero"`
		SamplingLogprob       float64      `json:"sampling_logprob,omitzero"`
		LastActivation        base.Unknown `json:"last_activation,omitzero"`
		RoutingMatrix         base.Unknown `json:"routing_matrix,omitzero"`
		ExtraTokens           base.Unknown `json:"extra_tokens,omitzero"`
		ExtraLogprobs         base.Unknown `json:"extra_logprobs,omitzero"`
		ExtraSamplingLogprobs base.Unknown `json:"extra_sampling_logprobs,omitzero"`
		TopLogprobs           []struct {
			Token   string       `json:"token"`
			Bytes   []base.Uint8 `json:"bytes"`
			Logprob float64      `json:"logprob"`
			TokenID int64        `json:"token_id,omitzero"`
		} `json:"top_logprobs"`
	} `json:"content"`
	// Alternative format used by some models
	Tokens         []base.Unknown `json:"tokens,omitzero"`
	TokenLogprobs  []base.Unknown `json:"token_logprobs,omitzero"`
	TokenIDs       []base.Unknown `json:"token_ids,omitzero"`
	TopLogprobsAlt []base.Unknown `json:"top_logprobs,omitzero"`
	Refusal        base.Unknown   `json:"refusal,omitzero"`
}

// IsZero reports whether the value is zero.
func (l *Logprobs) IsZero() bool {
	return len(l.Content) == 0
}

// To converts to the genai equivalent.
func (l *Logprobs) To() [][]genai.Logprob {
	out := make([][]genai.Logprob, 0, len(l.Content))
	for i := range l.Content {
		p := &l.Content[i]
		lp := make([]genai.Logprob, 0, len(p.TopLogprobs))
		// The first token is the same as the content token.
		// Intentionally discard Bytes. Skip entries with empty Token since they can't be represented.
		for _, tlp := range p.TopLogprobs {
			if tlp.Token == "" {
				continue
			}
			lp = append(lp, genai.Logprob{Text: tlp.Token, Logprob: tlp.Logprob})
		}
		if len(lp) != 0 {
			out = append(out, lp)
		}
	}
	return out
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
	case FinishStopSequence:
		return genai.FinishedStopSequence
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
	FinishStop         FinishReason = "stop"
	FinishLength       FinishReason = "length"
	FinishStopSequence FinishReason = "stop_sequence"
	FinishToolCalls    FinishReason = "tool_calls"
)

// Usage is the provider-specific token usage.
type Usage struct {
	PromptTokens        int64       `json:"prompt_tokens"`
	CompletionTokens    int64       `json:"completion_tokens"`
	TotalTokens         int64       `json:"total_tokens"`
	EstimatedCost       float64     `json:"estimated_cost,omitzero"`
	Cost                float64     `json:"cost,omitzero"`
	CostDetails         CostDetails `json:"cost_details,omitzero"`
	IsByok              bool        `json:"is_byok,omitzero"`
	PromptTokensDetails struct {
		AudioTokens              int64            `json:"audio_tokens"`
		CachedTokens             int64            `json:"cached_tokens"`
		CacheWriteTokens         int64            `json:"cache_write_tokens,omitzero"`
		VideoTokens              int64            `json:"video_tokens,omitzero"`
		CacheCreationInputTokens int64            `json:"cache_creation_input_tokens"`
		CacheReadInputTokens     int64            `json:"cache_read_input_tokens"`
		CreatedCacheTokens       int64            `json:"created_cache_tokens,omitzero"`
		ImageTokens              int64            `json:"image_tokens,omitzero"`
		MultimodalTokens         map[string]int64 `json:"multimodal_tokens,omitzero"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		AudioTokens              int64 `json:"audio_tokens"`
		ImageTokens              int64 `json:"image_tokens,omitzero"`
		ReasoningTokens          int64 `json:"reasoning_tokens"`
		AcceptedPredictionTokens int64 `json:"accepted_prediction_tokens"`
		RejectedPredictionTokens int64 `json:"rejected_prediction_tokens"`
	} `json:"completion_tokens_details"`
}

// To copies the token counts into out, leaving the other fields intact.
//
// prompt_tokens includes prompt_tokens_details.cached_tokens.
func (u *Usage) To(out *genai.Usage) {
	out.InputTokens = u.PromptTokens
	out.InputCachedTokens = u.PromptTokensDetails.CachedTokens
	out.ReasoningTokens = u.CompletionTokensDetails.ReasoningTokens
	out.OutputTokens = u.CompletionTokens
	out.TotalTokens = u.TotalTokens
}

// CostDetails reports the upstream cost and its prompt and completion components.
type CostDetails struct {
	UpstreamInferenceCost            float64 `json:"upstream_inference_cost,omitzero"`
	UpstreamInferencePromptCost      float64 `json:"upstream_inference_prompt_cost,omitzero"`
	UpstreamInferenceCompletionsCost float64 `json:"upstream_inference_completions_cost,omitzero"`
}

// ContentFilterResults contains content filter results.
type ContentFilterResults struct {
	Hate struct {
		Filtered bool `json:"filtered"`
	} `json:"hate"`
	SelfHarm struct {
		Filtered bool `json:"filtered"`
	} `json:"self_harm"`
	Sexual struct {
		Filtered bool `json:"filtered"`
	} `json:"sexual"`
	Violence struct {
		Filtered bool `json:"filtered"`
	} `json:"violence"`
	Jailbreak struct {
		Filtered bool `json:"filtered"`
		Detected bool `json:"detected"`
	} `json:"jailbreak"`
	Profanity struct {
		Filtered bool `json:"filtered"`
		Detected bool `json:"detected"`
	} `json:"profanity"`
}

// ReasoningDetail describes a segment of a model's reasoning.
type ReasoningDetail struct {
	Type   string `json:"type,omitzero"`
	Format string `json:"format,omitzero"`
	Index  *int64 `json:"index,omitzero"`
	Text   string `json:"text,omitzero"`
}

// MessageResponse uses a different structure than the request Message. :(.
type MessageResponse struct {
	Role             string            `json:"role"`
	Name             string            `json:"name,omitzero"`
	Content          string            `json:"content"`
	ToolCallID       string            `json:"tool_call_id"`
	ToolCalls        []ToolCall        `json:"tool_calls"`
	Refusal          base.Unknown      `json:"refusal"`
	FunctionCall     base.Unknown      `json:"function_call"`
	ReasoningContent string            `json:"reasoning_content,omitzero"`
	Annotations      base.Unknown      `json:"annotations"`
	Audio            base.Unknown      `json:"audio"`
	Reasoning        string            `json:"reasoning,omitzero"`
	ReasoningDetails []ReasoningDetail `json:"reasoning_details,omitzero"`
}

// To converts to the genai equivalent.
func (m *MessageResponse) To(out *genai.Message) error {
	if m.ReasoningContent != "" {
		out.Replies = append(out.Replies, genai.Reply{Reasoning: m.ReasoningContent})
	}
	if m.Reasoning != "" {
		out.Replies = append(out.Replies, genai.Reply{Reasoning: m.Reasoning})
	}
	if m.Content != "" {
		out.Replies = append(out.Replies, genai.Reply{Text: m.Content})
	}
	for i := range m.ToolCalls {
		out.Replies = append(out.Replies, genai.Reply{})
		m.ToolCalls[i].To(&out.Replies[len(out.Replies)-1].ToolCall)
	}
	return nil
}

// ChatStreamChunkResponse is the provider-specific streaming chat chunk.
type ChatStreamChunkResponse struct {
	Object            string     `json:"object"` // "chat.completion.chunk"
	Created           base.TimeS `json:"created"`
	ID                string     `json:"id"`
	Model             string     `json:"model"`
	Provider          string     `json:"provider,omitzero"`
	SystemFingerprint string     `json:"system_fingerprint"`
	ServiceTier       string     `json:"service_tier,omitzero"`
	PromptText        string     `json:"prompt_text,omitzero"`
	PromptTokenIDs    []int64    `json:"prompt_token_ids,omitzero"`
	Choices           []struct {
		Index              int64        `json:"index,omitzero"`
		FinishReason       FinishReason `json:"finish_reason"`
		NativeFinishReason string       `json:"native_finish_reason,omitzero"`
		Text               string       `json:"text,omitzero"`
		Logprobs           Logprobs     `json:"logprobs,omitzero"`
		Delta              struct {
			Role             string            `json:"role"`
			Content          string            `json:"content"`
			ToolCalls        []ToolCall        `json:"tool_calls"`
			TokenID          int64             `json:"token_id,omitzero"`
			Reasoning        string            `json:"reasoning,omitzero"`
			ReasoningContent string            `json:"reasoning_content,omitzero"`
			ReasoningDetails []ReasoningDetail `json:"reasoning_details,omitzero"`
		} `json:"delta"`
		RawOutput            base.Unknown         `json:"raw_output,omitzero"`
		ContentFilterResults ContentFilterResults `json:"content_filter_results,omitzero"`
		StopReason           string               `json:"stop_reason,omitzero"`
		TokenIDs             []int64              `json:"token_ids,omitzero"`
	} `json:"choices"`
	Usage      Usage `json:"usage"`
	NVExt      NVExt `json:"nvext,omitzero"`
	SLAMetrics struct {
		TSUs int64           `json:"ts_us"`
		TTFT base.DurationMS `json:"ttft_ms"`
	} `json:"sla_metrics,omitzero"`
}

// Model is the provider-specific model metadata.
type Model struct {
	ID            string    `json:"id"`
	ID2           string    `json:"_id"`
	Likes         int64     `json:"likes"`
	TrendingScore float64   `json:"trendingScore"`
	Private       bool      `json:"private"`
	Downloads     int64     `json:"downloads"`
	Tags          []string  `json:"tags"` // Tags can be a single word or key:value, like base_model, doi, license, region, arxiv.
	PipelineTag   string    `json:"pipeline_tag"`
	LibraryName   string    `json:"library_name"`
	CreatedAt     time.Time `json:"createdAt"`
	ModelID       string    `json:"modelId"`

	// When full=true is specified:
	Author       string    `json:"author"`
	Gated        bool      `json:"gated"`
	LastModified time.Time `json:"lastModified"`
	SHA          string    `json:"sha"`
	Siblings     []struct {
		RFilename string `json:"r_filename"`
	} `json:"siblings"`
}

// GetID implements [genai.Model].
func (m *Model) GetID() string {
	return m.ID
}

func (m *Model) String() string {
	return fmt.Sprintf("%s (%s) %s Trending: %.1f", m.ID, m.CreatedAt.Format("2006-01-02"), m.PipelineTag, m.TrendingScore)
}

// Context implements [genai.Model].
func (m *Model) Context() int64 {
	return 0
}

// ModelsResponse represents the response structure for Huggingface models listing.
type ModelsResponse []Model

// ToModels converts Huggingface models to [genai.Model] interfaces.
func (r *ModelsResponse) ToModels() []genai.Model {
	models := make([]genai.Model, len(*r))
	for i := range *r {
		models[i] = &(*r)[i]
	}
	return models
}

// ErrorResponse is the provider-specific error response.
//
//nolint:errname // Preserve the exported provider wire type name.
type ErrorResponse struct {
	ErrorVal  ErrorError   `json:"error"`
	ErrorType string       `json:"error_type"`
	Detail    string       `json:"detail"`
	Code      int64        `json:"code"`
	Reason    string       `json:"reason"`
	Message   string       `json:"message"`
	Metadata  base.Unknown `json:"metadata,omitzero"`
	Type      string       `json:"type"`        // "server_error"
	ID        string       `json:"id,omitzero"` // Some models include request ID in error response
}

func (er *ErrorResponse) Error() string {
	if er.Detail != "" {
		return er.Detail
	}
	if er.ErrorVal.HTTPStatusCode != 0 {
		// This is a relayed http failure from the router.
		return fmt.Sprintf("http %d: %s", er.ErrorVal.HTTPStatusCode, er.ErrorVal.Message)
	}
	if er.ErrorVal.Message != "" {
		if er.ErrorVal.Type != "" {
			return fmt.Sprintf("%s (%s): %s: %s", er.ErrorVal.Type, er.ErrorVal.Code, er.ErrorVal.Param, er.ErrorVal.Message)
		}
		return er.ErrorVal.Message
	}
	return fmt.Sprintf("http %d (%s): %s", er.Code, er.Reason, er.Message)
}

// IsAPIError implements [base.ErrAPI].
func (er *ErrorResponse) IsAPIError() bool {
	return true
}

// ErrorError is the nested error in an error response.
type ErrorError struct {
	Message        string `json:"message"`
	HTTPStatusCode int64  `json:"http_status_code"`
	Type           string `json:"type"`
	Param          string `json:"param"`
	Code           string `json:"code"`
	Object         string `json:"object,omitzero"`
}

// UnmarshalJSONFrom decodes a value using the enclosing decoder's options.
func (ee *ErrorError) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	opts := internal.JSONDecoderOptions(dec)
	s := ""
	if err := json.Unmarshal(b, &s); err == nil {
		ee.Message = s
		return nil
	}
	type Alias ErrorError
	a := struct{ *Alias }{Alias: (*Alias)(ee)}
	if err := json.Unmarshal(b, &a, opts); err != nil {
		return err
	}
	return nil
}
