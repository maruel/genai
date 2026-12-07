// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the Google Gemini REST API.
//
// API reference: https://ai.google.dev/api/?lang=rest
//
// Source: https://github.com/googleapis/go-genai

package gemini

import (
	"encoding/base64"
	jsonv1 "encoding/json"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"mime"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/bb"
)

// Schema types.

// Type is documented at https://ai.google.dev/api/caching#Type
//
// The official Go SDK documentation is at https://pkg.go.dev/google.golang.org/genai#Type
type Type string

// Type values.
const (
	TypeUnspecified Type = "TYPE_UNSPECIFIED"
	TypeString      Type = "STRING"
	TypeNumber      Type = "NUMBER"
	TypeInteger     Type = "INTEGER"
	TypeBoolean     Type = "BOOLEAN"
	TypeArray       Type = "ARRAY"
	TypeObject      Type = "OBJECT"
	TypeNull        Type = "NULL"
)

// Format is described at https://spec.openapis.org/oas/v3.0.3#data-types
//
// Values outside of the consts are acceptable.
type Format string

const (
	// FormatFloat is for [TypeNumber] only.
	FormatFloat Format = "float"
	// FormatDouble is for [TypeNumber] only.
	FormatDouble Format = "double"

	// FormatInt32 is for [TypeInteger] only.
	FormatInt32 Format = "int32"
	// FormatInt64 is for [TypeInteger] only.
	FormatInt64 Format = "int64"

	// FormatEnum is for [TypeString] only.
	FormatEnum Format = "enum"
	// FormatDate is for [TypeString] only.
	FormatDate Format = "date"
	// FormatDateTime is for [TypeString] only.
	FormatDateTime Format = "date-time"
	// FormatByte is for [TypeString] only.
	FormatByte Format = "byte"
	// FormatPassword is for [TypeString] only.
	FormatPassword Format = "password"
	// FormatEmail is for [TypeString] only.
	FormatEmail Format = "email"
	// FormatUUID is for [TypeString] only.
	FormatUUID Format = "uuid"
)

// Schema support is documented at https://ai.google.dev/gemini-api/docs/structured-output
//
// The Schema struct is documented at https://ai.google.dev/api/caching#Schema
// and in the official Go SDK documentation is at https://pkg.go.dev/google.golang.org/genai#Schema
//
// Adapted to have less pointers and use omitzero.
type Schema struct {
	// Optional. The value should be validated against any (one or more) of the subschemas
	// in the list.
	AnyOf []*Schema `json:"anyOf,omitzero"`
	// Optional. Default value of the data.
	Default jsontext.Value `json:"default,omitzero"`
	// Optional. The description of the data.
	Description string `json:"description,omitzero"`
	// Optional. Possible values of the element of primitive type with enum format. Examples:
	// 1. We can define direction as : {type:STRING, format:enum, enum:["EAST", NORTH",
	// "SOUTH", "WEST"]} 2. We can define apartment number as : {type:INTEGER, format:enum,
	// enum:["101", "201", "301"]}
	Enum []string `json:"enum,omitzero"`
	// Optional. Example of the object. Will only populated when the object is the root.
	Example jsontext.Value `json:"example,omitzero"`
	// Optional. The format of the data. Supported formats: for NUMBER type: "float", "double"
	// for INTEGER type: "int32", "int64" for STRING type: "email", "byte", etc
	Format Format `json:"format,omitzero"`
	// Optional. SCHEMA FIELDS FOR TYPE ARRAY Schema of the elements of Type.ARRAY.
	Items *Schema `json:"items,omitzero"`
	// Optional. Maximum number of the elements for Type.ARRAY.
	MaxItems int64 `json:"maxItems,omitzero,string"`
	// Optional. Maximum length of the Type.STRING
	MaxLength int64 `json:"maxLength,omitzero,string"`
	// Optional. Maximum number of the properties for Type.OBJECT.
	MaxProperties int64 `json:"maxProperties,omitzero,string"`
	// Optional. Maximum value of the Type.INTEGER and Type.NUMBER
	Maximum float64 `json:"maximum,omitzero"`
	// Optional. Minimum number of the elements for Type.ARRAY.
	MinItems int64 `json:"minItems,omitzero,string"`
	// Optional. SCHEMA FIELDS FOR TYPE STRING Minimum length of the Type.STRING
	MinLength int64 `json:"minLength,omitzero,string"`
	// Optional. Minimum number of the properties for Type.OBJECT.
	MinProperties int64 `json:"minProperties,omitzero,string"`
	// Optional. Minimum value of the Type.INTEGER and Type.NUMBER.
	Minimum float64 `json:"minimum,omitzero"`
	// Optional. Indicates if the value may be null.
	Nullable bool `json:"nullable,omitzero"`
	// Optional. Pattern of the Type.STRING to restrict a string to a regular expression.
	Pattern string `json:"pattern,omitzero"`
	// Optional. SCHEMA FIELDS FOR TYPE OBJECT Properties of Type.OBJECT.
	Properties map[string]Schema `json:"properties,omitzero"`
	// Optional. The order of the properties. Not a standard field in open API spec. Only
	// used to support the order of the properties.
	PropertyOrdering []string `json:"propertyOrdering,omitzero"`
	// Optional. Required properties of Type.OBJECT.
	Required []string `json:"required,omitzero"`
	// Optional. The title of the Schema.
	Title string `json:"title,omitzero"`
	// Optional. The type of the data.
	Type Type `json:"type,omitzero"`
}

// FromJSONSchema populates s from a JSON Schema document.
//
// Accepts standard JSON Schema with lowercase type names ("string", "integer", etc.).
// Use with [genai.GenOptionText].DecodeSchema() or [genai.ToolDef].GetInputSchema().
func (s *Schema) FromJSONSchema(js genai.JSONSchema) error {
	var n jsonSchemaNode
	if err := json.Unmarshal(js, &n); err != nil {
		return fmt.Errorf("invalid JSON schema: %w", err)
	}
	return s.fromNode(&n)
}

func (s *Schema) fromNode(n *jsonSchemaNode) error {
	s.Description = n.Description
	s.Title = n.Title
	s.Default = n.Default
	s.Example = n.Example

	// anyOf: detect the nullable shorthand [T, null] or [null, T] vs a real union.
	if len(n.AnyOf) > 0 {
		if nonNull := nullableFrom(n.AnyOf); nonNull != nil {
			if err := s.fromNode(nonNull); err != nil {
				return err
			}
			s.Nullable = true
			return nil
		}
		s.AnyOf = make([]*Schema, len(n.AnyOf))
		for i := range n.AnyOf {
			sub := &Schema{}
			if err := sub.fromNode(&n.AnyOf[i]); err != nil {
				return fmt.Errorf("anyOf[%d]: %w", i, err)
			}
			s.AnyOf[i] = sub
		}
		return nil
	}

	// Nullable comes from the "nullable" field or the ["T","null"] type-array form.
	s.Nullable = n.Nullable || n.Type.nullable
	if len(n.Enum) > 0 {
		s.Enum = make([]string, len(n.Enum))
		for i, raw := range n.Enum {
			// Gemini's Schema.Enum is []string, but integer enums in JSON Schema are
			// encoded as numbers. Convert numbers to their string representation so that
			// e.g. {"type":"integer","enum":[101,201]} becomes Enum:["101","201"].
			// Preserve number literals so large integers are not rounded via float64.
			var v any
			if err := json.Unmarshal(raw, &v, internal.UseNumber); err != nil {
				return fmt.Errorf("enum[%d]: %w", i, err)
			}
			switch tv := v.(type) {
			case string:
				s.Enum[i] = tv
			case jsonv1.Number:
				s.Enum[i] = tv.String()
			default:
				return fmt.Errorf("enum[%d]: unsupported type %T, must be string or number", i, v)
			}
		}
	}
	s.Required = n.Required
	s.MinLength = n.MinLength
	s.MaxLength = n.MaxLength
	s.MinItems = n.MinItems
	s.MaxItems = n.MaxItems
	s.Minimum = n.Minimum
	s.Maximum = n.Maximum
	s.Format = Format(n.Format)

	switch n.Type.value {
	case "string":
		s.Type = TypeString
	case "integer":
		s.Type = TypeInteger
	case "number":
		s.Type = TypeNumber
	case "boolean":
		s.Type = TypeBoolean
	case "null":
		s.Type = TypeNull
	case "array":
		s.Type = TypeArray
		if n.Items != nil {
			s.Items = &Schema{}
			if err := s.Items.fromNode(n.Items); err != nil {
				return fmt.Errorf("items: %w", err)
			}
		}
	case "object":
		s.Type = TypeObject
		if len(n.Properties) > 0 {
			s.Properties = make(map[string]Schema, len(n.Properties))
			for k := range n.Properties {
				prop := Schema{}
				v := n.Properties[k]
				if err := prop.fromNode(&v); err != nil {
					return fmt.Errorf("property %q: %w", k, err)
				}
				s.Properties[k] = prop
			}
			// PropertyOrdering is not set: JSON Schema has no standard ordering field,
			// and map iteration is unordered. Callers that need deterministic field
			// ordering in Gemini structured output must set PropertyOrdering themselves.
		}
	case "":
		// No type — valid alongside anyOf/allOf or for schemaless nodes.
	default:
		return fmt.Errorf("unsupported JSON Schema type: %q", n.Type.value)
	}

	return nil
}

// jsonSchemaNode is a minimal subset of JSON Schema used for conversion to Gemini's Schema.
type jsonSchemaNode struct {
	AnyOf       []jsonSchemaNode          `json:"anyOf"`
	Default     jsontext.Value            `json:"default"`
	Description string                    `json:"description"`
	Enum        []jsontext.Value          `json:"enum"`
	Example     jsontext.Value            `json:"example"`
	Format      string                    `json:"format"`
	Items       *jsonSchemaNode           `json:"items"`
	MaxItems    int64                     `json:"maxItems"`
	MaxLength   int64                     `json:"maxLength"`
	Maximum     float64                   `json:"maximum"`
	MinItems    int64                     `json:"minItems"`
	MinLength   int64                     `json:"minLength"`
	Minimum     float64                   `json:"minimum"`
	Nullable    bool                      `json:"nullable"`
	Properties  map[string]jsonSchemaNode `json:"properties"`
	Required    []string                  `json:"required"`
	Title       string                    `json:"title"`
	// Type handles both the single-string form ("string") and the
	// type-array nullable form (["string", "null"]).
	Type jsonSchemaType `json:"type"`
}

// jsonSchemaType unmarshals the JSON Schema "type" field which may be either a
// plain string ("string") or an array encoding a nullable type (["string", "null"]).
type jsonSchemaType struct {
	value    string
	nullable bool
}

func (t *jsonSchemaType) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	if len(b) > 0 && b[0] == '[' {
		var arr []string
		if err := json.Unmarshal(b, &arr, dec.Options()); err != nil {
			return err
		}
		for _, v := range arr {
			if v == "null" {
				t.nullable = true
			} else {
				t.value = v
			}
		}
		return nil
	}
	return json.Unmarshal(b, &t.value, dec.Options())
}

// nullableFrom returns the non-null node when anyOf encodes a nullable type as [T, null] or [null, T].
// Only the 2-element form is detected; a 3+-element anyOf that includes null is treated as a real union,
// leaving the null arm in place. invopop/jsonschema always emits the 2-element form for pointer types.
func nullableFrom(anyOf []jsonSchemaNode) *jsonSchemaNode {
	if len(anyOf) != 2 {
		return nil
	}
	if anyOf[0].Type.value == "null" {
		return &anyOf[1]
	}
	if anyOf[1].Type.value == "null" {
		return &anyOf[0]
	}
	return nil
}

// Content and Part types.

// Blob is documented at https://ai.google.dev/api/caching?hl=en#Blob
type Blob struct {
	MimeType string `json:"mimeType,omitzero"`
	Data     []byte `json:"data,omitzero"`
}

// FileData is documented at https://ai.google.dev/api/caching?hl=en#FileData
type FileData struct {
	MimeType string `json:"mimeType,omitzero"`
	FileURI  string `json:"fileUri,omitzero"`
}

// StructValue is documented at https://protobuf.dev/reference/protobuf/google.protobuf/#struct
type StructValue map[string]jsontext.Value

// Value is documented at https://protobuf.dev/reference/protobuf/google.protobuf/#value
type Value struct {
	NullValue   int64       `json:"null_value,omitzero"`
	NumberValue float64     `json:"number_value,omitzero"`
	StringValue string      `json:"string_value,omitzero"`
	BoolValue   bool        `json:"bool_value,omitzero"`
	StructValue StructValue `json:"struct_value,omitzero"`
	ListValue   []Value     `json:"list_value,omitzero"`
}

// SafetySetting is documented at https://ai.google.dev/api/generate-content?hl=en#v1beta.SafetySetting
type SafetySetting struct {
	Category  string `json:"category"`  // https://ai.google.dev/api/generate-content?hl=en#v1beta.HarmCategory
	Threshold int64  `json:"threshold"` // https://ai.google.dev/api/generate-content?hl=en#HarmBlockThreshold
}

// Tool is documented at https://ai.google.dev/api/caching?hl=en#Tool
type Tool struct {
	FunctionDeclarations []FunctionDeclaration `json:"functionDeclarations,omitzero"`
	// https://ai.google.dev/api/caching?hl=en#GoogleSearchRetrieval
	GoogleSearchRetrieval struct {
		// https://ai.google.dev/api/caching?hl=en#DynamicRetrievalConfig
		DynamicRetrievalConfig struct {
			// https://ai.google.dev/api/caching?hl=en#Mode
			Mode             string  `json:"mode,omitzero"` // MODE_UNSPECIFIED, MODE_DYNAMIC
			DynamicThreshold float64 `json:"dynamicThreshold,omitzero"`
		} `json:"dynamicRetrievalConfig,omitzero"`
	} `json:"googleSearchRetrieval,omitzero"`
	CodeExecution *struct{} `json:"codeExecution,omitzero"`
	URLContext    *struct{} `json:"urlContext,omitzero"`
	// GoogleSearch presence signifies that it should be enabled,
	GoogleSearch *GoogleSearch `json:"googleSearch,omitzero"`
	// FileSearch enables file search tool.
	FileSearch *FileSearch `json:"fileSearch,omitzero"`
}

// GoogleSearch is "documented" at https://ai.google.dev/gemini-api/docs/google-search
type GoogleSearch struct{}

// FileSearch is documented at https://ai.google.dev/gemini-api/docs/file-search
type FileSearch struct {
	FileSearchStoreNames []string `json:"fileSearchStoreNames,omitzero"`
	TopK                 int32    `json:"topK,omitzero"`
	MetadataFilter       string   `json:"metadataFilter,omitzero"`
}

// FunctionDeclaration is documented at https://ai.google.dev/api/caching?hl=en#FunctionDeclaration
type FunctionDeclaration struct {
	Name        string `json:"name,omitzero"`
	Description string `json:"description,omitzero"`
	Parameters  Schema `json:"parameters,omitzero"`
	Response    Schema `json:"response,omitzero"`
}

// ToolMode is documented at https://ai.google.dev/api/caching?hl=en#Mode_1
type ToolMode string

const (
	// ToolModeUnspecified is an unspecified function calling mode. This value should not be used.
	ToolModeUnspecified ToolMode = "" // "MODE_UNSPECIFIED"
	// ToolModeAuto is the default model behavior, model decides to predict either a function call or a natural language response.
	ToolModeAuto ToolMode = "AUTO"
	// ToolModeAny means the model is constrained to always predicting a function call only.
	ToolModeAny ToolMode = "ANY"
	// ToolModeNone means the model will not predict any function call.
	ToolModeNone ToolMode = "NONE"
	// ToolModeValidated means the model decides to predict either a function call or a natural language response, but will validate
	// function calls with constrained decoding.
	ToolModeValidated ToolMode = "VALIDATED"
)

// ToolConfig is documented at https://ai.google.dev/api/caching?hl=en#ToolConfig
type ToolConfig struct {
	// https://ai.google.dev/api/caching?hl=en#FunctionCallingConfig
	FunctionCallingConfig struct {
		Mode                 ToolMode `json:"mode,omitzero"`
		AllowedFunctionNames []string `json:"allowedFunctionNames,omitzero"`
	} `json:"functionCallingConfig,omitzero"`
}

// Modality is documented at https://ai.google.dev/api/generate-content#Modality
type Modality string

// Modality values.
const (
	ModalityUnspecified Modality = "" // "MODALITY_UNSPECIFIED"
	ModalityAudio       Modality = "AUDIO"
	ModalityImage       Modality = "IMAGE"
	ModalityText        Modality = "TEXT"
)

// MediaResolution is documented at https://ai.google.dev/api/generate-content#MediaResolution
type MediaResolution string

// Media resolution values.
const (
	MediaResolutionUnspecified MediaResolution = ""       // "MEDIA_RESOLUTION_UNSPECIFIED"
	MediaResolutionLow         MediaResolution = "LOW"    // 64 tokens
	MediaResolutionMedium      MediaResolution = "MEDIUM" // 256 tokens
	MediaResolutionHigh        MediaResolution = "HIGH"   // zoomed reframing with 256 tokens
)

// Request and response types.

// ChatRequest is documented at https://ai.google.dev/api/generate-content?hl=en#text_gen_text_only_prompt-SHELL
type ChatRequest struct {
	Contents          []Content       `json:"contents"`
	Tools             []Tool          `json:"tools,omitzero"`
	ToolConfig        ToolConfig      `json:"toolConfig,omitzero"`
	SafetySettings    []SafetySetting `json:"safetySettings,omitzero"`
	SystemInstruction Content         `json:"systemInstruction,omitzero"`
	// https://ai.google.dev/api/generate-content?hl=en#v1beta.GenerationConfig
	GenerationConfig struct {
		StopSequences              []string   `json:"stopSequences,omitzero"`
		ResponseMimeType           string     `json:"responseMimeType,omitzero"` // "text/plain", "application/json", "text/x.enum"
		ResponseSchema             Schema     `json:"responseSchema,omitzero"`   // Requires ResponseMimeType == "application/json"
		ResponseModalities         []Modality `json:"responseModalities,omitzero"`
		CandidateCount             int64      `json:"candidateCount,omitzero"` // >= 1
		MaxOutputTokens            int64      `json:"maxOutputTokens,omitzero"`
		Temperature                float64    `json:"temperature,omitzero"` // [0, 2]
		TopP                       float64    `json:"topP,omitzero"`
		TopK                       int64      `json:"topK,omitzero"`
		Seed                       int64      `json:"seed,omitzero"`
		PresencePenalty            float64    `json:"presencePenalty,omitzero"`
		FrequencyPenalty           float64    `json:"frequencyPenalty,omitzero"`
		ResponseLogprobs           bool       `json:"responseLogprobs,omitzero"`
		Logprobs                   int64      `json:"logprobs,omitzero"`
		EnableEnhancedCivicAnswers bool       `json:"enableEnhancedCivicAnswers,omitzero"`
		// https://ai.google.dev/api/generate-content?hl=en#SpeechConfig
		SpeechConfig struct {
			// https://ai.google.dev/api/generate-content?hl=en#VoiceConfig
			VoiceConfig struct {
				// https://ai.google.dev/api/generate-content?hl=en#PrebuiltVoiceConfig
				PrebuiltVoiceConfig struct {
					VoiceName string `json:"voiceName,omitzero"`
				} `json:"prebuiltVoiceConfig,omitzero"`
			} `json:"voiceConfig,omitzero"`
		} `json:"speechConfig,omitzero"`
		// See https://ai.google.dev/gemini-api/docs/thinking#rest
		// This is frustrating: it must be present for thinking models to make it possible to disable thinking. It
		// must NOT be present for non-thinking models.
		ThinkingConfig  *ThinkingConfig `json:"thinkingConfig,omitzero"`
		MediaResolution MediaResolution `json:"mediaResolution,omitzero"`
	} `json:"generationConfig,omitzero"`
	CachedContent string `json:"cachedContent,omitzero"` // Name of the cached content with "cachedContents/" prefix.
}

// SetStream sets the streaming mode.
func (c *ChatRequest) SetStream(stream bool) {
	// There's no field to set, the URL is different.
}

// Init initializes the provider specific completion request with the generic completion request.
func (c *ChatRequest) Init(msgs genai.Messages, model string, opts ...genai.GenOption) error {
	// Validate messages
	if err := msgs.Validate(); err != nil {
		return err
	}
	var errs []error
	var unsupported []string

	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			errs = append(errs, err)
			continue
		}
		switch v := opt.(type) {
		case *GenOption:
			if v.CodeExecution {
				c.Tools = append(c.Tools, Tool{CodeExecution: &struct{}{}})
			}
			if v.URLContext {
				c.Tools = append(c.Tools, Tool{URLContext: &struct{}{}})
			}
			if v.FileSearch != nil {
				c.Tools = append(c.Tools, Tool{FileSearch: v.FileSearch})
			}
		case genai.EffortLevel:
			if v == "" {
				continue
			}
			cfg, err := thinkingConfig(model, v)
			if err != nil {
				return err
			}
			if c.GenerationConfig.ThinkingConfig != nil {
				cfg.IncludeThoughts = c.GenerationConfig.ThinkingConfig.IncludeThoughts
			}
			c.GenerationConfig.ThinkingConfig = &cfg
		case genai.ReasoningOutput:
			if c.GenerationConfig.ThinkingConfig == nil {
				c.GenerationConfig.ThinkingConfig = &ThinkingConfig{}
			}
			c.GenerationConfig.ThinkingConfig.IncludeThoughts = true
		case *genai.GenOptionText:
			errs = append(errs, c.initOptionsText(v)...)
		case *genai.GenOptionTools:
			errs = append(errs, c.initOptionsTools(v)...)
		case *genai.GenOptionWeb:
			if v.Search {
				// https://ai.google.dev/gemini-api/docs/google-search
				c.Tools = append(c.Tools, Tool{GoogleSearch: &GoogleSearch{}})
			}
			if v.Fetch {
				// https://ai.google.dev/gemini-api/docs/url-context
				c.Tools = append(c.Tools, Tool{URLContext: &struct{}{}})
			}
		case *genai.GenOptionAudio:
			errs = append(errs, fmt.Errorf("todo: implement options type %T", opt))
		case *genai.GenOptionImage:
			errs = append(errs, fmt.Errorf("todo: implement options type %T", opt))
		case *genai.GenOptionVideo:
			errs = append(errs, fmt.Errorf("todo: implement options type %T", opt))
		case genai.GenOptionSeed:
			c.GenerationConfig.Seed = int64(v)
		default:
			unsupported = append(unsupported, internal.TypeName(opt))
		}
	}

	c.Contents = make([]Content, len(msgs))
	for i := range msgs {
		if err := c.Contents[i].From(&msgs[i]); err != nil {
			errs = append(errs, fmt.Errorf("message #%d: %w", i, err))
		}
	}
	// If we have unsupported features but no other errors, return a structured error.
	if len(unsupported) > 0 && len(errs) == 0 {
		return &base.ErrNotSupported{Options: unsupported}
	}
	return errors.Join(errs...)
}

func (c *ChatRequest) initOptionsText(v *genai.GenOptionText) []error {
	var errs []error
	c.GenerationConfig.MaxOutputTokens = v.MaxTokens
	c.GenerationConfig.Temperature = v.Temperature
	c.GenerationConfig.TopP = v.TopP
	// For large ones, we could use cached storage.
	if v.SystemPrompt != "" {
		c.SystemInstruction.Parts = []Part{{Text: v.SystemPrompt}}
	}
	if v.TopLogprobs > 0 {
		// TODO: It is unsupported when streaming, but we don't know here if streaming is enabled.
		c.GenerationConfig.Logprobs = v.TopLogprobs
		c.GenerationConfig.ResponseLogprobs = true
	}
	c.GenerationConfig.TopK = v.TopK
	c.GenerationConfig.StopSequences = v.Stop
	if v.DecodeAs != nil {
		c.GenerationConfig.ResponseMimeType = "application/json"
		js, err := v.DecodeSchema()
		if err != nil {
			errs = append(errs, fmt.Errorf("decodeAs schema: %w", err))
		} else if err = c.GenerationConfig.ResponseSchema.FromJSONSchema(js); err != nil {
			errs = append(errs, fmt.Errorf("decodeAs: %w", err))
		}
	} else if v.ReplyAsJSON {
		c.GenerationConfig.ResponseMimeType = "application/json"
	}
	return errs
}

func (c *ChatRequest) initOptionsTools(v *genai.GenOptionTools) []error {
	var errs []error
	if len(v.Tools) != 0 {
		switch v.Force {
		case genai.ToolCallAny:
			c.ToolConfig.FunctionCallingConfig.Mode = ToolModeValidated
		case genai.ToolCallRequired:
			c.ToolConfig.FunctionCallingConfig.Mode = ToolModeAny
		case genai.ToolCallNone:
			c.ToolConfig.FunctionCallingConfig.Mode = ToolModeNone
		}
		c.Tools = make([]Tool, len(v.Tools))
		for i, t := range v.Tools {
			params := Schema{}
			js, err := t.GetInputSchema()
			if err != nil {
				errs = append(errs, fmt.Errorf("%s: tool parameters schema: %w", t.Name, err))
			} else if err = params.FromJSONSchema(js); err != nil {
				errs = append(errs, fmt.Errorf("%s: tool parameters: %w", t.Name, err))
			}
			// See FunctionResponse.To().
			c.Tools[i].FunctionDeclarations = []FunctionDeclaration{{
				Name:        t.Name,
				Description: t.Description,
				Parameters:  params,
			}}
			if err := c.Tools[i].FunctionDeclarations[0].Response.FromJSONSchema(functionResponseSchema); err != nil {
				errs = append(errs, fmt.Errorf("%s: tool response: %w", t.Name, err))
			}
		}
	}
	return errs
}

// Content is the equivalent of Message for other providers.
// https://ai.google.dev/api/caching?hl=en#Content
type Content struct {
	Role string `json:"role,omitzero"` // "user", "model"
	// Parts can be both content and tool calls.
	Parts []Part `json:"parts"`
}

// From converts from the genai equivalent.
func (c *Content) From(in *genai.Message) error {
	switch r := in.Role(); r {
	case "user", "computer":
		c.Role = "user"
	case "assistant":
		c.Role = "model"
	default:
		return fmt.Errorf("unsupported role %q", r)
	}
	c.Parts = make([]Part, len(in.Requests)+len(in.Replies)+len(in.ToolCallResults))
	for i := range in.Requests {
		if err := c.Parts[i].FromRequest(&in.Requests[i]); err != nil {
			return fmt.Errorf("request #%d: %w", i, err)
		}
	}
	offset := len(in.Requests)
	for i := range in.Replies {
		if err := c.Parts[i].FromReply(&in.Replies[i]); err != nil {
			return fmt.Errorf("reply #%d: %w", i, err)
		}
	}
	offset += len(in.Replies)
	for i := range in.ToolCallResults {
		c.Parts[offset+i].FunctionResponse.From(&in.ToolCallResults[i])
	}
	return nil
}

// To converts to the genai equivalent.
func (c *Content) To(out *genai.Message) error {
	for i := range c.Parts {
		part := &c.Parts[i]
		if part.Thought {
			r := genai.Reply{Reasoning: part.Text}
			addThoughtSignature(part, &r)
			out.Replies = append(out.Replies, r)
			continue
		}
		// There's no signal as to what it is, we have to test its content.
		// We need to split out content from tools.
		if part.Text != "" {
			r := genai.Reply{Text: part.Text}
			addThoughtSignature(part, &r)
			out.Replies = append(out.Replies, r)
			continue
		}
		if part.InlineData.MimeType != "" {
			exts, err := mime.ExtensionsByType(part.InlineData.MimeType)
			if err != nil {
				return &internal.BadError{Err: fmt.Errorf("failed to get extension for mime type %q: %w", part.InlineData.MimeType, err)}
			}
			if len(exts) == 0 {
				return fmt.Errorf("mime type %q has no extension", part.InlineData.MimeType)
			}
			r := genai.Reply{
				Doc: genai.Doc{Filename: "content" + exts[0], Src: &bb.BytesBuffer{D: part.InlineData.Data}},
			}
			addThoughtSignature(part, &r)
			out.Replies = append(out.Replies, r)
			continue
		}
		if part.FileData.MimeType != "" {
			exts, err := mime.ExtensionsByType(part.FileData.MimeType)
			if err != nil {
				return &internal.BadError{Err: fmt.Errorf("failed to get extension for mime type %q: %w", part.FileData.MimeType, err)}
			}
			if len(exts) == 0 {
				return &internal.BadError{Err: fmt.Errorf("mime type %q has no extension", part.FileData.MimeType)}
			}
			r := genai.Reply{Doc: genai.Doc{Filename: "content" + exts[0], URL: part.FileData.FileURI}}
			addThoughtSignature(part, &r)
			out.Replies = append(out.Replies, r)
			continue
		}
		if part.FunctionCall.Name != "" {
			r := genai.Reply{}
			if len(part.ThoughtSignature) != 0 {
				r.ToolCall.Opaque = map[string]any{"signature": part.ThoughtSignature}
			}
			if err := part.FunctionCall.To(&r.ToolCall); err != nil {
				return err
			}
			out.Replies = append(out.Replies, r)
			continue
		}
		if part.ExecutableCode.Language != "" || part.ExecutableCode.Code != "" {
			out.Replies = append(out.Replies, genai.Reply{
				Text:   part.ExecutableCode.Code,
				Opaque: map[string]any{"type": "executable_code", "language": part.ExecutableCode.Language},
			})
			continue
		}
		if part.CodeExecutionResult.Outcome != "" || part.CodeExecutionResult.Output != "" {
			out.Replies = append(out.Replies, genai.Reply{
				Text:   part.CodeExecutionResult.Output,
				Opaque: map[string]any{"type": "code_execution_result", "outcome": part.CodeExecutionResult.Outcome},
			})
			continue
		}
		// Streaming can end with a separate signature-only part. Replay it as
		// its own part, without attaching it to the preceding text.
		if len(part.ThoughtSignature) != 0 {
			v := *part
			v.ThoughtSignature = nil
			if reflect.ValueOf(v).IsZero() {
				out.Replies = append(out.Replies, genai.Reply{Opaque: map[string]any{"signature": part.ThoughtSignature}})
				continue
			}
		}
		if reflect.ValueOf(*part).IsZero() {
			continue
		}
		return &internal.BadError{Err: fmt.Errorf("implement support for part %#v", part)}
	}
	return nil
}

func addThoughtSignature(p *Part, r *genai.Reply) {
	if len(p.ThoughtSignature) != 0 {
		r.Opaque = map[string]any{"signature": p.ThoughtSignature}
	}
}

// Part is a union that only has one of the field set.
// Part is the equivalent of Content for other providers.
//
// https://ai.google.dev/api/caching?hl=en#Part
type Part struct {
	Thought          bool   `json:"thought,omitzero"`
	ThoughtSignature []byte `json:"thoughtSignature,omitzero"`

	// Union:
	Text                string              `json:"text,omitzero"`
	InlineData          Blob                `json:"inlineData,omitzero"` // Uploaded with /v1beta/cachedContents. Content is deleted after 1 hour.
	FunctionCall        FunctionCall        `json:"functionCall,omitzero"`
	FunctionResponse    FunctionResponse    `json:"functionResponse,omitzero"`
	FileData            FileData            `json:"fileData,omitzero"`            // Uploaded with /upload/v1beta/files. Files are deleted after 2 days.
	ExecutableCode      ExecutableCode      `json:"executableCode,omitzero"`      // TODO: Map to genai types.
	CodeExecutionResult CodeExecutionResult `json:"codeExecutionResult,omitzero"` // TODO: Map to genai types.

	// Union:
	VideoMetadata VideoMetadata `json:"videoMetadata,omitzero"`
}

// FromRequest converts from a genai request.
func (p *Part) FromRequest(in *genai.Request) error {
	if in.Text != "" {
		p.Text = in.Text
		return nil
	}
	if !in.Doc.IsZero() {
		var mimeType string
		var data []byte
		if in.Doc.URL == "" {
			// If more than 20MB, we need to use
			// https://ai.google.dev/gemini-api/docs/document-processing?hl=en&lang=rest#large-pdfs-urls
			// cacheName, err := c.cacheContent(ctx, context, mime, sp)
			// When using cached content, system instruction, tools or tool_config cannot be used. Weird.
			// in.CachedContent = cacheName
			var err error
			if mimeType, data, err = in.Doc.Read(10 * 1024 * 1024); err != nil {
				return err
			}
			// Gemini refuses text documents as attachment. WTF.
			if strings.HasPrefix(mimeType, "text/") {
				if in.Doc.URL != "" {
					return fmt.Errorf("%s documents must be provided inline, not as a URL", mimeType)
				}
				p.Text = string(data)
			} else {
				p.InlineData.MimeType = mimeType
				p.InlineData.Data = data
			}
		} else {
			if mimeType = in.Doc.MIMEType(); mimeType == "" {
				return fmt.Errorf("could not determine mime type for URL %q", in.Doc.URL)
			}
			p.FileData.MimeType = mimeType
			p.FileData.FileURI = in.Doc.URL
		}
		return nil
	}
	return errors.New("unknown Request type")
}

// FromReply converts from a genai reply.
func (p *Part) FromReply(in *genai.Reply) error {
	o := in.Opaque
	if len(in.ToolCall.Opaque) != 0 {
		if len(o) != 0 {
			return errors.New("thought signature set on both reply and tool call")
		}
		o = in.ToolCall.Opaque
	}
	if len(o) != 0 {
		if len(o) != 1 {
			return &internal.BadError{Err: errors.New("unsupported thought signature metadata")}
		}
		switch v := o["signature"].(type) {
		case []byte:
			p.ThoughtSignature = v
		case string:
			var err error
			if p.ThoughtSignature, err = base64.StdEncoding.DecodeString(v); err != nil {
				return fmt.Errorf("invalid thought signature: %w", err)
			}
		default:
			return fmt.Errorf("invalid thought signature type %T", v)
		}
		if len(p.ThoughtSignature) == 0 {
			return errors.New("empty thought signature")
		}
	}
	if in.Reasoning != "" {
		p.Thought = true
		p.Text = in.Reasoning
		return nil
	}
	if in.Text != "" {
		p.Text = in.Text
		return nil
	}
	if !in.ToolCall.IsZero() {
		if err := p.FunctionCall.From(&in.ToolCall); err != nil {
			return err
		}
		return nil
	}
	if !in.Doc.IsZero() {
		var mimeType string
		var data []byte
		if in.Doc.URL == "" {
			// If more than 20MB, we need to use
			// https://ai.google.dev/gemini-api/docs/document-processing?hl=en&lang=rest#large-pdfs-urls
			// cacheName, err := c.cacheContent(ctx, context, mime, sp)
			// When using cached content, system instruction, tools or tool_config cannot be used. Weird.
			// in.CachedContent = cacheName
			var err error
			if mimeType, data, err = in.Doc.Read(10 * 1024 * 1024); err != nil {
				return err
			}
			// Gemini refuses text documents as attachment. WTF.
			if strings.HasPrefix(mimeType, "text/") {
				if in.Doc.URL != "" {
					return fmt.Errorf("%s documents must be provided inline, not as a URL", mimeType)
				}
				p.Text = string(data)
			} else {
				p.InlineData.MimeType = mimeType
				p.InlineData.Data = data
			}
		} else {
			if mimeType = in.Doc.MIMEType(); mimeType == "" {
				return fmt.Errorf("could not determine mime type for URL %q", in.Doc.URL)
			}
			p.FileData.MimeType = mimeType
			p.FileData.FileURI = in.Doc.URL
		}
		return nil
	}
	if len(in.Opaque) != 0 && in.Citation.IsZero() {
		return nil
	}
	return &internal.BadError{Err: errors.New("unknown Reply type")}
}

// FunctionCall is documented at https://ai.google.dev/api/caching?hl=en#FunctionCall
type FunctionCall struct {
	ID               string      `json:"id,omitzero"`
	Name             string      `json:"name,omitzero"`
	Args             StructValue `json:"args,omitzero"`
	ThoughtSignature []byte      `json:"thoughtSignature,omitzero"` // Returned by some models with thinking
}

// From converts from the genai equivalent.
func (f *FunctionCall) From(in *genai.ToolCall) error {
	f.ID = in.ID
	f.Name = in.Name
	if err := json.Unmarshal([]byte(in.Arguments), &f.Args); err != nil {
		return &internal.BadError{Err: fmt.Errorf("failed to unmarshal arguments: %w", err)}
	}
	return nil
}

// To converts to the genai equivalent.
func (f *FunctionCall) To(out *genai.ToolCall) error {
	out.ID = f.ID
	out.Name = f.Name
	raw, err := json.Marshal(f.Args, internal.JSONMarshalOptions)
	if err != nil {
		return &internal.BadError{Err: fmt.Errorf("failed to marshal arguments: %w", err)}
	}
	out.Arguments = string(raw)
	return nil
}

// FunctionResponse is documented at https://ai.google.dev/api/caching?hl=en#FunctionResponse
type FunctionResponse struct {
	ID       string      `json:"id,omitzero"`
	Name     string      `json:"name,omitzero"`
	Response StructValue `json:"response,omitzero"`
}

// From converts from the genai equivalent.
func (f *FunctionResponse) From(in *genai.ToolCallResult) {
	f.ID = in.ID
	f.Name = in.Name
	// Must match functionResponse
	f.Response = StructValue{"response": jsontext.Value(strconv.AppendQuote(nil, in.Result))}
}

// ExecutableCode is documented at https://ai.google.dev/api/caching?hl=en#ExecutableCode
type ExecutableCode struct {
	Language string `json:"language,omitzero"` // Only PYTHON is supported as of March 2025.
	Code     string `json:"code,omitzero"`
}

// CodeExecutionResult is documented at https://ai.google.dev/api/caching?hl=en#CodeExecutionResult
type CodeExecutionResult struct {
	Outcome string `json:"outcome,omitzero"` // One of OUTCOME_UNSPECIFIED, OUTCOME_OK, OUTCOME_FAILED, OUTCOME_DEADLINE_EXCEEDED
	Output  string `json:"output,omitzero"`
}

// VideoMetadata is documented at https://ai.google.dev/api/caching#VideoMetadata
type VideoMetadata struct {
	StartOffset Duration `json:"startOffset,omitzero"`
	EndOffset   Duration `json:"endOffset,omitzero"`
	FPS         int64    `json:"fps,omitzero"` // Default: 1.0, range ]0, 24]
}

// ThinkingConfig is documented at https://ai.google.dev/api/generate-content?hl=en#ThinkingConfig
// See https://ai.google.dev/gemini-api/docs/thinking#rest
type ThinkingConfig struct {
	ThinkingLevel   ThinkingLevel `json:"thinkingLevel,omitzero"`
	ThinkingBudget  *int64        `json:"thinkingBudget,omitzero"`
	IncludeThoughts bool          `json:"includeThoughts,omitzero"`
}

// ChatResponse is documented at https://ai.google.dev/api/generate-content?hl=en#v1beta.GenerateContentResponse
type ChatResponse struct {
	Candidates     []ResponseCandidate `json:"candidates"`
	PromptFeedback base.Unknown        `json:"promptFeedback,omitzero"`
	UsageMetadata  UsageMetadata       `json:"usageMetadata"`
	ModelVersion   string              `json:"modelVersion"`
	ResponseID     string              `json:"responseId"`
}

// ToResult converts the response to a [genai.Result].
func (c *ChatResponse) ToResult() (genai.Result, error) {
	out := genai.Result{}
	c.UsageMetadata.To(&out.Usage)
	if len(c.Candidates) != 1 {
		return out, fmt.Errorf("unexpected number of candidates; expected 1, got %d", len(c.Candidates))
	}
	// Gemini is the only one returning uppercase so convert down for compatibility.
	out.Usage.FinishReason = c.Candidates[0].FinishReason.ToFinishReason()
	err := c.Candidates[0].To(&out.Message)
	if out.Usage.FinishReason == genai.FinishedStop && slices.ContainsFunc(out.Replies, func(r genai.Reply) bool { return !r.ToolCall.IsZero() }) {
		// Lie for the benefit of everyone.
		out.Usage.FinishReason = genai.FinishedToolCalls
	}
	// It'd be nice to have citation support, but it's only filled with
	// https://ai.google.dev/api/semantic-retrieval/question-answering and the likes and as of June 2025, it
	// only works in English (!)

	out.Logprobs = c.Candidates[0].LogprobsResult.To()
	return out, err
}

// ResponseCandidate is described at https://ai.google.dev/api/generate-content?hl=en#v1beta.Candidate
//
// It is essentially a "Message".
type ResponseCandidate struct {
	Content       Content      `json:"content"`
	FinishReason  FinishReason `json:"finishReason"`
	FinishMessage string       `json:"finishMessage,omitzero"` // Newer models with thinking return this
	// https://ai.google.dev/api/generate-content?hl=en#v1beta.SafetyRating
	SafetyRatings []struct {
		// https://ai.google.dev/api/generate-content?hl=en#v1beta.HarmCategory
		Category string `json:"category"`
		// https://ai.google.dev/api/generate-content?hl=en#HarmProbability
		Probability string `json:"probability"`
		Blocked     bool   `json:"blocked"`
	} `json:"safetyRatings"`
	// https://ai.google.dev/api/generate-content?hl=en#v1beta.CitationMetadata
	CitationMetadata struct {
		// https://ai.google.dev/api/generate-content?hl=en#CitationSource
		CitationSources []struct {
			StartIndex int64  `json:"startIndex"`
			EndIndex   int64  `json:"endIndex"`
			URI        string `json:"uri"`
			License    string `json:"license"`
		} `json:"citationSources"`
	} `json:"citationMetadata"`
	TokenCount int64 `json:"tokenCount"`
	// https://ai.google.dev/api/generate-content?hl=en#GroundingAttribution
	GroundingAttributions []struct {
		SourceID string  `json:"sourceId"`
		Countent Content `json:"countent"`
	} `json:"groundingAttributions"`
	GroundingMetadata  GroundingMetadata  `json:"groundingMetadata"`
	UrlContextMetadata UrlContextMetadata `json:"urlContextMetadata"`
	AvgLogprobs        float64            `json:"avgLogprobs"`
	LogprobsResult     LogprobsResult     `json:"logprobsResult"`
	Index              int64              `json:"index"`
	// ContinuationToken is an opaque token to resume generation. Gemini 4 models
	// also return it on MAX_TOKENS.
	ContinuationToken []byte `json:"continuationToken,omitzero"`
}

// To converts to the genai equivalent.
func (r *ResponseCandidate) To(out *genai.Message) error {
	if err := r.Content.To(out); err != nil {
		return err
	}
	if !internal.BeLenient {
		if len(r.SafetyRatings) > 0 {
			return &internal.BadError{Err: fmt.Errorf("implement safety rating: %v", r.SafetyRatings)}
		}
		if len(r.CitationMetadata.CitationSources) > 0 {
			return &internal.BadError{Err: fmt.Errorf("implement citation metadata: %v", r.CitationMetadata.CitationSources)}
		}
		if len(r.GroundingAttributions) > 0 {
			return &internal.BadError{Err: fmt.Errorf("implement grounding attributions: %v", r.GroundingAttributions)}
		}
	}
	if !r.GroundingMetadata.IsZero() {
		replies, err := r.GroundingMetadata.To()
		if err != nil {
			return err
		}
		out.Replies = append(out.Replies, replies...)
	}
	if len(r.UrlContextMetadata.UrlMetadata) > 0 {
		out.Replies = append(out.Replies, r.UrlContextMetadata.To()...)
	}
	return nil
}

// Grounding types.

// GroundingChunkWeb is documented at https://ai.google.dev/api/generate-content?hl=en#Web
type GroundingChunkWeb struct {
	URI   string `json:"uri,omitzero"`
	Title string `json:"title,omitzero"`
}

// GroundingChunkRetrievedContext is documented at https://ai.google.dev/api/generate-content?hl=en#RetrievedContext
type GroundingChunkRetrievedContext struct {
	URI          string `json:"uri,omitzero"`
	Title        string `json:"title,omitzero"`
	Text         string `json:"text,omitzero"`
	DocumentName string `json:"documentName,omitzero"`
	// FileSearchStore is the store name that sourced this chunk. Not in the official Go SDK but returned by the API.
	FileSearchStore string `json:"fileSearchStore,omitzero"`
}

// GroundingChunk is documented at https://ai.google.dev/api/generate-content?hl=en#GroundingChunk
type GroundingChunk struct {
	Web              GroundingChunkWeb              `json:"web,omitzero"`
	RetrievedContext GroundingChunkRetrievedContext `json:"retrievedContext,omitzero"`
}

// Segment is documented at https://ai.google.dev/api/generate-content?hl=en#Segment
type Segment struct {
	PartIndex  int64  `json:"partIndex,omitzero"`
	StartIndex int64  `json:"startIndex,omitzero"`
	EndIndex   int64  `json:"endIndex,omitzero"`
	Text       string `json:"text,omitzero"`
}

// GroundingSupport is documented at https://ai.google.dev/api/generate-content?hl=en#GroundingSupport
type GroundingSupport struct {
	GroundingChunkIndices []int64   `json:"groundingChunkIndices,omitzero"`
	ConfidenceScores      []float64 `json:"confidenceScores,omitzero"`
	Segment               Segment   `json:"segment,omitzero"`
}

// SearchEntryPoint is documented at https://ai.google.dev/api/generate-content?hl=en#SearchEntryPoint
type SearchEntryPoint struct {
	RenderedContent string `json:"renderedContent,omitzero"`
	SDKBlob         []byte `json:"sdkBlob,omitzero"` // JSON encoded list of (search term,search url) results
}

// RetrievalMetadata is documented at https://ai.google.dev/api/generate-content?hl=en#RetrievalMetadata
type RetrievalMetadata struct {
	GoogleSearchDynamicRetrievalScore float64 `json:"googleSearchDynamicRetrievalScore,omitzero"`
}

// GroundingMetadata is documented at https://ai.google.dev/api/generate-content?hl=en#GroundingMetadata
type GroundingMetadata struct {
	GroundingChunks   []GroundingChunk   `json:"groundingChunks,omitzero"`
	GroundingSupports []GroundingSupport `json:"groundingSupports,omitzero"`
	WebSearchQueries  []string           `json:"webSearchQueries,omitzero"`
	SearchEntryPoint  SearchEntryPoint   `json:"searchEntryPoint,omitzero"`
	RetrievalMetadata RetrievalMetadata  `json:"retrievalMetadata,omitzero"`
}

// IsZero reports whether the value is zero.
func (g *GroundingMetadata) IsZero() bool {
	return len(g.GroundingChunks) == 0 && len(g.GroundingSupports) == 0 && len(g.WebSearchQueries) == 0 && len(g.SearchEntryPoint.SDKBlob) == 0 && g.RetrievalMetadata.GoogleSearchDynamicRetrievalScore == 0
}

// To converts to the genai equivalent.
func (g *GroundingMetadata) To() ([]genai.Reply, error) {
	var out []genai.Reply
	src := make([]genai.CitationSource, 0, len(g.WebSearchQueries))
	for _, q := range g.WebSearchQueries {
		src = append(src, genai.CitationSource{Type: genai.CitationWebQuery, Snippet: q})
	}
	for _, s := range g.GroundingSupports {
		c := genai.Citation{
			StartIndex: s.Segment.StartIndex,
			EndIndex:   s.Segment.EndIndex,
		}
		c.Sources = append(c.Sources, src...)
		// This will cause duplicate source.
		for _, idx := range s.GroundingChunkIndices {
			if idx < 0 || idx > int64(len(g.GroundingChunks)) {
				return out, &internal.BadError{Err: fmt.Errorf("invalid grounding chunk index: %v", idx)}
			}
			gc := g.GroundingChunks[idx]
			rc := gc.RetrievedContext
			if rc.DocumentName != "" || rc.URI != "" || rc.FileSearchStore != "" {
				id := rc.DocumentName
				if id == "" {
					id = rc.FileSearchStore
				}
				c.Sources = append(c.Sources, genai.CitationSource{
					Type:    genai.CitationDocument,
					ID:      id,
					Title:   rc.Title,
					URL:     rc.URI,
					Snippet: rc.Text,
				})
			} else {
				// TODO: The URL points to https://vertexaisearch.cloud.google.com/grounding-api-redirect/... which is
				// not good. We should to a HEAD request to get the actual URL.
				c.Sources = append(c.Sources, genai.CitationSource{
					Type:  genai.CitationWeb,
					URL:   gc.Web.URI,
					Title: gc.Web.Title,
				})
			}
		}
		out = append(out, genai.Reply{Citation: c})
	}
	// Sometimes there's no GroundingSupports. Make sure to still flush the web query.
	if len(src) > 0 && len(g.GroundingSupports) == 0 {
		out = append(out, genai.Reply{Citation: genai.Citation{Sources: src}})
	}
	// SearchEntryPoint will contain some HTML.
	return out, nil
}

// URL context types.

// UrlContextMetadata is documented at https://ai.google.dev/gemini-api/docs/url-context
type UrlContextMetadata struct {
	UrlMetadata []UrlMetadataEntry `json:"urlMetadata,omitzero"`
}

// To converts to the genai equivalent.
func (u *UrlContextMetadata) To() []genai.Reply {
	out := make([]genai.Reply, 0, len(u.UrlMetadata))
	for _, um := range u.UrlMetadata {
		out = append(out, genai.Reply{
			Citation: genai.Citation{
				Sources: []genai.CitationSource{{Type: genai.CitationWeb, URL: um.RetrievedUrl}},
			},
		})
	}
	return out
}

// UrlMetadataEntry is a single URL retrieval result.
type UrlMetadataEntry struct {
	RetrievedUrl       string `json:"retrievedUrl,omitzero"`
	UrlRetrievalStatus string `json:"urlRetrievalStatus,omitzero"`
}

// Logprobs types.

// LogprobsResult is documented at https://ai.google.dev/api/generate-content#LogprobsResult
type LogprobsResult struct {
	TopCandidates    []TopCandidate   `json:"topCandidates"`
	ChosenCandidates []TokenCandidate `json:"chosenCandidates"`
}

// To converts to the genai equivalent.
func (l *LogprobsResult) To() [][]genai.Logprob {
	out := make([][]genai.Logprob, 0, len(l.ChosenCandidates))
	for i, chosen := range l.ChosenCandidates {
		lp := make([]genai.Logprob, 1, len(l.TopCandidates[i].Candidates)+1)
		lp[0] = genai.Logprob{ID: chosen.TokenID, Text: chosen.Token, Logprob: chosen.LogProbability}
		for _, tc := range l.TopCandidates[i].Candidates {
			lp = append(lp, genai.Logprob{ID: tc.TokenID, Text: tc.Token, Logprob: tc.LogProbability})
		}
		out = append(out, lp)
	}
	return out
}

// TopCandidate is documented at https://ai.google.dev/api/generate-content#TopCandidates
type TopCandidate struct {
	Candidates []TokenCandidate `json:"candidates"`
}

// TokenCandidate is documented at https://ai.google.dev/api/generate-content#TokenCandidate
type TokenCandidate struct {
	Token          string  `json:"token"`
	TokenID        int64   `json:"tokenId"`
	LogProbability float64 `json:"logProbability"`
}

// FinishReason is documented at https://ai.google.dev/api/generate-content?hl=en#FinishReason
type FinishReason string

// ToFinishReason converts to a [genai.FinishReason].
func (f FinishReason) ToFinishReason() genai.FinishReason {
	switch f {
	case FinishStop:
		return genai.FinishedStop
	case FinishMaxTokens:
		return genai.FinishedLength
	case FinishSafety, FinishBlocklist, FinishProhibitedContent, FinishSPII, FinishImageSafety:
		// TODO: Confirm. We lose on nuance here but does it matter?
		return genai.FinishedContentFilter
	case FinishRecitation, FinishLanguage, FinishOther, FinishMalformed:
		if !internal.BeLenient {
			panic(f)
		}
		return genai.FinishReason(strings.ToLower(string(f)))
	default:
		if !internal.BeLenient {
			panic(f)
		}
		return genai.FinishReason(strings.ToLower(string(f)))
	}
}

// Usage types.

const (
	// FinishStop is the natural stop point of the model or provided stop sequence.
	FinishStop FinishReason = "STOP"
	// FinishMaxTokens means the maximum number of tokens as specified in the request was reached.
	FinishMaxTokens FinishReason = "MAX_TOKENS"
	// FinishSafety means the response candidate content was flagged for safety reasons.
	FinishSafety FinishReason = "SAFETY"
	// FinishRecitation means the response candidate content was flagged for recitation reasons.
	FinishRecitation FinishReason = "RECITATION"
	// FinishLanguage means the response candidate content was flagged for using an unsupported language.
	FinishLanguage FinishReason = "LANGUAGE"
	// FinishOther is an unknown reason.
	FinishOther FinishReason = "OTHER"
	// FinishBlocklist means token generation stopped because the content contains forbidden terms.
	FinishBlocklist FinishReason = "BLOCKLIST"
	// FinishProhibitedContent means token generation stopped for potentially containing prohibited content.
	FinishProhibitedContent FinishReason = "PROHIBITED_CONTENT"
	// FinishSPII means token generation stopped because the content potentially contains Sensitive Personally Identifiable Information.
	FinishSPII FinishReason = "SPII"
	// FinishMalformed means the function call generated by the model is invalid.
	FinishMalformed FinishReason = "MALFORMED_FUNCTION_CALL"
	// FinishImageSafety means token generation stopped because generated images contain safety violations.
	FinishImageSafety FinishReason = "IMAGE_SAFETY"
)

// UsageMetadata is documented at https://ai.google.dev/api/generate-content?hl=en#UsageMetadata
type UsageMetadata struct {
	PromptTokenCount           int64                `json:"promptTokenCount"`
	CachedContentTokenCount    int64                `json:"cachedContentTokenCount"`
	CandidatesTokenCount       int64                `json:"candidatesTokenCount"`
	ToolUsePromptTokenCount    int64                `json:"toolUsePromptTokenCount"`
	ThoughtsTokenCount         int64                `json:"thoughtsTokenCount"`
	TotalTokenCount            int64                `json:"totalTokenCount"`
	PromptTokensDetails        []ModalityTokenCount `json:"promptTokensDetails"`
	CacheTokensDetails         []ModalityTokenCount `json:"cacheTokensDetails"`
	CandidatesTokensDetails    []ModalityTokenCount `json:"candidatesTokensDetails"`
	ToolUsePromptTokensDetails []ModalityTokenCount `json:"toolUsePromptTokensDetails"`
	ServiceTier                string               `json:"serviceTier,omitzero"`
}

// To copies the token counts into out, leaving the other fields intact.
//
// promptTokenCount includes cachedContentTokenCount.
func (u *UsageMetadata) To(out *genai.Usage) {
	out.InputTokens = u.PromptTokenCount
	out.InputCachedTokens = u.CachedContentTokenCount
	out.ReasoningTokens = u.ThoughtsTokenCount
	out.OutputTokens = u.CandidatesTokenCount + u.ToolUsePromptTokenCount + u.ThoughtsTokenCount
	out.TotalTokens = u.TotalTokenCount
}

// ModalityTokenCount is documented at
// https://ai.google.dev/api/generate-content?hl=en#v1beta.ModalityTokenCount
type ModalityTokenCount struct {
	Modality   Modality `json:"modality"`
	TokenCount int64    `json:"tokenCount"`
}

// Streaming types.

// ChatStreamChunkResponse is the provider-specific streaming chat chunk.
type ChatStreamChunkResponse struct {
	Candidates []struct {
		Content            Content            `json:"content"`
		FinishReason       FinishReason       `json:"finishReason"`
		FinishMessage      string             `json:"finishMessage"`
		Index              int64              `json:"index"`
		GroundingMetadata  GroundingMetadata  `json:"groundingMetadata"`
		UrlContextMetadata UrlContextMetadata `json:"urlContextMetadata"`
		ContinuationToken  []byte             `json:"continuationToken,omitzero"`
	} `json:"candidates"`
	UsageMetadata UsageMetadata `json:"usageMetadata"`
	ModelVersion  string        `json:"modelVersion"`
	ResponseID    string        `json:"responseId"`
}

// Image types.

// ImageRequest is not really documented. It is used for both image and video generation.
//
// See https://ai.google.dev/gemini-api/docs/imagen#imagen
//
// See https://pkg.go.dev/google.golang.org/genai#GenerateImagesConfig for image generation and
// https://ai.google.dev/gemini-api/docs/video for video generation.
//
// See generateImagesConfigToMldev() in https://github.com/googleapis/go-genai/blob/main/models.go
// or GenerateImagesConfig and generateImagesInternal() in
// https://github.com/googleapis/js-genai/blob/main/src/models.ts and generateImagesParametersToMldev() and
// generateImagesConfigToMldev()
//
// As of 2025-08, Google Vertex AI API supports way more features than the Gemini API. For example: specifying
// the video's last frame, whether to generate audio, compression level, resolution, randomness seed, sending
// updates to a pubsub topic (instead of polling), etc.
type ImageRequest struct {
	// There should be only one instance.
	Instances  []ImageInstance `json:"instances"`
	Parameters ImageParameters `json:"parameters"`
}

// Init initializes the request from the given parameters.
func (i *ImageRequest) Init(msg *genai.Message, model string, mod genai.Modalities, opts ...genai.GenOption) error {
	if err := msg.Validate(); err != nil {
		return err
	}
	var mimeStr string
	var img []byte
	for i := range msg.Requests {
		if msg.Requests[i].Text != "" {
			continue
		}
		if msg.Requests[i].Doc.IsZero() {
			return errors.New("only text or image can be passed as input")
		}
		if len(img) != 0 {
			return errors.New("only one image can be passed as input")
		}
		var err error
		if mimeStr, img, err = msg.Requests[i].Doc.Read(10 * 1024 * 1024); err != nil {
			return err
		}
	}
	if slices.Contains(mod, genai.ModalityImage) {
		i.Parameters = ImageParameters{
			IncludeSafetyAttributes: true,
			IncludeRAIReason:        true,
			OutputOptions:           ImageOutput{MimeType: "image/jpeg"},
		}
	}
	i.Instances = []ImageInstance{{Prompt: msg.String()}}
	if len(img) != 0 {
		i.Instances[0].Image.BytesBase64Encoded = img
		i.Instances[0].Image.MimeType = mimeStr
	}
	// This is important otherwise it can return 2 images.
	// TODO: Expose it in OptionsImage.
	i.Parameters.SampleCount = 1
	// The acceptable value depends on the country the paying user account is associated with.
	i.Parameters.PersonGeneration = "allow_adult"
	// Seems like it's not supported?
	// i.Parameters.EnhancePrompt = true
	var uce error
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return err
		}
		switch v := opt.(type) {
		case *GenOption:
		case *genai.GenOptionImage:
			// TODO: Width and Height
		case *genai.GenOptionVideo:
			if v.Duration != 0 {
				i.Parameters.Duration = base.DurationS(v.Duration.Round(time.Second).Seconds())
			}
		default:
			return &base.ErrNotSupported{Options: []string{internal.TypeName(opt)}}
		}
	}
	return uce
}

// ImageInstance is not really documented, better to read the SDK code and guess, since they don't use proper
// structs there either and it's all hand written.
type ImageInstance struct {
	Prompt string `json:"prompt"`
	Image  struct {
		BytesBase64Encoded []byte `json:"bytesBase64Encoded,omitzero"`
		MimeType           string `json:"mimeType,omitzero"`
	} `json:"image,omitzero"`
}

// ImageParameters is not really documented, better to read the SDK code and guess, since they don't use proper
// structs there either and it's all hand written.
type ImageParameters struct {
	// Both image and video:
	SampleCount      int64  `json:"sampleCount,omitzero"` // Number of images to generate. Default to 4.
	AspectRatio      string `json:"aspectRatio,omitzero"` // "1:1", "3:4", "4:3", "9:16", and "16:9".
	PersonGeneration string `json:"personGeneration"`     // "dont_allow", "allow_adult", "allow_all" (not valid in EU, UK, CH, MENA locations)
	EnhancePrompt    bool   `json:"enhancePrompt,omitzero"`

	// Image only.
	GuidanceScale           float64     `json:"guidanceScale,omitzero"`
	Seed                    int64       `json:"seed,omitzero"`
	SafetySetting           string      `json:"safetySetting,omitzero"`
	IncludeSafetyAttributes bool        `json:"includeSafetyAttributes,omitzero"`
	IncludeRAIReason        bool        `json:"includeRAIReason,omitzero"`
	Language                string      `json:"language,omitzero"`
	OutputOptions           ImageOutput `json:"outputOptions,omitzero"`
	AddWatermark            bool        `json:"addWatermark,omitzero"`
	SampleImageSize         string      `json:"SampleImageSize,omitzero"`
	// VertexAI only:
	// OutputGCSURI             string  `json:"outputGcsUri,omitzero"`
	// NegativePrompt           string  `json:"negativePrompt,omitzero"`

	// Video only.
	Duration       base.DurationS `json:"durationSeconds,omitzero"`
	NegativePrompt string         `json:"negativePrompt,omitzero"`
	// VertexAI only:
	// FPS int64 `json:"fps,omitzero"`
	// Seed int64 `json:"seed,omitzero"`
	// Resolution string `json:"resolution,omitzero"`
	// PubSubTopic string `json:"pubSubTopic,omitzero"`
	// GenerateAudio string `json:"generateAudio,omitzero"`
	// LastFrame string `json:"lastFrame,omitzero"`
	// CompressionQuality string `json:"compressionQuality,omitzero"`
}

// ImageOutput is the provider-specific image output configuration.
type ImageOutput struct {
	MimeType           string  `json:"mimeType,omitzero"` // "image/jpeg"
	CompressionQuality float64 `json:"compressionQuality,omitzero"`
}

// ImageResponse is the provider-specific image generation response.
type ImageResponse struct {
	Predictions []struct {
		MimeType         string `json:"mimeType"`
		SafetyAttributes struct {
			Categories []string  `json:"categories"`
			Scores     []float64 `json:"scores"`
		} `json:"safetyAttributes"`
		BytesBase64Encoded []byte `json:"bytesBase64Encoded"`
		ContentType        string `json:"contentType"` // "Positive Prompt"
	} `json:"predictions"`
}

// Operation types.

// Operation is documented at https://ai.google.dev/api/batch-mode#Operation
//
// See generateVideosResponseFromMldev in js-genai for more details.
type Operation struct {
	Name     string                    `json:"name"`
	Metadata map[string]jsontext.Value `json:"metadata"`
	Done     bool                      `json:"done"`
	// One of the following:
	Error    Status `json:"error"`
	Response struct {
		Type string `json:"@type"`
		// Video generation response.
		GenerateVideoResponse struct {
			GeneratedSamples []struct {
				Video struct {
					URI        string `json:"uri"`
					VideoBytes []byte `json:"videoBytes"` // Not set in Gemini API
					MimeType   string `json:"mimeType"`   // Not set in Gemini API
				} `json:"video"`
				RAIMediaFilteredCount   int64    `json:"raiMediaFilteredCount"`
				RAIMediaFilteredReasons []string `json:"raiMediaFilteredReasons"`
			} `json:"generatedSamples"`
		} `json:"generateVideoResponse"`
		// File search store document upload response.
		DocumentName string `json:"documentName,omitzero"`
		Parent       string `json:"parent,omitzero"`
		MimeType     string `json:"mimeType,omitzero"`
		SizeBytes    string `json:"sizeBytes,omitzero"`
	} `json:"response"`
}

// Status is documented at https://ai.google.dev/api/files#v1beta.Status
type Status struct {
	Code    int64                     `json:"code"`
	Message string                    `json:"message"`
	Details map[string]jsontext.Value `json:"details"`
}

// File types.

// FileState represents the processing state of an uploaded file.
//
// https://ai.google.dev/api/files#State
type FileState string

// File state values.
const (
	FileStateUnspecified FileState = "STATE_UNSPECIFIED"
	FileStateProcessing  FileState = "PROCESSING"
	FileStateActive      FileState = "ACTIVE"
	FileStateFailed      FileState = "FAILED"
)

// FileMetadata is the metadata for an uploaded file.
//
// https://ai.google.dev/api/files#File
type FileMetadata struct {
	Name           string    `json:"name,omitzero"`
	DisplayName    string    `json:"displayName,omitzero"`
	MimeType       string    `json:"mimeType,omitzero"`
	SizeBytes      int64     `json:"sizeBytes,omitzero,string"`
	CreateTime     time.Time `json:"createTime,omitzero"`
	UpdateTime     time.Time `json:"updateTime,omitzero"`
	ExpirationTime time.Time `json:"expirationTime,omitzero"`
	SHA256Hash     string    `json:"sha256Hash,omitzero"`
	URI            string    `json:"uri,omitzero"`
	DownloadURI    string    `json:"downloadUri,omitzero"`
	State          FileState `json:"state,omitzero"`
	Source         string    `json:"source,omitzero"`
	Error          *Status   `json:"error,omitzero"`
}

// FileListResponse is the response from listing files.
//
// https://ai.google.dev/api/files#method:-files.list
type FileListResponse struct {
	Files         []FileMetadata `json:"files,omitzero"`
	NextPageToken string         `json:"nextPageToken,omitzero"`
}

// File search store types.

// FileSearchStoreState represents the state of a file search store.
type FileSearchStoreState string

// File search store state values.
const (
	FileSearchStoreStateUnspecified FileSearchStoreState = "STATE_UNSPECIFIED"
	FileSearchStoreStateActive      FileSearchStoreState = "STATE_ACTIVE"
)

// FileSearchStore represents a file search store resource.
//
// https://ai.google.dev/gemini-api/docs/file-search
type FileSearchStore struct {
	Name                 string               `json:"name,omitzero"`
	DisplayName          string               `json:"displayName,omitzero"`
	CreateTime           time.Time            `json:"createTime,omitzero"`
	UpdateTime           time.Time            `json:"updateTime,omitzero"`
	State                FileSearchStoreState `json:"state,omitzero"`
	ActiveDocumentsCount int64                `json:"activeDocumentsCount,omitzero,string"`
	SizeBytes            int64                `json:"sizeBytes,omitzero,string"`
	EmbeddingModel       string               `json:"embeddingModel,omitzero"`
}

// FileSearchStoreListResponse is the response from listing file search stores.
type FileSearchStoreListResponse struct {
	FileSearchStores []FileSearchStore `json:"fileSearchStores,omitzero"`
	NextPageToken    string            `json:"nextPageToken,omitzero"`
}

// FileSearchStoreDocumentState represents the state of a document in a file search store.
type FileSearchStoreDocumentState string

// File search store document state values.
const (
	FileSearchStoreDocumentStateUnspecified FileSearchStoreDocumentState = "STATE_UNSPECIFIED"
	FileSearchStoreDocumentStateProcessing  FileSearchStoreDocumentState = "STATE_PROCESSING"
	FileSearchStoreDocumentStateActive      FileSearchStoreDocumentState = "STATE_ACTIVE"
	FileSearchStoreDocumentStateFailed      FileSearchStoreDocumentState = "STATE_FAILED"
)

// FileSearchStoreDocument represents a document within a file search store.
//
// https://ai.google.dev/gemini-api/docs/file-search
type FileSearchStoreDocument struct {
	Name        string                       `json:"name,omitzero"`
	DisplayName string                       `json:"displayName,omitzero"`
	State       FileSearchStoreDocumentState `json:"state,omitzero"`
	CreateTime  time.Time                    `json:"createTime,omitzero"`
	UpdateTime  time.Time                    `json:"updateTime,omitzero"`
	SizeBytes   int64                        `json:"sizeBytes,omitzero,string"`
	MimeType    string                       `json:"mimeType,omitzero"`
	Error       *Status                      `json:"error,omitzero"`
}

// FileSearchStoreDocumentListResponse is the response from listing documents in a file search store.
type FileSearchStoreDocumentListResponse struct {
	Documents     []FileSearchStoreDocument `json:"documents,omitzero"`
	NextPageToken string                    `json:"nextPageToken,omitzero"`
}

// Caching types.

// CachedContent is documented at https://ai.google.dev/api/caching?hl=en#CachedContent
// https://ai.google.dev/api/caching?hl=en#request-body
type CachedContent struct {
	Expiration

	Contents          []Content  `json:"contents,omitzero"`
	Tools             []Tool     `json:"tools,omitzero"`
	Name              string     `json:"name,omitzero"`
	DisplayName       string     `json:"displayName,omitzero"`
	Model             string     `json:"model"`
	SystemInstruction Content    `json:"systemInstruction,omitzero"`
	ToolConfig        ToolConfig `json:"toolConfig,omitzero"`

	// Not to be set on upload.
	CreateTime    string               `json:"createTime,omitzero"`
	UpdateTime    string               `json:"updateTime,omitzero"`
	UsageMetadata CachingUsageMetadata `json:"usageMetadata,omitzero"`
}

// GetID implements [genai.Model].
func (c *CachedContent) GetID() string {
	return c.Name
}

// GetDisplayName implements [genai.CacheEntry].
func (c *CachedContent) GetDisplayName() string {
	return c.DisplayName
}

// GetExpiry implements [genai.CacheEntry].
func (c *CachedContent) GetExpiry() time.Time {
	return c.ExpireTime
}

// Init initializes the request from the given parameters.
func (c *CachedContent) Init(msgs genai.Messages, model, name, displayName string, ttl time.Duration, opts ...genai.GenOption) error {
	if err := msgs.Validate(); err != nil {
		return err
	}
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return err
		}
		if o, ok := opt.(*genai.GenOptionText); ok && o.SystemPrompt != "" {
			c.SystemInstruction.Parts = []Part{{Text: o.SystemPrompt}}
		}
	}
	// For large files, use https://ai.google.dev/gemini-api/docs/caching?hl=en&lang=rest#pdfs_1
	c.Contents = make([]Content, len(msgs))
	for i := range msgs {
		if err := c.Contents[i].From(&msgs[i]); err != nil {
			return fmt.Errorf("message #%d: %w", i, err)
		}
	}
	c.Model = "models/" + model
	c.DisplayName = displayName
	// Note: Do not set c.Name here. The API auto-generates the name and returns it in the response.
	// Setting it causes "INVALID_ARGUMENT (400): Do not set 'name' in a request to create cached content."
	if ttl > 0 {
		c.TTL = Duration(ttl)
	}
	// TODO: ToolConfig
	return nil
}

// Expiration must be embedded. Only one of the fields can be set.
type Expiration struct {
	ExpireTime time.Time `json:"expireTime,omitzero"` // ISO 8601
	TTL        Duration  `json:"ttl,omitzero"`        // Duration; input only
}

// Duration is a JSON-serializable [time.Duration].
type Duration time.Duration

// IsZero reports whether the value is zero.
func (d *Duration) IsZero() bool {
	return *d == 0
}

// MarshalJSON implements [json.Marshaler].
func (d *Duration) MarshalJSON() ([]byte, error) {
	v := time.Duration(*d)
	return json.Marshal(fmt.Sprintf("%1.fs", v.Seconds()), internal.JSONMarshalOptions)
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (d *Duration) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	s := ""
	if err := json.Unmarshal(b, &s, dec.Options()); err != nil {
		return fmt.Errorf("invalid duration %q: %w", string(b), err)
	}
	v, err := time.ParseDuration(s)
	if err != nil {
		return fmt.Errorf("invalid duration %q: %w", s, err)
	}
	*d = Duration(v)
	return nil
}

// CachingUsageMetadata is documented at https://ai.google.dev/api/caching?hl=en#UsageMetadata
type CachingUsageMetadata struct {
	TotalTokenCount int64 `json:"totalTokenCount"`
}

// Model types.

// Model is documented at  https://ai.google.dev/api/models#Model
type Model struct {
	Name                       string   `json:"name"`
	BaseModelID                string   `json:"baseModelId"`
	Version                    string   `json:"version"`
	DisplayName                string   `json:"displayName"`
	Description                string   `json:"description"`
	InputTokenLimit            int64    `json:"inputTokenLimit"`
	OutputTokenLimit           int64    `json:"outputTokenLimit"`
	SupportedGenerationMethods []string `json:"supportedGenerationMethods"` // "batchGenerateContent", "bidiGenerateContent", "createCachedContent", "countTokens", "countTextTokens", "embedText", "generateContent", "predict", "predictLongRunning"
	Temperature                float64  `json:"temperature"`
	MaxTemperature             float64  `json:"maxTemperature"`
	TopP                       float64  `json:"topP"`
	TopK                       int64    `json:"topK"`
	Thinking                   bool     `json:"thinking"`
}

// GetID implements [genai.Model].
func (m *Model) GetID() string {
	return strings.TrimPrefix(m.Name, "models/")
}

func (m *Model) String() string {
	if m.Description == "" {
		return fmt.Sprintf("%s: %s Context: %d/%d", m.GetID(), m.DisplayName, m.InputTokenLimit, m.OutputTokenLimit)
	}
	d := strings.TrimSuffix(m.Description, ".")
	return fmt.Sprintf("%s: %s (%s) Context: %d/%d", m.GetID(), m.DisplayName, d, m.InputTokenLimit, m.OutputTokenLimit)
}

// Context implements [genai.Model].
func (m *Model) Context() int64 {
	return m.InputTokenLimit
}

func (m *Model) embeddingOnly() bool {
	if slices.Contains(m.SupportedGenerationMethods, "generateContent") || slices.Contains(m.SupportedGenerationMethods, "bidiGenerateContent") || slices.Contains(m.SupportedGenerationMethods, "predict") || slices.Contains(m.SupportedGenerationMethods, "predictLongRunning") {
		return false
	}
	return slices.Contains(m.SupportedGenerationMethods, "embedContent") || slices.Contains(m.SupportedGenerationMethods, "batchEmbedContents") || slices.Contains(m.SupportedGenerationMethods, "embedText")
}

// ModelsResponse represents the response structure for Gemini models listing.
type ModelsResponse struct {
	Models        []Model `json:"models"`
	NextPageToken string  `json:"nextPageToken"`
}

// ToModels converts Gemini models to [genai.Model] interfaces.
func (r *ModelsResponse) ToModels() []genai.Model {
	models := make([]genai.Model, len(r.Models))
	for i := range r.Models {
		models[i] = &r.Models[i]
	}
	return models
}

// CountTokensResponse is the response from the countTokens API.
//
// https://ai.google.dev/api/tokens#v1beta.CountTokensResponse
type CountTokensResponse struct {
	TotalTokens             int64 `json:"totalTokens"`
	CachedContentTokenCount int64 `json:"cachedContentTokenCount,omitzero"`
}

// Error types.

// ErrorResponse represents the response structure for Gemini errors.
//
// It is returned as an error.
//
//nolint:errname // Preserve the exported provider wire type name.
type ErrorResponse struct {
	ErrorVal ErrorResponseError `json:"error"`
}

func (e *ErrorResponse) Error() string {
	return fmt.Sprintf("%s (%d): %s", e.ErrorVal.Status, e.ErrorVal.Code, strings.TrimSpace(e.ErrorVal.Message))
}

// IsAPIError implements [base.ErrAPI].
func (e *ErrorResponse) IsAPIError() bool {
	return true
}

// ErrorResponseError is the nested error in an error response.
type ErrorResponseError struct {
	Code    int64  `json:"code"` // 429
	Message string `json:"message"`
	Status  string `json:"status"` // "RESOURCE_EXHAUSTED"
	Details []struct {
		Type     string `json:"@type"`
		Reason   string `json:"reason"`
		Domain   string `json:"domain"`
		Metadata struct {
			Service string `json:"service"`
		} `json:"metadata"`
		FieldViolations []struct {
			Field       string `json:"field"`
			Description string `json:"description"`
		} `json:"fieldViolations"`
		Locale  string `json:"locale"`
		Message string `json:"message"`

		// "type.googleapis.com/google.rpc.QuotaFailure"
		Violations []struct {
			// "generativelanguage.googleapis.com/generate_requests_per_model_per_day"
			// "generativelanguage.googleapis.com/generate_requests_per_model"
			// "generativelanguage.googleapis.com/generate_content_paid_tier_input_token_count"
			QuotaMetric string `json:"quotaMetric"`
			// "GenerateRequestsPerDayPerProjectPerModel"
			// "GenerateRequestsPerMinutePerProjectPerModel"
			// "GenerateContentPaidTierInputTokensPerModelPerMinute"
			QuotaID         string `json:"quotaId"`
			QuotaDimensions struct {
				Location string `json:"location"` // "global"
				Model    string `json:"model"`    // model name
			} `json:"quotaDimensions"`
		} `json:"violations"`

		// "type.googleapis.com/google.rpc.Help"
		Links []struct {
			Description string `json:"description"`
			URL         string `json:"url"`
		} `json:"links"`

		// Type == "type.googleapis.com/google.rpc.RetryInfo"
		RetryDelay string `json:"retryDelay"` // "28s"
	} `json:"details"`
}

// EmbeddingTaskType describes the use of a Gemini embedding.
type EmbeddingTaskType string

const (
	// EmbeddingTaskClassification embeds text for classification.
	EmbeddingTaskClassification EmbeddingTaskType = "CLASSIFICATION"
	// EmbeddingTaskClustering embeds text for clustering.
	EmbeddingTaskClustering EmbeddingTaskType = "CLUSTERING"
	// EmbeddingTaskCodeRetrievalQuery embeds queries for code retrieval.
	EmbeddingTaskCodeRetrievalQuery EmbeddingTaskType = "CODE_RETRIEVAL_QUERY"
	// EmbeddingTaskFactVerification embeds text for fact verification.
	EmbeddingTaskFactVerification EmbeddingTaskType = "FACT_VERIFICATION"
	// EmbeddingTaskQuestionAnswering embeds questions for answering.
	EmbeddingTaskQuestionAnswering EmbeddingTaskType = "QUESTION_ANSWERING"
	// EmbeddingTaskRetrievalDocument embeds documents for retrieval.
	EmbeddingTaskRetrievalDocument EmbeddingTaskType = "RETRIEVAL_DOCUMENT"
	// EmbeddingTaskRetrievalQuery embeds queries for retrieval.
	EmbeddingTaskRetrievalQuery EmbeddingTaskType = "RETRIEVAL_QUERY"
	// EmbeddingTaskSemanticSimilarity embeds text for similarity comparison.
	EmbeddingTaskSemanticSimilarity EmbeddingTaskType = "SEMANTIC_SIMILARITY"
	// EmbeddingTaskUnspecified leaves task selection to the model.
	EmbeddingTaskUnspecified EmbeddingTaskType = "TASK_TYPE_UNSPECIFIED"
)

// EmbedContentConfig configures a native embedding request.
// Controls require a model that supports them.
// https://ai.google.dev/api/embeddings#EmbedContentConfig
type EmbedContentConfig struct {
	// Title is applicable only with RETRIEVAL_DOCUMENT.
	Title    string            `json:"title,omitzero"`
	TaskType EmbeddingTaskType `json:"taskType,omitzero"`
	// AutoTruncate controls truncation of inputs exceeding the model's limit.
	// Nil leaves the model default unchanged.
	AutoTruncate *bool `json:"autoTruncate,omitzero"`
	// OutputDimensionality requests a reduced vector size; zero uses the default.
	OutputDimensionality int32 `json:"outputDimensionality,omitzero"`
	// DocumentOCR enables OCR for document content. Nil uses the model default.
	DocumentOCR *bool `json:"documentOcr,omitzero"`
	// AudioTrackExtraction extracts audio from video. Nil uses the model default.
	AudioTrackExtraction *bool `json:"audioTrackExtraction,omitzero"`
}

// Validate implements [genai.Validatable].
func (c *EmbedContentConfig) Validate() error {
	if c.OutputDimensionality < 0 {
		return errors.New("embedding dimensionality must be positive when specified")
	}
	switch c.TaskType {
	case "", EmbeddingTaskUnspecified, EmbeddingTaskClassification, EmbeddingTaskClustering, EmbeddingTaskCodeRetrievalQuery, EmbeddingTaskFactVerification, EmbeddingTaskQuestionAnswering, EmbeddingTaskRetrievalDocument, EmbeddingTaskRetrievalQuery, EmbeddingTaskSemanticSimilarity:
	default:
		return fmt.Errorf("invalid embedding task type %q", c.TaskType)
	}
	if c.Title != "" && c.TaskType != EmbeddingTaskRetrievalDocument {
		return errors.New("embedding title requires RETRIEVAL_DOCUMENT task type")
	}
	return nil
}

// EmbeddingRequest is one content item in a native batchEmbedContents request.
// Model must be a resource name such as "models/gemini-embedding-2". Content
// may contain multiple modalities on models that support them.
type EmbeddingRequest struct {
	Model              string             `json:"model"`
	Content            Content            `json:"content"`
	EmbedContentConfig EmbedContentConfig `json:"embedContentConfig,omitzero"`
}

// Validate implements [genai.Validatable].
func (r *EmbeddingRequest) Validate() error {
	if !strings.HasPrefix(r.Model, "models/") || len(r.Model) == len("models/") || strings.Contains(strings.TrimPrefix(r.Model, "models/"), "/") {
		return errors.New("embedding model must be a models/<model> resource name")
	}
	if len(r.Content.Parts) == 0 {
		return errors.New("embedding content requires at least one part")
	}
	return r.EmbedContentConfig.Validate()
}

// Embedding is the native Gemini embedding vector.
type Embedding struct {
	Values []float32 `json:"values"`
	Shape  []int32   `json:"shape,omitzero"`
}

// BatchEmbeddingRequest is the native batchEmbedContents request.
// Each request must name the same model; embeddings preserve request order.
type BatchEmbeddingRequest struct {
	Requests []EmbeddingRequest `json:"requests"`
}

// Validate implements [genai.Validatable].
func (r *BatchEmbeddingRequest) Validate() error {
	if len(r.Requests) == 0 {
		return errors.New("embedding batch is empty")
	}
	for i := range r.Requests {
		if err := r.Requests[i].Validate(); err != nil {
			return fmt.Errorf("embedding request #%d: %w", i, err)
		}
		if r.Requests[i].Model != r.Requests[0].Model {
			return errors.New("embedding batch requests must use the same model")
		}
	}
	return nil
}

// BatchEmbeddingResponse is the native batchEmbedContents response.
type BatchEmbeddingResponse struct {
	Embeddings    []Embedding            `json:"embeddings"`
	UsageMetadata EmbeddingUsageMetadata `json:"usageMetadata,omitzero"`
}

// EmbeddingUsageMetadata reports input tokens used by embedding models.
type EmbeddingUsageMetadata struct {
	PromptTokenCount   int64                `json:"promptTokenCount"`
	PromptTokenDetails []ModalityTokenCount `json:"promptTokenDetails,omitzero"`
}

func thinkingConfig(model string, l genai.EffortLevel) (ThinkingConfig, error) {
	c := ThinkingConfig{}
	if strings.Contains(model, "gemini-2.5") {
		var n int64
		switch l {
		case "":
			return c, nil
		case genai.EffortOff:
			if strings.Contains(model, "pro") {
				n = 128
			}
		case genai.EffortMinimal:
			n = 128
			if strings.Contains(model, "flash-lite") {
				n = 512
			}
		case genai.EffortLow:
			n = 1024
		case genai.EffortMedium:
			n = 8192
		case genai.EffortHigh:
			n = 16384
		case genai.EffortXHigh, genai.EffortMax:
			n = 24576
			if strings.Contains(model, "pro") {
				n = 32768
			}
		default:
			return c, &base.ErrNotSupported{Options: []string{"EffortLevel"}}
		}
		c.ThinkingBudget = &n
	} else {
		switch l {
		case "":
		case genai.EffortOff, genai.EffortMinimal:
			c.ThinkingLevel = ThinkingLevelMinimal
			if strings.HasPrefix(model, "gemini-4-live") {
				// Minimal is gemini-4-live's fast mode, the gemini-3.8-live profile.
				break
			}
			if strings.Contains(model, "pro") || strings.Contains(model, "live") ||
				l == genai.EffortMinimal && (strings.HasPrefix(model, "gemini-4") || strings.HasPrefix(model, "gemini-3.7-") || strings.HasPrefix(model, "gemini-3.8-")) {
				c.ThinkingLevel = ThinkingLevelLow
			}
		case genai.EffortLow:
			c.ThinkingLevel = ThinkingLevelLow
		case genai.EffortMedium:
			c.ThinkingLevel = ThinkingLevelMedium
			if strings.Contains(model, "pro") {
				c.ThinkingLevel = ThinkingLevelLow
			}
		case genai.EffortHigh, genai.EffortXHigh, genai.EffortMax:
			c.ThinkingLevel = ThinkingLevelHigh
		default:
			return c, &base.ErrNotSupported{Options: []string{"EffortLevel"}}
		}
	}
	return c, nil
}

// ThinkingLevel controls the depth of Gemini 3's internal reasoning.
//
// See https://ai.google.dev/gemini-api/docs/generate-content/thinking
type ThinkingLevel string

// Validate implements [genai.Validatable].
func (t ThinkingLevel) Validate() error {
	switch t {
	case "", ThinkingLevelHigh, ThinkingLevelLow, ThinkingLevelMedium, ThinkingLevelMinimal:
		return nil
	default:
		return fmt.Errorf("unsupported thinking level %q", t)
	}
}

const (
	// ThinkingLevelHigh enables the deepest available reasoning.
	ThinkingLevelHigh ThinkingLevel = "high"
	// ThinkingLevelLow minimizes reasoning latency.
	ThinkingLevelLow ThinkingLevel = "low"
	// ThinkingLevelMedium enables the default reasoning depth for many Gemini 3 models.
	ThinkingLevelMedium ThinkingLevel = "medium"
	// ThinkingLevelMinimal minimizes reasoning for models that support it.
	//
	// It does not guarantee that a model will not reason.
	ThinkingLevelMinimal ThinkingLevel = "minimal"
)
