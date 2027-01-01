// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for the Google Gemini REST API.
//
// API reference: https://ai.google.dev/api/?lang=rest
//
// Source: https://github.com/googleapis/go-genai tag v1.80.0, commit
// 27375d075c00f610108cf372a47ad59d26f155c5. The generateContent request,
// response, safety and enum types follow types.go and the Gemini Developer API
// converters in models.go (generateContentParametersToMldev,
// generateContentConfigToMldev, candidateFromMldev); fields those converters
// reject are not modeled. v1.80.0 only generates images through Vertex AI, so
// [ImageInstance], [Image] and [ImageResponse] follow its Vertex converters;
// [ImageParameters] predates them. go-genai leaves error details
// untyped; [ErrorDetail] follows google/rpc/error_details.proto.

package gemini

import (
	"bytes"
	"encoding/base64"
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
	// Optional. SCHEMA FIELDS FOR TYPE ARRAY Schema of the elements of [TypeArray].
	Items *Schema `json:"items,omitzero"`
	// Optional. Maximum number of the elements for [TypeArray].
	MaxItems int64 `json:"maxItems,omitzero,string"`
	// Optional. Maximum length of the [TypeString]
	MaxLength int64 `json:"maxLength,omitzero,string"`
	// Optional. Maximum number of the properties for [TypeObject].
	MaxProperties int64 `json:"maxProperties,omitzero,string"`
	// Optional. Maximum value of the [TypeInteger] and [TypeNumber]
	Maximum float64 `json:"maximum,omitzero"`
	// Optional. Minimum number of the elements for [TypeArray].
	MinItems int64 `json:"minItems,omitzero,string"`
	// Optional. SCHEMA FIELDS FOR TYPE STRING Minimum length of the [TypeString]
	MinLength int64 `json:"minLength,omitzero,string"`
	// Optional. Minimum number of the properties for [TypeObject].
	MinProperties int64 `json:"minProperties,omitzero,string"`
	// Optional. Minimum value of the [TypeInteger] and [TypeNumber].
	Minimum float64 `json:"minimum,omitzero"`
	// Optional. Indicates if the value may be null.
	Nullable bool `json:"nullable,omitzero"`
	// Optional. Pattern of the [TypeString] to restrict a string to a regular expression.
	Pattern string `json:"pattern,omitzero"`
	// Optional. SCHEMA FIELDS FOR TYPE OBJECT Properties of [TypeObject].
	Properties map[string]Schema `json:"properties,omitzero"`
	// Optional. The order of the properties. Not a standard field in open API spec. Only
	// used to support the order of the properties.
	PropertyOrdering []string `json:"propertyOrdering,omitzero"`
	// Optional. Required properties of [TypeObject].
	Required []string `json:"required,omitzero"`
	// Optional. The title of the Schema.
	Title string `json:"title,omitzero"`
	// Optional. The type of the data.
	Type Type `json:"type,omitzero"`
}

// FromJSONSchema populates s from a JSON Schema document.
//
// Accepts standard JSON Schema with lowercase type names ("string", "integer", etc.).
// Use with [genai.GenOptionText.DecodeSchema] or [genai.ToolDef.GetInputSchema].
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
			switch raw.Kind() {
			case '"':
				if err := json.Unmarshal(raw, &s.Enum[i]); err != nil {
					return fmt.Errorf("enum[%d]: %w", i, err)
				}
			case '0':
				s.Enum[i] = string(raw)
			default:
				return fmt.Errorf("enum[%d]: unsupported value %s, must be string or number", i, raw)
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

// SafetySetting is documented at https://ai.google.dev/api/generate-content#v1beta.SafetySetting
//
// The Gemini Developer API rejects the method field, so it is not modeled.
type SafetySetting struct {
	Category  HarmCategory       `json:"category"`
	Threshold HarmBlockThreshold `json:"threshold"`
}

// HarmCategory is documented at https://ai.google.dev/api/generate-content#v1beta.HarmCategory
type HarmCategory string

// [HarmCategory] values. The image categories and [HarmCategoryJailbreak] are
// documented as unsupported by the Gemini Developer API.
const (
	HarmCategoryCivicIntegrity        HarmCategory = "HARM_CATEGORY_CIVIC_INTEGRITY"
	HarmCategoryDangerousContent      HarmCategory = "HARM_CATEGORY_DANGEROUS_CONTENT"
	HarmCategoryHarassment            HarmCategory = "HARM_CATEGORY_HARASSMENT"
	HarmCategoryHateSpeech            HarmCategory = "HARM_CATEGORY_HATE_SPEECH"
	HarmCategoryImageDangerousContent HarmCategory = "HARM_CATEGORY_IMAGE_DANGEROUS_CONTENT"
	HarmCategoryImageHarassment       HarmCategory = "HARM_CATEGORY_IMAGE_HARASSMENT"
	HarmCategoryImageHate             HarmCategory = "HARM_CATEGORY_IMAGE_HATE"
	HarmCategoryImageSexuallyExplicit HarmCategory = "HARM_CATEGORY_IMAGE_SEXUALLY_EXPLICIT"
	HarmCategoryJailbreak             HarmCategory = "HARM_CATEGORY_JAILBREAK"
	HarmCategorySexuallyExplicit      HarmCategory = "HARM_CATEGORY_SEXUALLY_EXPLICIT"
	HarmCategoryUnspecified           HarmCategory = "HARM_CATEGORY_UNSPECIFIED"
)

// HarmBlockThreshold is documented at https://ai.google.dev/api/generate-content#HarmBlockThreshold
//
// Content whose harm probability reaches the threshold is blocked.
type HarmBlockThreshold string

// [HarmBlockThreshold] values.
const (
	HarmBlockThresholdBlockLowAndAbove    HarmBlockThreshold = "BLOCK_LOW_AND_ABOVE"
	HarmBlockThresholdBlockMediumAndAbove HarmBlockThreshold = "BLOCK_MEDIUM_AND_ABOVE"
	HarmBlockThresholdBlockNone           HarmBlockThreshold = "BLOCK_NONE"
	HarmBlockThresholdBlockOnlyHigh       HarmBlockThreshold = "BLOCK_ONLY_HIGH"
	HarmBlockThresholdOff                 HarmBlockThreshold = "OFF"
	HarmBlockThresholdUnspecified         HarmBlockThreshold = "HARM_BLOCK_THRESHOLD_UNSPECIFIED"
)

// Tool is documented at https://ai.google.dev/api/caching?hl=en#Tool
type Tool struct {
	FunctionDeclarations  []FunctionDeclaration `json:"functionDeclarations,omitzero"`
	GoogleSearchRetrieval GoogleSearchRetrieval `json:"googleSearchRetrieval,omitzero"`
	CodeExecution         *struct{}             `json:"codeExecution,omitzero"`
	URLContext            *struct{}             `json:"urlContext,omitzero"`
	// GoogleSearch presence signifies that it should be enabled,
	GoogleSearch *GoogleSearch `json:"googleSearch,omitzero"`
	// FileSearch enables file search tool.
	FileSearch *FileSearch `json:"fileSearch,omitzero"`
}

// GoogleSearchRetrieval is documented at https://ai.google.dev/api/caching?hl=en#GoogleSearchRetrieval
//
// It is the legacy search grounding tool; newer models use [GoogleSearch].
type GoogleSearchRetrieval struct {
	DynamicRetrievalConfig DynamicRetrievalConfig `json:"dynamicRetrievalConfig,omitzero"`
}

// DynamicRetrievalConfig is documented at https://ai.google.dev/api/caching?hl=en#DynamicRetrievalConfig
type DynamicRetrievalConfig struct {
	Mode DynamicRetrievalConfigMode `json:"mode,omitzero"`
	// DynamicThreshold is a pointer because 0 always triggers retrieval while
	// omission uses the server default.
	DynamicThreshold *float64 `json:"dynamicThreshold,omitzero"`
}

// DynamicRetrievalConfigMode is documented at https://ai.google.dev/api/caching?hl=en#Mode
type DynamicRetrievalConfigMode string

// [DynamicRetrievalConfigMode] values.
const (
	// DynamicRetrievalConfigModeDynamic retrieves only when the system decides it is necessary.
	DynamicRetrievalConfigModeDynamic DynamicRetrievalConfigMode = "MODE_DYNAMIC"
	// DynamicRetrievalConfigModeUnspecified always triggers retrieval.
	DynamicRetrievalConfigModeUnspecified DynamicRetrievalConfigMode = "MODE_UNSPECIFIED"
)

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
	FunctionCallingConfig FunctionCallingConfig `json:"functionCallingConfig,omitzero"`
	RetrievalConfig       RetrievalConfig       `json:"retrievalConfig,omitzero"`
	// IncludeServerSideToolInvocations returns the server-side tool calls and
	// their responses within the candidate content.
	IncludeServerSideToolInvocations bool `json:"includeServerSideToolInvocations,omitzero"`
}

// FunctionCallingConfig is documented at https://ai.google.dev/api/caching?hl=en#FunctionCallingConfig
//
// The Gemini Developer API rejects streamFunctionCallArguments, so it is not
// modeled.
type FunctionCallingConfig struct {
	Mode ToolMode `json:"mode,omitzero"`
	// AllowedFunctionNames limits the predicted calls when Mode is [ToolModeAny]
	// or [ToolModeValidated].
	AllowedFunctionNames []string `json:"allowedFunctionNames,omitzero"`
}

// RetrievalConfig is documented at https://ai.google.dev/api/caching?hl=en#RetrievalConfig
type RetrievalConfig struct {
	LatLng       *LatLng `json:"latLng,omitzero"`
	LanguageCode string  `json:"languageCode,omitzero"`
}

// LatLng is documented at https://ai.google.dev/api/caching?hl=en#LatLng
//
// Both coordinates are always sent: 0 is a valid latitude and longitude.
type LatLng struct {
	Latitude  float64 `json:"latitude"`  // [-90, 90]
	Longitude float64 `json:"longitude"` // [-180, 180]
}

// Modality is documented at https://ai.google.dev/api/generate-content#Modality
//
// It is a requested response modality; token counts use [MediaModality].
type Modality string

// Modality values.
const (
	ModalityAudio       Modality = "AUDIO"
	ModalityImage       Modality = "IMAGE"
	ModalityText        Modality = "TEXT"
	ModalityUnspecified Modality = "MODALITY_UNSPECIFIED"
	ModalityVideo       Modality = "VIDEO"
)

// MediaResolution is documented at https://ai.google.dev/api/generate-content#MediaResolution
type MediaResolution string

// Media resolution values.
const (
	MediaResolutionHigh        MediaResolution = "MEDIA_RESOLUTION_HIGH"   // zoomed reframing with 256 tokens
	MediaResolutionLow         MediaResolution = "MEDIA_RESOLUTION_LOW"    // 64 tokens
	MediaResolutionMedium      MediaResolution = "MEDIA_RESOLUTION_MEDIUM" // 256 tokens
	MediaResolutionUnspecified MediaResolution = "MEDIA_RESOLUTION_UNSPECIFIED"
)

// Request and response types.

// ChatRequest is documented at https://ai.google.dev/api/generate-content?hl=en#text_gen_text_only_prompt-SHELL
//
// Its fields follow generateContentParametersToMldev and
// generateContentConfigToMldev in go-genai models.go: the converter moves
// safetySettings, tools, toolConfig, systemInstruction, labels, cachedContent,
// serviceTier, continuationToken and store to the top level.
type ChatRequest struct {
	Contents          []Content        `json:"contents"`
	Tools             []Tool           `json:"tools,omitzero"`
	ToolConfig        ToolConfig       `json:"toolConfig,omitzero"`
	SafetySettings    []SafetySetting  `json:"safetySettings,omitzero"`
	SystemInstruction Content          `json:"systemInstruction,omitzero"`
	GenerationConfig  GenerationConfig `json:"generationConfig,omitzero"`
	CachedContent     string           `json:"cachedContent,omitzero"` // Name of the cached content with "cachedContents/" prefix.
	// Labels are user-defined metadata attached to the request.
	Labels      map[string]string `json:"labels,omitzero"`
	ServiceTier ServiceTier       `json:"serviceTier,omitzero"`
	// ContinuationToken resumes generation from a candidate that finished with
	// [FinishContinuation]. Pass [ResponseCandidate.ContinuationToken] back
	// unchanged with the original request.
	ContinuationToken []byte `json:"continuationToken,omitzero"`
	// Store sets request logging. It is a pointer because omission uses the
	// project-level setting.
	Store *bool `json:"store,omitzero"`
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

// GenerationConfig is documented at https://ai.google.dev/api/generate-content?hl=en#v1beta.GenerationConfig
//
// The Gemini Developer API rejects audioTimestamp, generationOutputConfig,
// modelArmorConfig, modelSelectionConfig and routingConfig, so they are not
// modeled.
type GenerationConfig struct {
	StopSequences              []string     `json:"stopSequences,omitzero"`
	ResponseMimeType           string       `json:"responseMimeType,omitzero"` // "text/plain", "application/json", "text/x.enum"
	ResponseSchema             Schema       `json:"responseSchema,omitzero"`   // Requires ResponseMimeType == "application/json"
	ResponseModalities         []Modality   `json:"responseModalities,omitzero"`
	CandidateCount             int64        `json:"candidateCount,omitzero"` // >= 1
	MaxOutputTokens            int64        `json:"maxOutputTokens,omitzero"`
	Temperature                float64      `json:"temperature,omitzero"` // [0, 2]
	TopP                       float64      `json:"topP,omitzero"`
	TopK                       int64        `json:"topK,omitzero"`
	Seed                       int64        `json:"seed,omitzero"`
	PresencePenalty            float64      `json:"presencePenalty,omitzero"`
	FrequencyPenalty           float64      `json:"frequencyPenalty,omitzero"`
	ResponseLogprobs           bool         `json:"responseLogprobs,omitzero"`
	Logprobs                   int64        `json:"logprobs,omitzero"`
	EnableEnhancedCivicAnswers bool         `json:"enableEnhancedCivicAnswers,omitzero"`
	SpeechConfig               SpeechConfig `json:"speechConfig,omitzero"`
	// See https://ai.google.dev/gemini-api/docs/thinking#rest
	// This is frustrating: it must be present for thinking models to make it possible to disable thinking. It
	// must NOT be present for non-thinking models.
	ThinkingConfig  *ThinkingConfig `json:"thinkingConfig,omitzero"`
	MediaResolution MediaResolution `json:"mediaResolution,omitzero"`
	// ResponseJSONSchema is a JSON Schema document, an alternative to
	// [GenerationConfig.ResponseSchema]. It requires
	// [GenerationConfig.ResponseMimeType] and excludes
	// [GenerationConfig.ResponseSchema].
	ResponseJSONSchema       jsontext.Value           `json:"responseJsonSchema,omitzero"`
	ImageConfig              ImageConfig              `json:"imageConfig,omitzero"`
	AudioTranscriptionConfig AudioTranscriptionConfig `json:"audioTranscriptionConfig,omitzero"`
}

// SpeechConfig is documented at https://ai.google.dev/api/generate-content?hl=en#SpeechConfig
//
// generateContent requests and Live sessions share it.
type SpeechConfig struct {
	VoiceConfig VoiceConfig `json:"voiceConfig,omitzero"`
	// LanguageCode is the ISO 639-1 code of the synthesized speech.
	LanguageCode string `json:"languageCode,omitzero"`
	// MultiSpeakerVoiceConfig is mutually exclusive with [SpeechConfig.VoiceConfig].
	MultiSpeakerVoiceConfig *MultiSpeakerVoiceConfig `json:"multiSpeakerVoiceConfig,omitzero"`
	TextNormalization       TextNormalization        `json:"textNormalization,omitzero"`
}

// MultiSpeakerVoiceConfig is documented at https://ai.google.dev/api/generate-content#MultiSpeakerVoiceConfig
type MultiSpeakerVoiceConfig struct {
	// SpeakerVoiceConfigs holds one entry per speaker: two to ten for
	// generateContent, exactly two for a Live session.
	SpeakerVoiceConfigs []SpeakerVoiceConfig `json:"speakerVoiceConfigs,omitempty"`
}

// SpeakerVoiceConfig configures one speaker of a [MultiSpeakerVoiceConfig].
//
// Documented at https://ai.google.dev/api/generate-content#SpeakerVoiceConfig
type SpeakerVoiceConfig struct {
	// Speaker is the name the prompt uses to identify the speaker.
	Speaker     string      `json:"speaker,omitempty"`
	VoiceConfig VoiceConfig `json:"voiceConfig,omitzero"`
}

// VoiceConfig is documented at https://ai.google.dev/api/generate-content#VoiceConfig
//
// [VoiceConfig.Voice], [VoiceConfig.PrebuiltVoiceConfig] and
// [VoiceConfig.ReplicatedVoiceConfig] are a union: set at most one of them.
type VoiceConfig struct {
	// Voice is the speaker identifier for synthesis.
	Voice                 string                 `json:"voice,omitempty"`
	PrebuiltVoiceConfig   PrebuiltVoiceConfig    `json:"prebuiltVoiceConfig,omitzero"`
	ReplicatedVoiceConfig *ReplicatedVoiceConfig `json:"replicatedVoiceConfig,omitzero"`
}

// PrebuiltVoiceConfig is documented at https://ai.google.dev/api/generate-content#PrebuiltVoiceConfig
type PrebuiltVoiceConfig struct {
	VoiceName string `json:"voiceName"`
}

// ReplicatedVoiceConfig is a clone of a user's voice.
//
// Source: go-genai types.go v1.80.0, absent from the Gemini API reference.
type ReplicatedVoiceConfig struct {
	// MIMEType is "audio/wav": 16-bit signed little-endian wav data at 24kHz.
	MIMEType string `json:"mimeType,omitempty"`
	// VoiceSampleAudio is the audio sample of the cloned voice.
	VoiceSampleAudio []byte `json:"voiceSampleAudio,omitempty"`
	// ConsentAudio is recorded consent, in the same format as
	// [ReplicatedVoiceConfig.VoiceSampleAudio].
	ConsentAudio []byte `json:"consentAudio,omitempty"`
	// VoiceConsentSignature is a server signature for an earlier
	// [ReplicatedVoiceConfig.ConsentAudio]. When set, the server verifies it
	// instead of [ReplicatedVoiceConfig.ConsentAudio].
	VoiceConsentSignature *VoiceConsentSignature `json:"voiceConsentSignature,omitzero"`
}

// VoiceConsentSignature is the signature of a verified consent audio.
//
// Source: go-genai types.go v1.80.0, absent from the Gemini API reference.
type VoiceConsentSignature struct {
	Signature string `json:"signature,omitempty"`
}

// TextNormalization controls text normalization before speech synthesis.
type TextNormalization string

// [TextNormalization] values.
const (
	// TextNormalizationAuto decides from the model and speech mode.
	TextNormalizationAuto TextNormalization = "AUTO"
	// TextNormalizationDisabled is for pre-normalized or phonetic input.
	TextNormalizationDisabled TextNormalization = "DISABLED"
	// TextNormalizationEnabled normalizes numbers, currencies, dates and units.
	TextNormalizationEnabled TextNormalization = "ENABLED"
	// TextNormalizationUnspecified defaults to [TextNormalizationAuto].
	TextNormalizationUnspecified TextNormalization = "TEXT_NORMALIZATION_UNSPECIFIED"
)

// ImageConfig is documented at https://ai.google.dev/api/generate-content?hl=en#ImageConfig
//
// The Gemini Developer API rejects personGeneration, prominentPeople,
// outputMimeType, outputCompressionQuality and imageOutputOptions, so they are
// not modeled.
type ImageConfig struct {
	// AspectRatio is one of "1:1", "2:3", "3:2", "3:4", "4:3", "9:16", "16:9" or "21:9".
	AspectRatio string `json:"aspectRatio,omitzero"`
	// ImageSize is one of "1K", "2K" or "4K". The server defaults to "1K".
	ImageSize string `json:"imageSize,omitzero"`
}

// AudioTranscriptionConfig configures speech recognition of the audio input.
//
// The deprecated languageAuto, languageHints and adaptationPhrases fields are
// not modeled.
type AudioTranscriptionConfig struct {
	// LanguageCodes are BCP-47 hints. Omission detects the language.
	LanguageCodes []string `json:"languageCodes,omitzero"`
	// CustomVocabulary biases recognition toward these phrases.
	CustomVocabulary []string `json:"customVocabulary,omitzero"`
	// Diarization and WordTimestamp are pointers because omission uses the
	// server default. Both are incompatible with [AudioTranscriptionModeSmart].
	Diarization   *bool                  `json:"diarization,omitzero"`
	WordTimestamp *bool                  `json:"wordTimestamp,omitzero"`
	Mode          AudioTranscriptionMode `json:"mode,omitzero"`
	// SourceText is the text to edit with voice instructions in
	// [AudioTranscriptionModeSmart]; the candidate then holds its replacement.
	SourceText string `json:"sourceText,omitzero"`
}

// AudioTranscriptionMode selects verbatim or cleaned-up transcription.
type AudioTranscriptionMode string

// [AudioTranscriptionMode] values.
const (
	// AudioTranscriptionModeSmart removes disfluencies and formats the text.
	AudioTranscriptionModeSmart AudioTranscriptionMode = "SMART"
	// AudioTranscriptionModeUnspecified defaults to [AudioTranscriptionModeVerbatim].
	AudioTranscriptionModeUnspecified AudioTranscriptionMode = "MODE_UNSPECIFIED"
	// AudioTranscriptionModeVerbatim transcribes the audio as spoken.
	AudioTranscriptionModeVerbatim AudioTranscriptionMode = "VERBATIM"
)

// ServiceTier is the pricing and performance tier of a request, sourced from
// go-genai types.go. The values are lowercase on the wire.
type ServiceTier string

// [ServiceTier] values.
const (
	ServiceTierFlex        ServiceTier = "flex"
	ServiceTierPriority    ServiceTier = "priority"
	ServiceTierStandard    ServiceTier = "standard"
	ServiceTierUnspecified ServiceTier = "unspecified"
)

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
			doc, err := generatedDoc(part.InlineData.MimeType, part.InlineData.Data)
			if err != nil {
				return &internal.BadError{Err: err}
			}
			r := genai.Reply{Doc: doc}
			addThoughtSignature(part, &r)
			out.Replies = append(out.Replies, r)
			continue
		}
		if part.FileData.MimeType != "" {
			ext, err := internal.ExtByMime(part.FileData.MimeType)
			if err != nil {
				return &internal.BadError{Err: err}
			}
			r := genai.Reply{Doc: genai.Doc{Filename: "content" + ext, URL: part.FileData.FileURI}}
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

// isL16 tells whether a MIME type is raw audio samples without a container.
func isL16(mimeType string) bool {
	t, _, _ := strings.Cut(mimeType, ";")
	return strings.EqualFold(strings.TrimSpace(t), "audio/l16")
}

// generatedDoc returns the document for generated content.
//
// Speech models return audio/l16 from a stream, and some of them always do.
// Only its type has the sample rate, which a document cannot keep, so the
// samples become a WAV. They are little-endian, unlike what RFC 2586 specifies:
// observed on 2027-01-01 with gemini-3.1-flash-tts-preview.
func generatedDoc(mimeType string, data []byte) (genai.Doc, error) {
	if !isL16(mimeType) {
		ext, err := internal.ExtByMime(mimeType)
		if err != nil {
			return genai.Doc{}, err
		}
		return genai.Doc{Filename: "content" + ext, Src: &bb.BytesBuffer{D: data}}, nil
	}
	_, params, err := mime.ParseMediaType(mimeType)
	if err != nil {
		return genai.Doc{}, fmt.Errorf("invalid mime type %q: %w", mimeType, err)
	}
	rate, err := strconv.Atoi(params["rate"])
	if err != nil {
		return genai.Doc{}, fmt.Errorf("invalid sample rate in mime type %q: %w", mimeType, err)
	}
	channels := 1
	if c := params["channels"]; c != "" {
		if channels, err = strconv.Atoi(c); err != nil {
			return genai.Doc{}, fmt.Errorf("invalid channel count in mime type %q: %w", mimeType, err)
		}
	}
	wav, err := internal.EncodePCM16WAV(data, rate, channels)
	if err != nil {
		return genai.Doc{}, fmt.Errorf("mime type %q: %w", mimeType, err)
	}
	return genai.Doc{Filename: "content.wav", Src: &bb.BytesBuffer{D: wav}}, nil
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
	FileData            FileData            `json:"fileData,omitzero"` // Uploaded with /upload/v1beta/files. Files are deleted after 2 days.
	ExecutableCode      ExecutableCode      `json:"executableCode,omitzero"`
	CodeExecutionResult CodeExecutionResult `json:"codeExecutionResult,omitzero"`

	// Union:
	VideoMetadata VideoMetadata `json:"videoMetadata,omitzero"`
}

// TODO: Map Part.ExecutableCode and Part.CodeExecutionResult to genai types.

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
	// Invalid UTF-8 becomes U+FFFD; strconv quoting would emit \x escapes,
	// which are not JSON.
	v, _ := jsontext.AppendQuote(nil, in.Result)
	f.Response = StructValue{"response": v}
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
	FPS         float64  `json:"fps,omitzero"` // Default: 1.0, range ]0, 24]
	// ContentLayers defaults to [VideoContentLayerFrames] and
	// [VideoContentLayerAudio].
	ContentLayers []VideoContentLayer `json:"contentLayers,omitzero"`
}

// VideoContentLayer is a layer extracted from a video.
//
// Source: VideoMetadataContentLayer in go-genai types.go v1.80.0.
type VideoContentLayer string

// [VideoContentLayer] values.
const (
	VideoContentLayerAudio       VideoContentLayer = "AUDIO"
	VideoContentLayerFrames      VideoContentLayer = "FRAMES"
	VideoContentLayerTranscript  VideoContentLayer = "TRANSCRIPT"
	VideoContentLayerUnspecified VideoContentLayer = "CONTENT_LAYER_UNSPECIFIED"
)

// DocumentMetadata configures the preprocessing of an inline or file document.
//
// Source: go-genai types.go v1.80.0, absent from the Gemini API reference.
type DocumentMetadata struct {
	// StartPage and EndPage are 1-indexed and inclusive; 0 means unset.
	StartPage int32 `json:"startPage,omitzero"`
	EndPage   int32 `json:"endPage,omitzero"`
	// ContentLayers defaults to [DocumentContentLayerPageImage].
	ContentLayers []DocumentContentLayer `json:"contentLayers,omitzero"`
}

// DocumentContentLayer is a layer extracted from a document.
//
// Source: DocumentMetadataContentLayer in go-genai types.go v1.80.0.
type DocumentContentLayer string

// [DocumentContentLayer] values.
const (
	DocumentContentLayerPageImage   DocumentContentLayer = "PAGE_IMAGE"
	DocumentContentLayerPageText    DocumentContentLayer = "PAGE_TEXT"
	DocumentContentLayerUnspecified DocumentContentLayer = "CONTENT_LAYER_UNSPECIFIED"
)

// SpreadsheetMetadata configures the preprocessing of an inline or file
// spreadsheet.
//
// Source: go-genai types.go v1.80.0, absent from the Gemini API reference.
type SpreadsheetMetadata struct {
	// VisibleCells is an A1 range, e.g. "A1:D10". It defaults to the occupied
	// area.
	VisibleCells string `json:"visibleCells,omitzero"`
	// SheetIndex is 1-indexed in workbook order; 0 extracts every sheet.
	SheetIndex int32 `json:"sheetIndex,omitzero"`
	// ContentLayers defaults to [SpreadsheetContentLayerData] and
	// [SpreadsheetContentLayerFormulas].
	ContentLayers []SpreadsheetContentLayer `json:"contentLayers,omitzero"`
}

// SpreadsheetContentLayer is a layer extracted from a spreadsheet.
//
// Source: SpreadsheetMetadataContentLayer in go-genai types.go v1.80.0.
type SpreadsheetContentLayer string

// [SpreadsheetContentLayer] values.
const (
	SpreadsheetContentLayerData        SpreadsheetContentLayer = "DATA"
	SpreadsheetContentLayerFormulas    SpreadsheetContentLayer = "FORMULAS"
	SpreadsheetContentLayerUnspecified SpreadsheetContentLayer = "CONTENT_LAYER_UNSPECIFIED"
	SpreadsheetContentLayerVisual      SpreadsheetContentLayer = "VISUAL"
)

// AudioMetadata clips an inline or file audio.
//
// StartOffset and EndOffset are proto durations encoded as JSON strings, e.g.
// "1.5s", relative to the start of the audio.
//
// Source: go-genai types.go v1.80.0, absent from the Gemini API reference.
type AudioMetadata struct {
	StartOffset string `json:"startOffset,omitzero"`
	EndOffset   string `json:"endOffset,omitzero"`
}

// MediaProcessing selects how the model processes video media.
//
// Source: go-genai types.go v1.80.0, absent from the Gemini API reference.
type MediaProcessing string

// [MediaProcessing] values.
const (
	// MediaProcessingAgentic lets the model decide which frames to extract.
	MediaProcessingAgentic MediaProcessing = "AGENTIC"
	// MediaProcessingStatic extracts frames at a fixed rate and places them all in context.
	MediaProcessingStatic MediaProcessing = "STATIC"
	// MediaProcessingUnspecified uses the model default.
	MediaProcessingUnspecified MediaProcessing = "MEDIA_PROCESSING_UNSPECIFIED"
)

// PartMediaResolution is documented at https://ai.google.dev/api/caching#MediaResolution
type PartMediaResolution struct {
	Level PartMediaResolutionLevel `json:"level,omitzero"`
	// NumTokens is the sequence length of the media tokenization; 0 means unset.
	NumTokens int32 `json:"numTokens,omitzero"`
}

// PartMediaResolutionLevel is the tokenization quality of one media part.
//
// Source: go-genai types.go v1.80.0.
type PartMediaResolutionLevel string

// [PartMediaResolutionLevel] values.
const (
	PartMediaResolutionLevelHigh        PartMediaResolutionLevel = "MEDIA_RESOLUTION_HIGH"
	PartMediaResolutionLevelLow         PartMediaResolutionLevel = "MEDIA_RESOLUTION_LOW"
	PartMediaResolutionLevelMedium      PartMediaResolutionLevel = "MEDIA_RESOLUTION_MEDIUM"
	PartMediaResolutionLevelUltraHigh   PartMediaResolutionLevel = "MEDIA_RESOLUTION_ULTRA_HIGH"
	PartMediaResolutionLevelUnspecified PartMediaResolutionLevel = "MEDIA_RESOLUTION_UNSPECIFIED"
)

// ThinkingConfig is documented at https://ai.google.dev/api/generate-content?hl=en#ThinkingConfig
// See https://ai.google.dev/gemini-api/docs/thinking#rest
type ThinkingConfig struct {
	ThinkingLevel   ThinkingLevel `json:"thinkingLevel,omitzero"`
	ThinkingBudget  *int64        `json:"thinkingBudget,omitzero"`
	IncludeThoughts bool          `json:"includeThoughts,omitzero"`
}

// ChatResponse is documented at https://ai.google.dev/api/generate-content?hl=en#v1beta.GenerateContentResponse
type ChatResponse struct {
	Candidates []ResponseCandidate `json:"candidates"`
	// PromptFeedback is only set on the first stream chunk, when the prompt was
	// blocked and no candidate was generated.
	PromptFeedback PromptFeedback `json:"promptFeedback,omitzero"`
	UsageMetadata  UsageMetadata  `json:"usageMetadata"`
	ModelVersion   string         `json:"modelVersion"`
	ResponseID     string         `json:"responseId"`
	ModelStatus    ModelStatus    `json:"modelStatus,omitzero"`
}

// ToResult converts the response to a [genai.Result].
func (c *ChatResponse) ToResult() (genai.Result, error) {
	out := genai.Result{}
	c.UsageMetadata.To(&out.Usage)
	if err := c.PromptFeedback.blocked(); err != nil {
		return out, err
	}
	if len(c.Candidates) != 1 {
		return out, fmt.Errorf("unexpected number of candidates; expected 1, got %d", len(c.Candidates))
	}
	// go-genai's continuation protocol: a checkpoint carrying a continuation
	// token may have an empty finish reason.
	if f := c.Candidates[0].FinishReason; f != "" {
		// Gemini is the only one returning uppercase so convert down for compatibility.
		out.Usage.FinishReason = f.ToFinishReason()
	}
	err := c.Candidates[0].To(&out.Message)
	lieToolCalls(&out)
	// It'd be nice to have citation support, but it's only filled with
	// https://ai.google.dev/api/semantic-retrieval/question-answering and the likes and as of June 2025, it
	// only works in English (!)

	out.Logprobs = c.Candidates[0].LogprobsResult.To()
	return out, err
}

// continuationToken returns the token to resume generation with, or nil to
// stop. sent is the token the request was sent with: a response that repeats
// it would loop without progress. A finish reason that is not resumable
// stops, including [FinishMaxTokens] with a token. c holds exactly one candidate, as [ChatResponse.ToResult]
// requires; a blocked prompt has none.
func (c *ChatResponse) continuationToken(sent []byte) []byte {
	cand := &c.Candidates[0]
	if !cand.FinishReason.resumable() {
		return nil
	}
	if len(cand.ContinuationToken) == 0 || bytes.Equal(cand.ContinuationToken, sent) {
		return nil
	}
	return cand.ContinuationToken
}

// lieToolCalls reports [genai.FinishedToolCalls] instead of
// [genai.FinishedStop] when the reply calls a tool, for the benefit of
// everyone.
func lieToolCalls(r *genai.Result) {
	if r.Usage.FinishReason == genai.FinishedStop && slices.ContainsFunc(r.Replies, func(r genai.Reply) bool { return !r.ToolCall.IsZero() }) {
		r.Usage.FinishReason = genai.FinishedToolCalls
	}
}

// ResponseCandidate is described at https://ai.google.dev/api/generate-content?hl=en#v1beta.Candidate
//
// It is essentially a "Message". Streamed chunks carry the same shape.
type ResponseCandidate struct {
	Content       Content      `json:"content"`
	FinishReason  FinishReason `json:"finishReason"`
	FinishMessage string       `json:"finishMessage,omitzero"` // Newer models with thinking return this
	// SafetyRatings holds at most one rating per category.
	SafetyRatings    []SafetyRating   `json:"safetyRatings,omitzero"`
	CitationMetadata CitationMetadata `json:"citationMetadata,omitzero"`
	TokenCount       int64            `json:"tokenCount,omitzero"`
	// GroundingAttributions is documented in the REST reference but absent from
	// the official Go SDK.
	GroundingAttributions []GroundingAttribution `json:"groundingAttributions,omitzero"`
	GroundingMetadata     GroundingMetadata      `json:"groundingMetadata,omitzero"`
	UrlContextMetadata    UrlContextMetadata     `json:"urlContextMetadata,omitzero"`
	AvgLogprobs           float64                `json:"avgLogprobs,omitzero"`
	LogprobsResult        LogprobsResult         `json:"logprobsResult,omitzero"`
	Index                 int64                  `json:"index,omitzero"`
	// ContinuationToken is an opaque token to resume generation with
	// [ChatRequest.ContinuationToken] when [FinishReason] is [FinishContinuation].
	// Gemini 4 models also return it on [FinishMaxTokens].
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

// Safety and citation types.

// SafetyRating is documented at https://ai.google.dev/api/generate-content?hl=en#v1beta.SafetyRating
//
// [SafetyRating.OverwrittenThreshold], [SafetyRating.ProbabilityScore],
// [SafetyRating.Severity] and [SafetyRating.SeverityScore] are documented as
// unsupported by the Gemini Developer API.
type SafetyRating struct {
	Category             HarmCategory       `json:"category,omitzero"`
	Probability          HarmProbability    `json:"probability,omitzero"`
	Blocked              bool               `json:"blocked,omitzero"`
	OverwrittenThreshold HarmBlockThreshold `json:"overwrittenThreshold,omitzero"`
	ProbabilityScore     float64            `json:"probabilityScore,omitzero"`
	Severity             HarmSeverity       `json:"severity,omitzero"`
	SeverityScore        float64            `json:"severityScore,omitzero"`
}

// HarmProbability is documented at https://ai.google.dev/api/generate-content?hl=en#HarmProbability
type HarmProbability string

// [HarmProbability] values.
const (
	HarmProbabilityHigh        HarmProbability = "HIGH"
	HarmProbabilityLow         HarmProbability = "LOW"
	HarmProbabilityMedium      HarmProbability = "MEDIUM"
	HarmProbabilityNegligible  HarmProbability = "NEGLIGIBLE"
	HarmProbabilityUnspecified HarmProbability = "HARM_PROBABILITY_UNSPECIFIED"
)

// HarmSeverity is the severity of a [SafetyRating]. It is documented as
// unsupported by the Gemini Developer API.
type HarmSeverity string

// [HarmSeverity] values.
const (
	HarmSeverityHigh        HarmSeverity = "HARM_SEVERITY_HIGH"
	HarmSeverityLow         HarmSeverity = "HARM_SEVERITY_LOW"
	HarmSeverityMedium      HarmSeverity = "HARM_SEVERITY_MEDIUM"
	HarmSeverityNegligible  HarmSeverity = "HARM_SEVERITY_NEGLIGIBLE"
	HarmSeverityUnspecified HarmSeverity = "HARM_SEVERITY_UNSPECIFIED"
)

// PromptFeedback is documented at https://ai.google.dev/api/generate-content?hl=en#PromptFeedback
type PromptFeedback struct {
	BlockReason BlockedReason `json:"blockReason,omitzero"`
	// BlockReasonMessage is documented as unsupported by the Gemini Developer API.
	BlockReasonMessage string `json:"blockReasonMessage,omitzero"`
	// SafetyRatings holds one rating per category.
	SafetyRatings []SafetyRating `json:"safetyRatings,omitzero"`
}

// blocked returns an error naming the block reason and message when the
// prompt was blocked, nil otherwise.
func (p *PromptFeedback) blocked() error {
	if p.BlockReason == "" {
		return nil
	}
	if p.BlockReasonMessage != "" {
		return fmt.Errorf("prompt blocked: %s: %s", p.BlockReason, p.BlockReasonMessage)
	}
	return fmt.Errorf("prompt blocked: %s", p.BlockReason)
}

// BlockedReason is documented at https://ai.google.dev/api/generate-content?hl=en#BlockReason
type BlockedReason string

// [BlockedReason] values. [BlockedReasonJailbreak] and [BlockedReasonModelArmor]
// are documented as unsupported by the Gemini Developer API.
const (
	BlockedReasonBlocklist         BlockedReason = "BLOCKLIST"
	BlockedReasonImageSafety       BlockedReason = "IMAGE_SAFETY"
	BlockedReasonJailbreak         BlockedReason = "JAILBREAK"
	BlockedReasonModelArmor        BlockedReason = "MODEL_ARMOR"
	BlockedReasonOther             BlockedReason = "OTHER"
	BlockedReasonProhibitedContent BlockedReason = "PROHIBITED_CONTENT"
	BlockedReasonSafety            BlockedReason = "SAFETY"
	BlockedReasonUnspecified       BlockedReason = "BLOCKED_REASON_UNSPECIFIED"
)

// CitationMetadata is documented at https://ai.google.dev/api/generate-content?hl=en#v1beta.CitationMetadata
type CitationMetadata struct {
	CitationSources []CitationSource `json:"citationSources,omitzero"`
}

// CitationSource is documented at https://ai.google.dev/api/generate-content?hl=en#CitationSource
type CitationSource struct {
	StartIndex int64  `json:"startIndex,omitzero"`
	EndIndex   int64  `json:"endIndex,omitzero"`
	URI        string `json:"uri,omitzero"`
	License    string `json:"license,omitzero"`
}

// GroundingAttribution is documented at https://ai.google.dev/api/generate-content?hl=en#GroundingAttribution
type GroundingAttribution struct {
	SourceID AttributionSourceID `json:"sourceId,omitzero"`
	Content  Content             `json:"content,omitzero"`
}

// AttributionSourceID is documented at https://ai.google.dev/api/generate-content?hl=en#AttributionSourceId
//
// Exactly one field is set.
type AttributionSourceID struct {
	GroundingPassage       GroundingPassageID     `json:"groundingPassage,omitzero"`
	SemanticRetrieverChunk SemanticRetrieverChunk `json:"semanticRetrieverChunk,omitzero"`
}

// GroundingPassageID is documented at https://ai.google.dev/api/generate-content?hl=en#GroundingPassageId
type GroundingPassageID struct {
	PassageID string `json:"passageId,omitzero"`
	PartIndex int64  `json:"partIndex,omitzero"`
}

// SemanticRetrieverChunk is documented at https://ai.google.dev/api/generate-content?hl=en#SemanticRetrieverChunk
type SemanticRetrieverChunk struct {
	Source string `json:"source,omitzero"`
	Chunk  string `json:"chunk,omitzero"`
}

// ModelStatus is the stage of the model that served the request.
type ModelStatus struct {
	Message    string     `json:"message,omitzero"`
	ModelStage ModelStage `json:"modelStage,omitzero"`
	// RetirementTime is when the model is retired.
	RetirementTime time.Time `json:"retirementTime,omitzero"`
}

// ModelStage is the lifecycle stage of a model.
type ModelStage string

// [ModelStage] values.
const (
	ModelStageDeprecated           ModelStage = "DEPRECATED"
	ModelStageExperimental         ModelStage = "EXPERIMENTAL"
	ModelStageLegacy               ModelStage = "LEGACY"
	ModelStagePreview              ModelStage = "PREVIEW"
	ModelStageRetired              ModelStage = "RETIRED"
	ModelStageStable               ModelStage = "STABLE"
	ModelStageUnspecified          ModelStage = "MODEL_STAGE_UNSPECIFIED"
	ModelStageUnstableExperimental ModelStage = "UNSTABLE_EXPERIMENTAL"
)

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
//
// It is empty while the candidate is still being generated.
type FinishReason string

// ToFinishReason converts to a [genai.FinishReason].
//
// [genai.FinishReason] accepts custom values: reasons that report an aborted
// generation without a well-known equivalent (malformed or unexpected tool
// calls, a missing thought signature, a missing image, ...) return their
// lowercased native value instead of being disguised as [genai.FinishedStop].
func (f FinishReason) ToFinishReason() genai.FinishReason {
	switch f {
	case FinishStop:
		return genai.FinishedStop
	case FinishMaxTokens:
		return genai.FinishedLength
	case FinishContinuation:
		// Same convention as Anthropic's pause_turn: resend to continue.
		return genai.Pending
	case FinishBlocklist, FinishEscalation, FinishImageProhibitedContent, FinishImageRecitation, FinishImageSafety,
		FinishLanguage, FinishModelArmor, FinishProhibitedContent, FinishPupLimitedDisabled, FinishRecitation,
		FinishSafety, FinishSPII:
		// A policy, recitation or language filter stopped the reply. The native
		// value is in the raw response.
		return genai.FinishedContentFilter
	case FinishImageOther, FinishMalformed, FinishMalformedResponse, FinishMissingThoughtSignature, FinishNoImage,
		FinishOther, FinishTooManyToolCalls, FinishUnexpectedToolCall, FinishUnspecified:
		return genai.FinishReason(strings.ToLower(string(f)))
	default:
		if !internal.BeLenient {
			panic(f)
		}
		return genai.FinishReason(strings.ToLower(string(f)))
	}
}

// resumable reports whether a candidate with finish reason f and a
// continuation token can be resumed: the server marks a checkpoint with an
// empty or unspecified reason and the per-request decode limit with
// [FinishContinuation].
func (f FinishReason) resumable() bool {
	return f == "" || f == FinishUnspecified || f == FinishContinuation
}

// [FinishReason] values.
const (
	// FinishBlocklist means token generation stopped because the content contains forbidden terms.
	FinishBlocklist FinishReason = "BLOCKLIST"
	// FinishContinuation means the reply reached the server's per-request
	// decode limit before completion. Resend the request with
	// [ResponseCandidate.ContinuationToken] to continue.
	FinishContinuation FinishReason = "CONTINUATION"
	// FinishEscalation means an escalation rule filtered the request.
	FinishEscalation FinishReason = "ESCALATION"
	// FinishImageOther means image generation stopped for another reason.
	FinishImageOther FinishReason = "IMAGE_OTHER"
	// FinishImageProhibitedContent means the generated image may contain prohibited content.
	FinishImageProhibitedContent FinishReason = "IMAGE_PROHIBITED_CONTENT"
	// FinishImageRecitation means the generated image may be a recitation from a source.
	FinishImageRecitation FinishReason = "IMAGE_RECITATION"
	// FinishImageSafety means token generation stopped because generated images contain safety violations.
	FinishImageSafety FinishReason = "IMAGE_SAFETY"
	// FinishLanguage means the response candidate content was flagged for using an unsupported language.
	FinishLanguage FinishReason = "LANGUAGE"
	// FinishMalformed means the function call generated by the model is invalid.
	FinishMalformed FinishReason = "MALFORMED_FUNCTION_CALL"
	// FinishMalformedResponse means the response was malformed.
	FinishMalformedResponse FinishReason = "MALFORMED_RESPONSE"
	// FinishMaxTokens means the maximum number of tokens as specified in the request was reached.
	FinishMaxTokens FinishReason = "MAX_TOKENS"
	// FinishMissingThoughtSignature means the request lacks at least one thought signature.
	FinishMissingThoughtSignature FinishReason = "MISSING_THOUGHT_SIGNATURE"
	// FinishModelArmor means Model Armor blocked the response. It is documented
	// as unsupported by the Gemini Developer API.
	FinishModelArmor FinishReason = "MODEL_ARMOR"
	// FinishNoImage means the model was expected to generate an image but did not.
	FinishNoImage FinishReason = "NO_IMAGE"
	// FinishOther is an unknown reason.
	FinishOther FinishReason = "OTHER"
	// FinishProhibitedContent means token generation stopped for potentially containing prohibited content.
	FinishProhibitedContent FinishReason = "PROHIBITED_CONTENT"
	// FinishPupLimitedDisabled means the account is limited or disabled for
	// Prohibited Use Policy violations.
	FinishPupLimitedDisabled FinishReason = "PUP_LIMITED_DISABLED"
	// FinishRecitation means the response candidate content was flagged for recitation reasons.
	FinishRecitation FinishReason = "RECITATION"
	// FinishSPII means token generation stopped because the content potentially contains Sensitive Personally Identifiable Information.
	FinishSPII FinishReason = "SPII"
	// FinishSafety means the response candidate content was flagged for safety reasons.
	FinishSafety FinishReason = "SAFETY"
	// FinishStop is the natural stop point of the model or provided stop sequence.
	FinishStop FinishReason = "STOP"
	// FinishTooManyToolCalls means the server-side tool loop stopped before the
	// model returned a final answer.
	FinishTooManyToolCalls FinishReason = "TOO_MANY_TOOL_CALLS"
	// FinishUnexpectedToolCall means the model called a function that is not
	// declared or while function calling is disabled.
	FinishUnexpectedToolCall FinishReason = "UNEXPECTED_TOOL_CALL"
	// FinishUnspecified is the unset enum value.
	FinishUnspecified FinishReason = "FINISH_REASON_UNSPECIFIED"
)

// Usage types.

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
	ServiceTier                ServiceTier          `json:"serviceTier,omitzero"`
	// TrafficType is documented as unsupported by the Gemini Developer API.
	TrafficType TrafficType `json:"trafficType,omitzero"`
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

// TrafficType is the quota a request was billed against.
type TrafficType string

// [TrafficType] values.
const (
	TrafficTypeOnDemand              TrafficType = "ON_DEMAND"
	TrafficTypeOnDemandFlex          TrafficType = "ON_DEMAND_FLEX"
	TrafficTypeOnDemandOffpeak       TrafficType = "ON_DEMAND_OFFPEAK"
	TrafficTypeOnDemandPriority      TrafficType = "ON_DEMAND_PRIORITY"
	TrafficTypeProvisionedThroughput TrafficType = "PROVISIONED_THROUGHPUT"
	TrafficTypeUnspecified           TrafficType = "TRAFFIC_TYPE_UNSPECIFIED"
)

// ModalityTokenCount is documented at
// https://ai.google.dev/api/generate-content?hl=en#v1beta.ModalityTokenCount
//
// generateContent responses and Live sessions share it.
type ModalityTokenCount struct {
	Modality   MediaModality `json:"modality"`
	TokenCount int64         `json:"tokenCount"`
}

// MediaModality is documented at https://ai.google.dev/api/generate-content#Modality
//
// It is the modality of an input or output token count; [Modality] is the
// requested response modality.
type MediaModality string

// [MediaModality] values.
const (
	MediaModalityAudio       MediaModality = "AUDIO"
	MediaModalityDocument    MediaModality = "DOCUMENT"
	MediaModalityImage       MediaModality = "IMAGE"
	MediaModalityText        MediaModality = "TEXT"
	MediaModalityUnspecified MediaModality = "MODALITY_UNSPECIFIED"
	MediaModalityVideo       MediaModality = "VIDEO"
)

// Streaming types.

// ChatStreamChunkResponse is one streamed GenerateContentResponse. It has the
// wire shape of [ChatResponse].
type ChatStreamChunkResponse ChatResponse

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

// ImageInstance is one predict instance.
//
// Source: generateImagesParametersToVertex in go-genai models.go v1.80.0; the
// Gemini Developer API predict endpoint has no reference page.
type ImageInstance struct {
	Prompt string `json:"prompt"`
	Image  Image  `json:"image,omitzero"`
}

// Image is the predict wire encoding of go-genai's Image.
//
// Source: imageToVertex in go-genai models.go v1.80.0. The Gemini Developer API
// does not read Cloud Storage, so gcsUri is not modeled.
type Image struct {
	BytesBase64Encoded []byte `json:"bytesBase64Encoded,omitzero"`
	MimeType           string `json:"mimeType,omitzero"`
}

// TODO: two tags differ from go-genai v1.80.0 generateImagesConfigToVertex
// (models.go): IncludeRAIReason sends "includeRAIReason" where upstream writes
// "includeRaiReason", and SampleImageSize sends "SampleImageSize" where
// upstream writes "sampleImageSize". The first is sent on every image request
// and appears in the bad_apiKey_image recordings, so fixing it needs those
// recordings refreshed with RECORD=failure_only after deleting them. Then
// re-source the remaining fields from the same converter.

// ImageParameters is the predict request's parameters for images and videos.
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
//
// Source: generateImagesResponseFromVertex in go-genai models.go v1.80.0.
type ImageResponse struct {
	Predictions []GeneratedImage `json:"predictions"`
}

// GeneratedImage is the predict wire encoding of go-genai's GeneratedImage: the
// [Image] fields are inlined next to the safety fields.
//
// Source: generatedImageFromVertex and safetyAttributesFromVertex in go-genai
// models.go v1.80.0.
type GeneratedImage struct {
	MimeType           string           `json:"mimeType"`
	SafetyAttributes   SafetyAttributes `json:"safetyAttributes"`
	BytesBase64Encoded []byte           `json:"bytesBase64Encoded"`
	// ContentType is "Positive Prompt" for the prompt safety attributes entry,
	// which carries no image.
	ContentType string `json:"contentType"`
	// RAIFilteredReason is set when the image was filtered out of the response.
	RAIFilteredReason string `json:"raiFilteredReason,omitzero"`
	// Prompt is the rewritten prompt when the prompt enhancer is enabled.
	Prompt string `json:"prompt,omitzero"`
}

// SafetyAttributes lists the Responsible AI categories of a [GeneratedImage] or
// of the prompt, and their scores.
//
// Source: go-genai types.go v1.80.0.
type SafetyAttributes struct {
	Categories []string  `json:"categories"`
	Scores     []float64 `json:"scores"`
}

// Operation types.

// Operation is documented at https://ai.google.dev/api/batch-mode#Operation
//
// Source: GenerateVideosOperation, UploadToFileSearchStoreOperation and
// ImportFileOperation in go-genai types.go v1.80.0.
type Operation struct {
	Name     string                    `json:"name"`
	Metadata map[string]jsontext.Value `json:"metadata"`
	Done     bool                      `json:"done"`
	// One of the following:
	Error    Status            `json:"error"`
	Response OperationResponse `json:"response"`
}

// OperationResponse is the result of a done [Operation]. Type selects the
// members that are set.
type OperationResponse struct {
	// Type is the protobuf type URL, e.g.
	// "type.googleapis.com/google.ai.generativelanguage.v1beta.PredictLongRunningResponse".
	Type string `json:"@type"`
	// GenerateVideoResponse is the video generation response.
	GenerateVideoResponse GenerateVideoResponse `json:"generateVideoResponse"`
	// DocumentName and Parent are the file search store upload and import
	// response.
	DocumentName string `json:"documentName,omitzero"`
	Parent       string `json:"parent,omitzero"`
	// MimeType and SizeBytes are returned by the upload but not modeled by
	// go-genai.
	MimeType  string `json:"mimeType,omitzero"`
	SizeBytes string `json:"sizeBytes,omitzero"`
}

// GenerateVideoResponse is the wire encoding of go-genai's
// GenerateVideosResponse.
//
// Source: generateVideosResponseFromMldev in go-genai operations.go v1.80.0.
type GenerateVideoResponse struct {
	GeneratedSamples []GeneratedVideo `json:"generatedSamples"`
	// RAIMediaFilteredCount is the number of videos filtered out by Responsible
	// AI policies.
	RAIMediaFilteredCount   int64    `json:"raiMediaFilteredCount"`
	RAIMediaFilteredReasons []string `json:"raiMediaFilteredReasons"`
}

// GeneratedVideo is one generated video.
//
// Source: go-genai types.go v1.80.0.
type GeneratedVideo struct {
	Video Video `json:"video"`
}

// Video is a generated video. The Gemini API returns a URI that requires the API
// key to download.
//
// Source: videoFromMldev in go-genai operations.go v1.80.0.
type Video struct {
	URI        string `json:"uri"`
	VideoBytes []byte `json:"encodedVideo,omitzero"`
	MimeType   string `json:"encoding,omitzero"` // e.g. "video/mp4"
}

// Status is documented at https://ai.google.dev/api/files#v1beta.Status
type Status struct {
	Code    int64         `json:"code"`
	Message string        `json:"message"`
	Details []ErrorDetail `json:"details"`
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

// CreateFileRequest is the metadata that starts a resumable file upload.
//
// Source: createFileParametersToMldev in go-genai files.go v1.80.0.
type CreateFileRequest struct {
	File CreateFileRequestFile `json:"file"`
}

// CreateFileRequestFile is the subset of File that [Client.FileUpload] sets.
//
// Source: File in go-genai types.go v1.80.0.
type CreateFileRequestFile struct {
	DisplayName string `json:"displayName"`
}

// UploadFileResponse is the response to the final request of a resumable file
// upload.
//
// Source: uploadFile in go-genai api_client.go v1.80.0.
type UploadFileResponse struct {
	File FileMetadata `json:"file"`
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

// CreateFileSearchStoreRequest is the body to create a file search store.
//
// Source: CreateFileSearchStoreConfig in go-genai types.go and
// createFileSearchStoreConfigToMldev in filesearchstores.go v1.80.0.
type CreateFileSearchStoreRequest struct {
	DisplayName string `json:"displayName"`
}

// UploadToFileSearchStoreRequest is the metadata that starts a resumable
// upload to a file search store.
//
// Source: UploadToFileSearchStoreConfig in go-genai types.go and
// uploadToFileSearchStoreConfigToMldev in filesearchstores.go v1.80.0.
type UploadToFileSearchStoreRequest struct {
	DisplayName string `json:"displayName,omitzero"`
}

// ImportFileRequest is the body to import an uploaded file into a file search
// store.
//
// Source: importFileParametersToMldev in go-genai filesearchstores.go v1.80.0.
type ImportFileRequest struct {
	FileName string `json:"fileName"`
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

// ListCachedContentsResponse is one page of cached contents.
//
// Source: go-genai types.go v1.80.0.
type ListCachedContentsResponse struct {
	CachedContents []CachedContent `json:"cachedContents"`
	NextPageToken  string          `json:"nextPageToken"`
}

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
//
// It encodes the protobuf JSON form, seconds with up to 9 fractional digits and
// an "s" suffix, e.g. "3600s" or "1.5s".
func (d *Duration) MarshalJSON() ([]byte, error) {
	v := time.Duration(*d)
	b := make([]byte, 0, 24)
	b = append(b, '"')
	u := uint64(v) //nolint:gosec // Two's complement; negated below when v is negative.
	if v < 0 {
		b = append(b, '-')
		u = -u
	}
	b = strconv.AppendUint(b, u/uint64(time.Second), 10)
	if ns := u % uint64(time.Second); ns != 0 {
		frac := strconv.AppendUint(nil, ns+uint64(time.Second), 10)
		b = append(b, '.')
		b = append(b, bytes.TrimRight(frac[1:], "0")...)
	}
	return append(b, 's', '"'), nil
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

// ErrorResponseError is the nested error in an error response and the terminal
// error frame of a Live session.
//
// Source: APIError in go-genai api_client.go v1.80.0.
type ErrorResponseError struct {
	Code    int64         `json:"code"` // 429
	Message string        `json:"message"`
	Status  string        `json:"status"` // "RESOURCE_EXHAUSTED"
	Details []ErrorDetail `json:"details"`
}

// ErrorDetail is one google.rpc error detail. Type selects the members that are
// set.
//
// go-genai leaves details untyped; the members follow
// https://github.com/googleapis/googleapis/blob/master/google/rpc/error_details.proto
type ErrorDetail struct {
	// Type is the protobuf type URL, e.g. "type.googleapis.com/google.rpc.ErrorInfo".
	Type string `json:"@type"`

	// "type.googleapis.com/google.rpc.ErrorInfo"
	Reason   string            `json:"reason"` // "API_KEY_INVALID"
	Domain   string            `json:"domain"` // "googleapis.com"
	Metadata map[string]string `json:"metadata"`

	// "type.googleapis.com/google.rpc.BadRequest"
	FieldViolations []FieldViolation `json:"fieldViolations"`

	// "type.googleapis.com/google.rpc.LocalizedMessage"
	Locale  string `json:"locale"`
	Message string `json:"message"`

	// "type.googleapis.com/google.rpc.QuotaFailure" and
	// "type.googleapis.com/google.rpc.PreconditionFailure"
	Violations []ErrorViolation `json:"violations"`

	// "type.googleapis.com/google.rpc.Help"
	Links []HelpLink `json:"links"`

	// "type.googleapis.com/google.rpc.RetryInfo"
	RetryDelay string `json:"retryDelay"` // "28s"

	// "type.googleapis.com/google.rpc.DebugInfo"
	StackEntries []string `json:"stackEntries,omitzero"`
	Detail       string   `json:"detail,omitzero"`

	// "type.googleapis.com/google.rpc.RequestInfo"
	RequestID   string `json:"requestId,omitzero"`
	ServingData string `json:"servingData,omitzero"`

	// "type.googleapis.com/google.rpc.ResourceInfo"
	ResourceType string `json:"resourceType,omitzero"`
	ResourceName string `json:"resourceName,omitzero"`
	Owner        string `json:"owner,omitzero"`
	Description  string `json:"description,omitzero"`
}

// FieldViolation is one invalid request field of a google.rpc.BadRequest.
type FieldViolation struct {
	Field            string           `json:"field"`
	Description      string           `json:"description"`
	Reason           string           `json:"reason,omitzero"`
	LocalizedMessage LocalizedMessage `json:"localizedMessage,omitzero"`
}

// LocalizedMessage is a google.rpc.LocalizedMessage.
type LocalizedMessage struct {
	Locale  string `json:"locale"`
	Message string `json:"message"`
}

// ErrorViolation is one violation of a google.rpc.QuotaFailure or a
// google.rpc.PreconditionFailure.
type ErrorViolation struct {
	// Subject and Description are set by both detail types.
	Subject     string `json:"subject,omitzero"`
	Description string `json:"description,omitzero"`

	// QuotaFailure only:
	APIService string `json:"apiService,omitzero"`
	// "generativelanguage.googleapis.com/generate_requests_per_model_per_day"
	// "generativelanguage.googleapis.com/generate_requests_per_model"
	// "generativelanguage.googleapis.com/generate_content_paid_tier_input_token_count"
	QuotaMetric string `json:"quotaMetric"`
	// "GenerateRequestsPerDayPerProjectPerModel"
	// "GenerateRequestsPerMinutePerProjectPerModel"
	// "GenerateContentPaidTierInputTokensPerModelPerMinute"
	QuotaID string `json:"quotaId"`
	// QuotaDimensions holds e.g. "location": "global" and "model": the model name.
	QuotaDimensions  map[string]string `json:"quotaDimensions"`
	QuotaValue       int64             `json:"quotaValue,omitzero,string"`
	FutureQuotaValue int64             `json:"futureQuotaValue,omitzero,string"`

	// PreconditionFailure only: the service-specific precondition type, e.g.
	// "TOS".
	Type string `json:"type,omitzero"`
}

// HelpLink is one link of a google.rpc.Help.
type HelpLink struct {
	Description string `json:"description"`
	URL         string `json:"url"`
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

// Validate checks for invalid fields.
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

// Validate checks for invalid fields.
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

// Validate checks for invalid fields.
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

// Validate checks for invalid fields.
func (t ThinkingLevel) Validate() error {
	switch t {
	case "", ThinkingLevelHigh, ThinkingLevelLow, ThinkingLevelMedium, ThinkingLevelMinimal, ThinkingLevelXHigh:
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
	// ThinkingLevelXHigh enables reasoning beyond [ThinkingLevelHigh] on models
	// that support it.
	ThinkingLevelXHigh ThinkingLevel = "xhigh"
)
