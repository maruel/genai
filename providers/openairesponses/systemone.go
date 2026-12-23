// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenAI decision requests, sourced from github.com/openai/openai-go v4.15.0
// commit f882c72175e6c8355af14516b8e72f4aa40a50bc, decision.go and shared/shared.go.

package openairesponses

import (
	"bytes"
	"encoding/base64"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal/decision"
)

// decisionModel is the only model that /v1/decisions supports.
//
// https://developers.openai.com/api/docs/guides/decisions
const decisionModel = "gpt-6-luna"

// SystemOneRequest is the native POST /v1/decisions request.
//
// The API also accepts plain strings for the input, message contents and
// instructions; this client always sends lists of parts.
type SystemOneRequest struct {
	Model              string              `json:"model"`
	Input              []DecisionItem      `json:"input"`
	Questions          []DecisionQuestion  `json:"questions"`
	PromptCacheKey     string              `json:"prompt_cache_key,omitzero"`
	PromptCacheOptions *PromptCacheOptions `json:"prompt_cache_options,omitzero"`
	SafetyIdentifier   string              `json:"safety_identifier,omitzero"`
}

// From converts shared decision input to one user message, preserving the
// fields it does not set. Questions and choices are sorted by name.
//
// JSON content in the state and instructions is sent as [DecisionPartJSON] when
// the API accepts it: an object or an array of objects, within the documented
// 32 levels, 10,000 values and 256 KiB. Other JSON content, and JSON criteria,
// are sent as their JSON text. The API has no field for noul criteria, so they
// follow the instructions as text parts. Docs accepts inline images, read with a
// 10 MiB bound each.
func (r *SystemOneRequest) From(in *genai.SystemOneRequest) error {
	const maxDocBytes = 10 * 1024 * 1024
	state, docs, err := in.ReadState(maxDocBytes)
	if err != nil {
		return err
	}
	parts := make([]DecisionPart, 1, len(docs)+1)
	if err := parts[0].from(state); err != nil {
		return fmt.Errorf("state: %w", err)
	}
	for i := range docs {
		if mt := docs[i].MIMEType(); !strings.HasPrefix(mt, "image/") {
			return fmt.Errorf("document #%d: unsupported document type %q", i, mt)
		}
		mt, data, err := docs[i].Read(maxDocBytes)
		if err != nil {
			return fmt.Errorf("document #%d: %w", i, err)
		}
		parts = append(parts, DecisionPart{Type: DecisionPartImage, ImageURL: "data:" + mt + ";base64," + base64.StdEncoding.EncodeToString(data)})
	}
	qs := make([]DecisionQuestion, 0, len(in.Questions))
	for _, name := range slices.Sorted(maps.Keys(in.Questions)) {
		q := DecisionQuestion{Name: name}
		if err := q.from(in.Questions[name]); err != nil {
			return fmt.Errorf("question %q: %w", name, err)
		}
		qs = append(qs, q)
	}
	r.Input = []DecisionItem{{Role: DecisionRoleUser, Content: parts}}
	r.Questions = qs
	return nil
}

// Validate checks the documented question limits and that names are unique,
// since they identify the answers.
func (r *SystemOneRequest) Validate() error {
	var errs []error
	if strings.TrimSpace(r.Model) == "" {
		errs = append(errs, errors.New("model is required"))
	}
	if len(r.Input) == 0 {
		errs = append(errs, errors.New("input is required"))
	}
	if len(r.Questions) < 1 || len(r.Questions) > 400 {
		errs = append(errs, errors.New("1 to 400 questions are required"))
	}
	seen := make(map[string]struct{}, len(r.Questions))
	for i := range r.Questions {
		q := &r.Questions[i]
		if _, ok := seen[q.Name]; ok {
			errs = append(errs, fmt.Errorf("question %q: duplicate name", q.Name))
		}
		seen[q.Name] = struct{}{}
		if err := q.Validate(); err != nil {
			errs = append(errs, fmt.Errorf("question %q: %w", q.Name, err))
		}
	}
	return errors.Join(errs...)
}

// DecisionItem is one item of a decision input.
//
// Type is [MessageMessage] when unset. The other supported types are
// [MessageFunctionCall], [MessageFunctionCallOutput], [MessageCustomToolCall]
// and [MessageCustomToolCallOutput].
type DecisionItem struct {
	Type MessageType `json:"type,omitzero"`

	// Fields for a message.
	Role    DecisionRole   `json:"role,omitzero"`
	Phase   DecisionPhase  `json:"phase,omitzero"` // For an assistant message.
	Content []DecisionPart `json:"content,omitzero"`

	// Fields for tool calls and their outputs.
	ID        string             `json:"id,omitzero"`
	CallID    string             `json:"call_id,omitzero"`
	Name      string             `json:"name,omitzero"`
	Namespace string             `json:"namespace,omitzero"`
	Arguments string             `json:"arguments,omitzero"` // Function call.
	Input     string             `json:"input,omitzero"`     // Custom tool call.
	Output    []DecisionPart     `json:"output,omitzero"`
	Status    DecisionItemStatus `json:"status,omitzero"`
}

// DecisionRole is the author of an input message.
type DecisionRole string

// Native wire values.
const (
	DecisionRoleAssistant DecisionRole = "assistant"
	DecisionRoleDeveloper DecisionRole = "developer"
	DecisionRoleSystem    DecisionRole = "system"
	DecisionRoleUser      DecisionRole = "user"
)

// DecisionPhase is the phase of an assistant message.
type DecisionPhase string

// Native wire values.
const (
	DecisionPhaseCommentary  DecisionPhase = "commentary"
	DecisionPhaseFinalAnswer DecisionPhase = "final_answer"
)

// DecisionItemStatus is the status of a tool call or its output.
type DecisionItemStatus string

// Native wire values.
const (
	DecisionItemCompleted  DecisionItemStatus = "completed"
	DecisionItemInProgress DecisionItemStatus = "in_progress"
	DecisionItemIncomplete DecisionItemStatus = "incomplete"
)

// DecisionImageDetail is the detail level of an image. The API defaults to auto.
type DecisionImageDetail string

// Native wire values.
const (
	DecisionImageAuto     DecisionImageDetail = "auto"
	DecisionImageHigh     DecisionImageDetail = "high"
	DecisionImageLow      DecisionImageDetail = "low"
	DecisionImageOriginal DecisionImageDetail = "original"
)

// DecisionPartType identifies a decision content part.
type DecisionPartType string

// Native wire values.
const (
	DecisionPartImage      DecisionPartType = "input_image"
	DecisionPartJSON       DecisionPartType = "input_json"
	DecisionPartOutputText DecisionPartType = "output_text"
	DecisionPartRefusal    DecisionPartType = "refusal"
	DecisionPartText       DecisionPartType = "input_text"
)

// DecisionPart is a content part of an input item or of question instructions.
//
// [DecisionPartOutputText] and [DecisionPartRefusal] are for assistant messages.
type DecisionPart struct {
	Type DecisionPartType `json:"type"`
	// Text is set for [DecisionPartText] and [DecisionPartOutputText].
	Text string `json:"text,omitzero"`
	// Refusal is set for [DecisionPartRefusal].
	Refusal string `json:"refusal,omitzero"`
	// ImageURL is a base64 data URL or a public HTTP(S) URL, for [DecisionPartImage].
	ImageURL string `json:"image_url,omitzero"`
	// Detail is for [DecisionPartImage].
	Detail DecisionImageDetail `json:"detail,omitzero"`
	// Data is an object or an array of objects, for [DecisionPartJSON].
	Data jsontext.Value `json:"data,omitzero"`
	// PromptCacheBreakpoint is for text and images outside question instructions.
	PromptCacheBreakpoint *PromptCacheBreakpoint `json:"prompt_cache_breakpoint,omitzero"`
}

func (p *DecisionPart) from(c genai.DecisionContent) error {
	s, err := decision.Text(c)
	if err != nil {
		return err
	}
	if _, ok := c.(genai.Text); !ok {
		if data := jsontext.Value(s); isDecisionJSON(data) {
			*p = DecisionPart{Type: DecisionPartJSON, Data: data}
			return nil
		}
	}
	*p = DecisionPart{Type: DecisionPartText, Text: s}
	return nil
}

// DecisionQuestionType identifies a decision question or its answer.
type DecisionQuestionType string

// Native wire values.
const (
	DecisionQuestionChoice    DecisionQuestionType = "choice"
	DecisionQuestionPredicate DecisionQuestionType = "predicate"
	DecisionQuestionScore     DecisionQuestionType = "score"
	// DecisionAnswerRefusal is only returned in [DecisionAnswer.Type], when the
	// model declined to answer the question.
	DecisionAnswerRefusal DecisionQuestionType = "refusal"
)

// DecisionQuestion is one native decision question.
type DecisionQuestion struct {
	Type         DecisionQuestionType `json:"type"`
	Name         string               `json:"name,omitzero"`
	Instructions []DecisionPart       `json:"instructions"`
	// Choices is set for [DecisionQuestionChoice].
	Choices []DecisionChoice `json:"choices,omitzero"`
	// Levels is set for [DecisionQuestionScore], from lowest to highest.
	Levels []DecisionLevel `json:"levels,omitzero"`
}

// Validate checks the documented limits: instructions are required, a choice
// question has 2 to 255 choices and a score question has 2 to 10 labeled levels.
func (q *DecisionQuestion) Validate() error {
	var errs []error
	if len(q.Instructions) == 0 {
		errs = append(errs, errors.New("instructions are required"))
	}
	if q.Type != DecisionQuestionChoice && q.Choices != nil {
		errs = append(errs, fmt.Errorf("choices can't be set on a %s question", q.Type))
	}
	if q.Type != DecisionQuestionScore && q.Levels != nil {
		errs = append(errs, fmt.Errorf("levels can't be set on a %s question", q.Type))
	}
	switch q.Type {
	case DecisionQuestionPredicate:
	case DecisionQuestionChoice:
		if len(q.Choices) < 2 || len(q.Choices) > 255 {
			errs = append(errs, errors.New("2 to 255 choices are required"))
		}
	case DecisionQuestionScore:
		if len(q.Levels) < 2 || len(q.Levels) > 10 {
			errs = append(errs, errors.New("2 to 10 score levels are required"))
		}
		for i := range q.Levels {
			if q.Levels[i].Label == "" {
				errs = append(errs, fmt.Errorf("score level %d must be described", i))
			}
		}
	default:
		errs = append(errs, fmt.Errorf("unknown type %q", q.Type))
	}
	return errors.Join(errs...)
}

func (q *DecisionQuestion) from(in *genai.Question) error {
	if in.Instructions != nil && in.Instructions != genai.DecisionContent(genai.Text("")) {
		q.Instructions = make([]DecisionPart, 1)
		if err := q.Instructions[0].from(in.Instructions); err != nil {
			return fmt.Errorf("instructions: %w", err)
		}
	}
	var err error
	switch in.Type {
	case genai.QuestionNoul:
		q.Type = DecisionQuestionPredicate
		if in.Noul == nil || len(q.Instructions) == 0 {
			break
		}
		if err := q.addCriterion("True", in.Noul.True); err != nil {
			return err
		}
		return q.addCriterion("False", in.Noul.False)
	case genai.QuestionChoice:
		q.Type = DecisionQuestionChoice
		q.Choices = make([]DecisionChoice, 0, len(in.Choice))
		for _, k := range slices.Sorted(maps.Keys(in.Choice)) {
			c := DecisionChoice{Value: k}
			if c.Description, err = decision.Text(in.Choice[k]); err != nil {
				return fmt.Errorf("choice %q: %w", k, err)
			}
			q.Choices = append(q.Choices, c)
		}
	case genai.QuestionScore:
		q.Type = DecisionQuestionScore
		q.Levels = make([]DecisionLevel, len(in.Score))
		for i, c := range in.Score {
			if q.Levels[i].Label, err = decision.Text(c); err != nil {
				return fmt.Errorf("score level %d: %w", i, err)
			}
		}
	}
	return nil
}

// addCriterion appends the meaning of a noul outcome to the instructions, if it is described.
func (q *DecisionQuestion) addCriterion(name string, c genai.DecisionContent) error {
	if c == nil {
		return nil
	}
	s, err := decision.Text(c)
	if err != nil {
		return fmt.Errorf("criteria %s: %w", name, err)
	}
	q.Instructions = append(q.Instructions, DecisionPart{Type: DecisionPartText, Text: name + " means: " + s})
	return nil
}

// DecisionChoice is one option of a choice question.
//
// The API also accepts a boolean Value, which this client does not send.
type DecisionChoice struct {
	Value       string `json:"value"`
	Description string `json:"description,omitzero"`
}

// DecisionLevel is one level of a score question.
type DecisionLevel struct {
	Label       string `json:"label"`
	Description string `json:"description,omitzero"`
}

// SystemOneResponse is the native decision response.
type SystemOneResponse struct {
	Model   string           `json:"model"`
	Answers []DecisionAnswer `json:"answers"`
	Usage   DecisionUsage    `json:"usage"`
}

// To converts the native response to shared decision output.
//
// When the model refused questions, To omits their answers, stores the other
// ones in out and returns a [*DecisionRefusedError]. Any other error leaves out
// unchanged.
//
// The legend of a score answer holds the level labels as text.
func (r *SystemOneResponse) To(out *genai.SystemOneResponse) error {
	answers := make(genai.Answers, len(r.Answers))
	var refused []string
	for i := range r.Answers {
		a := &r.Answers[i]
		if err := a.Validate(); err != nil {
			return fmt.Errorf("answer %q: %w", a.Name, err)
		}
		g := &genai.Answer{}
		switch a.Type {
		case DecisionAnswerRefusal:
			refused = append(refused, a.Name)
			continue
		case DecisionQuestionPredicate:
			g.Type = genai.QuestionNoul
			g.Noul = a.Probability
		case DecisionQuestionChoice:
			g.Type = genai.QuestionChoice
			g.Choice = string(a.Choice)
			g.Confidence = a.Confidence
			g.Probabilities = make(map[string]float64, len(a.Probabilities))
			for j := range a.Probabilities {
				g.Probabilities[string(a.Probabilities[j].Value)] = a.Probabilities[j].Probability
			}
		case DecisionQuestionScore:
			g.Type = genai.QuestionScore
			g.Score = a.Score
			g.Confidence = a.Confidence
			g.Probabilities = make(map[string]float64, len(a.Probabilities))
			g.Legend = make(genai.ScoreLegend, len(a.Probabilities))
			for j := range a.Probabilities {
				k := string(a.Probabilities[j].Value)
				g.Probabilities[k] = a.Probabilities[j].Probability
				g.Legend[k] = genai.Text(a.Probabilities[j].Label)
			}
		}
		answers[a.Name] = g
	}
	*out = genai.SystemOneResponse{
		Answers: answers,
		Usage: genai.DecisionUsage{
			InputTokens:           r.Usage.InputTokens,
			InputCachedTokens:     r.Usage.InputTokensDetails.CachedTokens,
			InputCacheWriteTokens: r.Usage.InputTokensDetails.CacheWriteTokens,
			OutputTokens:          r.Usage.OutputTokens,
			ReasoningTokens:       r.Usage.OutputTokensDetails.ReasoningTokens,
		},
	}
	if len(refused) != 0 {
		return &DecisionRefusedError{Questions: refused}
	}
	return nil
}

// DecisionAnswer is the answer to one question.
//
// Probability is set for a predicate answer, Choice for a choice answer and
// Score for a score answer. Confidence and Probabilities are set for the last two.
type DecisionAnswer struct {
	Type          DecisionQuestionType  `json:"type"`
	Name          string                `json:"name"`
	Probability   float64               `json:"probability,omitzero"`
	Choice        DecisionValue         `json:"choice,omitzero"`
	Score         float64               `json:"score,omitzero"`
	Confidence    float64               `json:"confidence,omitzero"`
	Probabilities []DecisionProbability `json:"probabilities,omitzero"`
}

// Validate checks the type and that every probability is in [0, 1].
func (a *DecisionAnswer) Validate() error {
	switch a.Type {
	case DecisionAnswerRefusal, DecisionQuestionChoice, DecisionQuestionPredicate, DecisionQuestionScore:
	default:
		return fmt.Errorf("unknown type %q", a.Type)
	}
	if !decision.ValidProbability(a.Probability) || !decision.ValidProbability(a.Confidence) || a.Score < 0 {
		return errors.New("invalid probability, confidence or score")
	}
	for i := range a.Probabilities {
		if p := &a.Probabilities[i]; !decision.ValidProbability(p.Probability) {
			return fmt.Errorf("invalid probability for %q", p.Value)
		}
	}
	return nil
}

// DecisionProbability is the probability of one choice or score level.
type DecisionProbability struct {
	Value       DecisionValue `json:"value"`
	Label       string        `json:"label,omitzero"` // Score level.
	Probability float64       `json:"probability"`
}

// DecisionValue is a choice value, or the 0-based index of a score level in
// decimal.
type DecisionValue string

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (v *DecisionValue) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	t, err := dec.ReadToken()
	if err != nil {
		return err
	}
	switch t.Kind() {
	case jsontext.KindString:
		*v = DecisionValue(t.String())
	case jsontext.KindNumber:
		i, err := strconv.ParseInt(t.String(), 10, 64)
		if err != nil {
			return fmt.Errorf("invalid level: %w", err)
		}
		*v = DecisionValue(strconv.FormatInt(i, 10))
	default:
		return fmt.Errorf("expected a string or an integer, got %s", t.Kind())
	}
	return nil
}

// DecisionUsage is the token usage of a decision request.
//
// InputTokens includes cache reads and writes.
type DecisionUsage struct {
	InputTokens         int64                       `json:"input_tokens"`
	InputTokensDetails  DecisionInputTokensDetails  `json:"input_tokens_details"`
	OutputTokens        int64                       `json:"output_tokens"`
	OutputTokensDetails DecisionOutputTokensDetails `json:"output_tokens_details"`
	TotalTokens         int64                       `json:"total_tokens"`
}

// DecisionInputTokensDetails breaks down the input tokens.
type DecisionInputTokensDetails struct {
	CacheWriteTokens int64 `json:"cache_write_tokens"`
	CachedTokens     int64 `json:"cached_tokens"`
}

// DecisionOutputTokensDetails breaks down the output tokens.
type DecisionOutputTokensDetails struct {
	ReasoningTokens int64 `json:"reasoning_tokens"`
}

// DecisionRefusedError reports the questions that the model declined to answer.
type DecisionRefusedError struct {
	// Questions holds the names of the refused questions, in request order.
	Questions []string
}

// Error implements error.
func (e *DecisionRefusedError) Error() string {
	return fmt.Sprintf("model refused to answer questions %q", e.Questions)
}

// isDecisionJSON reports whether [DecisionPartJSON] accepts b.
//
// The documentation does not say how it counts values, so this counts object
// names too, which can only select the text form earlier than needed.
func isDecisionJSON(b jsontext.Value) bool {
	if len(b) > 256*1024 {
		return false
	}
	dec := jsontext.NewDecoder(bytes.NewReader(b))
	array := false
	for n := 0; ; n++ {
		t, err := dec.ReadToken()
		if err != nil {
			return errors.Is(err, io.EOF)
		}
		k := t.Kind()
		if n == 0 {
			array = k == jsontext.KindBeginArray
			if !array && k != jsontext.KindBeginObject {
				return false
			}
		} else if array && dec.StackDepth() == 1 && k != jsontext.KindEndObject {
			// A scalar item, or the end of a nested array item.
			return false
		}
		if n >= 10000 || dec.StackDepth() > 32 {
			return false
		}
	}
}
