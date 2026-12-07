// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Gemini decision requests, sourced from github.com/googleapis/go-genai v1.80.0
// commit 27375d075c00f610108cf372a47ad59d26f155c5, interactions/models/decisions.

package gemini

import (
	"encoding/base64"
	"encoding/json/v2"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal"
)

// SystemOneRequest is the native POST /v1beta/decisions request.
//
// The API accepts the input as a string, one content block or a list of
// blocks; this client always sends a list.
type SystemOneRequest struct {
	Model     string                      `json:"model"`
	Input     []DecisionInput             `json:"input"`
	Questions map[string]DecisionQuestion `json:"questions"`
}

// From converts shared decision input, preserving Model.
//
// Text state is sent as is; JSON object and array states, and structured
// instructions and criteria, are sent as their JSON text. Inline documents are
// read with a 20 MiB bound each; audio, images, PDFs and video are supported.
func (r *SystemOneRequest) From(in *genai.SystemOneRequest) error {
	const maxDocBytes = 20 * 1024 * 1024
	state, docs, err := in.ReadState(maxDocBytes)
	if err != nil {
		return err
	}
	s, err := decisionText(state)
	if err != nil {
		return fmt.Errorf("state: %w", err)
	}
	input := []DecisionInput{{Type: DecisionInputText, Text: s}}
	for i := range docs {
		mt, data, err := docs[i].Read(maxDocBytes)
		if err != nil {
			return fmt.Errorf("document #%d: %w", i, err)
		}
		var t DecisionInputType
		switch {
		case strings.HasPrefix(mt, "audio/"):
			t = DecisionInputAudio
		case strings.HasPrefix(mt, "image/"):
			t = DecisionInputImage
		case strings.HasPrefix(mt, "video/"):
			t = DecisionInputVideo
		case mt == "application/pdf":
			t = DecisionInputDocument
		default:
			return fmt.Errorf("document #%d: unsupported document type %q", i, mt)
		}
		input = append(input, DecisionInput{Type: t, MIMEType: mt, Data: base64.StdEncoding.EncodeToString(data)})
	}
	qs := make(map[string]DecisionQuestion, len(in.Questions))
	for _, id := range slices.Sorted(maps.Keys(in.Questions)) {
		q := in.Questions[id]
		d := DecisionQuestion{Type: q.Type}
		if d.Instructions, err = decisionText(q.Instructions); err != nil {
			return fmt.Errorf("question %q: instructions: %w", id, err)
		}
		switch q.Type {
		case genai.QuestionNoul:
			if q.Noul != nil {
				d.Noul = &DecisionNoulCriteria{}
				if d.Noul.TrueDescription, err = decisionText(q.Noul.True); err != nil {
					return fmt.Errorf("question %q: criteria true: %w", id, err)
				}
				if d.Noul.FalseDescription, err = decisionText(q.Noul.False); err != nil {
					return fmt.Errorf("question %q: criteria false: %w", id, err)
				}
			}
		case genai.QuestionChoice:
			d.Choice = make(map[string]string, len(q.Choice))
			for _, k := range slices.Sorted(maps.Keys(q.Choice)) {
				if d.Choice[k], err = decisionText(q.Choice[k]); err != nil {
					return fmt.Errorf("question %q: choice %q: %w", id, k, err)
				}
			}
		case genai.QuestionScore:
			d.Score = make([]string, len(q.Score))
			for i, v := range q.Score {
				if d.Score[i], err = decisionText(v); err != nil {
					return fmt.Errorf("question %q: score level %d: %w", id, i, err)
				}
			}
		}
		qs[id] = d
	}
	r.Input = input
	r.Questions = qs
	return nil
}

// Validate checks the documented limits: instructions are required and a
// score question has 2 to 255 non-empty levels.
func (r *SystemOneRequest) Validate() error {
	var errs []error
	if strings.TrimSpace(r.Model) == "" {
		errs = append(errs, errors.New("model is required"))
	}
	if len(r.Input) == 0 {
		errs = append(errs, errors.New("input is required"))
	}
	for i := range r.Input {
		if err := r.Input[i].Validate(); err != nil {
			errs = append(errs, fmt.Errorf("input #%d: %w", i, err))
		}
	}
	if len(r.Questions) == 0 {
		errs = append(errs, errors.New("at least one question is required"))
	}
	for _, id := range slices.Sorted(maps.Keys(r.Questions)) {
		q := r.Questions[id]
		if err := q.Validate(); err != nil {
			errs = append(errs, fmt.Errorf("question %q: %w", id, err))
		}
	}
	return errors.Join(errs...)
}

// DecisionInputType identifies a decision input content block.
type DecisionInputType string

// Native wire values.
const (
	DecisionInputAudio    DecisionInputType = "audio"
	DecisionInputDocument DecisionInputType = "document"
	DecisionInputImage    DecisionInputType = "image"
	DecisionInputText     DecisionInputType = "text"
	DecisionInputVideo    DecisionInputType = "video"
)

// DecisionInput is a decision input content block.
//
// Text is set for [DecisionInputText]. Media blocks set MIMEType and either
// base64-encoded Data or a URI returned by the Files API.
type DecisionInput struct {
	Type     DecisionInputType `json:"type"`
	Text     string            `json:"text,omitzero"`
	Data     string            `json:"data,omitzero"`
	URI      string            `json:"uri,omitzero"`
	MIMEType string            `json:"mime_type,omitzero"`
}

// Validate checks that the block sets the fields its type requires.
func (d *DecisionInput) Validate() error {
	switch d.Type {
	case DecisionInputText:
		if d.Data != "" || d.URI != "" || d.MIMEType != "" {
			return errors.New("text block must only set text")
		}
	case DecisionInputAudio, DecisionInputDocument, DecisionInputImage, DecisionInputVideo:
		if d.Text != "" {
			return fmt.Errorf("%s block must not set text", d.Type)
		}
		if (d.Data == "") == (d.URI == "") {
			return fmt.Errorf("%s block must set exactly one of data or uri", d.Type)
		}
	default:
		return fmt.Errorf("unknown type %q", d.Type)
	}
	return nil
}

// DecisionQuestion is one native decision question.
//
// Exactly one of Noul, Choice or Score can be set, the one matching Type. Noul
// is optional for a noul question.
type DecisionQuestion struct {
	Type         genai.QuestionType
	Instructions string
	Noul         *DecisionNoulCriteria
	Choice       map[string]string
	Score        []string
}

// Validate checks the union consistency and the documented limits.
func (q *DecisionQuestion) Validate() error {
	var errs []error
	if strings.TrimSpace(q.Instructions) == "" {
		errs = append(errs, errors.New("instructions are required"))
	}
	switch q.Type {
	case genai.QuestionNoul:
		if q.Choice != nil || q.Score != nil {
			errs = append(errs, errors.New("choice and score criteria can't be set on a noul question"))
		}
	case genai.QuestionChoice:
		if q.Noul != nil || q.Score != nil {
			errs = append(errs, errors.New("noul and score criteria can't be set on a choice question"))
		}
		if len(q.Choice) == 0 {
			errs = append(errs, errors.New("at least one choice is required"))
		}
	case genai.QuestionScore:
		if q.Noul != nil || q.Choice != nil {
			errs = append(errs, errors.New("noul and choice criteria can't be set on a score question"))
		}
		if len(q.Score) < 2 || len(q.Score) > 255 {
			errs = append(errs, errors.New("2 to 255 score levels are required"))
		}
		for i, c := range q.Score {
			if c == "" {
				errs = append(errs, fmt.Errorf("score level %d must be described", i))
			}
		}
	default:
		errs = append(errs, fmt.Errorf("unknown type %q", q.Type))
	}
	return errors.Join(errs...)
}

// MarshalJSON implements [json.Marshaler].
//
// The criteria field is the one of Noul, Choice or Score that Type selects.
func (q *DecisionQuestion) MarshalJSON() ([]byte, error) {
	switch q.Type {
	case genai.QuestionNoul:
		return json.Marshal(decisionQuestionJSON[*DecisionNoulCriteria]{Type: q.Type, Instructions: q.Instructions, Criteria: q.Noul}, internal.JSONMarshalOptions)
	case genai.QuestionChoice:
		return json.Marshal(decisionQuestionJSON[map[string]string]{Type: q.Type, Instructions: q.Instructions, Criteria: q.Choice}, internal.JSONMarshalOptions)
	case genai.QuestionScore:
		return json.Marshal(decisionQuestionJSON[[]string]{Type: q.Type, Instructions: q.Instructions, Criteria: q.Score}, internal.JSONMarshalOptions)
	default:
		return nil, fmt.Errorf("unknown question type %q", q.Type)
	}
}

// DecisionNoulCriteria describes the true and false outcomes of a noul question.
type DecisionNoulCriteria struct {
	TrueDescription  string `json:"true_description,omitzero"`
	FalseDescription string `json:"false_description,omitzero"`
}

// SystemOneResponse is the native decision response.
type SystemOneResponse struct {
	Answers        map[string]DecisionAnswer `json:"answers,omitzero"`
	PromptFeedback *DecisionPromptFeedback   `json:"prompt_feedback,omitzero"`
	Usage          InteractionUsage          `json:"usage,omitzero"`
}

// To converts the native response to shared decision output.
//
// A blocked prompt is returned as an error. Thought tokens are counted in
// OutputTokens and reported as ReasoningTokens.
func (r *SystemOneResponse) To(out *genai.SystemOneResponse) error {
	if f := r.PromptFeedback; f != nil && f.BlockReason != "" {
		if f.BlockReasonMessage != "" {
			return fmt.Errorf("prompt blocked: %s: %s", f.BlockReason, f.BlockReasonMessage)
		}
		return fmt.Errorf("prompt blocked: %s", f.BlockReason)
	}
	answers := make(genai.Answers, len(r.Answers))
	for _, id := range slices.Sorted(maps.Keys(r.Answers)) {
		a := r.Answers[id]
		if err := a.Validate(); err != nil {
			return fmt.Errorf("answer %q: %w", id, err)
		}
		g := &genai.Answer{Type: a.Type, Noul: a.Noul, Choice: a.Choice, Score: a.Score, Confidence: a.Confidence, Probabilities: a.Probabilities}
		if a.Legend != nil {
			g.Legend = make(genai.ScoreLegend, len(a.Legend))
			for k, v := range a.Legend {
				g.Legend[k] = genai.Text(v)
			}
		}
		answers[id] = g
	}
	*out = genai.SystemOneResponse{
		Answers: answers,
		Usage: genai.DecisionUsage{
			InputTokens:     int64(r.Usage.TotalInputTokens),
			OutputTokens:    int64(r.Usage.TotalOutputTokens + r.Usage.TotalThoughtTokens),
			ReasoningTokens: int64(r.Usage.TotalThoughtTokens),
		},
	}
	return nil
}

// DecisionAnswer is the calibrated answer to one question.
//
// Noul is set for a noul answer, Choice for a choice answer, Score and Legend
// for a score answer. Probabilities is keyed by option, or by 0-based level for
// a score answer. Confidence is the probability of the winning outcome.
type DecisionAnswer struct {
	Type          genai.QuestionType `json:"type"`
	Noul          float64            `json:"noul,omitzero"`
	Choice        string             `json:"choice,omitzero"`
	Score         float64            `json:"score,omitzero"`
	Confidence    float64            `json:"confidence"`
	Probabilities map[string]float64 `json:"probabilities,omitzero"`
	Legend        map[string]string  `json:"legend,omitzero"`
}

// Validate checks the type and that every probability is in [0, 1].
func (a *DecisionAnswer) Validate() error {
	switch a.Type {
	case genai.QuestionNoul, genai.QuestionChoice, genai.QuestionScore:
	default:
		return fmt.Errorf("unknown type %q", a.Type)
	}
	if !validProbability(a.Noul) || !validProbability(a.Confidence) || math.IsNaN(a.Score) || math.IsInf(a.Score, 0) || a.Score < 0 {
		return errors.New("invalid probability, confidence or score")
	}
	for _, k := range slices.Sorted(maps.Keys(a.Probabilities)) {
		if !validProbability(a.Probabilities[k]) {
			return fmt.Errorf("invalid probability for %q", k)
		}
	}
	return nil
}

// DecisionBlockReason is why input content filters blocked a decision request.
type DecisionBlockReason string

// Native wire values.
const (
	DecisionBlockBlocklist         DecisionBlockReason = "blocklist"
	DecisionBlockImageSafety       DecisionBlockReason = "image_safety"
	DecisionBlockOther             DecisionBlockReason = "other"
	DecisionBlockProhibitedContent DecisionBlockReason = "prohibited_content"
	DecisionBlockSafety            DecisionBlockReason = "safety"
)

// DecisionPromptFeedback is feedback from input content filters.
type DecisionPromptFeedback struct {
	BlockReason        DecisionBlockReason `json:"block_reason,omitzero"`
	BlockReasonMessage string              `json:"block_reason_message,omitzero"`
}

// decisionQuestionJSON is the wire representation of a DecisionQuestion.
type decisionQuestionJSON[T any] struct {
	Type         genai.QuestionType `json:"type"`
	Instructions string             `json:"instructions"`
	Criteria     T                  `json:"criteria,omitzero"`
}

// decisionText encodes shared decision content as the API's text: a Text
// value as is, other content as its JSON text, nil as the empty string.
func decisionText(c genai.DecisionContent) (string, error) {
	switch v := c.(type) {
	case nil:
		return "", nil
	case genai.Text:
		return string(v), nil
	default:
		b, err := json.Marshal(v, internal.JSONMarshalOptions)
		return string(b), err
	}
}

func validProbability(p float64) bool {
	return !math.IsNaN(p) && !math.IsInf(p, 0) && p >= 0 && p <= 1
}
