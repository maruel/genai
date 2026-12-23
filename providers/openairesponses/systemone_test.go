// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenAI decision wire types tests: state encoding, request limits, answer values

package openairesponses_test

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"reflect"
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/providers/openairesponses"
)

func TestSystemOneRequest(t *testing.T) {
	t.Parallel()

	t.Run("From", func(t *testing.T) {
		t.Parallel()

		// The API takes JSON parts for an object or an array of objects within its
		// limits; anything else must be sent as text.
		big := strings.Repeat("a", 256*1024)
		for _, tc := range []struct {
			name, state string
			want        openairesponses.DecisionPart
		}{
			{"objects", `[{"a": [1, null]}, {}]`, openairesponses.DecisionPart{Type: openairesponses.DecisionPartJSON, Data: jsontext.Value(`[{"a":[1,null]},{}]`)}},
			{"string", `"a\nb"`, openairesponses.DecisionPart{Type: openairesponses.DecisionPartText, Text: "a\nb"}},
			{"nested array", `[{},[{}]]`, openairesponses.DecisionPart{Type: openairesponses.DecisionPartText, Text: `[{},[{}]]`}},
			{"too large", `{"a":"` + big + `"}`, openairesponses.DecisionPart{Type: openairesponses.DecisionPartText, Text: `{"a":"` + big + `"}`}},
			{"too deep", `{"a":` + strings.Repeat("[", 32) + strings.Repeat("]", 32) + `}`, openairesponses.DecisionPart{Type: openairesponses.DecisionPartText, Text: `{"a":` + strings.Repeat("[", 32) + strings.Repeat("]", 32) + `}`}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				r := openairesponses.SystemOneRequest{Model: "gpt-6-luna"}
				if err := r.From(&genai.SystemOneRequest{
					Docs:      []genai.Doc{{Filename: "state.json", Src: strings.NewReader(tc.state)}},
					Questions: genai.Questions{"q": {Type: genai.QuestionNoul, Instructions: genai.Text("yes?")}},
				}); err != nil {
					t.Fatal(err)
				}
				if got := r.Input[0].Content; len(got) != 1 || !reflect.DeepEqual(got[0], tc.want) {
					t.Fatalf("unexpected parts %+v", got)
				}
			})
		}
	})
	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		q := openairesponses.DecisionQuestion{
			Type: "future", Name: "q",
			Instructions: []openairesponses.DecisionPart{{Type: openairesponses.DecisionPartText, Text: "yes?"}},
			Choices:      []openairesponses.DecisionChoice{{Value: "a"}},
			Levels:       []openairesponses.DecisionLevel{{Label: "a"}},
		}
		r := openairesponses.SystemOneRequest{Questions: []openairesponses.DecisionQuestion{q, q}}
		const wantQ = `question "q": choices can't be set on a future question
levels can't be set on a future question
unknown type "future"`
		const want = "model is required\ninput is required\n" + wantQ + "\nquestion \"q\": duplicate name\n" + wantQ
		if err := r.Validate(); err == nil || err.Error() != want {
			t.Fatalf("got %v, want %s", err, want)
		}
		r = openairesponses.SystemOneRequest{Model: "gpt-6-luna", Input: []openairesponses.DecisionItem{{Role: openairesponses.DecisionRoleUser}}}
		if err := r.Validate(); err == nil || err.Error() != "1 to 400 questions are required" {
			t.Fatalf("unexpected error %v", err)
		}
	})
}

func TestDecisionValue(t *testing.T) {
	t.Parallel()

	for _, in := range []string{"1.5", "true"} {
		var got openairesponses.DecisionValue
		if err := json.Unmarshal([]byte(in), &got); err == nil {
			t.Errorf("%q: got %q, want an error", in, got)
		}
	}
}
