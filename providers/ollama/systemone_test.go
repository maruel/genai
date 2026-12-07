// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for native Ollama System One decisions and inline images.

package ollama_test

import (
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/providers/ollama"
)

func TestSystemOneRequest(t *testing.T) {
	t.Parallel()

	q := genai.Questions{"yes": {Type: genai.QuestionNoul, Instructions: genai.Text("Yes?")}}
	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name   string
			model  string
			images []string
		}{{"no model", "", nil}, {"invalid base64", "clef-flash", []string{"data:image/png;base64,aW1n"}}, {"empty image", "clef-flash", []string{""}}} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				r := ollama.SystemOneRequest{Model: tc.model, State: genai.Text("state"), Questions: q, Images: tc.images}
				if err := r.Validate(); err == nil {
					t.Fatal("expected error")
				}
			})
		}
	})
	t.Run("From errors", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name string
			doc  genai.Doc
		}{{"URL", genai.Doc{URL: "https://example.com/image.png"}}, {"text", genai.Doc{Filename: "state.txt", Src: strings.NewReader("hello")}}} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				var r ollama.SystemOneRequest
				if err := r.From(&genai.SystemOneRequest{State: genai.Text("state"), Questions: q, Docs: []genai.Doc{tc.doc}}); err == nil {
					t.Fatal("expected error")
				}
			})
		}
	})
}
