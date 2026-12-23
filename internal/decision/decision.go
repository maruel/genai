// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// decision provider helpers: shared content as text, probability range

// Package decision provides the conversions shared by the System One providers.
package decision

import (
	"encoding/json/jsontext"
	"encoding/json/v2"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal"
)

// Text returns the text of c: a JSON string as its value, other content as its
// JSON text, nil as the empty string.
func Text(c genai.DecisionContent) (string, error) {
	switch v := c.(type) {
	case nil:
		return "", nil
	case genai.Text:
		return string(v), nil
	default:
		b, err := json.Marshal(v, internal.JSONMarshalOptions)
		if err != nil {
			return "", err
		}
		// A state document can hold a JSON string.
		if jsontext.Value(b).Kind() == jsontext.KindString {
			var s string
			err = json.Unmarshal(b, &s)
			return s, err
		}
		return string(b), nil
	}
}

// ValidProbability reports whether p is in [0, 1].
func ValidProbability(p float64) bool {
	return p >= 0 && p <= 1
}
