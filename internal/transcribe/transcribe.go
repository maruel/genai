// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// batch transcription: BCP 47 language tag reduction to service codes

// Package transcribe holds what batch transcription clients share: the
// reduction of BCP 47 language tags to the codes each service accepts.
package transcribe

import (
	"fmt"

	"golang.org/x/text/language"

	"github.com/maruel/genai/base"
)

// Base returns the canonical base language subtag of the BCP 47 tag, such as
// "pt" for "pt-BR" or "fil" for "tl". An empty or undetermined ("und") tag
// returns "", which requests detection. A malformed tag, or one whose base
// language is not exact, is [base.ErrNotSupported].
func Base(tag string) (string, error) {
	if tag == "" {
		return "", nil
	}
	t, err := language.Parse(tag)
	if err != nil {
		return "", fmt.Errorf("transcription language %q: %w: %w", tag, err, &base.ErrNotSupported{Options: []string{"Transcribe.language"}})
	}
	if t == language.Und {
		return "", nil
	}
	if b, c := t.Base(); c == language.Exact {
		return b.String(), nil
	}
	return "", fmt.Errorf("transcription language %q: %w", tag, &base.ErrNotSupported{Options: []string{"Transcribe.language"}})
}

// Language returns the service's code for the BCP 47 tag. codes maps
// canonical base subtags, as [Base] returns them, to the service's codes. An
// empty or undetermined tag returns "". A base language outside codes is
// [base.ErrNotSupported].
func Language(tag string, codes map[string]string) (string, error) {
	b, err := Base(tag)
	if err != nil || b == "" {
		return "", err
	}
	if c, ok := codes[b]; ok {
		return c, nil
	}
	return "", fmt.Errorf("transcription language %q: %w", tag, &base.ErrNotSupported{Options: []string{"Transcribe.language"}})
}
