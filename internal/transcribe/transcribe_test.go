// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for language reduction to service codes.

package transcribe_test

import (
	"testing"

	"github.com/maruel/genai/internal/transcribe"
)

func TestLanguage(t *testing.T) {
	t.Parallel()

	// x/text canonicalizes Tagalog to fil and parses "und" as English with low
	// confidence.
	codes := map[string]string{"en": "en", "fil": "tl"}
	for in, want := range map[string]string{"tl": "tl", "fil-PH": "tl", "und": ""} {
		if got, err := transcribe.Language(in, codes); err != nil || got != want {
			t.Errorf("%q: %q, %v; want %q", in, got, err, want)
		}
	}
}
