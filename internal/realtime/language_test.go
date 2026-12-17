// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the ISO-639-1 input language mapping.

package realtime_test

import (
	"errors"
	"testing"

	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/realtime"
)

func TestPrimaryLanguage(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		in   string
		want string
	}{
		{in: "", want: ""},
		{in: "FR", want: "fr"},
		{in: "zh-Hant-TW", want: "zh"},
	} {
		got, err := realtime.PrimaryLanguage("test", "RealtimeOptionAudio.InputLanguage", tc.in)
		if err != nil || got != tc.want {
			t.Errorf("PrimaryLanguage(%q) = %q, %v; want %q", tc.in, got, err, tc.want)
		}
	}
	_, err := realtime.PrimaryLanguage("test", "RealtimeOptionAudio.OutputLanguage", "fil")
	if e, ok := errors.AsType[*base.ErrNotSupported](err); !ok || len(e.Options) != 1 || e.Options[0] != "RealtimeOptionAudio.OutputLanguage" {
		t.Errorf("language without an ISO-639-1 code: %v", err)
	}
}
