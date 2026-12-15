// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the input and tool declaration checks.

package realtime_test

import (
	"errors"
	"slices"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/realtime"
)

func TestTranscriptionInput(t *testing.T) {
	t.Parallel()
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		for _, in := range []genai.RealtimeInputContent{{Audio: []byte{1, 0}}, {Commit: true}} {
			if got, err := realtime.TranscriptionInput("test", in); err != nil || got.Commit != in.Commit || len(got.Audio) != len(in.Audio) {
				t.Errorf("TranscriptionInput(%+v) = %+v, %v", in, got, err)
			}
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			in   genai.RealtimeInput
			want string
		}{
			{genai.RealtimeCancel{}, "RealtimeCancel"},
			{genai.RealtimeInputContent{Commit: true, Generate: true}, "RealtimeInputContent.Generate"},
			{genai.RealtimeInputContent{Text: "hi"}, "RealtimeInputContent.Text"},
			{genai.RealtimeInputContent{Doc: genai.Doc{URL: "https://example.com/a.png"}}, "RealtimeInputContent.Doc"},
			{genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: "1", Name: "f"}}}, "RealtimeInputContent.ToolResults"},
		} {
			_, err := realtime.TranscriptionInput("test", tc.in)
			if e, ok := errors.AsType[*base.ErrNotSupported](err); !ok || !slices.Equal(e.Options, []string{tc.want}) {
				t.Errorf("TranscriptionInput(%+v) = %v, want Options [%s]", tc.in, err, tc.want)
			}
		}
	})
}
