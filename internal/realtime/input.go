// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Transcription input checks shared by realtime providers.

package realtime

import (
	"fmt"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
)

// TranscriptionInput returns the valid input in when a transcription session
// accepts it: audio or a commit, without generation. Otherwise it returns
// [base.ErrNotSupported] naming the rejected input; provider names the caller
// in that error.
func TranscriptionInput(provider string, in genai.RealtimeInput) (genai.RealtimeInputContent, error) {
	v, ok := in.(genai.RealtimeInputContent)
	var opt string
	switch {
	case !ok:
		opt = internal.TypeName(in)
	case v.Generate:
		opt = "RealtimeInputContent.Generate"
	case v.Audio != nil || v.Commit:
		return v, nil
	case v.Text != "":
		opt = "RealtimeInputContent.Text"
	case !v.Doc.IsZero():
		opt = "RealtimeInputContent.Doc"
	default:
		opt = "RealtimeInputContent.ToolResults"
	}
	return v, fmt.Errorf("%s transcription accepts only audio and commits: %w", provider, &base.ErrNotSupported{Options: []string{opt}})
}
