// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Input checks shared by realtime providers.

package realtime

import (
	"errors"
	"fmt"
	"reflect"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
)

// CheckOptions rejects a nil option, a second option of the same type, and an
// invalid option.
func CheckOptions(opts []genai.RealtimeOption) error {
	seen := make(map[reflect.Type]struct{}, len(opts))
	for _, opt := range opts {
		if opt == nil || (reflect.ValueOf(opt).Kind() == reflect.Pointer && reflect.ValueOf(opt).IsNil()) {
			return errors.New("realtime option must not be nil")
		}
		t := reflect.TypeOf(opt)
		if _, ok := seen[t]; ok {
			return fmt.Errorf("duplicate realtime option type %s", t)
		}
		seen[t] = struct{}{}
		if err := opt.Validate(); err != nil {
			return err
		}
	}
	return nil
}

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
