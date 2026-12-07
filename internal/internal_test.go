// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the internal package.

package internal

import (
	"encoding/json/v2"
	"strings"
	"testing"
)

func TestMimeByExt(t *testing.T) {
	t.Parallel()

	tests := []struct {
		ext  string
		want string
	}{
		{".aac", "audio/aac"},
		{".flac", "audio/flac"},
		{".wav", "audio/wav"},
		{".webm", "video/webm"},
		{".md", "text/markdown"},
	}
	for _, tt := range tests {
		if got := MimeByExt(tt.ext); got != tt.want {
			t.Errorf("MimeByExt(%q) = %q, want %q", tt.ext, got, tt.want)
		}
	}
}

func TestTypeName(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		in   any
		want string
	}{
		{"pointer to int", func() any { v := 42; return &v }(), "int"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			if got := TypeName(tt.in); got != tt.want {
				t.Errorf("TypeName() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestDecodeJSON(t *testing.T) {
	t.Parallel()

	const data = `{"value":42,"extra_one":1,"extra_two":2}`
	type result struct {
		Value int `json:"value"`
	}
	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		var out result
		if err := DecodeJSON([]byte(data), &out, json.RejectUnknownMembers(false)); err != nil || out.Value != 42 {
			t.Fatalf("DecodeJSON() = %+v, %v", out, err)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		var out result
		err := DecodeJSON([]byte(data), &out, json.RejectUnknownMembers(true))
		if !IsUnknownJSONField(err) || !strings.Contains(err.Error(), "extra_one") || !strings.Contains(err.Error(), "extra_two") {
			t.Fatalf("want both unknown fields, got %v", err)
		}
	})
}
