// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the internal package.

package internal

import (
	"encoding/json/v2"
	"mime"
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
		{".csv", "text/csv"},
		{".flac", "audio/flac"},
		{".gif", "image/gif"},
		{".htm", "text/html"},
		{".html", "text/html"},
		{".jfif", "image/jpeg"},
		{".jpeg", "image/jpeg"},
		{".jpg", "image/jpeg"},
		{".json", "application/json"},
		{".m4a", "audio/mp4"},
		{".md", "text/markdown"},
		{".mp3", "audio/mpeg"},
		{".mp4", "video/mp4"},
		{".oga", "audio/ogg"},
		{".ogg", "audio/ogg"},
		{".opus", "audio/ogg"},
		{".pdf", "application/pdf"},
		{".PDF", "application/pdf"},
		{".png", "image/png"},
		{".txt", "text/plain"},
		{".wav", "audio/wav"},
		{".webm", "video/webm"},
		{".webp", "image/webp"},
	}
	for _, tt := range tests {
		// Stands in for an operating system that declares another type.
		if err := mime.AddExtensionType(tt.ext, "application/x-wrong"); err != nil {
			t.Fatal(err)
		}
		if got := MimeByExt(tt.ext); got != tt.want {
			t.Errorf("MimeByExt(%q) = %q, want %q", tt.ext, got, tt.want)
		}
	}
	// The mime package adds a charset to it.
	if err := mime.AddExtensionType(".x-text", "text/x-text"); err != nil {
		t.Fatal(err)
	}
	if got := MimeByExt(".x-text"); got != "text/x-text" {
		t.Errorf("got %q for a type that only the system declares", got)
	}
}

func TestExtByMime(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		tests := []struct {
			mimeType string
			want     string
		}{
			{"application/json", ".json"},
			{"application/pdf", ".pdf"},
			{"audio/aac", ".aac"},
			{"audio/flac", ".flac"},
			{"audio/mp4", ".m4a"},
			{"audio/mpeg", ".mp3"},
			{"audio/ogg", ".ogg"},
			{"audio/wav", ".wav"},
			{"image/gif", ".gif"},
			{"image/jpeg", ".jpg"},
			{"image/png", ".png"},
			{"image/webp", ".webp"},
			{"text/csv", ".csv"},
			{"text/html", ".html"},
			{"text/markdown", ".md"},
			{"Text/Plain; charset=utf-8", ".txt"},
			{"video/mp4", ".mp4"},
			{"video/webm", ".webm"},
		}
		for _, tt := range tests {
			// Stands in for an operating system that declares another extension, which sorts first.
			if err := mime.AddExtensionType(".0-wrong", tt.mimeType); err != nil {
				t.Fatal(err)
			}
			if got, err := ExtByMime(tt.mimeType); err != nil || got != tt.want {
				t.Errorf("ExtByMime(%q) = %q, %v, want %q", tt.mimeType, got, err, tt.want)
			}
		}
		if err := mime.AddExtensionType(".x-declared", "application/x-declared"); err != nil {
			t.Fatal(err)
		}
		if got, err := ExtByMime("application/x-declared"); err != nil || got != ".x-declared" {
			t.Errorf("got %q, %v for a type that only the system declares", got, err)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		tests := []struct {
			mimeType string
			want     string
		}{
			{"", `invalid mime type "": mime: no media type`},
			{"application/x-undeclared", `mime type "application/x-undeclared" has no extension`},
		}
		for _, tt := range tests {
			if _, err := ExtByMime(tt.mimeType); err == nil || err.Error() != tt.want {
				t.Errorf("ExtByMime(%q) = %v, want %q", tt.mimeType, err, tt.want)
			}
		}
	})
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
