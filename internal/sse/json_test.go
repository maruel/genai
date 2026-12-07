// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for JSON payload decoding from SSE events.

package sse

import (
	"errors"
	"io"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/maruel/genai/internal"
)

type testChunk struct {
	Type    string `json:"type"`
	Message string `json:"message"`
}

type testNamedErrorChunk testChunk

func (*testNamedErrorChunk) DecodeNamedSSEErrors() {}

type testProviderError struct {
	Detail struct {
		Message string `json:"message"`
		Code    int    `json:"code"`
	} `json:"error"`
}

func (e *testProviderError) Error() string { return e.Detail.Message }

type testMapError map[string]string

func (*testMapError) Error() string { return "provider error" }

func TestJSONDecoder(t *testing.T) {
	t.Parallel()
	t.Run("Next", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			input := "data:\n\n" +
				"data: {\"type\":\"message\",\n" +
				"data: \"message\":\"multiline\"}\n\n" +
				"event: error\n" +
				"data: {\"type\":\"error\",\"message\":\"flat error chunk\"}\n\n" +
				"data: {}\n\n" +
				"data: [DONE]\n\n"
			d := NewJSONDecoder[testChunk](NewReader(strings.NewReader(input)), &testProviderError{}, false)
			for _, want := range []testChunk{
				{Type: "message", Message: "multiline"},
				{Type: "error", Message: "flat error chunk"},
				{},
			} {
				got, err := d.Next()
				if err != nil {
					t.Fatal(err)
				}
				if got != want {
					t.Fatalf("chunk = %+v, want %+v", got, want)
				}
			}
			if _, err := d.Next(); !errors.Is(err, io.EOF) {
				t.Fatalf("got %v, want EOF", err)
			}
			t.Run("unknown_chunk_with_map_error_target", func(t *testing.T) {
				t.Parallel()
				input := "data: {\"index\":\"meta\"}\n\n"
				d := NewJSONDecoder[testChunk](NewReader(strings.NewReader(input)), &testMapError{}, true)
				got, err := d.Next()
				if err != nil || got != (testChunk{}) {
					t.Fatalf("chunk = %+v, error = %v", got, err)
				}
			})
			t.Run("empty_chunk_after_failed_error_decode", func(t *testing.T) {
				t.Parallel()
				input := "data: {\"error\":{\"message\":\"partial\",\"code\":\"invalid\"}}\n\n" +
					"data: {}\n\n"
				d := NewJSONDecoder[testChunk](NewReader(strings.NewReader(input)), &testProviderError{}, true)
				for range 2 {
					if got, err := d.Next(); err != nil || got != (testChunk{}) {
						t.Fatalf("chunk = %+v, error = %v", got, err)
					}
				}
			})
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			t.Run("named", func(t *testing.T) {
				t.Parallel()
				input := "data: {\"type\":\"error\",\n" +
					"data: \"error\":{\"message\":\"overloaded\"}}\n" +
					"event: error\n\n"
				d := NewJSONDecoder[testNamedErrorChunk](NewReader(strings.NewReader(input)), &testProviderError{}, true)
				_, err := d.Next()
				e, ok := errors.AsType[*testProviderError](err)
				if !ok || e.Detail.Message != "overloaded" {
					t.Fatalf("stream error = %#v", err)
				}
			})
			t.Run("fallback", func(t *testing.T) {
				t.Parallel()
				input := "data: {\"error\":{\"message\":\"completion failed\"}}\n\n"
				d := NewJSONDecoder[testChunk](NewReader(strings.NewReader(input)), &testProviderError{}, true)
				_, err := d.Next()
				e, ok := errors.AsType[*testProviderError](err)
				if !ok || e.Detail.Message != "completion failed" {
					t.Fatalf("stream error = %#v", err)
				}
			})
			t.Run("bad_payload", func(t *testing.T) {
				t.Parallel()
				type testCase struct {
					name        string
					input       string
					want        string
					namedErrors bool
				}
				tests := []testCase{
					{
						name:  "invalid_chunk",
						input: "data: {invalid json}\n\n",
						want:  "sse: failed to decode server response \"{invalid json}\": jsontext: invalid character 'i' at start of value after offset 1",
					},
					{
						name:        "invalid_named_error",
						input:       "event: error\ndata: {invalid json}\n\n",
						want:        "sse: failed to decode error event: jsontext: invalid character 'i' at start of value after offset 1",
						namedErrors: true,
					},
					{
						name:        "empty_named_error",
						input:       "event: error\ndata: {}\n\n",
						want:        "sse: error event has no error details",
						namedErrors: true,
					},
				}
				for _, tt := range tests {
					t.Run(tt.name, func(t *testing.T) {
						t.Parallel()
						r := NewReader(strings.NewReader(tt.input))
						var err error
						if tt.namedErrors {
							_, err = NewJSONDecoder[testNamedErrorChunk](r, &testProviderError{}, true).Next()
						} else {
							_, err = NewJSONDecoder[testChunk](r, &testProviderError{}, false).Next()
						}
						e, ok := errors.AsType[*internal.BadError](err)
						if !ok || e.Error() != tt.want {
							t.Fatalf("got %v, want %q", err, tt.want)
						}
					})
				}
			})
			t.Run("reader_failure", func(t *testing.T) {
				t.Parallel()
				want := errors.New("broken stream")
				d := NewJSONDecoder[testChunk](NewReader(iotest.ErrReader(want)), &testProviderError{}, false)
				_, err := d.Next()
				if !errors.Is(err, want) {
					t.Fatalf("got %v, want %v", err, want)
				}
			})
			t.Run("drop_after_complete_data_line", func(t *testing.T) {
				t.Parallel()
				input := io.MultiReader(strings.NewReader("data: {\"message\":\"checkpoint\"}\n"), iotest.ErrReader(io.ErrUnexpectedEOF))
				d := NewJSONDecoder[testChunk](NewReader(input), &testProviderError{}, false)
				got, err := d.Next()
				if err != nil || got.Message != "checkpoint" {
					t.Fatalf("chunk = %+v, error = %v", got, err)
				}
				if _, err := d.Next(); !errors.Is(err, io.ErrUnexpectedEOF) {
					t.Fatalf("got %v, want unexpected EOF", err)
				}
			})
		})
	})
}
