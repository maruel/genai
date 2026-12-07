// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for SSE event framing.

package sse

import (
	"errors"
	"io"
	"strings"
	"testing"
	"testing/iotest"
)

func TestReader(t *testing.T) {
	t.Parallel()
	t.Run("Next", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			input := "\uFEFF: keep-alive\r\n" +
				"data: first \r\n" +
				"ignored: field\r" +
				"data:  second\r" +
				"event:late_name\r\r" +
				"event: label_without_data\n\n" +
				"data\n\n" +
				"data: unterminated\n"
			r := NewReader(iotest.OneByteReader(strings.NewReader(input)))
			for _, want := range []struct {
				name string
				data string
			}{
				{"late_name", "first \n second"},
				{"", ""},
			} {
				event, err := r.Next()
				if err != nil {
					t.Fatal(err)
				}
				if event.Name != want.name || string(event.Data) != want.data {
					t.Errorf("event = {%q %q}, want {%q %q}", event.Name, event.Data, want.name, want.data)
				}
			}
			if _, err := r.Next(); !errors.Is(err, io.EOF) {
				t.Fatalf("unterminated event: got %v, want EOF", err)
			}
			t.Run("long_line", func(t *testing.T) {
				t.Parallel()
				data := strings.Repeat("text ", 20_000)
				r := NewReader(strings.NewReader("data: " + data + "\n\n"))
				event, err := r.Next()
				if err != nil {
					t.Fatal(err)
				}
				if string(event.Data) != data {
					t.Fatalf("data length = %d, want %d unmodified bytes", len(event.Data), len(data))
				}
			})
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			want := errors.New("broken stream")
			r := NewReader(io.MultiReader(strings.NewReader("data: incomplete"), iotest.ErrReader(want)))
			if _, err := r.Next(); !errors.Is(err, want) {
				t.Fatalf("got %v, want %v", err, want)
			}
			t.Run("drop_inside_data_line", func(t *testing.T) {
				t.Parallel()
				input := io.MultiReader(strings.NewReader("data: first\ndata: incomplete"), iotest.ErrReader(io.ErrUnexpectedEOF))
				event, err := NewReader(input).Next()
				if !errors.Is(err, io.ErrUnexpectedEOF) || event.Data != nil {
					t.Fatalf("event = %+v, error = %v", event, err)
				}
			})
		})
	})
}
