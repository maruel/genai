// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Package sse provides Server-Sent Events (SSE) processing utilities.
package sse

import (
	"bufio"
	"bytes"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"reflect"

	"github.com/maruel/genai/internal"
)

// Process reads and processes Server-Sent Events (SSE) from the provided reader.
//
// It parses the SSE format and decodes JSON messages into values of type T.
// The decoded values are sent to the iterator.
//
// If decoding into T fails, it tries to decode into er, which the error code path. If this succeeds, the
// error is returned and the iterator is stopped.
//
// https://developer.mozilla.org/en-US/docs/Web/API/Server-sent%5Fevents/Using%5Fserver-sent%5Fevents
func Process[T any](body io.Reader, er error, lenient bool) (events iter.Seq[T], finish func() error) {
	var finalErr error
	opts := json.RejectUnknownMembers(!lenient)
	it := func(yield func(T) bool) {
		for r := bufio.NewReader(body); ; {
			line, err := r.ReadBytes('\n')
			if line = bytes.TrimSpace(line); errors.Is(err, io.EOF) {
				if len(line) == 0 {
					return
				}
			} else if err != nil {
				finalErr = &internal.BadError{Err: fmt.Errorf("sse: failed to get server response: %w", err)}
				return
			}
			if len(line) == 0 {
				continue
			}

			switch {
			case bytes.HasPrefix(line, dataPrefix):
				suffix := line[len(dataPrefix):]
				if bytes.Equal(suffix, done) {
					return
				}
				var msg T
				if err = internal.DecodeJSON(suffix, &msg, opts); err == nil {
					// It may have succeeded but not decoded anything.
					if v := reflect.ValueOf(&msg); !reflect.DeepEqual(&msg, reflect.Zero(v.Type()).Interface()) {
						if !yield(msg) {
							return
						}
						continue
					}
				}
				if er == nil {
					if err == nil {
						finalErr = &internal.BadError{Err: fmt.Errorf("sse: failed to decode server response %q", string(line))}
						return
					}
					finalErr = &internal.BadError{Err: fmt.Errorf("sse: failed to decode server response %q: %w", string(line), err)}
					return
				}
				if err2 := internal.DecodeJSON(suffix, er, opts); err2 == nil {
					// Do not wrap the error here since we decoded the error from the server.
					finalErr = er
					return
				}
				// Falling back or when in strict mode, return the decoding error instead.
				finalErr = &internal.BadError{Err: fmt.Errorf("sse: failed to decode server response %q: %w", string(line), err)}
				return
			case bytes.Equal(line, keepAlive):
				// Ignore keep-alive messages. Very few send this.
			case bytes.Equal(line, keepAliveHuggingface):
				// Huggingface...
			case line[0] == ':':
				// SSE comment; covers OpenRouter processing hints, etc.
			case bytes.HasPrefix(line, eventPrefix):
				// Ignore event headers. Very few send this.
			default:
				finalErr = &internal.BadError{Err: fmt.Errorf("sse: unexpected line. expected \"data: \", got %q", line)}
				return
			}
		}
	}
	return it, func() error {
		return finalErr
	}
}

var (
	dataPrefix           = []byte("data: ")
	eventPrefix          = []byte("event:")
	done                 = []byte("[DONE]")
	keepAlive            = []byte(": keep-alive")
	keepAliveHuggingface = []byte(":")
)
