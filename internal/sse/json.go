// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// JSON payload decoding for SSE streams.

package sse

import (
	"bytes"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"reflect"

	"github.com/maruel/genai/internal"
)

// JSONDecoder decodes complete SSE events into provider chunks and errors.
type JSONDecoder[T any] struct {
	events      *Reader
	providerErr error
	options     json.Options
	namedErrors bool
	readErr     error
}

// NewJSONDecoder constructs a decoder with a non-nil provider error target.
// A chunk type implementing DecodeNamedSSEErrors() opts into decoding named
// error events through that target before attempting chunk decoding.
func NewJSONDecoder[T any](events *Reader, providerErr error, lenient bool) *JSONDecoder[T] {
	var chunk T
	_, namedErrors := any(&chunk).(namedErrorEvents)
	return &JSONDecoder[T]{
		events:      events,
		providerErr: providerErr,
		options:     json.RejectUnknownMembers(!lenient),
		namedErrors: namedErrors,
	}
}

// Next returns a chunk, a stream error, or [io.EOF] when the stream ends.
func (d *JSONDecoder[T]) Next() (T, error) {
	for {
		var chunk T
		if d.readErr != nil {
			return chunk, d.readErr
		}
		event, err := d.events.Next()
		if errors.Is(err, io.EOF) {
			return chunk, io.EOF
		}
		if err != nil {
			d.readErr = &internal.BadError{Err: fmt.Errorf("sse: failed to get server response: %w", err)}
			if len(event.Data) != 0 && (!d.namedErrors || event.Name != "error") &&
				internal.DecodeJSON(event.Data, &chunk, d.options) == nil && !reflect.ValueOf(&chunk).Elem().IsZero() {
				return chunk, nil
			}
			return chunk, d.readErr
		}
		if d.namedErrors && event.Name == "error" {
			found, err := d.decodeProviderError(event.Data)
			if err != nil {
				return chunk, &internal.BadError{Err: fmt.Errorf("sse: failed to decode error event: %w", err)}
			}
			if !found {
				return chunk, &internal.BadError{Err: errors.New("sse: error event has no error details")}
			}
			return chunk, d.providerErr
		}
		if len(event.Data) == 0 {
			continue
		}
		if bytes.Equal(bytes.TrimSpace(event.Data), []byte("[DONE]")) {
			return chunk, io.EOF
		}
		err = internal.DecodeJSON(event.Data, &chunk, d.options)
		if err == nil && !reflect.ValueOf(&chunk).Elem().IsZero() {
			return chunk, nil
		}
		v := reflect.Indirect(reflect.ValueOf(d.providerErr))
		// A catch-all error map also accepts ordinary events with unknown fields.
		if err != nil || v.Kind() != reflect.Map {
			if found, _ := d.decodeProviderError(event.Data); found {
				return chunk, d.providerErr
			}
		}
		if err != nil {
			return chunk, &internal.BadError{Err: fmt.Errorf("sse: failed to decode server response %q: %w", event.Data, err)}
		}
		return chunk, nil
	}
}

func (d *JSONDecoder[T]) decodeProviderError(data []byte) (bool, error) {
	v := reflect.Indirect(reflect.ValueOf(d.providerErr))
	v.SetZero()
	if err := internal.DecodeJSON(data, d.providerErr, d.options); err != nil {
		return false, err
	}
	return !v.IsZero(), nil
}

type namedErrorEvents interface {
	DecodeNamedSSEErrors()
}
