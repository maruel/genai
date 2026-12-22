// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Server-Sent Events reader: event stream parsing, provider payload decoding

// Package sse reads Server-Sent Events (SSE) streams and decodes provider payloads.
//
// https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation
package sse

import (
	"bufio"
	"bytes"
	"errors"
	"io"
)

// Event is a complete server-sent event.
type Event struct {
	// Name is empty for an event with the default type.
	Name string
	Data []byte
}

// Reader assembles SSE events from an input stream.
type Reader struct {
	input     *bufio.Reader
	line      []byte
	data      []byte
	firstLine bool
	skipLF    bool
}

// NewReader constructs an SSE reader.
func NewReader(input io.Reader) *Reader {
	return &Reader{input: bufio.NewReader(input), firstLine: true}
}

// Next returns the next complete event or an error. At clean EOF it discards
// an unfinished event. If the input returns [io.ErrUnexpectedEOF] between
// lines, Next also returns the pending event so a decoder can recover complete
// records. The returned Data is valid until the next call to Next.
func (r *Reader) Next() (Event, error) {
	var name string
	r.data = r.data[:0]
	for {
		line, err := r.readLine()
		if err != nil {
			if errors.Is(err, io.ErrUnexpectedEOF) && len(r.line) == 0 && len(r.data) != 0 {
				return r.event(name), err
			}
			return Event{}, err
		}
		if r.firstLine {
			r.firstLine = false
			line = bytes.TrimPrefix(line, []byte("\uFEFF"))
		}
		if len(line) == 0 {
			if len(r.data) != 0 {
				return r.event(name), nil
			}
			name = ""
			continue
		}

		field, value, _ := bytes.Cut(line, []byte(":"))
		value = bytes.TrimPrefix(value, []byte(" "))
		switch string(field) {
		case "event":
			name = string(value)
		case "data":
			r.data = append(r.data, value...)
			r.data = append(r.data, '\n')
		}
	}
}

func (r *Reader) event(name string) Event {
	return Event{Name: name, Data: r.data[:len(r.data)-1]}
}

func (r *Reader) readLine() ([]byte, error) {
	r.line = r.line[:0]
	for {
		if r.input.Buffered() == 0 {
			if _, err := r.input.Peek(1); err != nil {
				return nil, err
			}
		}
		buf, _ := r.input.Peek(r.input.Buffered())
		if r.skipLF {
			r.skipLF = false
			if buf[0] == '\n' {
				_, _ = r.input.Discard(1)
				continue
			}
		}
		i := bytes.IndexAny(buf, "\r\n")
		if i < 0 {
			r.line = append(r.line, buf...)
			_, _ = r.input.Discard(len(buf))
			continue
		}
		r.skipLF = buf[i] == '\r'
		r.line = append(r.line, buf[:i]...)
		_, _ = r.input.Discard(i + 1)
		return r.line, nil
	}
}
