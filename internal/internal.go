// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// shared internals: Validatable, context logger, strict JSON decoding, unknown fields, redirects, MIME types, list cursors

// Package internal provides shared utilities for the genai library.
package internal

import (
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"log/slog"
	"mime"
	"net/http"
	"net/url"
	"reflect"
	"strings"

	"github.com/maruel/httpjson"
)

//go:generate go run regen_docs.go ..
//go:generate go run regen_readme.go ..
//go:generate go run regen_scoreboards.go ..

// BeLenient is used by all clients to enable or disable base.ProviderBase.Lenient.
//
// It is true by default. Tests must manually set it to false.
var BeLenient = true

// Validatable is an interface to an object that can be validated.
type Validatable interface {
	// Validate ensures the object is valid.
	Validate() error
}

// Logger retrieves a [slog.Logger] from the context if any, otherwise returns [slog.Default]().
func Logger(ctx context.Context) *slog.Logger {
	v := ctx.Value(contextKey{})
	switch v := v.(type) {
	case *slog.Logger:
		return v
	default:
		return slog.Default()
	}
}

// WithLogger injects a [slog.Logger] into the context. It can be retrieved with Logger().
func WithLogger(ctx context.Context, logger *slog.Logger) context.Context {
	return context.WithValue(ctx, contextKey{}, logger)
}

// JSONMarshalOptions preserves deterministic map order and the null
// representation of nil collections in genai's serialized output.
var JSONMarshalOptions = json.JoinOptions(
	json.Deterministic(true),
	json.FormatNilMapAsNull(true),
	json.FormatNilSliceAsNull(true),
)

// RawNumbers decodes JSON numbers into any as their literal [jsontext.Value],
// for callers that must preserve the exact spelling.
var RawNumbers = json.WithUnmarshalers(json.UnmarshalFromFunc(func(d *jsontext.Decoder, v *any) error {
	if d.PeekKind() != jsontext.KindNumber {
		return errors.ErrUnsupported
	}
	b, err := d.ReadValue()
	if err != nil {
		return err
	}
	*v = b
	return nil
}))

// UnmarshalJSON decodes a provider message using the default provider policy.
func UnmarshalJSON(data []byte, out any) error {
	return DecodeJSON(data, out, json.RejectUnknownMembers(!BeLenient))
}

// JSONDecoderOptions inherits the active options, filling in the default provider
// policy when the decoder has no explicit unknown-field setting.
func JSONDecoderOptions(d *jsontext.Decoder) json.Options {
	opts := d.Options()
	if _, ok := json.GetOption(opts, json.RejectUnknownMembers); !ok {
		return json.JoinOptions(opts, json.RejectUnknownMembers(!BeLenient))
	}
	return opts
}

// DecodeJSON decodes a provider message. Strict decoding collects all extra
// keys for diagnostics when the target's fields can be inspected.
func DecodeJSON(data []byte, out any, opts json.Options) error {
	err := json.Unmarshal(data, out, opts)
	strict, _ := json.GetOption(opts, json.RejectUnknownMembers)
	if err == nil || !strict {
		return err
	}
	if e, ok := errors.AsType[*json.SemanticError](err); ok && (e.Err == nil || errors.Is(e.Err, json.ErrUnknownName)) {
		var v any
		if json.Unmarshal(data, &v) == nil {
			switch v.(type) {
			case map[string]any, []any:
				if extra := errors.Join(httpjson.FindExtraKeys(reflect.TypeOf(out), v)...); extra != nil {
					return extra
				}
			}
		}
	}
	return err
}

// IsUnknownJSONField reports whether err describes an unknown object member.
func IsUnknownJSONField(err error) bool {
	_, ok := errors.AsType[*httpjson.UnknownFieldError](err)
	return ok || errors.Is(err, json.ErrUnknownName)
}

//

// SameOriginRedirect is an [http.Client] CheckRedirect policy for a client whose
// transport attaches credentials to every request. It refuses a redirect that
// changes the scheme or host, so the credentials stay with the configured
// server, and keeps net/http's default limit of 10 redirects.
func SameOriginRedirect(req *http.Request, via []*http.Request) error {
	first := via[0].URL
	if req.URL.Scheme != first.Scheme || !strings.EqualFold(req.URL.Host, first.Host) {
		return errors.New("refusing redirect to a different origin")
	}
	if len(via) >= 10 {
		return errors.New("stopped after 10 redirects")
	}
	return nil
}

// MimeByExt returns the mime type for the given extension.
//
// It works around OS-specific bugs for audio and markdown.
func MimeByExt(ext string) string {
	switch ext {
	case ".aac":
		return "audio/aac"
	case ".flac":
		return "audio/flac"
	case ".wav":
		return "audio/wav"
	case ".webm":
		// Go 1.26 builtin has "audio/webm" which is incorrect for the video
		// container format. Override to match the IANA registry.
		return "video/webm"
	case ".md":
		// It is the case on linux but it is blank on macOS (!?)
		return "text/markdown"
	default:
		return mime.TypeByExtension(ext)
	}
}

// PageCursor is a position in a paginated listing.
type PageCursor struct {
	// Param is the query parameter that carries Value. It is empty for the first page.
	Param string
	Value string
}

// Set adds the cursor to q. It does nothing for the first page.
func (p *PageCursor) Set(q url.Values) {
	if p.Param != "" {
		q.Set(p.Param, p.Value)
	}
}

// PageCursors walks a paginated listing and rejects cursors that would loop forever.
//
// The zero value starts at the first page.
type PageCursors struct {
	Current PageCursor

	seen map[PageCursor]struct{}
}

// Add moves to the page identified by value.
func (p *PageCursors) Add(param, value string) error {
	if value == "" {
		return fmt.Errorf("missing %s cursor for the next page", param)
	}
	c := PageCursor{Param: param, Value: value}
	if _, ok := p.seen[c]; ok {
		return fmt.Errorf("repeated %s cursor %q", param, value)
	}
	if p.seen == nil {
		p.seen = make(map[PageCursor]struct{})
	}
	p.seen[c] = struct{}{}
	p.Current = c
	return nil
}

// BadError is a bad error that must stop the smoke test.
type BadError struct {
	Err error
}

func (b *BadError) Error() string {
	return b.Err.Error()
}

func (b *BadError) Unwrap() error {
	return b.Err
}

//

type contextKey struct{}

// TypeName returns the unqualified type name, dereferencing pointers as needed.
func TypeName(v any) string {
	t := reflect.TypeOf(v)
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	return t.Name()
}
