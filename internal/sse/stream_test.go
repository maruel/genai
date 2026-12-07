// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for stream shutdown and response-body ownership.

package sse

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/iotest"
	"testing/synctest"
	"time"
)

func TestStreamJSON(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		t.Run("http_request_canceled_on_break", func(t *testing.T) {
			t.Parallel()
			requestDone := make(chan struct{})
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				defer close(requestDone)
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, "data: {\"message\":\"partial\"}\n\n")
				if err := http.NewResponseController(w).Flush(); err != nil {
					t.Error(err)
					return
				}
				<-req.Context().Done()
			}))
			t.Cleanup(server.Close)
			parent, stop := context.WithTimeout(t.Context(), 5*time.Second)
			t.Cleanup(stop)
			ctx, cancel := context.WithCancelCause(parent)
			t.Cleanup(func() { cancel(nil) })
			req, err := http.NewRequestWithContext(ctx, http.MethodGet, server.URL, http.NoBody)
			if err != nil {
				t.Fatal(err)
			}
			resp, err := server.Client().Do(req) //nolint:bodyclose // StreamJSON owns the response body.
			if err != nil {
				t.Fatal(err)
			}
			chunks, finish := StreamJSON[testChunk](ctx, cancel, resp.Body, &testProviderError{}, false)
			var got string
			for pkt := range chunks {
				got = pkt.Message
				break
			}
			if ctx.Err() == nil {
				t.Fatal("breaking iteration did not cancel the request context")
			}
			if err := finish(); err != nil {
				t.Fatal(err)
			}
			if got != "partial" {
				t.Fatalf("first chunk = %q", got)
			}
			select {
			case <-requestDone:
			case <-parent.Done():
				t.Fatal("breaking iteration did not cancel the HTTP request")
			}
		})

		t.Run("early_exit", func(t *testing.T) {
			t.Parallel()
			for _, tt := range []struct {
				name  string
				count int
			}{
				{name: "blocked_read", count: 1},
				{name: "full_prefetch_buffer", count: 32},
			} {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()
					synctest.Test(t, func(t *testing.T) {
						ctx, cancel := context.WithCancelCause(t.Context())
						body := &blockingStreamBody{
							ctx:    ctx,
							data:   strings.NewReader(strings.Repeat("data: {\"message\":\"partial\"}\n\n", tt.count)),
							closed: make(chan struct{}),
						}
						chunks, finish := StreamJSON[testChunk](ctx, cancel, body, &testProviderError{}, false)
						synctest.Wait()
						var got string
						for pkt := range chunks {
							got = pkt.Message
							break
						}
						if got != "partial" {
							t.Fatalf("first chunk = %q", got)
						}
						if err := finish(); err != nil {
							t.Fatal(err)
						}
						select {
						case <-body.closed:
						default:
							t.Fatal("breaking iteration did not close the body")
						}
					})
				})
			}
		})

		t.Run("finish_without_iteration", func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				ctx, cancel := context.WithCancelCause(t.Context())
				body := &blockingStreamBody{ctx: ctx, data: strings.NewReader(""), closed: make(chan struct{})}
				_, finish := StreamJSON[testChunk](ctx, cancel, body, &testProviderError{}, false)
				synctest.Wait()
				if err := finish(); err != nil {
					t.Fatal(err)
				}
				select {
				case <-body.closed:
				default:
					t.Fatal("finish did not close the unread body")
				}
			})
		})
	})

	t.Run("error", func(t *testing.T) {
		t.Parallel()
		t.Run("cancellation_cause", func(t *testing.T) {
			t.Parallel()
			for _, tt := range []struct {
				name  string
				count int
			}{
				{name: "blocked_read", count: 0},
				{name: "full_prefetch_buffer", count: 32},
			} {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()
					synctest.Test(t, func(t *testing.T) {
						parent, stop := context.WithCancelCause(t.Context())
						t.Cleanup(func() { stop(nil) })
						ctx, cancel := context.WithCancelCause(parent)
						body := &blockingStreamBody{
							ctx:    ctx,
							data:   strings.NewReader(strings.Repeat("data: {\"message\":\"partial\"}\n\n", tt.count)),
							closed: make(chan struct{}),
						}
						_, finish := StreamJSON[testChunk](ctx, cancel, body, &testProviderError{}, false)
						synctest.Wait()
						cause := errors.New("intentional cancellation")
						stop(cause)
						synctest.Wait()
						select {
						case <-body.closed:
						default:
							t.Fatal("cancellation did not close the body")
						}
						if err := finish(); !errors.Is(err, cause) {
							t.Fatalf("finish returned %v, want %v", err, cause)
						}
					})
				})
			}
		})
		t.Run("read_error_before_break", func(t *testing.T) {
			t.Parallel()
			body := io.NopCloser(io.MultiReader(strings.NewReader("data: {\"message\":\"partial\"}\n"), iotest.ErrReader(io.ErrUnexpectedEOF)))
			ctx, cancel := context.WithCancelCause(t.Context())
			chunks, finish := StreamJSON[testChunk](ctx, cancel, body, &testProviderError{}, false)
			var got string
			for pkt := range chunks {
				got = pkt.Message
				break
			}
			if got != "partial" {
				t.Fatalf("first chunk = %q", got)
			}
			if err := finish(); !errors.Is(err, io.ErrUnexpectedEOF) {
				t.Fatalf("finish returned %v, want unexpected EOF", err)
			}
		})
	})
}

type blockingStreamBody struct {
	ctx    context.Context
	data   *strings.Reader
	closed chan struct{}
}

func (b *blockingStreamBody) Read(p []byte) (int, error) {
	if b.data.Len() != 0 {
		return b.data.Read(p)
	}
	<-b.ctx.Done()
	return 0, context.Cause(b.ctx)
}

func (b *blockingStreamBody) Close() error {
	close(b.closed)
	return nil
}
