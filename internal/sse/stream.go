// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Response-body cleanup and prefetching for streamed JSON events.

package sse

import (
	"context"
	"errors"
	"io"
	"iter"
	"sync"
)

var errStreamStopped = errors.New("sse: iteration stopped")

// StreamJSON prefetches JSON chunks and takes ownership of body and the
// cancel function for its HTTP request. Breaking iteration cancels the
// request so the worker can close the body. The finish function cancels
// the request even if iteration never started, waits for cleanup, and
// returns any stream error observed before stopping.
func StreamJSON[T any](ctx context.Context, cancel context.CancelCauseFunc, body io.ReadCloser, providerErr error, lenient bool) (chunks iter.Seq[T], finish func() error) {
	out := make(chan T, 16)
	stop := func() { cancel(errStreamStopped) }

	var streamErr error
	var worker sync.WaitGroup
	worker.Go(func() {
		defer close(out)
		defer func() { _ = body.Close() }()
		decoder := NewJSONDecoder[T](NewReader(body), providerErr, lenient)
		for {
			pkt, err := decoder.Next()
			// Next can recover a final chunk and report the read failure on
			// the following call. Save the failure before yielding the chunk.
			terminalErr := err
			if terminalErr == nil {
				terminalErr = decoder.readErr
			}
			if terminalErr != nil {
				streamErr = streamError(ctx, terminalErr)
			}
			if err != nil {
				return
			}
			select {
			case <-ctx.Done():
				if streamErr == nil {
					streamErr = streamError(ctx, context.Cause(ctx))
				}
				return
			case out <- pkt:
			}
			if terminalErr != nil {
				return
			}
		}
	})

	return func(yield func(T) bool) {
			defer stop()
			for pkt := range out {
				if !yield(pkt) {
					return
				}
			}
		}, func() error {
			stop()
			worker.Wait()
			return streamErr
		}
}

func streamError(ctx context.Context, err error) error {
	if errors.Is(err, io.EOF) {
		return nil
	}
	if errors.Is(context.Cause(ctx), errStreamStopped) &&
		(errors.Is(err, errStreamStopped) || errors.Is(err, context.Canceled)) {
		return nil
	}
	return err
}
