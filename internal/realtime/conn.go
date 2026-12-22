// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// realtime WebSocket Conn: cancellable dial, bounded reads, writes, close and handshake errors

// Package realtime provides cancellable WebSocket I/O with bounded reads,
// relayed data channel I/O, and input checks for realtime providers.
package realtime

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"sync"
	"time"

	"github.com/coder/websocket"

	"github.com/maruel/genai/internal"
)

// Conn owns one connection, its lifetime cancellation, and an optional keepalive worker.
// The provider runs one Read loop; writes can run concurrently. Cancelling a
// per-call I/O context terminates the connection, as does lifetime cancellation.
type Conn struct {
	ws       *websocket.Conn
	ctx      context.Context
	cancel   context.CancelCauseFunc
	closed   chan struct{}
	closeErr error
	wg       sync.WaitGroup
}

// Dial opens a connection using the provider's HTTP authentication and transport.
// maxReadBytes bounds inbound messages and must be positive. A zero pingInterval
// disables keepalive; otherwise pingInterval and pingTimeout must be positive.
// Call Close once on success.
func Dial(ctx context.Context, url string, hc *http.Client, maxReadBytes int, pingInterval, pingTimeout time.Duration) (*Conn, error) {
	if maxReadBytes <= 0 {
		return nil, errors.New("realtime read limit must be positive")
	}
	// Never let an authentication wrapper reapply credentials to a redirected
	// origin. Copy the client so the caller's redirect policy remains unchanged.
	client := *hc
	client.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if err := internal.SameOriginRedirect(req, via); err != nil {
			return fmt.Errorf("realtime WebSocket upgrade: %w", err)
		}
		if hc.CheckRedirect != nil {
			return hc.CheckRedirect(req, via)
		}
		return nil
	}
	// coder/websocket owns the response body, including failed upgrades.
	ws, resp, err := websocket.Dial(ctx, url, &websocket.DialOptions{HTTPClient: &client}) //nolint:bodyclose // coder/websocket owns and closes upgrade response bodies.
	if err != nil {
		// Handshake errors may include URL credentials or response bodies.
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		h := &HandshakeError{}
		if resp != nil {
			h.StatusCode = resp.StatusCode
		}
		return nil, h
	}
	ws.SetReadLimit(int64(maxReadBytes))
	life, cancel := context.WithCancelCause(ctx)
	c := &Conn{ws: ws, ctx: life, cancel: cancel, closed: make(chan struct{})}
	context.AfterFunc(life, func() {
		if err := ws.CloseNow(); err != nil && !errors.Is(err, net.ErrClosed) && !errors.Is(err, io.EOF) {
			// A read/write failure may already have closed the socket. Unexpected
			// cleanup failures are retained without echoing peer-controlled text.
			c.closeErr = errors.New("realtime WebSocket cleanup failed")
		}
		close(c.closed)
	})
	if pingInterval != 0 {
		c.wg.Go(func() {
			ticker := time.NewTicker(pingInterval)
			defer ticker.Stop()
			for {
				select {
				case <-life.Done():
					return
				case <-ticker.C:
					pingCtx, stop := context.WithTimeout(life, pingTimeout)
					err := ws.Ping(pingCtx)
					stop()
					if err != nil {
						if life.Err() == nil {
							cancel(errors.New("realtime WebSocket keepalive failed"))
						}
						return
					}
				}
			}
		})
	}
	return c, nil
}

// Err returns the terminal cause, if any.
func (c *Conn) Err() error {
	return context.Cause(c.ctx)
}

// Done is closed when the connection terminates, including lifetime cancellation.
func (c *Conn) Done() <-chan struct{} {
	return c.ctx.Done()
}

// Read returns one owned data message. Providers decode its JSON payload.
// Gemini uses binary messages; OpenAI uses text messages. I/O errors terminate the session.
func (c *Conn) Read(ctx context.Context) ([]byte, error) {
	_, data, err := c.ReadMessage(ctx)
	return data, err
}

// ReadMessage returns one owned data message and reports whether it is
// binary, for protocols that interleave JSON text with raw binary media, such
// as MOSS-Live. I/O errors terminate the session.
func (c *Conn) ReadMessage(ctx context.Context) (binary bool, data []byte, err error) {
	if err := c.Err(); err != nil {
		return false, nil, err
	}
	typ, data, err := c.ws.Read(ctx)
	if err != nil {
		return false, nil, c.fail(ctx, err)
	}
	return typ == websocket.MessageBinary, data, nil
}

// WriteRaw writes one complete text message under sendMu. It rejects empty
// messages and leaves message validation to the caller. A failed write cannot
// be retried safely.
func WriteRaw(ctx context.Context, c Transport, sendMu chan struct{}, data []byte) error {
	if len(data) == 0 {
		return errors.New("raw realtime message is empty")
	}
	select {
	case sendMu <- struct{}{}:
		defer func() { <-sendMu }()
	case <-ctx.Done():
		return ctx.Err()
	case <-c.Done():
		return c.Err()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := c.Err(); err != nil {
		return err
	}
	return c.Write(ctx, data)
}

// Write writes one text message. A failed write cannot be retried safely.
func (c *Conn) Write(ctx context.Context, data []byte) error {
	return c.write(ctx, websocket.MessageText, data)
}

// WriteBinary writes one binary message. A failed write cannot be retried safely.
func (c *Conn) WriteBinary(ctx context.Context, data []byte) error {
	return c.write(ctx, websocket.MessageBinary, data)
}

// Abort terminates the connection because a recognized provider message is invalid.
func (c *Conn) Abort(err error) {
	c.cancel(err)
}

// Shutdown performs the WebSocket close handshake, then cleans up like Close.
// The peer reads the close frame after every message written before it, and
// the handshake drains inbound messages until the peer closes, up to 5
// seconds. Close drops the socket without a close frame, so a peer may stop
// reading before it handles the last messages.
func (c *Conn) Shutdown() error {
	if c.Err() == nil {
		// Best effort: a peer that is gone or does not answer ends the session anyway.
		_ = c.ws.Close(websocket.StatusNormalClosure, "")
	}
	return c.Close()
}

// Close stops I/O and waits for socket and worker cleanup.
func (c *Conn) Close() error {
	c.cancel(io.EOF)
	<-c.closed
	c.wg.Wait()
	return c.closeErr
}

func (c *Conn) write(ctx context.Context, typ websocket.MessageType, data []byte) error {
	if err := c.Err(); err != nil {
		return err
	}
	if err := c.ws.Write(ctx, typ, data); err != nil {
		return c.fail(ctx, err)
	}
	return nil
}

func (c *Conn) fail(ctx context.Context, err error) error {
	if cause := c.Err(); cause != nil {
		return cause
	}
	switch {
	case ctx.Err() != nil:
		err = ctx.Err()
	case websocket.CloseStatus(err) == websocket.StatusNormalClosure || websocket.CloseStatus(err) == websocket.StatusGoingAway:
		err = io.EOF
	default:
		// The close reason is provider-authored and distinguishes failures
		// sharing a status, such as Gemini Live's 1008 causes. RFC 6455 caps
		// it at 123 bytes.
		if ce, ok := errors.AsType[websocket.CloseError](err); ok {
			err = &CloseError{Code: int(ce.Code), Reason: ce.Reason}
		} else {
			// Transport errors can embed local addresses; preserve the category only.
			err = errors.New("realtime WebSocket I/O failed")
		}
	}
	c.cancel(err)
	return c.Err()
}

// CloseError is a close the server sent with a status other than normal
// closure or going away: the server's answer, not a transport failure.
type CloseError struct {
	Code   int
	Reason string
}

func (e *CloseError) Error() string {
	return fmt.Sprintf("realtime WebSocket closed (status %d): %q", e.Code, e.Reason)
}

// HandshakeError is a failed WebSocket opening handshake. It omits the
// response body and URL, which may hold credentials.
type HandshakeError struct {
	// StatusCode is the HTTP status of the rejected upgrade, or zero when no
	// response arrived.
	StatusCode int
}

func (e *HandshakeError) Error() string {
	if e.StatusCode == 0 {
		return "realtime WebSocket handshake failed"
	}
	return fmt.Sprintf("realtime WebSocket handshake failed: HTTP %d", e.StatusCode)
}
