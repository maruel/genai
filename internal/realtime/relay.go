// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Relayed data channel connections: a WebRTC client carries a provider's event channel for the server.

package realtime

import (
	"context"
	"errors"
	"fmt"
	"io"

	"github.com/maruel/genai"
)

// Transport is the message connection a session runs over: a provider
// WebSocket ([Conn]) or a data channel the remote client relays ([Relay]).
type Transport interface {
	// Err returns the terminal cause, if any.
	Err() error
	// Done is closed when the connection terminates.
	Done() <-chan struct{}
	// Read returns one owned message. An error terminates the connection.
	Read(ctx context.Context) ([]byte, error)
	// Write writes one text message. An error terminates the connection.
	Write(ctx context.Context, data []byte) error
	// Abort terminates the connection because a recognized provider message
	// is invalid.
	Abort(err error)
	// Shutdown ends the connection after the messages written before it.
	Shutdown() error
}

// Relay carries one relayed data channel, identified by its label, over a
// [genai.RealtimeRelay]. The caller of [genai.RealtimePeer.Session] owns the
// relay; Shutdown only stops using it. Cancelling a per-call I/O context
// terminates the connection, as on [Conn].
type Relay struct {
	r      genai.RealtimeRelay
	label  string
	ctx    context.Context
	cancel context.CancelCauseFunc
}

// NewRelay returns the connection of the channel labelled label over r.
func NewRelay(r genai.RealtimeRelay, label string) *Relay {
	ctx, cancel := context.WithCancelCause(context.Background())
	return &Relay{r: r, label: label, ctx: ctx, cancel: cancel}
}

// Err implements [Transport].
func (c *Relay) Err() error {
	return context.Cause(c.ctx)
}

// Done implements [Transport].
func (c *Relay) Done() <-chan struct{} {
	return c.ctx.Done()
}

// Read implements [Transport]. A message on another channel terminates the
// connection.
func (c *Relay) Read(ctx context.Context) ([]byte, error) {
	if err := c.Err(); err != nil {
		return nil, err
	}
	ctx, stop := c.bind(ctx)
	defer stop()
	m, err := c.r.Read(ctx)
	if err != nil {
		return nil, c.fail(ctx, err)
	}
	if m.Label != c.label {
		c.cancel(fmt.Errorf("relayed message on unexpected data channel %q", m.Label))
		return nil, c.Err()
	}
	return m.Data, nil
}

// Write implements [Transport].
func (c *Relay) Write(ctx context.Context, data []byte) error {
	if err := c.Err(); err != nil {
		return err
	}
	ctx, stop := c.bind(ctx)
	defer stop()
	if err := c.r.Send(ctx, genai.RealtimeRelayMessage{Label: c.label, Data: data}); err != nil {
		return c.fail(ctx, err)
	}
	return nil
}

// Abort implements [Transport].
func (c *Relay) Abort(err error) {
	c.cancel(err)
}

// Shutdown implements [Transport]. The relay has no close handshake: it stops
// using the relay, whose Send already delivered the earlier messages.
func (c *Relay) Shutdown() error {
	c.cancel(io.EOF)
	return nil
}

// bind returns ctx, also cancelled when the connection terminates.
func (c *Relay) bind(ctx context.Context) (context.Context, func()) {
	ctx, cancel := context.WithCancelCause(ctx)
	stop := context.AfterFunc(c.ctx, func() { cancel(context.Cause(c.ctx)) })
	return ctx, func() {
		stop()
		cancel(nil)
	}
}

// fail terminates the connection with the cause of a relay error.
func (c *Relay) fail(ctx context.Context, err error) error {
	if cause := c.Err(); cause != nil {
		return cause
	}
	if ctx.Err() != nil {
		err = context.Cause(ctx)
	} else if !errors.Is(err, io.EOF) {
		err = fmt.Errorf("realtime relay: %w", err)
	}
	c.cancel(err)
	return c.Err()
}

var (
	_ Transport = (*Conn)(nil)
	_ Transport = (*Relay)(nil)
)
