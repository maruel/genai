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
	"slices"

	"github.com/maruel/genai"
)

// Transport is the message connection a session runs over: a provider
// WebSocket ([Conn]) or data channels the remote client relays ([Relay]).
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

// Relay carries relayed data channels, identified by their labels, over a
// [genai.RealtimeRelay]. Its [Transport] methods use the first channel. The
// caller of [genai.RealtimePeer.Session] owns the relay; Shutdown only stops
// using it. Cancelling a per-call I/O context terminates the connection, as on
// [Conn].
type Relay struct {
	r      genai.RealtimeRelay
	labels []string
	ctx    context.Context
	cancel context.CancelCauseFunc
}

// NewRelay returns the connection of the channels labelled labels, at least
// one, over r.
func NewRelay(r genai.RealtimeRelay, labels ...string) *Relay {
	ctx, cancel := context.WithCancelCause(context.Background())
	return &Relay{r: r, labels: labels, ctx: ctx, cancel: cancel}
}

// Err implements [Transport].
func (c *Relay) Err() error {
	return context.Cause(c.ctx)
}

// Done implements [Transport].
func (c *Relay) Done() <-chan struct{} {
	return c.ctx.Done()
}

// Read implements [Transport]. It returns the next message of any channel.
func (c *Relay) Read(ctx context.Context) ([]byte, error) {
	m, err := c.ReadMessage(ctx)
	return m.Data, err
}

// ReadMessage returns the next message of any channel. A message on a channel
// without one of the connection's labels terminates the connection.
func (c *Relay) ReadMessage(ctx context.Context) (genai.RealtimeRelayMessage, error) {
	if err := c.Err(); err != nil {
		return genai.RealtimeRelayMessage{}, err
	}
	ctx, stop := c.bind(ctx)
	defer stop()
	m, err := c.r.Read(ctx)
	if err != nil {
		return genai.RealtimeRelayMessage{}, c.fail(ctx, err)
	}
	if !slices.Contains(c.labels, m.Label) {
		c.cancel(fmt.Errorf("relayed message on unexpected data channel %q", m.Label))
		return genai.RealtimeRelayMessage{}, c.Err()
	}
	return m, nil
}

// Write implements [Transport].
func (c *Relay) Write(ctx context.Context, data []byte) error {
	return c.WriteTo(ctx, c.labels[0], data)
}

// WriteTo writes one text message on the channel labelled label. An error
// terminates the connection.
func (c *Relay) WriteTo(ctx context.Context, label string, data []byte) error {
	if err := c.Err(); err != nil {
		return err
	}
	ctx, stop := c.bind(ctx)
	defer stop()
	if err := c.r.Send(ctx, genai.RealtimeRelayMessage{Label: label, Data: data}); err != nil {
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
