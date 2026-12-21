// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// WebRTC peers whose provider answers one offer.

package realtime

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
)

// PeerCalls is the provider side of a [Peer].
type PeerCalls interface {
	// Create posts the client's offer, which starts a provider session, and
	// returns the session ID and the SDP answer. When it fails after the
	// provider session started, it returns the ID with the error, and the
	// [Peer] ends the session.
	Create(ctx context.Context, offerSDP string) (id, answerSDP string, err error)
	// Attach opens the control session of session id. Closing it ends the
	// provider session. relay carries the data channels that the plan relays,
	// nil when it relays none.
	Attach(ctx context.Context, id string, relay genai.RealtimeRelay) (genai.RealtimeSession, error)
	// End ends session id, which has no control session. It bounds its own
	// duration.
	End(ctx context.Context, id string) error
}

// Peer implements the lifecycle of a [genai.RealtimePeer] whose provider
// answers a single offer and cannot renegotiate its media. It ends the provider
// session unless a control session owns it.
type Peer struct {
	name  string
	calls PeerCalls
	// relayed reports that the plan relays data channels.
	relayed bool

	mu sync.Mutex
	// id is the session ID once Answer succeeded.
	id string
	// answering, attached and closed track the lifecycle.
	answering bool
	attached  bool
	closed    bool
}

// NewPeer returns a peer over calls whose errors start with name. relayed
// reports that its plan relays data channels.
func NewPeer(name string, calls PeerCalls, relayed bool) *Peer {
	return &Peer{name: name, calls: calls, relayed: relayed}
}

// Answer implements [genai.RealtimePeer].
func (p *Peer) Answer(ctx context.Context, offerSDP string) (string, error) {
	if offerSDP == "" {
		return "", p.error("offer SDP is required")
	}
	p.mu.Lock()
	switch {
	case p.closed:
		p.mu.Unlock()
		return "", p.error("peer closed")
	case p.answering || p.id != "":
		p.mu.Unlock()
		return "", fmt.Errorf("%s: renegotiation: %w", p.name, &base.ErrNotSupported{Options: []string{"RealtimePeer.Answer"}})
	}
	p.answering = true
	p.mu.Unlock()
	id, answer, err := p.calls.Create(ctx, offerSDP)
	p.mu.Lock()
	p.answering = false
	if err == nil && p.closed {
		err = p.error("peer closed")
	}
	if err == nil {
		p.id = id
	}
	p.mu.Unlock()
	if err != nil {
		if id != "" {
			err = errors.Join(err, p.calls.End(context.WithoutCancel(ctx), id))
		}
		return "", err
	}
	return answer, nil
}

// Session implements [genai.RealtimePeer]. relay must be nil unless the plan
// relays data channels.
func (p *Peer) Session(ctx context.Context, relay genai.RealtimeRelay) (genai.RealtimeSession, error) {
	if relay != nil && !p.relayed {
		return nil, p.error("the plan relays no data channel")
	}
	if relay == nil && p.relayed {
		return nil, p.error("Session requires a relay")
	}
	p.mu.Lock()
	switch {
	case p.closed:
		p.mu.Unlock()
		return nil, p.error("peer closed")
	case p.id == "":
		p.mu.Unlock()
		return nil, p.error("Session requires an answered offer")
	case p.attached:
		p.mu.Unlock()
		return nil, p.error("Session called twice")
	}
	p.attached = true
	id := p.id
	p.mu.Unlock()
	s, err := p.calls.Attach(ctx, id, relay)
	if err != nil {
		p.mu.Lock()
		p.attached = false
		closed := p.closed
		p.mu.Unlock()
		if closed {
			// Close ran meanwhile and left the session to this call.
			err = errors.Join(err, p.calls.End(context.WithoutCancel(ctx), id))
		}
		return nil, err
	}
	return s, nil
}

// Close implements [genai.RealtimePeer].
func (p *Peer) Close() error {
	p.mu.Lock()
	p.closed = true
	id, attached := p.id, p.attached
	p.mu.Unlock()
	if id == "" || attached {
		return nil
	}
	return p.calls.End(context.Background(), id)
}

func (p *Peer) error(msg string) error {
	return errors.New(p.name + ": " + msg)
}

// HTTPURL returns the http or https form of a ws or wss URL.
func HTTPURL(ws string) string {
	if s, ok := strings.CutPrefix(ws, "wss://"); ok {
		return "https://" + s
	}
	return "http://" + strings.TrimPrefix(ws, "ws://")
}
