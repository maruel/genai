// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Qwen-Audio-Live WebRTC peers: the server sends the client's offer over the WebSocket that then controls the session.

package alibaba

import (
	"context"
	"errors"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal/realtime"
)

// LivePeer is a Qwen-Audio-Live session whose audio a remote WebRTC client
// carries.
//
// Alibaba-specific behavior:
//   - [LivePeer.Plan] lists one data channel, oai-events: Alibaba refuses an
//     offer without one. The client can send commands on it, and Alibaba offers
//     no way to restrict them. Observed 2026-12-21: it can add user text, answer
//     a pending function call or a delegated task, mute its input and end the
//     session, but not change the instructions, tools or voice. The model may
//     obey user text over its instructions.
//   - [LivePeer.Answer] opens the control WebSocket and sends the offer with
//     the whole configuration. Billing starts with the offer, even one that
//     Alibaba refuses, and lasts until the WebSocket closes, whatever the
//     client's media does. A failed Answer closes it.
//   - Alibaba cannot renegotiate media: a second Answer returns
//     [github.com/maruel/genai/base.ErrNotSupported]. Recover with a new peer.
//   - [LivePeer.Session] hands over that WebSocket as a [LiveSession]. Its
//     context bounds the session.
type LivePeer struct {
	peer *realtime.Peer
}

// Plan implements [genai.RealtimePeer].
func (p *LivePeer) Plan(context.Context) (genai.RealtimePeerPlan, error) {
	return genai.RealtimePeerPlan{DataChannels: []genai.RealtimeDataChannel{{Label: "oai-events"}}}, nil
}

// Answer implements [genai.RealtimePeer].
func (p *LivePeer) Answer(ctx context.Context, offerSDP string) (string, error) {
	return p.peer.Answer(ctx, offerSDP)
}

// Session implements [genai.RealtimePeer]. The plan relays no channel, so relay
// must be nil.
func (p *LivePeer) Session(ctx context.Context, relay genai.RealtimeRelay) (genai.RealtimeSession, error) {
	return p.peer.Session(ctx, relay)
}

// Close implements [genai.RealtimePeer]. Before Session, it ends an answered
// session.
func (p *LivePeer) Close() error {
	return p.peer.Close()
}

// liveCalls implements [realtime.PeerCalls] over one control WebSocket, which
// Create opens and Attach or End takes. [realtime.Peer] orders the calls.
type liveCalls struct {
	c       *Client
	cfg     liveSetup
	session *LiveSession
}

// Create implements [realtime.PeerCalls]. It ends the session it fails to set
// up.
func (p *liveCalls) Create(ctx context.Context, offerSDP string) (string, string, error) {
	// The connection outlives ctx, which bounds only the setup.
	life, cancel := context.WithCancel(context.WithoutCancel(ctx))
	stop := context.AfterFunc(ctx, cancel)
	ws, err := realtime.Dial(life, p.cfg.endpoint+"?model="+liveModel, p.c.HTTPClient(), 4<<20, 0, 0)
	if err != nil {
		stop()
		cancel()
		return "", "", errors.Join(ctx.Err(), err)
	}
	s := newLiveSession(ws, p.cfg.session.Tools)
	answer, err := s.setup(ctx, &p.cfg.session, offerSDP)
	if !stop() && err == nil {
		err = ctx.Err()
	}
	if err != nil {
		return "", "", errors.Join(err, s.Close()) //nolint:contextcheck // io.Closer takes no context; Close bounds its own duration.
	}
	p.session = s
	return s.info.ID, answer, nil
}

// Attach implements [realtime.PeerCalls].
func (p *liveCalls) Attach(ctx context.Context, _ string, _ genai.RealtimeRelay) (genai.RealtimeSession, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s := p.session
	s.release = context.AfterFunc(ctx, func() { s.ws.Abort(ctx.Err()) })
	return s, nil
}

// End implements [realtime.PeerCalls].
func (p *liveCalls) End(context.Context, string) error {
	return p.session.Close() //nolint:contextcheck // io.Closer takes no context; Close bounds its own duration.
}

var (
	_ genai.RealtimePeer = (*LivePeer)(nil)
	_ realtime.PeerCalls = (*liveCalls)(nil)
)
