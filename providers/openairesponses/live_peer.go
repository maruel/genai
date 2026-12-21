// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// GPT-Live WebRTC peers: the server posts the client's offer and controls the session over a sideband.

package openairesponses

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
)

// Bounds of the sideband attach and its replay.
const (
	// liveAttachAttempts bounds the attempts while the sideband answers 503,
	// which OpenAI documents as transient.
	liveAttachAttempts = 3
	liveAttachBackoff  = 250 * time.Millisecond
	// liveReplayIDs bounds the event IDs remembered to drop the sideband's
	// replay of the 3 s before it attached.
	liveReplayIDs = 1024
	// maxLiveAnswerBytes bounds the session creation response.
	maxLiveAnswerBytes = 1 << 20
)

// liveDataChannel is the data channel label the WebRTC client creates.
const liveDataChannel = "oai-events"

// LivePeer is a GPT-Live session whose audio a remote WebRTC client carries.
//
// OpenAI-specific behavior:
//   - [LivePeer.Plan] lists one data channel, oai-events: the session locks it
//     to no client and no server events.
//   - [LivePeer.Answer] posts the offer with the session configuration to
//     POST /v1/live/sessions, which starts the session and its billing.
//     GPT-Live cannot renegotiate media: a second call returns
//     [base.ErrNotSupported]. Recover with a new peer.
//   - [LivePeer.Session] attaches a sideband WebSocket to
//     /v1/live/sessions/{id}/attach?graceful_close=false, retrying briefly
//     while it answers 503. The URLs derive from [RealtimeOption.Endpoint]:
//     the POST uses its http or https form. The attach replays only the 3 s
//     before it: call [LivePeer.Session] within 3 s of [LivePeer.Answer], or
//     the earlier events are lost.
//   - The sideband [LiveSession] behaves like a WebSocket one, except that:
//     it sends no keepalive silence, since the WebRTC client streams audio;
//     [LiveSession.Send] rejects [genai.RealtimeInputContent.Audio];
//     [LiveSession.Receive] drops the reflected input and output audio, and
//     drops repeated event_ids, as OpenAI recommends for the replay;
//     session.paused and session.resumed are [LiveEvent] provider events; and
//     [LiveSession.Info] reports [genai.RealtimeSessionInfo.PeerMedia] and text
//     input only.
//   - Closing the sideband session sends session.close, which ends the
//     session for the client too.
type LivePeer struct {
	peer *realtime.Peer
}

// Plan implements [genai.RealtimePeer].
func (p *LivePeer) Plan(context.Context) (genai.RealtimePeerPlan, error) {
	return genai.RealtimePeerPlan{DataChannels: []genai.RealtimeDataChannel{{Label: liveDataChannel}}}, nil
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
// session over a short-lived sideband, within the ping timeout.
func (p *LivePeer) Close() error {
	return p.peer.Close()
}

// liveCalls implements [realtime.PeerCalls] over /v1/live/sessions.
type liveCalls struct {
	c   *Client
	cfg *liveSetup
}

// Create implements [realtime.PeerCalls].
func (p *liveCalls) Create(ctx context.Context, offerSDP string) (string, string, error) {
	u := realtime.HTTPURL(p.cfg.opt.Endpoint)
	req := LiveCreateRequest{Session: p.cfg.session, Transport: LiveTransport{Type: LiveTransportWebRTC, SDP: offerSDP}}
	resp, err := p.c.impl.JSONRequest(ctx, http.MethodPost, u, &req)
	if err != nil {
		return "", "", err
	}
	if resp.StatusCode != http.StatusCreated {
		return "", "", p.c.impl.DecodeError(u, resp)
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, maxLiveAnswerBytes+1))
	if err2 := resp.Body.Close(); err == nil {
		err = err2
	}
	if err != nil {
		return "", "", err
	}
	if len(b) > maxLiveAnswerBytes {
		return "", "", errors.New("OpenAI Live session creation response exceeds 1 MiB")
	}
	var out LiveCreateResponse
	if err := internal.UnmarshalJSON(b, &out); err != nil {
		return "", "", fmt.Errorf("invalid OpenAI Live session creation response: %w", err)
	}
	if out.Session.ID == "" {
		return "", "", errors.New("OpenAI Live returned no session ID")
	}
	if out.Transport.Type != LiveTransportWebRTC || out.Transport.SDP == "" {
		return out.Session.ID, "", errors.New("OpenAI Live returned no WebRTC answer")
	}
	return out.Session.ID, out.Transport.SDP, nil
}

// Attach implements [realtime.PeerCalls].
func (p *liveCalls) Attach(ctx context.Context, id string, _ genai.RealtimeRelay) (genai.RealtimeSession, error) {
	ws, err := p.dial(ctx, id)
	if err != nil {
		return nil, err
	}
	s := newLiveSession(ws, p.cfg.opt.PingTimeout, p.cfg.names)
	s.peer = true
	s.seen = newEventIDs(liveReplayIDs)
	s.info = genai.RealtimeSessionInfo{
		ID:              id,
		InputModalities: []genai.Modality{genai.ModalityText},
		TurnDetection:   genai.RealtimeTurnDuplex,
		Capabilities:    genai.RealtimeCapabilities{ToolResults: p.cfg.tools},
		PeerMedia:       true,
	}
	return s, nil
}

// End implements [realtime.PeerCalls]. It closes session id over a short-lived
// sideband, within the ping timeout.
func (p *liveCalls) End(ctx context.Context, id string) error {
	ctx, cancel := context.WithTimeout(ctx, p.cfg.opt.PingTimeout)
	defer cancel()
	ws, err := p.dial(ctx, id)
	if err != nil {
		return err
	}
	// The handshake makes the server read session.close before the close.
	return errors.Join(ws.Write(ctx, []byte(`{"type":"`+string(LiveEventSessionClose)+`"}`)), ws.Shutdown())
}

// dial opens the sideband of session id.
func (p *liveCalls) dial(ctx context.Context, id string) (*realtime.Conn, error) {
	o := &p.cfg.opt
	u := o.Endpoint + "/" + url.PathEscape(id) + "/attach?graceful_close=false"
	for i := 1; ; i++ {
		ws, err := realtime.Dial(ctx, u, p.c.HTTPClient(), maxMessageBytes, o.PingInterval, o.PingTimeout)
		if err == nil {
			return ws, nil
		}
		if h, ok := errors.AsType[*realtime.HandshakeError](err); !ok || h.StatusCode != http.StatusServiceUnavailable || i == liveAttachAttempts {
			return nil, fmt.Errorf("OpenAI Live sideband: %w", err)
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(liveAttachBackoff << (i - 1)):
		}
	}
}

var (
	_ genai.RealtimePeer = (*LivePeer)(nil)
	_ realtime.PeerCalls = (*liveCalls)(nil)
)
