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
	"strings"
	"sync"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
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
	c   *Client
	cfg *liveSetup

	mu sync.Mutex
	// id is the session ID once Answer succeeded.
	id string
	// answering, attached and closed track the lifecycle.
	answering bool
	attached  bool
	closed    bool
}

// Plan implements [genai.RealtimePeer].
func (p *LivePeer) Plan() genai.RealtimePeerPlan {
	return genai.RealtimePeerPlan{DataChannels: []genai.RealtimeDataChannel{{Label: liveDataChannel}}}
}

// Answer implements [genai.RealtimePeer].
func (p *LivePeer) Answer(ctx context.Context, offerSDP string) (string, error) {
	if offerSDP == "" {
		return "", errors.New("OpenAI Live: offer SDP is required")
	}
	p.mu.Lock()
	switch {
	case p.closed:
		p.mu.Unlock()
		return "", errors.New("OpenAI Live: peer closed")
	case p.answering || p.id != "":
		p.mu.Unlock()
		return "", fmt.Errorf("OpenAI Live: renegotiation: %w", &base.ErrNotSupported{Options: []string{"RealtimePeer.Answer"}})
	}
	p.answering = true
	p.mu.Unlock()
	id, answer, err := p.create(ctx, offerSDP)
	p.mu.Lock()
	p.answering = false
	closed := p.closed
	if err == nil && !closed {
		p.id = id
	}
	p.mu.Unlock()
	if err != nil {
		return "", err
	}
	if closed {
		return "", errors.Join(errors.New("OpenAI Live: peer closed"), p.end(context.WithoutCancel(ctx), id))
	}
	return answer, nil
}

// Session implements [genai.RealtimePeer]. The plan relays no channel, so relay
// must be nil.
func (p *LivePeer) Session(ctx context.Context, relay genai.RealtimeRelay) (genai.RealtimeSession, error) {
	if relay != nil {
		return nil, errors.New("OpenAI Live: the plan relays no data channel")
	}
	p.mu.Lock()
	switch {
	case p.closed:
		p.mu.Unlock()
		return nil, errors.New("OpenAI Live: peer closed")
	case p.id == "":
		p.mu.Unlock()
		return nil, errors.New("OpenAI Live: Session requires an answered offer")
	case p.attached:
		p.mu.Unlock()
		return nil, errors.New("OpenAI Live: Session called twice")
	}
	p.attached = true
	id := p.id
	p.mu.Unlock()
	ws, err := p.attach(ctx, id)
	if err != nil {
		p.mu.Lock()
		p.attached = false
		closed := p.closed
		p.mu.Unlock()
		if closed {
			// Close ran meanwhile and left the session to this call.
			err = errors.Join(err, p.end(context.WithoutCancel(ctx), id))
		}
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

// Close implements [genai.RealtimePeer]. Before Session, it ends an answered
// session over a short-lived sideband, within the ping timeout.
func (p *LivePeer) Close() error {
	p.mu.Lock()
	p.closed = true
	id, attached := p.id, p.attached
	p.mu.Unlock()
	if id == "" || attached {
		return nil
	}
	return p.end(context.Background(), id)
}

// create posts the offer and returns the session ID and the answer.
func (p *LivePeer) create(ctx context.Context, offerSDP string) (string, string, error) {
	u := p.httpURL()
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
		return "", "", errors.New("OpenAI Live returned no WebRTC answer")
	}
	return out.Session.ID, out.Transport.SDP, nil
}

// attach opens the sideband of session id.
func (p *LivePeer) attach(ctx context.Context, id string) (*realtime.Conn, error) {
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

// end closes session id over a short-lived sideband, within the ping timeout.
func (p *LivePeer) end(ctx context.Context, id string) error {
	ctx, cancel := context.WithTimeout(ctx, p.cfg.opt.PingTimeout)
	defer cancel()
	ws, err := p.attach(ctx, id)
	if err != nil {
		return err
	}
	// The handshake makes the server read session.close before the close.
	return errors.Join(ws.Write(ctx, []byte(`{"type":"`+string(LiveEventSessionClose)+`"}`)), ws.Shutdown())
}

// httpURL returns the session creation URL, the http form of the endpoint.
func (p *LivePeer) httpURL() string {
	e := p.cfg.opt.Endpoint
	if s, ok := strings.CutPrefix(e, "wss://"); ok {
		return "https://" + s
	}
	return "http://" + strings.TrimPrefix(e, "ws://")
}

var _ genai.RealtimePeer = (*LivePeer)(nil)
