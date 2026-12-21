// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Gemini Live Interactions WebRTC peers: the server creates the interaction, posts the client's offers and controls it over the relayed events channel.

package gemini

import (
	"context"
	"errors"
	"net/http"
	"net/url"
	"sync"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal/realtime"
)

// liveDataChannel is the label of the Live Interactions event channel.
const liveDataChannel = "events"

// LivePeer is a Gemini live interaction whose audio a remote WebRTC client
// carries. Gemini allows one transport per interaction and has no server
// control connection, so the client relays the interaction's events data
// channel to the server.
//
// Gemini-specific behavior, observed 2026-12-19 on gemini-live-duplex-1 unless
// marked otherwise:
//   - [LivePeer.Plan] lists one relayed channel, events. Gemini also opens a
//     channel labelled events from its side and sends its events there, as
//     binary messages holding JSON; it reads the client's.
//   - The first [LivePeer.Answer] creates the interaction with POST
//     /v1beta/interactions, so that preparing and closing a peer leaves
//     nothing behind, then posts the offer to POST
//     /v1beta/interactions/{id}:webrtc with the API key. Gemini answers as an ICE-lite peer with public UDP,
//     TCP and TLS candidates, so a client behind NAT connects with its host
//     candidates alone, without STUN or TURN: observed from a NATed host and
//     from a host on a phone's mobile data hotspot, for the first connection
//     and a reconnection with a new offer. A later call reattaches a new client peer
//     connection to the same interaction, after
//     interaction.requires_reconnection, which the session reports as
//     [genai.RealtimeEventPeerRenegotiate], or after the client lost its
//     connection: the open output audio stream continued without a new start.
//     The URLs derive from [RealtimeOption].Endpoint: its http or https form
//     without the final /live segment.
//   - [LivePeer.Session] returns a [*LiveInteractionSession] over the relayed
//     channel. It behaves like a WebSocket one, except that: it sends no
//     keepalive silence, since the WebRTC client streams audio; Send rejects
//     audio; Receive emits no audio and reports
//     interaction.requires_reconnection as
//     [genai.RealtimeEventPeerRenegotiate] instead of [*GoAway]; and Info
//     reports [genai.RealtimeSessionInfo.PeerMedia] and image input only.
//     Close ends the interaction for the client too, which must keep relaying
//     until then for the final usage to arrive.
//   - Gemini rejects cancelling a live interaction with HTTP 400, so nothing
//     but the session ends it: [LivePeer.Close] after [LivePeer.Answer] and
//     before [LivePeer.Session] leaves the interaction to end when the client
//     closes its peer connection and the interaction idles out.
type LivePeer struct {
	c *Client
	// cfg creates the interaction at url, the interactions collection.
	// Immutable.
	cfg         LiveInteractionConfig
	url         string
	pingTimeout time.Duration

	mu sync.Mutex
	// id is the interaction ID once the first Answer created it.
	id string
	// answering, answered, attached and closed track the lifecycle.
	answering bool
	answered  bool
	attached  bool
	closed    bool
}

// Plan implements [genai.RealtimePeer].
func (p *LivePeer) Plan(context.Context) (genai.RealtimePeerPlan, error) {
	return genai.RealtimePeerPlan{DataChannels: []genai.RealtimeDataChannel{{Label: liveDataChannel, Relay: true}}}, nil
}

// Answer implements [genai.RealtimePeer].
func (p *LivePeer) Answer(ctx context.Context, offerSDP string) (string, error) {
	if offerSDP == "" {
		return "", errors.New("gemini WebRTC peer: offer SDP is required")
	}
	p.mu.Lock()
	switch {
	case p.closed:
		p.mu.Unlock()
		return "", errors.New("gemini WebRTC peer closed")
	case p.answering:
		p.mu.Unlock()
		return "", errors.New("gemini WebRTC peer: Answer is already running")
	}
	p.answering = true
	id := p.id
	p.mu.Unlock()
	if id == "" {
		var created LiveInteraction
		err := p.c.impl.DoRequest(ctx, http.MethodPost, p.url, &p.cfg, &created)
		if err == nil && created.ID == "" {
			err = errors.New("gemini live interaction creation returned no ID")
		}
		p.mu.Lock()
		closed := p.closed
		if err == nil {
			// A created interaction serves the next offer.
			p.id = created.ID
		}
		if err != nil || closed {
			p.answering = false
			p.mu.Unlock()
			if err != nil {
				return "", err
			}
			return "", errors.New("gemini WebRTC peer closed")
		}
		p.mu.Unlock()
		id = created.ID
	}
	var out LiveInteractionWebRTCResponse
	err := p.c.impl.DoRequest(ctx, http.MethodPost, p.url+"/"+url.PathEscape(id)+":webrtc", &LiveInteractionWebRTCRequest{OfferSDP: offerSDP}, &out)
	if err == nil && out.AnswerSDP == "" {
		err = errors.New("gemini WebRTC peer: the response has no answer SDP")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.answering = false
	if err != nil {
		return "", err
	}
	if p.closed {
		// Gemini cannot cancel the interaction; without the answer, the
		// client connects no media and the interaction idles out.
		return "", errors.New("gemini WebRTC peer closed")
	}
	p.answered = true
	return out.AnswerSDP, nil
}

// Session implements [genai.RealtimePeer]. relay must carry the events
// channel.
func (p *LivePeer) Session(_ context.Context, relay genai.RealtimeRelay) (genai.RealtimeSession, error) {
	if relay == nil {
		return nil, errors.New("gemini WebRTC peer: Session requires a relay")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	switch {
	case p.closed:
		return nil, errors.New("gemini WebRTC peer closed")
	case !p.answered:
		return nil, errors.New("gemini WebRTC peer: Session requires an answered offer")
	case p.attached:
		return nil, errors.New("gemini WebRTC peer: Session called twice")
	}
	p.attached = true
	return &LiveInteractionSession{
		conn: realtime.NewRelay(relay, liveDataChannel),
		info: genai.RealtimeSessionInfo{
			ID:              p.id,
			InputModalities: []genai.Modality{genai.ModalityImage},
			TurnDetection:   genai.RealtimeTurnDuplex,
			Capabilities:    genai.RealtimeCapabilities{ToolResults: len(p.cfg.Tools) != 0, TurnEvents: true},
			PeerMedia:       true,
		},
		pingTimeout: p.pingTimeout,
		transcripts: map[string]*liveTranscript{},
		sendMu:      make(chan struct{}, 1),
		tools:       map[string]string{},
		resumed:     true,
	}, nil
}

// Close implements [genai.RealtimePeer]. It ends nothing; before the first
// [LivePeer.Answer] there is nothing to end. See [LivePeer].
func (p *LivePeer) Close() error {
	p.mu.Lock()
	p.closed = true
	p.mu.Unlock()
	return nil
}

var _ genai.RealtimePeer = (*LivePeer)(nil)
