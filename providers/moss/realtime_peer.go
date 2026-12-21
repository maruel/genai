// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// MOSS-Live WebRTC peers: the server obtains a grant, posts the client's offer and controls the session over the relayed data channels.

package moss

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/realtime"
)

const (
	// rtcOffers is the path of offers under the RTC endpoint.
	rtcOffers = "/offers"
	// maxRTCResponse bounds the body of an RTC response. MOSS limits an SDP to
	// 256 KiB.
	maxRTCResponse = 1 << 20
	// endTimeout bounds the request that ends a session.
	endTimeout = 5 * time.Second
	// maxConnection is MOSS's limit for one connection, and closeGrace the wait
	// for its last messages after it.
	maxConnection = time.Hour
	// TODO: Tune the end of a session against a live one held for 60 minutes:
	// when session.closing arrives, whether session.closed with its usage follows,
	// and whether closeGrace fits. None was observed.
	closeGrace = 10 * time.Second
	// minOfferWait and maxOfferWait bound the wait before a pending offer is
	// posted again, unless MOSS states one. MOSS's browser SDK waits as long.
	minOfferWait = 500 * time.Millisecond
	maxOfferWait = 2 * time.Second
)

// RealtimePeer is a MOSS-Live session whose audio a remote WebRTC client
// carries. MOSS has no server control connection for it: the client relays the
// session's three data channels to the server.
//
// MOSS-specific behavior; docs/WEBRTC.md records how each was observed:
//   - A session lasts at most 60 minutes: MOSS limits the connection, and this
//     package does not resume a session on another one. MOSS warns with
//     [SessionClosing], whose Reconnect then is true, and ends the session with
//     [SessionClosed]. The session fails 10 s after the limit without them.
//   - [RealtimePeer.Plan] requests a grant, whose TURN credentials belong to one
//     connection. MOSS accepts TURN relay candidates only. The plan expires
//     after 120 s.
//   - [RealtimePeer.Answer] posts the offer. MOSS bills the connection until it
//     ends. MOSS limits the account's concurrent connections and refuses the
//     offer above it.
//   - A second Plan or Answer returns
//     [github.com/maruel/genai/base.ErrNotSupported]. Recover from a failed offer
//     or a lost connection with a new peer.
//   - [RealtimePeer.Session] returns a [*RealtimeSession] over the relay. It
//     waits for the client's data channels, then for MOSS to confirm the
//     settings: MOSS drops the audio it receives before. It needs
//     [genai.RealtimePlayback] reports.
//   - [RealtimeSession.Close] ends the session at MOSS, whether or not the
//     client is still there.
type RealtimePeer struct {
	peer  *realtime.Peer
	calls *rtcCalls
}

func newRealtimePeer(c *Client, cfg *realtimeConfig) *RealtimePeer {
	calls := &rtcCalls{c: c, cfg: *cfg, url: realtime.HTTPURL(cfg.endpoint) + "/rtc"}
	return &RealtimePeer{peer: realtime.NewPeer("moss WebRTC peer", calls, true), calls: calls}
}

// Plan implements [genai.RealtimePeer].
func (p *RealtimePeer) Plan(ctx context.Context) (genai.RealtimePeerPlan, error) {
	return p.calls.plan(ctx)
}

// Answer implements [genai.RealtimePeer].
func (p *RealtimePeer) Answer(ctx context.Context, offerSDP string) (string, error) {
	return p.peer.Answer(ctx, offerSDP)
}

// Session implements [genai.RealtimePeer].
func (p *RealtimePeer) Session(ctx context.Context, relay genai.RealtimeRelay) (genai.RealtimeSession, error) {
	return p.peer.Session(ctx, relay)
}

// Close implements [genai.RealtimePeer]. Before Session, it ends an answered
// session.
func (p *RealtimePeer) Close() error {
	return p.peer.Close()
}

// rtcCalls implements [realtime.PeerCalls] over MOSS's RTC endpoints.
// [realtime.Peer] orders the calls.
type rtcCalls struct {
	c   *Client
	cfg realtimeConfig
	// url is the collection of RTC endpoints. Immutable.
	url string
	// control authorizes the end of the session that Create started.
	control string

	mu sync.Mutex
	// planned reports that plan runs or succeeded. credential authorizes one
	// offer until expiry; empty without a plan.
	planned    bool
	credential string
	expiry     time.Time
}

// Create implements [realtime.PeerCalls].
func (p *rtcCalls) Create(ctx context.Context, offerSDP string) (id, answerSDP string, err error) {
	p.mu.Lock()
	credential, expiry := p.credential, p.expiry
	p.credential = ""
	p.mu.Unlock()
	if credential == "" {
		return "", "", errors.New("moss WebRTC peer: Answer requires an unused plan")
	}
	var a RTCAnswer
	if err := p.offer(ctx, credential, expiry, offerSDP, &a); err != nil {
		return "", "", err
	}
	if a.SDP == "" || a.SessionID == "" || a.ControlCredential == "" {
		return "", "", errors.New("moss WebRTC peer: invalid answer")
	}
	p.control = a.ControlCredential
	return a.SessionID, a.SDP, nil
}

// Attach implements [realtime.PeerCalls].
func (p *rtcCalls) Attach(ctx context.Context, id string, relay genai.RealtimeRelay) (genai.RealtimeSession, error) {
	conn := realtime.NewRelay(relay, channelControl, channelRTC, channelTelemetry)
	info := p.cfg.info()
	info.ID = id
	info.InputFormat, info.OutputFormat = genai.AudioFormat{}, genai.AudioFormat{}
	info.InputModalities = []genai.Modality{genai.ModalityText}
	info.Capabilities.PlaybackReports = true
	info.PeerMedia = true
	s := &RealtimeSession{conn: conn, rtc: p, play: &playback{relay: conn}, info: info, sendMu: make(chan struct{}, 1), toolModes: p.cfg.toolModes}
	if err := s.setupPeer(ctx, &p.cfg); err != nil {
		return nil, errors.Join(err, conn.Shutdown())
	}
	// The relay outlives MOSS's connection, whose last messages may be lost.
	s.limit = time.AfterFunc(maxConnection+closeGrace, func() {
		conn.Abort(errors.New("moss WebRTC peer: the session reached MOSS's limit of 60 minutes"))
	})
	return s, nil
}

// End implements [realtime.PeerCalls]. MOSS accepts it again for a closed
// session.
func (p *rtcCalls) End(ctx context.Context, id string) error {
	ctx, cancel := context.WithTimeout(ctx, endTimeout)
	defer cancel()
	header := http.Header{"Authorization": {"Bearer " + p.control}}
	return p.c.postRTC(ctx, p.url+"/sessions/"+url.PathEscape(id)+"/close", header, struct{}{}, nil)
}

// plan requests the grant of the session's one connection.
func (p *rtcCalls) plan(ctx context.Context) (genai.RealtimePeerPlan, error) {
	p.mu.Lock()
	planned := p.planned
	p.planned = true
	p.mu.Unlock()
	if planned {
		return genai.RealtimePeerPlan{}, fmt.Errorf("moss WebRTC peer: renegotiation: %w", &base.ErrNotSupported{Options: []string{"RealtimePeer.Plan"}})
	}
	var g RTCGrant
	start := time.Now()
	err := p.c.postRTC(ctx, p.url+"/grants", nil, &RTCGrantRequest{Model: p.c.model}, &g)
	if err == nil && (g.ConnectCredential == "" || g.ExpiresIn <= 0 || g.Protocol.Version != rtcProtocolVersion) {
		err = errors.New("moss WebRTC peer: unsupported grant")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if err != nil {
		p.planned = false
		return genai.RealtimePeerPlan{}, err
	}
	p.credential = g.ConnectCredential
	p.expiry = start.Add(time.Duration(g.ExpiresIn) * time.Second)
	plan := genai.RealtimePeerPlan{
		RelayOnly: g.RTCConfiguration.ICETransportPolicy == ICETransportRelay,
		DataChannels: []genai.RealtimeDataChannel{
			{Label: channelControl, NegotiatedID: new(uint16(0)), Relay: true},
			{Label: channelRTC, NegotiatedID: new(uint16(1)), Relay: true},
			{Label: channelTelemetry, NegotiatedID: new(uint16(2)), Unordered: true, MaxRetransmits: new(uint16(0)), Relay: true},
		},
	}
	for _, s := range g.RTCConfiguration.ICEServers {
		plan.ICEServers = append(plan.ICEServers, genai.RealtimeICEServer(s))
	}
	return plan, nil
}

// offer posts the client's offer. MOSS may answer that it still processes the
// offer; the same request then collects the answer.
func (p *rtcCalls) offer(ctx context.Context, credential string, expiry time.Time, sdp string, out *RTCAnswer) error {
	ctx, cancel := context.WithDeadlineCause(ctx, expiry, errors.New("moss WebRTC peer: the plan expired"))
	defer cancel()
	header := http.Header{"Authorization": {"Bearer " + credential}, "Idempotency-Key": {rand.Text()}}
	body := RTCOffer{Type: "offer", SDP: sdp, ProtocolVersion: rtcProtocolVersion}
	for wait := minOfferWait; ; wait = min(wait*2, maxOfferWait) {
		err := p.c.postRTC(ctx, p.url+rtcOffers, header, &body, out)
		e, ok := errors.AsType[*RTCError](err)
		if !ok || !e.pending() {
			return err
		}
		select {
		case <-time.After(max(wait, e.retryAfter)):
		case <-ctx.Done():
			return errors.Join(context.Cause(ctx), err)
		}
	}
}

var (
	_ genai.RealtimePeer = (*RealtimePeer)(nil)
	_ realtime.PeerCalls = (*rtcCalls)(nil)
)

// RTCError is a refused RTC request.
type RTCError struct {
	// StatusCode is the HTTP status.
	StatusCode int
	// Code and Message are MOSS's, empty when the response has none.
	Code    string
	Message string

	retryAfter time.Duration
}

// Error implements error.
func (e *RTCError) Error() string {
	s := "moss WebRTC peer: "
	if e.StatusCode == http.StatusTooManyRequests && e.Code == rtcConcurrencyLimit {
		s += "the account has too many concurrent MOSS connections; end one or retry later: "
	}
	s += "HTTP " + strconv.Itoa(e.StatusCode)
	if e.Code != "" || e.Message != "" {
		s += ": " + strings.TrimSpace(e.Code+" "+e.Message)
	}
	return s
}

// rtcConcurrencyLimit is the code of an offer above the account's concurrent
// connections.
const rtcConcurrencyLimit = "106111008"

// rtcPending lists the errors of an offer that MOSS still processes.
var rtcPending = []string{"rtc_admission_pending", "rtc_offer_pending"}

// pending reports that the same offer will succeed or fail later. MOSS was
// observed to put the name in the message.
func (e *RTCError) pending() bool {
	return slices.Contains(rtcPending, e.Code) || slices.Contains(rtcPending, e.Message)
}
