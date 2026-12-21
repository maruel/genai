// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// OpenAI Realtime WebRTC peers: the server posts the client's offer and controls the call over a sideband.

package openaibase

import (
	"bytes"
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"net/url"
	"path"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
)

// maxAnswerBytes bounds the SDP answer.
const maxAnswerBytes = 1 << 20

// RealtimePeer is an OpenAI Realtime call whose audio a remote WebRTC client
// carries.
//
// OpenAI-specific behavior:
//   - [RealtimePeer.Plan] lists no data channel. OpenAI cannot restrict the
//     commands a client sends on its oai-events channel, and the sideband
//     carries every event, so [RealtimePeer.Answer] rejects an offer that
//     negotiates a data channel.
//   - [RealtimePeer.Answer] posts the offer with the session configuration to
//     POST /v1/realtime/calls, which starts the call. OpenAI Realtime cannot
//     renegotiate media: a second call returns [base.ErrNotSupported]. Recover
//     with a new peer.
//   - [RealtimePeer.Session] attaches a sideband WebSocket to
//     /v1/realtime?call_id={id}. It replays nothing: events from before the
//     attach are lost. The URLs derive from [RealtimeOption.Endpoint]: the POST
//     uses its http or https form.
//   - The sideband [Session] behaves like a WebSocket one, except that:
//     [Session.Send] rejects [genai.RealtimeInputContent.Audio],
//     [genai.RealtimeInputContent.Commit] and [genai.RealtimeTruncate];
//     [genai.RealtimeUpdate] cannot change the turn detection;
//     [Session.Receive] yields no audio; and [Session.Info] reports
//     [genai.RealtimeSessionInfo.PeerMedia] and the call ID.
//   - OpenAI generates audio faster than real time, then paces it to the client.
//     When user speech or [genai.RealtimeCancel] interrupts a reply, OpenAI
//     drops the unplayed audio and truncates the conversation to what it sent.
//     The session yields one [genai.RealtimeEventInterrupted] for each response
//     that lost audio: the one playing and those queued behind it, which may
//     have finished generating.
//   - [genai.RealtimeCancel] accepts the ResponseID of any response whose audio
//     is still buffered. OpenAI can only drop the whole buffer, so a cancel also
//     stops every other response still playing, queued or generating.
//   - Closing the sideband session hangs up the call, which ends it for the
//     client too.
type RealtimePeer struct {
	peer *realtime.Peer
}

// Plan implements [genai.RealtimePeer].
func (*RealtimePeer) Plan(context.Context) (genai.RealtimePeerPlan, error) {
	return genai.RealtimePeerPlan{}, nil
}

// Answer implements [genai.RealtimePeer].
func (p *RealtimePeer) Answer(ctx context.Context, offerSDP string) (string, error) {
	return p.peer.Answer(ctx, offerSDP)
}

// Session implements [genai.RealtimePeer]. The plan relays no channel, so relay
// must be nil.
func (p *RealtimePeer) Session(ctx context.Context, relay genai.RealtimeRelay) (genai.RealtimeSession, error) {
	return p.peer.Session(ctx, relay)
}

// Close implements [genai.RealtimePeer]. Before Session, it hangs up an
// answered call, within the ping timeout.
func (p *RealtimePeer) Close() error {
	return p.peer.Close()
}

// realtimeCalls implements [realtime.PeerCalls] over /v1/realtime/calls.
type realtimeCalls struct {
	c     *Client
	setup *realtimeSetup
}

// Create implements [realtime.PeerCalls].
func (p *realtimeCalls) Create(ctx context.Context, offerSDP string) (string, string, error) {
	if strings.Contains(offerSDP, "m=application") {
		return "", "", errors.New("OpenAI Realtime: the offer negotiates a data channel, which the plan does not list")
	}
	session, err := json.Marshal(p.setup.session, internal.JSONMarshalOptions)
	if err != nil {
		return "", "", fmt.Errorf("encode realtime setup: %w", err)
	}
	buf := bytes.Buffer{}
	w := multipart.NewWriter(&buf)
	for _, part := range []callPart{
		{"sdp", "application/sdp", []byte(offerSDP)},
		{"session", "application/json", session},
	} {
		pw, err := w.CreatePart(textproto.MIMEHeader{"Content-Disposition": {`form-data; name="` + part.name + `"`}, "Content-Type": {part.contentType}})
		if err != nil {
			return "", "", err
		}
		if _, err := pw.Write(part.data); err != nil {
			return "", "", err
		}
	}
	if err := w.Close(); err != nil {
		return "", "", err
	}
	u := p.callsURL()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, u, &buf)
	if err != nil {
		return "", "", err
	}
	req.Header.Set("Content-Type", w.FormDataContentType())
	resp, err := p.c.Impl.Client.Do(req)
	if err != nil {
		return "", "", err
	}
	if resp.StatusCode != http.StatusCreated {
		return "", "", p.c.Impl.DecodeError(u, resp)
	}
	// The call runs from here on: return its ID with every error.
	id, err := callID(resp.Header.Get("Location"))
	answer, err2 := io.ReadAll(io.LimitReader(resp.Body, maxAnswerBytes+1))
	err = errors.Join(err, err2, resp.Body.Close())
	if err != nil {
		return id, "", err
	}
	if len(answer) > maxAnswerBytes {
		return id, "", errors.New("OpenAI Realtime SDP answer exceeds 1 MiB")
	}
	if len(answer) == 0 {
		return id, "", errors.New("OpenAI Realtime returned no WebRTC answer")
	}
	return id, string(answer), nil
}

// callID returns the call ID of a creation response's Location, the call's path
// such as /v1/realtime/calls/rtc_123456.
func callID(location string) (string, error) {
	loc, err := url.Parse(location)
	if err != nil {
		return "", errors.New("OpenAI Realtime returned an invalid call location")
	}
	dir, id := path.Split(loc.Path)
	if !strings.HasSuffix(dir, "/calls/") || id == "" {
		return "", errors.New("OpenAI Realtime returned no call ID")
	}
	return id, nil
}

// Attach implements [realtime.PeerCalls].
func (p *realtimeCalls) Attach(ctx context.Context, id string, _ genai.RealtimeRelay) (genai.RealtimeSession, error) {
	o := &p.setup.opt
	ws, err := realtime.Dial(ctx, o.Endpoint+"?call_id="+url.QueryEscape(id), &p.c.Impl.Client, maxMessageBytes, o.PingInterval, o.PingTimeout)
	if err != nil {
		return nil, fmt.Errorf("OpenAI Realtime sideband: %w", err)
	}
	info := p.setup.session.info(id)
	info.InputFormat = genai.AudioFormat{}
	info.OutputFormat = genai.AudioFormat{}
	info.InputModalities = []genai.Modality{genai.ModalityImage, genai.ModalityText}
	info.Capabilities.Truncate = false
	info.Capabilities.Update.TurnDetection = false
	info.PeerMedia = true
	s := newSession(ws, &info, p.setup.session.Tools.Names())
	s.imageDetail = o.ImageDetail
	s.peer = p
	return s, nil
}

// End implements [realtime.PeerCalls]. It hangs up call id within the ping
// timeout. A call that already ended is not an error.
func (p *realtimeCalls) End(ctx context.Context, id string) error {
	ctx, cancel := context.WithTimeout(ctx, p.setup.opt.PingTimeout)
	defer cancel()
	u := p.callsURL() + "/" + url.PathEscape(id) + "/hangup"
	resp, err := p.c.Impl.JSONRequest(ctx, http.MethodPost, u, nil)
	if err != nil {
		return fmt.Errorf("OpenAI Realtime hangup: %w", err)
	}
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusNotFound {
		return fmt.Errorf("OpenAI Realtime hangup: %w", p.c.Impl.DecodeError(u, resp))
	}
	return resp.Body.Close()
}

// callsURL returns the call creation URL.
func (p *realtimeCalls) callsURL() string {
	return realtime.HTTPURL(p.setup.opt.Endpoint) + "/calls"
}

// callPart is one part of the multipart call creation request.
type callPart struct {
	name        string
	contentType string
	data        []byte
}

var (
	_ genai.RealtimePeer = (*RealtimePeer)(nil)
	_ realtime.PeerCalls = (*realtimeCalls)(nil)
)
