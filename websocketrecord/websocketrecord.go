// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Package websocketrecord provides recording and replay of WebSocket message
// exchanges for provider smoke tests.
//
// It is the WebSocket analog of httprecord (HTTP) and subprocessrecord
// (subprocess I/O). Use it to record real WebSocket interactions and replay
// them in tests without network access.
//
// A Recorder starts a local proxy. In record mode, the proxy forwards messages
// to the target and records every data message. In replay mode, the proxy
// replays the recorded script and verifies each client message. Discard a
// recording when the live exchange fails so a partial fixture is never replayed.
//
// Recording format is NDJSON where each line is a JSON object with direction,
// message type and content:
//
//	{"dir":">","msg":"{\"type\":\"request\"}"}
//	{"dir":"<","type":"binary","data":"AQID"}
//
// Text messages omit the type. Binary messages use base64 data. A "close" line
// records the status and reason of the server's close frame; replay closes the
// client with them. It is the last line, and a fixture without one ends with a
// normal closure.
//
//	{"dir":"<","type":"close","code":1008,"reason":"model not found"}
package websocketrecord

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/coder/websocket"

	"github.com/maruel/genai/internal"
)

// NormalizeFunc rewrites a WebSocket payload before recording and comparison.
//
// Returning the input unchanged is allowed. The recorder still forwards the
// original payload while recording; only the fixture and replay comparison use
// the normalized form.
type NormalizeFunc func(typ websocket.MessageType, data []byte) []byte

// message is a single recorded WebSocket message.
//
// A line with direction "=" records the handshake response headers, so a replay
// carries what the server said before the first frame: rate limits, request IDs
// and the like.
type message struct {
	Dir     string      `json:"dir"`
	Type    string      `json:"type,omitempty"`
	Msg     string      `json:"msg,omitempty"`
	Data    []byte      `json:"data,omitempty"`
	Status  int         `json:"status,omitzero"`
	Headers http.Header `json:"headers,omitempty"`
	// Code and Reason are the server's close status and reason.
	Code   websocket.StatusCode `json:"code,omitzero"`
	Reason string               `json:"reason,omitzero"`
}

func (m *message) payload() []byte {
	if m.Type == "binary" {
		return m.Data
	}
	return []byte(m.Msg)
}

func (m *message) messageType() websocket.MessageType {
	if m.Type == "binary" {
		return websocket.MessageBinary
	}
	return websocket.MessageText
}

func (m *message) validate() error {
	if m.Dir == "=" {
		if m.Type != "" || m.Msg != "" || m.Data != nil {
			return errors.New("websocketrecord: handshake line carries a message")
		}
		return nil
	}
	if m.Dir != ">" && m.Dir != "<" {
		return fmt.Errorf("websocketrecord: invalid fixture direction %q", m.Dir)
	}
	if m.Type == "close" {
		if m.Dir != "<" || m.Code == 0 || m.Msg != "" || m.Data != nil {
			return errors.New("websocketrecord: close line must come from the server with a code and no message")
		}
		return nil
	}
	if m.Code != 0 || m.Reason != "" {
		return errors.New("websocketrecord: message line carries a close status")
	}
	switch m.Type {
	case "", "text":
		if m.Data != nil {
			return errors.New("websocketrecord: text fixture line contains data")
		}
	case "binary":
		if m.Msg != "" {
			return errors.New("websocketrecord: binary fixture line contains text")
		}
	default:
		return fmt.Errorf("websocketrecord: invalid fixture type %q", m.Type)
	}
	return nil
}

// Recorder records or replays WebSocket messages through a local proxy.
//
// Call Start to start the proxy, then point the client at URL or WSURL. Call
// Close when done, or Discard when the recording failed.
type Recorder struct {
	fixture string
	replay  bool

	// Normalize rewrites payloads before recording and replay comparison.
	Normalize NormalizeFunc

	ctx    context.Context
	cancel context.CancelFunc

	mu        sync.Mutex
	handshake http.Header
	target    string
	srv       *httptest.Server
	lines     []message
	f         io.WriteCloser
	enc       *jsontext.Encoder
}

// New creates a Recorder for the given path.
//
// The path should not include the ".ndjson" extension; it is appended
// automatically. If a fixture file exists, the recorder replays it. An empty
// fixture replays no frame: a probe the client refused before it dialed leaves
// one, and its position in the sequence must stay. Otherwise the recorder
// records.
func New(path string) (*Recorder, error) {
	fixture := path + ".ndjson"
	ctx, cancel := context.WithCancel(context.Background())
	r := &Recorder{fixture: fixture, ctx: ctx, cancel: cancel}
	_, err := os.Stat(fixture)
	switch {
	case err == nil:
		r.replay = true
		if err := r.load(); err != nil {
			cancel()
			return nil, err
		}
	case errors.Is(err, os.ErrNotExist):
	default:
		cancel()
		return nil, fmt.Errorf("websocketrecord: failed to stat fixture: %w", err)
	}
	return r, nil
}

// Start starts the local proxy.
//
// target is the base URL the client is configured with, in http, https, ws or wss: the
// proxy forwards each dial to it, keeping the dialed path. It is required in record
// mode and ignored in replay mode.
func (r *Recorder) Start(target string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.srv != nil {
		return errors.New("websocketrecord: already started")
	}
	if r.ctx.Err() != nil {
		return errors.New("websocketrecord: closed")
	}
	if !r.replay {
		u, err := url.Parse(target)
		if err != nil || u.Host == "" {
			return errors.New("websocketrecord: target must be an absolute URL")
		}
		switch u.Scheme {
		case "http", "https", "ws", "wss":
		default:
			return errors.New("websocketrecord: target must be an http, https, ws or wss URL")
		}
		r.target = target
		if err := os.MkdirAll(filepath.Dir(r.fixture), 0o750); err != nil {
			return fmt.Errorf("websocketrecord: failed to create directory: %w", err)
		}
		f, err := os.Create(r.fixture)
		if err != nil {
			return fmt.Errorf("websocketrecord: failed to create fixture: %w", err)
		}
		r.f = f
		r.enc = jsontext.NewEncoder(f, internal.JSONMarshalOptions)
	}
	r.srv = httptest.NewServer(http.HandlerFunc(r.handle))
	return nil
}

// URL returns the local HTTP proxy URL, or empty before Start.
func (r *Recorder) URL() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.srv == nil {
		return ""
	}
	return r.srv.URL
}

// WSURL returns the local WebSocket proxy URL, or empty before Start.
func (r *Recorder) WSURL() string {
	u := r.URL()
	if u == "" {
		return ""
	}
	return "ws" + strings.TrimPrefix(u, "http")
}

// IsReplay reports whether the recorder is in replay mode.
func (r *Recorder) IsReplay() bool {
	return r.replay
}

// Close stops the proxy and closes the fixture file. In record mode it removes
// an empty fixture because no exchange was recorded.
func (r *Recorder) Close() error {
	return r.close(false)
}

// Discard stops the proxy and removes a recorded fixture. It does not remove
// the fixture in replay mode. Call it when a live recording fails and must not
// be replayed.
func (r *Recorder) Discard() error {
	return r.close(true)
}

func (r *Recorder) close(discard bool) error {
	r.mu.Lock()
	srv := r.srv
	r.srv = nil
	f := r.f
	r.f = nil
	r.enc = nil
	replay := r.replay
	r.cancel()
	r.mu.Unlock()
	var errs []error
	if srv != nil {
		srv.Close()
	}
	if f != nil {
		errs = append(errs, f.Close())
	}
	if !replay && discard {
		if err := os.Remove(r.fixture); err != nil && !errors.Is(err, os.ErrNotExist) {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

func (r *Recorder) load() error {
	data, err := os.ReadFile(r.fixture)
	if err != nil {
		return fmt.Errorf("websocketrecord: failed to read fixture: %w", err)
	}
	sc := bufio.NewScanner(bytes.NewReader(data))
	for sc.Scan() {
		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}
		var m message
		if err := json.Unmarshal(line, &m); err != nil {
			return fmt.Errorf("websocketrecord: invalid fixture line: %w", err)
		}
		if err := m.validate(); err != nil {
			return err
		}
		if m.Dir == "=" {
			r.handshake = m.Headers
			continue
		}
		if len(r.lines) != 0 && r.lines[len(r.lines)-1].Type == "close" {
			return errors.New("websocketrecord: fixture line after the close")
		}
		r.lines = append(r.lines, m)
	}
	if err := sc.Err(); err != nil {
		return fmt.Errorf("websocketrecord: failed to scan fixture: %w", err)
	}
	return nil
}

func (r *Recorder) handle(w http.ResponseWriter, req *http.Request) {
	subprotocols := parseSubprotocols(req.Header)
	accept := func(header http.Header) *websocket.Conn {
		for k, v := range header {
			if handshakeHeader(k) {
				continue
			}
			w.Header()[k] = v
		}
		c, err := websocket.Accept(w, req, &websocket.AcceptOptions{InsecureSkipVerify: true, Subprotocols: subprotocols})
		if err != nil {
			return nil
		}
		return c
	}
	ctx, cancel := context.WithCancel(req.Context())
	defer cancel()
	stop := context.AfterFunc(r.ctx, cancel) //nolint:contextcheck // recorder Close must cancel active handlers.
	defer stop()
	if r.replay {
		r.mu.Lock()
		handshake := r.handshake
		r.mu.Unlock()
		c := accept(handshake)
		if c == nil {
			return
		}
		defer func() { _ = c.CloseNow() }()
		r.replayConn(ctx, c)
		return
	}
	// Dial first: the client's handshake then carries what the server said, the
	// same way a replay does.
	target, err := r.upstreamURL(req)
	if err != nil {
		http.Error(w, "invalid target", http.StatusBadGateway)
		return
	}
	u, resp, err := websocket.Dial(ctx, target, &websocket.DialOptions{ //nolint:bodyclose // coder/websocket owns the response body.
		HTTPHeader:   forwardHeader(req.Header),
		Subprotocols: subprotocols,
	})
	if err != nil {
		http.Error(w, "upstream dial failed", http.StatusBadGateway)
		return
	}
	defer func() { _ = u.CloseNow() }()
	if err := r.recordHandshake(resp); err != nil {
		http.Error(w, "record handshake failed", http.StatusInternalServerError)
		return
	}
	c := accept(resp.Header)
	if c == nil {
		return
	}
	defer func() { _ = c.CloseNow() }()
	r.relayBoth(ctx, c, u)
}

// recordHandshake stores the upstream response headers as the first fixture line.
func (r *Recorder) recordHandshake(resp *http.Response) error {
	h := http.Header{}
	for k, v := range resp.Header {
		if handshakeHeader(k) {
			continue
		}
		h[k] = v
	}
	return r.write(&message{Dir: "=", Status: resp.StatusCode, Headers: h})
}

// handshakeHeader reports whether a header belongs to the WebSocket handshake and
// must not be copied: the proxy and the client negotiate those themselves.
func handshakeHeader(k string) bool {
	switch http.CanonicalHeaderKey(k) {
	case "Connection", "Upgrade", "Sec-Websocket-Accept", "Sec-Websocket-Extensions",
		"Sec-Websocket-Key", "Sec-Websocket-Protocol", "Sec-Websocket-Version", "Content-Length":
		return true
	}
	return false
}

func (r *Recorder) relayBoth(ctx context.Context, c, u *websocket.Conn) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	// clientClosed keeps the server's echo of a client close out of the fixture.
	var clientClosed atomic.Bool
	errs := make(chan error, 2)
	go func() { errs <- r.relay(ctx, c, u, ">", &clientClosed) }()
	go func() { errs <- r.relay(ctx, u, c, "<", &clientClosed) }()
	<-errs //nolint:errcheck // Either relay ending triggers shutdown of both sides.
	cancel()
	<-errs //nolint:errcheck // Wait for the other relay to finish cleanup.
}

// relay forwards src's messages to dst. When src closes with a status, relay
// closes dst with the same status and reason before returning, so that the
// client sees why the provider ended the session; the handler's CloseNow would
// otherwise leave it an abnormal closure. It records the server's close so a
// replay ends the same way, unless the client closed first.
func (r *Recorder) relay(ctx context.Context, src, dst *websocket.Conn, dir string, clientClosed *atomic.Bool) error {
	for {
		typ, data, err := src.Read(ctx)
		if err != nil {
			if ce, ok := errors.AsType[websocket.CloseError](err); ok {
				if dir == ">" {
					clientClosed.Store(true)
				} else if !clientClosed.Load() {
					err = errors.Join(err, r.write(&message{Dir: dir, Type: "close", Code: ce.Code, Reason: ce.Reason}))
				}
				_ = dst.Close(ce.Code, ce.Reason)
			}
			return err
		}
		if err := r.record(dir, typ, data); err != nil {
			return err
		}
		if err := dst.Write(ctx, typ, data); err != nil {
			return err
		}
	}
}

func (r *Recorder) replayConn(ctx context.Context, c *websocket.Conn) {
	r.mu.Lock()
	lines := slices.Clone(r.lines)
	r.mu.Unlock()
	for i := range lines {
		m := &lines[i]
		switch m.Dir {
		case ">":
			typ, data, err := c.Read(ctx)
			if err != nil {
				return
			}
			want := m.payload()
			if r.Normalize != nil {
				data = r.Normalize(typ, data)
				want = r.Normalize(m.messageType(), want)
			}
			if typ != m.messageType() || !bytes.Equal(data, want) {
				_ = c.Close(websocket.StatusPolicyViolation, "replay message mismatch")
				return
			}
		case "<":
			if m.Type == "close" {
				// Mirror relay: the same status, and the same failure for a status
				// that cannot be sent.
				_ = c.Close(m.Code, m.Reason)
				return
			}
			payload := m.payload()
			if r.Normalize != nil {
				payload = r.Normalize(m.messageType(), payload)
			}
			if err := c.Write(ctx, m.messageType(), payload); err != nil {
				return
			}
		}
	}
	// Close waits up to 5 s for the peer's close handshake, which a client that
	// reads on demand never completes during a replayed run. The wait is harmless:
	// httptest stops tracking a connection as soon as the handler hijacks it, so a
	// replayed test does not wait for the handler to return. CloseNow would end the
	// wait, but it can drop the close frame and leave the client with an abnormal
	// close instead of a normal one.
	_ = c.Close(websocket.StatusNormalClosure, "")
}

func (r *Recorder) record(dir string, typ websocket.MessageType, data []byte) error {
	if r.Normalize != nil {
		data = r.Normalize(typ, data)
	}
	m := message{Dir: dir}
	if typ == websocket.MessageBinary {
		m.Type = "binary"
		m.Data = data
	} else {
		m.Msg = string(data)
	}
	return r.write(&m)
}

// write appends m to the fixture.
func (r *Recorder) write(m *message) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.enc == nil {
		return errors.New("websocketrecord: not recording")
	}
	return json.MarshalEncode(r.enc, m)
}

func (r *Recorder) upstreamURL(req *http.Request) (string, error) {
	u, err := url.Parse(r.target)
	if err != nil {
		return "", err
	}
	switch u.Scheme {
	case "http":
		u.Scheme = "ws"
	case "https":
		u.Scheme = "wss"
	}
	// The client derives its socket path from its base URL, which is this proxy, so the
	// dial carries the endpoint under the target's own path.
	u.Path = filepath.ToSlash(filepath.Join(u.Path, req.URL.Path))
	u.RawPath = ""
	q := u.Query()
	for k, vs := range req.URL.Query() {
		for _, v := range vs {
			q.Add(k, v)
		}
	}
	u.RawQuery = q.Encode()
	return u.String(), nil
}

func parseSubprotocols(h http.Header) []string {
	var out []string
	for _, v := range h.Values("Sec-WebSocket-Protocol") {
		for p := range strings.SplitSeq(v, ",") {
			if p = strings.TrimSpace(p); p != "" {
				out = append(out, p)
			}
		}
	}
	return out
}

func forwardHeader(src http.Header) http.Header {
	h := src.Clone()
	for _, k := range []string{
		"Connection", "Content-Length", "Host", "Origin", "Proxy-Connection",
		"Sec-WebSocket-Accept", "Sec-WebSocket-Extensions", "Sec-WebSocket-Key",
		"Sec-WebSocket-Protocol", "Sec-WebSocket-Version", "Upgrade",
	} {
		h.Del(k)
	}
	return h
}
