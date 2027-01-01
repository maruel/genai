// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// WebSocket recording: local proxy, record and replay script, message normalization, drain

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
// client with them. A server that drops the connection without a close frame
// records status 1006 (abnormal closure), and replay drops the client's
// connection too. It is the last line, and a fixture without one ends with a
// normal closure.
//
//	{"dir":"<","type":"close","code":1008,"reason":"model not found"}
//
// Replay fails, through [Recorder.Close], when a client message differs from
// its fixture line, when a client sends a message after the last line, or when
// a client stops before it sends every client line.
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
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/coder/websocket"

	"github.com/maruel/genai/internal"
)

// drainTimeout bounds how long Close waits for recording connections to end
// before it cancels them.
const drainTimeout = 2 * time.Second

// lingerTimeout bounds how long a replayed connection waits for the client to
// close once the replay ends. It matches the wait of [websocket.Conn.Close].
const lingerTimeout = 5 * time.Second

// NormalizeFunc rewrites a WebSocket payload before recording and comparison.
//
// Returning the input unchanged is allowed. The recorder still forwards the
// original payload while recording; only the fixture and replay comparison use
// the normalized form.
type NormalizeFunc func(typ websocket.MessageType, data []byte) []byte

// SkipFunc reports whether a client message is a timing-driven keepalive that
// the fixture must not contain.
//
// The recorder still forwards a skipped message while recording. Replay
// discards it wherever it arrives, so the number of keepalives a client sends
// between two recorded messages does not have to match.
type SkipFunc func(typ websocket.MessageType, data []byte) bool

// message is a single recorded WebSocket message.
type message struct {
	Dir  string `json:"dir"`
	Type string `json:"type,omitempty"`
	Msg  string `json:"msg,omitempty"`
	Data []byte `json:"data,omitempty"`
	// Code and Reason are the server's close status and reason.
	Code   websocket.StatusCode `json:"code,omitzero"`
	Reason string               `json:"reason,omitzero"`

	// line is the 1-based fixture line number.
	line int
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

// drain tracks whether the client read every server line that replay wrote
// before the client message it waits for. The counts span connections.
type drain struct {
	mu sync.Mutex
	// ch is closed while replay is drained. A channel that is not closed yet
	// stays in place across pauses, so its holder sees the next drained one.
	ch      chan struct{}
	drained bool
	// paused reports that replay waits for a client message.
	paused bool
	// wrote counts the server lines written, pinged those a ping followed, and
	// read those the client is known to have read.
	wrote  int
	pinged int
	read   int
}

// wait returns the channel that is closed once replay is drained.
func (d *drain) wait() <-chan struct{} {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.ch
}

// write counts a server line.
func (d *drain) write() {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.wrote++
}

// pause marks replay as waiting for a client message. It returns the number of
// lines written, and whether a ping must follow them.
func (d *drain) pause() (n int, ping bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.paused = true
	ping = d.pinged != d.wrote
	d.pinged = d.wrote
	d.signalLocked()
	return d.wrote, ping
}

// resume marks the end of the pause.
func (d *drain) resume() {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.paused = false
	if d.drained {
		d.ch = make(chan struct{})
		d.drained = false
	}
}

// ack records that the client read the first n server lines.
func (d *drain) ack(n int) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.read = max(d.read, n)
	d.signalLocked()
}

func (d *drain) signalLocked() {
	if d.paused && !d.drained && d.read == d.wrote {
		close(d.ch)
		d.drained = true
	}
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
	// Skip leaves client keepalives out of recording and replay comparison.
	Skip SkipFunc

	ctx    context.Context
	cancel context.CancelFunc
	// wg tracks handlers, so Close lets a recording record what its client sent
	// before it went away, and a replay reach its verdict.
	wg    sync.WaitGroup
	drain drain

	mu     sync.Mutex
	closed bool
	target string
	srv    *httptest.Server
	lines  []message
	f      io.WriteCloser
	enc    *jsontext.Encoder
	// conns counts the replayed connections.
	conns int
	// errs holds each replayed connection's deviation from the fixture.
	errs []error
}

// New creates a Recorder for the given path.
//
// The path should not include the ".ndjson" extension; it is appended
// automatically. If a fixture file exists, the recorder replays it. Otherwise
// the recorder records.
func New(path string) (*Recorder, error) {
	fixture := path + ".ndjson"
	ctx, cancel := context.WithCancel(context.Background())
	r := &Recorder{fixture: fixture, ctx: ctx, cancel: cancel, drain: drain{ch: make(chan struct{})}}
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
	if r.closed {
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

// Drained returns a channel that is closed once the client has read every
// server message that the fixture holds before the next client message, and
// asks for more: nothing else arrives until the client sends. Replay then
// waits for that message, or for the client to close after the last line.
//
// Call it after the client received a message that answers its last one, and
// again for each wait. An earlier call can report the pause that the client's
// message in transit is about to end. The channel follows one connection at a
// time and is never closed while recording.
//
// It relies on a WebSocket ping, which a client answers only while it reads. A
// client that reads ahead of its consumer reports what it read, not what the
// consumer handled.
func (r *Recorder) Drained() <-chan struct{} {
	return r.drain.wait()
}

// Close stops the proxy and closes the fixture file. It first waits up to 2
// seconds for active connections to end, so a message a client wrote right
// before it disconnected reaches the fixture or the replay comparison, then
// cancels the remaining ones.
//
// In replay mode it returns the first deviation of each connection from the
// fixture: a client message that differs from its line, a client message after
// the last line, or a client that stopped, or never connected, before it sent
// every client line. A replayed connection stays open past the last line until
// the client closes it.
func (r *Recorder) Close() error {
	return r.close(false)
}

// Discard cancels active connections, stops the proxy and removes a recorded
// fixture. Call it when a live recording fails and must not be replayed. In
// replay mode it is Close: it keeps the fixture and reports the deviations
// from it.
func (r *Recorder) Discard() error {
	return r.close(!r.replay)
}

func (r *Recorder) close(discard bool) error {
	r.mu.Lock()
	srv := r.srv
	r.srv = nil
	r.closed = true
	r.mu.Unlock()
	if discard {
		r.cancel()
	}
	// The timer bounds both waits: srv.Close waits for a handler still dialing
	// upstream, and wg for a recording whose peers never close.
	t := time.AfterFunc(drainTimeout, r.cancel)
	if srv != nil {
		srv.Close()
	}
	r.wg.Wait()
	t.Stop()
	r.cancel()
	r.mu.Lock()
	f := r.f
	r.f = nil
	r.enc = nil
	r.mu.Unlock()
	var errs []error
	if f != nil {
		errs = append(errs, f.Close())
	}
	// Only the Close that stops the proxy reports, so a second Close does not
	// repeat the verdict.
	if r.replay && srv != nil {
		errs = append(errs, r.verdict()...)
	}
	if discard {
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
	for n := 1; sc.Scan(); n++ {
		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}
		var m message
		if err := json.Unmarshal(line, &m); err != nil {
			return fmt.Errorf("websocketrecord: invalid fixture line: %w", err)
		}
		m.line = n
		if err := m.validate(); err != nil {
			return err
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
	accept := func(w http.ResponseWriter) *websocket.Conn {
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
		// Close waits for the verdict; Add runs before the hijack, as below.
		r.wg.Add(1)
		h := lingerHijacker{ResponseWriter: w}
		c := accept(&h)
		if c == nil {
			r.wg.Done()
			return
		}
		var until time.Time
		defer func() { h.conn.finish(until) }()
		// CloseNow, which runs first, ends the pings.
		var pings sync.WaitGroup
		defer pings.Wait()
		defer func() { _ = c.CloseNow() }()
		code, reason, err := r.replayConn(ctx, c, &pings)
		r.mu.Lock()
		r.conns++
		if err != nil {
			r.errs = append(r.errs, err)
		}
		r.mu.Unlock()
		r.wg.Done()
		if code == websocket.StatusAbnormalClosure {
			// The server dropped the connection; the deferred calls do too.
			return
		}
		// The close handshake below and the linger share this deadline. Neither
		// delays the test: Recorder.Close waits for the verdict above, and httptest
		// stops tracking a connection once the handler hijacks it.
		until = time.Now().Add(lingerTimeout)
		if code != 0 {
			// Close waits up to 5 s for the peer's close handshake, which a client
			// that reads on demand never completes during a replayed run. CloseNow
			// would end the wait, but it can drop the close frame and leave the client
			// with an abnormal close.
			_ = c.Close(code, reason)
		}
		return
	}
	// Close waits for this handler; Add runs before the hijack that lets the
	// proxy's srv.Close return.
	r.wg.Add(1)
	defer r.wg.Done()
	// Dial first, so a failed upstream dial answers the client with an HTTP
	// error instead of an accepted socket.
	target, err := r.upstreamURL(req)
	if err != nil {
		http.Error(w, "invalid target", http.StatusBadGateway)
		return
	}
	u, _, err := websocket.Dial(ctx, target, &websocket.DialOptions{ //nolint:bodyclose // coder/websocket owns the response body.
		HTTPHeader:   forwardHeader(req.Header),
		Subprotocols: subprotocols,
	})
	if err != nil {
		http.Error(w, "upstream dial failed", http.StatusBadGateway)
		return
	}
	defer func() { _ = u.CloseNow() }()
	c := accept(w)
	if c == nil {
		return
	}
	defer func() { _ = c.CloseNow() }()
	r.relayBoth(ctx, c, u)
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
// otherwise leave it an abnormal closure. It records the server's close, or
// its drop of the connection, so a replay ends the same way, unless the client
// closed first.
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
			} else if dir == "<" && ctx.Err() == nil && !clientClosed.Load() {
				err = errors.Join(err, r.write(&message{Dir: dir, Type: "close", Code: websocket.StatusAbnormalClosure}))
			}
			return err
		}
		if dir == "<" || r.Skip == nil || !r.Skip(typ, data) {
			if err := r.record(dir, typ, data); err != nil {
				return err
			}
		}
		if err := dst.Write(ctx, typ, data); err != nil {
			return err
		}
	}
}

// replayConn plays the fixture on c. It returns the status the handler closes
// c with, zero when c already ended, and the client's first deviation from the
// fixture. pings tracks the pings it leaves waiting for the client.
func (r *Recorder) replayConn(ctx context.Context, c *websocket.Conn, pings *sync.WaitGroup) (websocket.StatusCode, string, error) {
	r.mu.Lock()
	lines := slices.Clone(r.lines)
	r.mu.Unlock()
	for i := range lines {
		m := &lines[i]
		switch m.Dir {
		case ">":
			typ, data, err := r.readClient(ctx, c, pings)
			if err != nil {
				return 0, "", r.stopped(lines[i:], err)
			}
			want := m.payload()
			if r.Normalize != nil {
				data = r.Normalize(typ, data)
				want = r.Normalize(m.messageType(), want)
			}
			if typ != m.messageType() || !bytes.Equal(data, want) {
				return websocket.StatusPolicyViolation, "replay message mismatch", r.mismatch(m, want, typ, data)
			}
		case "<":
			if m.Type == "close" {
				// Mirror relay: the same status, and the same failure for a status
				// that cannot be sent.
				return m.Code, m.Reason, nil
			}
			payload := m.payload()
			if r.Normalize != nil {
				payload = r.Normalize(m.messageType(), payload)
			}
			if err := c.Write(ctx, m.messageType(), payload); err != nil {
				return 0, "", r.stopped(lines[i+1:], err)
			}
			r.drain.write()
		}
	}
	// The recording holds every client message up to the close, so one past the
	// last line is a deviation. Read until the client closes or Close cancels:
	// the close handshake would drop a later data message unseen.
	typ, data, err := r.readClient(ctx, c, pings)
	if err == nil {
		last := 0
		if len(lines) != 0 {
			last = lines[len(lines)-1].line
		}
		if r.Normalize != nil {
			data = r.Normalize(typ, data)
		}
		err = fmt.Errorf("websocketrecord: %s:%d: client sent a message after the last line: %s %s", r.fixture, last, typeName(typ), excerpt(data, 0))
		return websocket.StatusPolicyViolation, "replay message after the fixture end", err
	}
	return 0, "", nil
}

// readClient returns the next client message that Skip does not drop. Its ping
// follows the server lines written so far, so the pong acknowledges them.
func (r *Recorder) readClient(ctx context.Context, c *websocket.Conn, pings *sync.WaitGroup) (websocket.MessageType, []byte, error) {
	n, ping := r.drain.pause()
	defer r.drain.resume()
	if ping {
		pings.Go(func() {
			// A failed ping means that the connection ended, which Read reports.
			if c.Ping(ctx) == nil {
				r.drain.ack(n)
			}
		})
	}
	for {
		typ, data, err := c.Read(ctx)
		if err != nil || r.Skip == nil || !r.Skip(typ, data) {
			return typ, data, err
		}
	}
}

// stopped reports a connection that ended with rest of the fixture unplayed.
// Server lines the client did not read are not a deviation; a client line it
// did not send is.
func (r *Recorder) stopped(rest []message, err error) error {
	i := slices.IndexFunc(rest, func(m message) bool { return m.Dir == ">" })
	if i == -1 {
		return nil
	}
	m := &rest[i]
	want := m.payload()
	if r.Normalize != nil {
		want = r.Normalize(m.messageType(), want)
	}
	return fmt.Errorf("websocketrecord: %s:%d: client stopped before sending %s %s: %w", r.fixture, m.line, typeName(m.messageType()), excerpt(want, 0), err)
}

// mismatch describes a client message that differs from fixture line m,
// centered on the first differing byte.
func (r *Recorder) mismatch(m *message, want []byte, typ websocket.MessageType, got []byte) error {
	at := 0
	for at < len(want) && at < len(got) && want[at] == got[at] {
		at++
	}
	return fmt.Errorf("websocketrecord: %s:%d: client message differs at byte %d:\n  want %s %s\n  got  %s %s",
		r.fixture, m.line, at, typeName(m.messageType()), excerpt(want, at), typeName(typ), excerpt(got, at))
}

// verdict returns the replay failures, and a failure when the fixture expects
// a client message but no client connected.
func (r *Recorder) verdict() []error {
	r.mu.Lock()
	defer r.mu.Unlock()
	errs := r.errs
	if r.conns == 0 {
		if err := r.stopped(r.lines, errors.New("no client connected")); err != nil {
			errs = append(errs, err)
		}
	}
	return errs
}

// excerptRadius is the number of bytes an excerpt shows on each side of the
// byte it centers on.
const excerptRadius = 80

// excerpt quotes up to excerptRadius bytes on each side of data[at]; binary
// bytes are escaped.
func excerpt(data []byte, at int) string {
	lo := max(at-excerptRadius, 0)
	hi := min(at+excerptRadius, len(data))
	s := strconv.Quote(string(data[lo:hi]))
	if lo > 0 {
		s = "…" + s
	}
	if hi < len(data) {
		s += "…"
	}
	return fmt.Sprintf("(%d bytes) %s", len(data), s)
}

func typeName(typ websocket.MessageType) string {
	if typ == websocket.MessageBinary {
		return "binary"
	}
	return "text"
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

// lingerHijacker hands the hijacked connection over as a [lingerConn].
type lingerHijacker struct {
	http.ResponseWriter

	conn *lingerConn
}

// Hijack implements [http.Hijacker].
func (h *lingerHijacker) Hijack() (net.Conn, *bufio.ReadWriter, error) {
	c, rw, err := http.NewResponseController(h.ResponseWriter).Hijack()
	if err != nil {
		return nil, nil, err
	}
	hc, ok := c.(halfCloser)
	if !ok {
		return nil, nil, errors.Join(fmt.Errorf("websocketrecord: %T cannot close its write side", c), c.Close())
	}
	h.conn = &lingerConn{halfCloser: hc}
	return h.conn, rw, nil
}

// halfCloser is a connection that can end its writes and keep reading.
type halfCloser interface {
	net.Conn
	CloseWrite() error
}

// lingerConn splits the end of a connection in two: [lingerConn.Close] ends the
// writes, and [lingerConn.finish] releases the socket.
//
// coder/websocket closes the socket right after its close reply. A client frame
// that is unread or still in transit then, such as the pong to the drain ping,
// resets the connection, and the client can lose the close reply.
//
// TODO: Delete [lingerConn], [lingerHijacker], [halfCloser] and [lingerTimeout]
// once coder/websocket reads until the client closes after its close reply. The
// late_pong test must pass without them. The library closes at once in
// https://github.com/coder/websocket/blob/v1.8.17/read.go#L399-L402.
type lingerConn struct {
	halfCloser
}

// Close sends the end of the stream and unblocks pending I/O. It does not wait
// for the client. The owner must call [lingerConn.finish] afterwards.
func (c *lingerConn) Close() error {
	return errors.Join(c.SetDeadline(time.Unix(1, 0)), c.CloseWrite())
}

// finish discards what the client sends until the client closes or the deadline
// until passes, then closes the socket. A zero until closes it at once.
func (c *lingerConn) finish(until time.Time) {
	if time.Now().Before(until) && c.SetReadDeadline(until) == nil {
		_, _ = io.Copy(io.Discard, c.halfCloser)
	}
	_ = c.halfCloser.Close()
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
