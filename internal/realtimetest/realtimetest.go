// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// realtime test helpers: scripted WebSocket peer, FakeSession, FakeRelay

// Package realtimetest provides scripted WebSocket peers, session checks, a
// fake session and a fake relay.
//
// It supports realtime provider tests.
package realtimetest

import (
	"context"
	"encoding/json/v2"
	"errors"
	"io"
	"iter"
	"net"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/maruel/genai"
)

// Peer starts a local WebSocket server and returns its ws:// URL. check may be
// nil and runs before the upgrade. script runs for each accepted connection.
//
// check and script run on a server goroutine: they report failures with
// [testing.T.Error] and return instead of calling [testing.T.Fatal]. When script returns and the
// test has failed, Peer closes the connection so the client stops waiting.
func Peer(t *testing.T, check func(*http.Request), script func(context.Context, *websocket.Conn)) string {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if check != nil {
			check(r)
		}
		ws, err := websocket.Accept(w, r, nil)
		if err != nil {
			t.Error(err)
			return
		}
		t.Cleanup(func() {
			if err := ws.CloseNow(); err != nil && !errors.Is(err, net.ErrClosed) {
				t.Error(err)
			}
		})
		ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
		t.Cleanup(cancel)
		script(ctx, ws)
		if t.Failed() {
			if err := ws.CloseNow(); err != nil && !errors.Is(err, net.ErrClosed) {
				t.Error(err)
			}
		}
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

// Write sends one text message.
func Write(t *testing.T, ctx context.Context, ws *websocket.Conn, data string) {
	if err := ws.Write(ctx, websocket.MessageText, []byte(data)); err != nil {
		t.Error(err)
	}
}

// Read returns the next text message as a JSON object.
func Read(t *testing.T, ctx context.Context, ws *websocket.Conn) map[string]any {
	_, b, err := ws.Read(ctx)
	if err != nil {
		t.Error(err)
		return nil
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Error(err)
	}
	return m
}

// Close registers cleanup that closes s and reports the error.
func Close(t *testing.T, s genai.RealtimeSession) {
	t.Cleanup(func() {
		if err := s.Close(); err != nil {
			t.Error(err)
		}
	})
}

// Receive returns the next event and requires it to have kind k. Call it from
// the test goroutine.
func Receive(t *testing.T, s genai.RealtimeSession, k genai.RealtimeEventKind) genai.RealtimeEvent {
	next, stop := iter.Pull2(s.Receive(t.Context()))
	defer stop()
	e, err, ok := next()
	if !ok {
		t.Fatal("realtime session ended")
	}
	if err != nil {
		t.Fatal(err)
	}
	if e.Kind != k {
		t.Fatalf("event %+v, want %s", e, k)
	}
	return e
}

// FakeSession is a scripted [genai.RealtimeSession] that records accepted inputs.
//
// Receive yields the events Reply queues for each accepted input and blocks
// otherwise. End ends the stream as a provider disconnect would, without closing
// the session. Close ends the stream and returns CloseErr. Call Close once. Send
// serializes concurrent calls, rejects input after End with [io.EOF] and after
// Close with [io.ErrClosedPipe].
type FakeSession struct {
	// SessionInfo is returned by Info.
	SessionInfo genai.RealtimeSessionInfo
	// Reply scripts the events Send queues for one input. The turn argument is
	// the ordinal of the accepted input. A nil Reply queues no event.
	Reply func(turn int, in genai.RealtimeInput) []genai.RealtimeEvent
	// CloseErr is returned by Close.
	CloseErr error
	// Replay makes IsReplay report that the session replays a recording.
	Replay bool
	// Sent records the inputs Send accepted, in order.
	Sent []genai.RealtimeInput

	mu     sync.Mutex
	sendMu sync.Mutex
	queue  []genai.RealtimeEvent
	// drained is closed while Receive waits with an empty queue.
	drained chan struct{}
	idle    bool
	notify  chan struct{}
	closed  chan struct{}
	ended   chan struct{}
}

// NewFakeSession returns a [FakeSession] that reports info and queues no event.
func NewFakeSession(info genai.RealtimeSessionInfo) *FakeSession { //nolint:gocritic // hugeParam: callers build the info value they assert on.
	return &FakeSession{
		SessionInfo: info,
		drained:     make(chan struct{}),
		notify:      make(chan struct{}, 1),
		closed:      make(chan struct{}),
		ended:       make(chan struct{}),
	}
}

// IsReplay reports whether the session replays a recording.
func (s *FakeSession) IsReplay() bool { return s.Replay }

// Drained returns a channel that is closed once Receive has yielded every
// queued event and waits for the next accepted input.
func (s *FakeSession) Drained() <-chan struct{} {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.drained
}

// Close implements [genai.RealtimeSession].
func (s *FakeSession) Close() error {
	close(s.closed)
	return s.CloseErr
}

// End ends the event stream without closing the session. Call it once.
func (s *FakeSession) End() {
	close(s.ended)
}

// Info implements [genai.RealtimeSession].
func (s *FakeSession) Info() genai.RealtimeSessionInfo {
	return s.SessionInfo
}

// Receive implements [genai.RealtimeSession].
func (s *FakeSession) Receive(ctx context.Context) iter.Seq2[genai.RealtimeEvent, error] {
	return func(yield func(genai.RealtimeEvent, error) bool) {
		for {
			s.mu.Lock()
			queued := len(s.queue) != 0
			var e genai.RealtimeEvent
			if queued {
				e = s.queue[0]
				s.queue = s.queue[1:]
			} else if !s.idle {
				close(s.drained)
				s.idle = true
			}
			s.mu.Unlock()
			if queued {
				if !yield(e, nil) {
					return
				}
				continue
			}
			select {
			case <-ctx.Done():
				yield(genai.RealtimeEvent{}, ctx.Err())
				return
			case <-s.closed:
				yield(genai.RealtimeEvent{}, io.EOF)
				return
			case <-s.ended:
				yield(genai.RealtimeEvent{}, io.EOF)
				return
			case <-s.notify:
			}
		}
	}
}

// Send implements [genai.RealtimeSession].
func (s *FakeSession) Send(ctx context.Context, in genai.RealtimeInput) error {
	if err := in.Validate(); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	select {
	case <-s.closed:
		return io.ErrClosedPipe
	case <-s.ended:
		return io.EOF
	default:
	}
	// sendMu holds the recording and the queuing together so concurrent sends
	// stay serialized, as the session contract requires.
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	s.Sent = append(s.Sent, in)
	if s.Reply == nil {
		return nil
	}
	s.mu.Lock()
	s.queue = append(s.queue, s.Reply(len(s.Sent), in)...)
	if s.idle {
		s.drained = make(chan struct{})
		s.idle = false
	}
	s.mu.Unlock()
	select {
	case s.notify <- struct{}{}:
	default:
	}
	return nil
}

var _ genai.RealtimeSession = (*FakeSession)(nil)

// FakeRelay is a [genai.RealtimeRelay] whose remote client is the test: In
// holds what the client read on the provider's channels, and Out what the
// session asked it to write.
type FakeRelay struct {
	In  chan genai.RealtimeRelayMessage
	Out chan genai.RealtimeRelayMessage
}

// NewFakeRelay returns a relay that buffers 64 messages each way.
func NewFakeRelay() *FakeRelay {
	return &FakeRelay{In: make(chan genai.RealtimeRelayMessage, 64), Out: make(chan genai.RealtimeRelayMessage, 64)}
}

// Send implements [genai.RealtimeRelay].
func (r *FakeRelay) Send(ctx context.Context, m genai.RealtimeRelayMessage) error {
	select {
	case r.Out <- m:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Read implements [genai.RealtimeRelay].
func (r *FakeRelay) Read(ctx context.Context) (genai.RealtimeRelayMessage, error) {
	select {
	case m := <-r.In:
		return m, nil
	case <-ctx.Done():
		return genai.RealtimeRelayMessage{}, ctx.Err()
	}
}
