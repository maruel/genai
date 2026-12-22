// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests Gemini Live Interactions WebRTC peers against a scripted HTTP server and a fake relay, without credentials.

package gemini_test

import (
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/realtimetest"
	"github.com/maruel/genai/providers/gemini"
)

func TestLivePeer(t *testing.T) {
	t.Parallel()
	t.Run("session", func(t *testing.T) {
		t.Parallel()
		srv := newPeerServer(t, `{"model":"gemini-live-duplex-1","store":false,"system_instruction":"Be brief.","tools":[{"type":"function","name":"a","description":"d","parameters":{"type":"object"}}],"generation_config":{"speech_config":{"speakers":[{"voice":"Fola"}]}}}`)
		tools := &genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{{Name: "a", Description: "d", InputSchemaOverride: []byte(`{"type":"object"}`)}}}
		p, err := liveClientForModel(t, "gemini-live-duplex-1").PrepareRealtimePeer(t.Context(), &gemini.RealtimeOption{Endpoint: srv.endpoint},
			genai.RealtimeOptionInstructions("Be brief."), &genai.RealtimeOptionAudio{Voice: "Fola"}, genai.IncludeReasoning, tools)
		if err != nil {
			t.Fatal(err)
		}
		// Gemini cannot cancel an interaction, so preparing a peer creates
		// none: closing a peer before its first offer leaves nothing behind.
		if n := srv.creates.Load(); n != 0 {
			t.Fatalf("%d interactions created before the first answer", n)
		}
		t.Cleanup(func() {
			if err := p.Close(); err != nil {
				t.Error(err)
			}
		})
		wantPlan := genai.RealtimePeerPlan{DataChannels: []genai.RealtimeDataChannel{{Label: "events", Relay: true}}}
		if plan, err := p.Plan(t.Context()); err != nil || !reflect.DeepEqual(plan, wantPlan) {
			t.Fatalf("plan %+v, %v", plan, err)
		}
		relay := newFakeRelay()
		if _, err := p.Session(t.Context(), relay); err == nil {
			t.Fatal("session before answer")
		}
		if got, err := p.Answer(t.Context(), "v=0 offer"); err != nil || got != "v=0 answer" {
			t.Fatalf("answer %q, %v", got, err)
		}
		if _, err := p.Session(t.Context(), nil); err == nil {
			t.Fatal("session without a relay")
		}
		s, err := p.Session(t.Context(), relay)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := p.Session(t.Context(), relay); err == nil {
			t.Fatal("second session accepted")
		}
		info := s.Info()
		if err := info.Validate(); err != nil {
			t.Fatal(err)
		}
		wantInfo := genai.RealtimeSessionInfo{ID: "v1_peer", InputModalities: []genai.Modality{genai.ModalityImage}, TurnDetection: genai.RealtimeTurnDuplex, Capabilities: genai.RealtimeCapabilities{ToolResults: true, TurnEvents: true}, PeerMedia: true}
		if !reflect.DeepEqual(info, wantInfo) {
			t.Fatalf("info\ngot  %+v\nwant %+v", info, wantInfo)
		}
		if _, ok := errors.AsType[*base.ErrNotSupported](s.Send(t.Context(), genai.RealtimeInputContent{Audio: []byte{0, 0}})); !ok {
			t.Fatal("audio accepted")
		}
		for _, m := range []string{
			`{"event_type":"interaction.connected"}`,
			`{"event_type":"output.audio.start","stream_id":"out_0","mime_type":"audio/pcm;rate=24000"}`,
			`{"event_type":"interaction.status_update","interaction_id":"v1_peer","status":"in_progress","usage":{"total_input_tokens":20,"total_tokens":20,"total_audio_seconds":10}}`,
			`{"event_type":"output.transcript.start","source":"model","transcript_id":"tr_1"}`,
			`{"event_type":"output.transcript.delta","text":"Hel","transcript_id":"tr_1","transcription_type":"final"}`,
			`{"event_type":"function_call","call_id":"c1","name":"a","arguments":{}}`,
			`{"event_type":"interaction.requires_reconnection"}`,
		} {
			relay.receive(t, m)
		}
		events := make(chan genai.RealtimeEvent, 16)
		done := make(chan error, 1)
		go func() {
			defer close(events)
			for e, err := range s.Receive(t.Context()) {
				if err != nil {
					done <- err
					return
				}
				events <- e
			}
		}()
		var got []string
		next := func(n int) {
			for range n {
				e, _ := await(t, events)
				k := string(e.Kind) + ":" + e.Content.Text
				if e.Usage != nil {
					k += fmt.Sprintf("%d,%gs", e.Usage.TotalTokens, e.Usage.SessionSeconds)
				}
				if e.Content.Final {
					k += "(final)"
				}
				got = append(got, k)
			}
		}
		next(4)
		// The client reattaches with a new offer to the same interaction. A
		// transcript whose start the drain lost still arrives.
		if a, err := p.Answer(t.Context(), "v=0 offer"); err != nil || a != "v=0 answer" || srv.offers.Load() != 2 || srv.creates.Load() != 1 {
			t.Fatalf("renegotiation %q, %v, %d offers, %d creations", a, err, srv.offers.Load(), srv.creates.Load())
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: "c1", Name: "a", Result: "1"}}}); err != nil {
			t.Fatal(err)
		}
		if m := relay.sent(t); m != `{"event_type":"function_result","call_id":"c1","name":"a","result":"1"}` {
			t.Fatalf("sent %s", m)
		}
		relay.receive(t, `{"event_type":"interaction.connected"}`)
		relay.receive(t, `{"event_type":"output.transcript.delta","text":"lo","transcript_id":"tr_2","transcription_type":"final"}`)
		relay.receive(t, `{"event_type":"output.transcript.stop","transcript_id":"tr_2"}`)
		relay.receive(t, `{"event_type":"interaction.status_update","interaction_id":"v1_peer","status":"idle","usage":{"total_input_tokens":12,"total_tokens":12,"total_audio_seconds":7}}`)
		next(5)
		// The new connection's usage restarts from zero.
		want := "usage:20,10s output_transcript:Hel tool_calls: peer_renegotiate: output_transcript:lo output_transcript:lo(final) usage:12,7s generation_done: turn_done:"
		if g := strings.Join(got, " "); g != want {
			t.Fatalf("events\ngot  %s\nwant %s", g, want)
		}
		// The final usage arrives before Close returns.
		closed := make(chan error, 1)
		go func() { closed <- s.Close() }()
		if m := relay.sent(t); m != `{"event_type":"interaction.complete"}` {
			t.Fatalf("close sent %s", m)
		}
		relay.receive(t, `{"event_type":"interaction.completed","usage":{"total_audio_seconds":9}}`)
		if err, _ := await(t, closed); err != nil {
			t.Fatal(err)
		}
		if e, ok := await(t, events); !ok || e.Usage == nil || e.Usage.SessionSeconds != 2 {
			t.Fatalf("final usage %+v", e)
		}
		if err, _ := await(t, done); !errors.Is(err, io.EOF) {
			t.Fatalf("receive ended with %v", err)
		}
	})
	t.Run("retry", func(t *testing.T) {
		t.Parallel()
		// An offer that fails after the creation retries on the same
		// interaction.
		srv := newPeerServer(t, `{"model":"gemini-live-duplex-1","store":false}`)
		srv.failOffers.Store(1)
		p, err := liveClientForModel(t, "gemini-live-duplex-1").PrepareRealtimePeer(t.Context(), &gemini.RealtimeOption{Endpoint: srv.endpoint})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := p.Close(); err != nil {
				t.Error(err)
			}
		})
		if _, err := p.Answer(t.Context(), "v=0 offer"); err == nil {
			t.Fatal("failed offer answered")
		}
		if a, err := p.Answer(t.Context(), "v=0 offer"); err != nil || a != "v=0 answer" {
			t.Fatalf("retry %q, %v", a, err)
		}
		if c, o := srv.creates.Load(), srv.offers.Load(); c != 1 || o != 2 {
			t.Fatalf("%d creations, %d offers", c, o)
		}
	})
	t.Run("closed while answering", func(t *testing.T) {
		t.Parallel()
		// A peer closed during its first answer posts no offer, so the client
		// connects no media to the interaction.
		srv := newPeerServer(t, `{"model":"gemini-live-duplex-1","store":false}`)
		p, err := liveClientForModel(t, "gemini-live-duplex-1").PrepareRealtimePeer(t.Context(), &gemini.RealtimeOption{Endpoint: srv.endpoint})
		if err != nil {
			t.Fatal(err)
		}
		srv.closeOnCreate = p
		if a, err := p.Answer(t.Context(), "v=0 offer"); err == nil || a != "" {
			t.Fatalf("answer %q, %v", a, err)
		}
		if c, o := srv.creates.Load(), srv.offers.Load(); c != 1 || o != 0 {
			t.Fatalf("%d creations, %d offers", c, o)
		}
	})
	t.Run("relay", func(t *testing.T) {
		t.Parallel()
		// A message on a channel the plan does not relay ends the session.
		srv := newPeerServer(t, `{"model":"gemini-live-duplex-1","store":false}`)
		p, err := liveClientForModel(t, "gemini-live-duplex-1").PrepareRealtimePeer(t.Context(), &gemini.RealtimeOption{Endpoint: srv.endpoint})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := p.Answer(t.Context(), "v=0 offer"); err != nil {
			t.Fatal(err)
		}
		relay := newFakeRelay()
		s, err := p.Session(t.Context(), relay)
		if err != nil {
			t.Fatal(err)
		}
		relay.In <- genai.RealtimeRelayMessage{Label: "other", Data: []byte(`{}`)}
		for _, err := range s.Receive(t.Context()) {
			if err == nil || !strings.Contains(err.Error(), `"other"`) {
				t.Fatalf("err=%v", err)
			}
			break
		}
		if err := s.Close(); err != nil {
			t.Fatal(err)
		}
		if err := p.Close(); err != nil {
			t.Fatal(err)
		}
		if _, err := p.Answer(t.Context(), "v=0 offer"); err == nil {
			t.Fatal("answer after close")
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		// Rejected before any request: the SDP negotiates the audio format,
		// renegotiation replaces resumption, and only Live Interactions models
		// have a WebRTC transport.
		for name, tc := range map[string]struct {
			model string
			opts  []genai.RealtimeOption
		}{
			"format":     {"gemini-live-duplex-1", []genai.RealtimeOption{&genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: 16000}}}},
			"resumption": {"gemini-live-duplex-1", []genai.RealtimeOption{&gemini.RealtimeOption{SessionResumption: true}}},
			"model":      {"gemini-3.8-live", nil},
		} {
			_, err := liveClientForModel(t, tc.model).PrepareRealtimePeer(t.Context(), tc.opts...)
			if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
				t.Errorf("%s: %v", name, err)
			}
		}
	})
}

// fakeRelay is the client side of a relay of Gemini's events channel.
type fakeRelay struct {
	*realtimetest.FakeRelay
}

func newFakeRelay() *fakeRelay {
	return &fakeRelay{realtimetest.NewFakeRelay()}
}

// receive pushes a server event through the relay, as Gemini sends it: binary
// JSON on its events channel.
func (r *fakeRelay) receive(t *testing.T, data string) {
	select {
	case r.In <- genai.RealtimeRelayMessage{Label: "events", Data: []byte(data)}:
	case <-time.After(peerTestTimeout):
		t.Fatalf("the session read no %s", data)
	}
}

// sent returns the next event the session wrote through the relay.
func (r *fakeRelay) sent(t *testing.T) string {
	select {
	case m := <-r.Out:
		if m.Label != "events" {
			t.Errorf("label %q", m.Label)
		}
		return string(m.Data)
	case <-time.After(peerTestTimeout):
		t.Fatal("nothing sent")
		return ""
	}
}

// peerTestTimeout bounds each wait on the session, so that a missing event
// fails the test instead of hanging it.
const peerTestTimeout = 5 * time.Second

// await returns the next value of c, or fails the test after peerTestTimeout.
func await[T any](t *testing.T, c <-chan T) (v T, ok bool) {
	select {
	case v, ok = <-c:
		return v, ok
	case <-time.After(peerTestTimeout):
		t.Fatal("timed out")
		return v, false
	}
}

// peerServer serves interaction creation and signaling with the live
// endpoint, and counts the requests.
type peerServer struct {
	endpoint string
	// creates counts interaction creations and offers the offers posted.
	creates, offers atomic.Int32
	// failOffers fails that many offers before answering.
	failOffers atomic.Int32
	// closeOnCreate, when set before the first request, is closed before the
	// server answers a creation.
	closeOnCreate io.Closer
}

func newPeerServer(t *testing.T, wantCreate string) *peerServer {
	s := &peerServer{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Goog-Api-Key") != "test-live-key" || r.Method != http.MethodPost {
			t.Errorf("%s %s without the API key", r.Method, r.URL)
		}
		// The client gzips request bodies.
		var body io.Reader = r.Body
		if r.Header.Get("Content-Encoding") == "gzip" {
			z, err := gzip.NewReader(r.Body)
			if err != nil {
				t.Error(err)
				return
			}
			body = z
		}
		b, _ := io.ReadAll(body)
		got := strings.TrimSpace(string(b))
		switch r.URL.Path {
		case "/v1beta/interactions":
			if got != wantCreate {
				t.Errorf("create\ngot  %s\nwant %s", got, wantCreate)
			}
			s.creates.Add(1)
			if s.closeOnCreate != nil {
				if err := s.closeOnCreate.Close(); err != nil {
					t.Error(err)
				}
			}
			_, _ = io.WriteString(w, `{"id":"v1_peer","model":"gemini-live-duplex-1","object":"interaction","status":"idle"}`)
		case "/v1beta/interactions/v1_peer:webrtc":
			if got != `{"offer_sdp":"v=0 offer"}` {
				t.Errorf("offer %s", got)
			}
			s.offers.Add(1)
			if s.failOffers.Add(-1) >= 0 {
				w.WriteHeader(http.StatusBadRequest)
				_, _ = io.WriteString(w, `{"error":{"code":400,"message":"bad offer","status":"INVALID_ARGUMENT"}}`)
				return
			}
			_, _ = io.WriteString(w, `{"answer_sdp":"v=0 answer"}`)
		default:
			t.Errorf("unexpected %s", r.URL)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)
	s.endpoint = "ws" + strings.TrimPrefix(srv.URL, "http") + "/v1beta/interactions/live"
	return s
}
