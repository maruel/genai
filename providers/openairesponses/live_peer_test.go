// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests GPT-Live WebRTC peers against a scripted HTTP and sideband server, without credentials.

package openairesponses

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/realtimetest"
)

func TestLivePeer(t *testing.T) {
	t.Parallel()
	const offer = "v=0 offer"
	const answer = `{"session":{"id":"live_1"},"transport":{"type":"webrtc","sdp":"v=0 answer"}}`
	tool := &genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{{Name: "a", Description: "d", InputSchemaOverride: []byte(`{"type":"object"}`)}}}
	t.Run("session", func(t *testing.T) {
		t.Parallel()
		endpoint, _ := livePeerServer(t, func(w http.ResponseWriter, r *http.Request) {
			// The session configuration rides the offer; audio.format is left to
			// the SDP, and the client channel is locked.
			want := `{"session":{"model":"gpt-live-1.2","instructions":"Be brief.\n\nBackend tools:\n- a: d\nDelegate to the backend when the user asks for anything these tools provide.\nDelegate to the backend before giving an answer that depends on backend work. Do not guess the result while waiting.","audio":{"output":{"voice":"marin"}},"delegation":{"type":"responses","responses":{"model":"gpt-6-sol","tools":[{"type":"function","name":"a","description":"d","parameters":{"type":"object"}}]}},"client":{"data_channel":{"allowed_client_events":[],"allowed_server_events":[]}}},"transport":{"type":"webrtc","sdp":"v=0 offer"}}`
			if got := readBody(t, r); got != want {
				t.Errorf("body\ngot  %s\nwant %s", got, want)
			}
			if !strings.HasPrefix(r.Header.Get("Content-Type"), "application/json") {
				t.Errorf("content type %q", r.Header.Get("Content-Type"))
			}
			w.WriteHeader(http.StatusCreated)
			_, _ = io.WriteString(w, answer)
		}, 0, func(ctx context.Context, r *http.Request, ws *websocket.Conn) {
			if r.URL.Path != "/v1/live/sessions/live_1/attach" || r.URL.RawQuery != "graceful_close=false" {
				t.Errorf("attach %s", r.URL)
			}
			for _, m := range []string{
				// The attach replays recent events: reflected audio has no
				// event_id and is dropped, and a repeated event_id is skipped.
				`{"type":"session.started","event_id":"e0","session":` + liveSessionJSON + `}`,
				`{"type":"session.input_transcript.delta","event_id":"e1","delta":"hi","start_ms":0,"end_ms":400}`,
				`{"type":"session.input_audio.append","audio":"AQI="}`,
				`{"type":"session.output_audio.delta","delta":"AQI=","start_ms":0,"end_ms":20}`,
				`{"type":"session.input_transcript.delta","event_id":"e1","delta":"hi","start_ms":0,"end_ms":400}`,
				`{"type":"session.paused","event_id":"e2"}`,
				`{"type":"response.event","event_id":"e3","delegation_id":"d1","event":{"type":"response.output_item.done","output_index":0,"item":{"id":"fc","type":"function_call","status":"completed","call_id":"c1","name":"a","arguments":"{}"}}}`,
				`{"type":"response.event","event_id":"e4","delegation_id":"d1","event":{"type":"response.completed","response":{"id":"resp_1","output":[]}}}`,
				`{"type":"session.usage.updated","event_id":"e5","usage":{"seconds":2}}`,
			} {
				realtimetest.Write(t, ctx, ws, m)
			}
			// The exact frames: no session.start, keepalive or audio.
			for _, want := range []string{
				`{"type":"session.instructions.append","delegation_id":null,"content":"Greet."}`,
				`{"type":"session.thinking.append","delegation_id":null,"content":"Context."}`,
				`{"type":"response.item.create","item":{"type":"function_call_output","call_id":"c1","output":"1"}}`,
				`{"type":"response.create"}`,
				`{"type":"session.close"}`,
			} {
				_, b, err := ws.Read(ctx)
				if err != nil {
					t.Error(err)
					return
				}
				if string(b) != want {
					t.Errorf("frame\ngot  %s\nwant %s", b, want)
				}
			}
			realtimetest.Write(t, ctx, ws, `{"type":"session.closed","event_id":"e9","reason":"close_requested","session":`+liveSessionJSON+`,"usage":{"seconds":5}}`)
			if err := ws.Close(websocket.StatusNormalClosure, ""); err != nil {
				t.Error(err)
			}
		})
		p, err := newLivePeerClient(t).PrepareRealtimePeer(t.Context(), &RealtimeOption{Endpoint: endpoint, LiveDelegationModel: "gpt-6-sol"},
			genai.RealtimeOptionInstructions("Be brief."), &genai.RealtimeOptionAudio{Voice: "marin"}, tool)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := p.Close(); err != nil {
				t.Error(err)
			}
		})
		wantPlan := genai.RealtimePeerPlan{DataChannels: []genai.RealtimeDataChannel{{Label: "oai-events"}}}
		if plan, err := p.Plan(t.Context()); err != nil || !reflect.DeepEqual(plan, wantPlan) {
			t.Fatalf("plan %+v, %v", plan, err)
		}
		if _, err := p.Session(t.Context(), nil); err == nil {
			t.Fatal("session before answer")
		}
		got, err := p.Answer(t.Context(), offer)
		if err != nil {
			t.Fatal(err)
		}
		if got != "v=0 answer" {
			t.Fatalf("answer %q", got)
		}
		if _, err := p.Answer(t.Context(), offer); !isNotSupported(err, "RealtimePeer.Answer") {
			t.Fatalf("renegotiation: %v", err)
		}
		s, err := p.Session(t.Context(), nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := p.Session(t.Context(), nil); err == nil {
			t.Fatal("second session accepted")
		}
		info := s.Info()
		if err := info.Validate(); err != nil {
			t.Fatal(err)
		}
		wantInfo := genai.RealtimeSessionInfo{ID: "live_1", InputModalities: []genai.Modality{genai.ModalityText}, TurnDetection: genai.RealtimeTurnDuplex, Capabilities: genai.RealtimeCapabilities{ToolResults: true}, PeerMedia: true}
		if !reflect.DeepEqual(info, wantInfo) {
			t.Fatalf("info\ngot  %+v\nwant %+v", info, wantInfo)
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
		var got1 []genai.RealtimeEvent
		for len(got1) < 6 {
			got1 = append(got1, <-events)
		}
		kinds := make([]genai.RealtimeEventKind, len(got1))
		for i := range got1 {
			kinds[i] = got1[i].Kind
		}
		pv := genai.RealtimeEventProvider
		if want := []genai.RealtimeEventKind{pv, genai.RealtimeEventTranscriptInput, pv, pv, genai.RealtimeEventContentToolCalls, genai.RealtimeEventUsage}; !slices.Equal(kinds, want) {
			t.Fatalf("kinds %v, want %v", kinds, want)
		}
		if e := got1[0].ProviderEvent; !reflect.DeepEqual(e, &LiveEvent{Type: LiveEventSessionStarted}) {
			t.Errorf("started %#v", e)
		}
		if e := got1[2].ProviderEvent; !reflect.DeepEqual(e, &LiveEvent{Type: LiveEventSessionPaused}) {
			t.Errorf("paused %#v", e)
		}
		if e := got1[4]; e.ResponseID != "resp_1" || !reflect.DeepEqual(e.Content.ToolCalls, []genai.ToolCall{{ID: "c1", Name: "a", Arguments: "{}"}}) {
			t.Errorf("tool calls %+v", e)
		}
		if u := got1[5].Usage; u == nil || u.SessionSeconds != 2 {
			t.Errorf("usage %+v", u)
		}
		// The WebRTC client carries the audio: rejected commands write nothing.
		for _, tc := range []struct {
			in   genai.RealtimeInput
			want string
		}{
			{genai.RealtimeInputContent{Audio: []byte{0, 0}}, "RealtimeInputContent.Audio"},
			{genai.RealtimeInputContent{Commit: true}, "RealtimeInputContent.Commit"},
		} {
			if err := s.Send(t.Context(), tc.in); !isNotSupported(err, tc.want) {
				t.Errorf("%+v: got %v, want ErrNotSupported for %s", tc.in, err, tc.want)
			}
		}
		for _, in := range []genai.RealtimeInput{
			genai.RealtimeInputContent{Text: "Greet.", Generate: true},
			genai.RealtimeInputContent{Text: "Context."},
			genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: "c1", Name: "a", Result: "1"}}},
		} {
			if err := s.Send(t.Context(), in); err != nil {
				t.Fatal(err)
			}
		}
		if err := s.Close(); err != nil {
			t.Fatal(err)
		}
		var got2 []genai.RealtimeEvent
		for e := range events {
			got2 = append(got2, e)
		}
		if err := <-done; !errors.Is(err, io.EOF) {
			t.Fatalf("receive ended with %v", err)
		}
		if len(got2) != 2 || got2[0].Usage == nil || got2[0].Usage.SessionSeconds != 3 {
			t.Fatalf("final events %+v", got2)
		}
		if m, ok := got2[1].ProviderEvent.(*LiveSessionClosedMessage); !ok || m.Usage.Seconds != 5 {
			t.Fatalf("session.closed %+v", got2[1])
		}
	})
	t.Run("close before session", func(t *testing.T) {
		t.Parallel()
		// Close ends an answered session over a sideband, retrying a 503 attach,
		// including after a failed Session.
		closed := make(chan string, 1)
		endpoint, attaches := livePeerServer(t, func(w http.ResponseWriter, r *http.Request) {
			// Without voice or tools, only the model and the lock remain.
			want := `{"session":{"model":"gpt-live-1.2","client":{"data_channel":{"allowed_client_events":[],"allowed_server_events":[]}}},"transport":{"type":"webrtc","sdp":"v=0 offer"}}`
			if got := readBody(t, r); got != want {
				t.Errorf("body\ngot  %s\nwant %s", got, want)
			}
			w.WriteHeader(http.StatusCreated)
			_, _ = io.WriteString(w, answer)
		}, 1, func(ctx context.Context, _ *http.Request, ws *websocket.Conn) {
			_, b, err := ws.Read(ctx)
			if err != nil {
				t.Error(err)
			}
			closed <- string(b)
			_, _, _ = ws.Read(ctx)
		})
		p, err := newLivePeerClient(t).PrepareRealtimePeer(t.Context(), &RealtimeOption{Endpoint: endpoint})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := p.Answer(t.Context(), offer); err != nil {
			t.Fatal(err)
		}
		canceled, cancel := context.WithCancel(t.Context())
		cancel()
		if _, err := p.Session(canceled, nil); err == nil {
			t.Fatal("session with a canceled context")
		}
		if err := p.Close(); err != nil {
			t.Fatal(err)
		}
		select {
		case got := <-closed:
			if got != `{"type":"session.close"}` || attaches.Load() != 2 {
				t.Fatalf("sent %s after %d attaches", got, attaches.Load())
			}
		case <-time.After(5 * time.Second):
			t.Fatal("Close did not end the session")
		}
		if _, err := p.Session(t.Context(), nil); err == nil {
			t.Fatal("session after close")
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		t.Run("not supported", func(t *testing.T) {
			t.Parallel()
			c, err := New(t.Context(), genai.ProviderOptionModel("gpt-live-transcribe"), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return noDial{t} }))
			if err != nil {
				t.Fatal(err)
			}
			if _, err := c.PrepareRealtimePeer(t.Context()); !isNotSupported(err) {
				t.Fatalf("transcription model: %v", err)
			}
			// The SDP negotiates the codec.
			if _, err := newLiveClient(t, noDial{t}).PrepareRealtimePeer(t.Context(), &genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: 24000}}); !isNotSupported(err, "RealtimeOptionAudio.InputFormat") {
				t.Fatalf("PCM format: %v", err)
			}
		})
		t.Run("answer", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name   string
				status int
				body   string
				want   string
				ends   int
			}{
				{"rejected", http.StatusBadRequest, `{"error":{"message":"Invalid SDP","type":"invalid_request_error","code":"invalid_sdp"}}`, "Invalid SDP", 0},
				// The session runs: a failure to use its answer ends it.
				{"no answer", http.StatusCreated, `{"session":{"id":"live_1"},"transport":{"type":"webrtc","sdp":""}}`, "no WebRTC answer", 1},
				{"no session ID", http.StatusCreated, `{"session":{"id":""},"transport":{"type":"webrtc","sdp":"a"}}`, "no session ID", 0},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					ends := make(chan string, 2)
					endpoint, _ := livePeerServer(t, func(w http.ResponseWriter, r *http.Request) {
						w.WriteHeader(tc.status)
						_, _ = io.WriteString(w, tc.body)
					}, 0, func(ctx context.Context, _ *http.Request, ws *websocket.Conn) {
						_, b, err := ws.Read(ctx)
						if err != nil {
							t.Error(err)
						}
						ends <- string(b)
						_, _, _ = ws.Read(ctx)
					})
					p, err := newLivePeerClient(t).PrepareRealtimePeer(t.Context(), &RealtimeOption{Endpoint: endpoint})
					if err != nil {
						t.Fatal(err)
					}
					if _, err := p.Answer(t.Context(), offer); err == nil || !strings.Contains(err.Error(), tc.want) {
						t.Fatalf("got %v, want %q", err, tc.want)
					}
					// Close has nothing left to end.
					if err := p.Close(); err != nil {
						t.Fatal(err)
					}
					if len(ends) != tc.ends {
						t.Fatalf("ended %d sessions, want %d", len(ends), tc.ends)
					}
					if tc.ends != 0 {
						if got := <-ends; got != `{"type":"session.close"}` {
							t.Errorf("sideband sent %s", got)
						}
					}
				})
			}
		})
	})
}

// livePeerServer serves session creation and the sideband of a local Live
// API, requiring the test client's key on both. It answers the first
// unavailable attaches with 503, then runs attach, which may be nil, on each
// accepted sideband. It returns the ws:// endpoint for
// [RealtimeOption.Endpoint] and the attach count.
func livePeerServer(t *testing.T, create http.HandlerFunc, unavailable int32, attach func(context.Context, *http.Request, *websocket.Conn)) (string, *atomic.Int32) {
	attaches := &atomic.Int32{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer sk-test" {
			t.Errorf("authorization %q", got)
		}
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/v1/live/sessions" && r.URL.RawQuery == "":
			create(w, r)
		case r.Method == http.MethodGet && strings.HasSuffix(r.URL.Path, "/attach") && attach != nil:
			if attaches.Add(1) <= unavailable {
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
			ws, err := websocket.Accept(w, r, nil)
			if err != nil {
				t.Error(err)
				return
			}
			defer func() { _ = ws.CloseNow() }()
			ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
			defer cancel()
			attach(ctx, r, ws)
		default:
			t.Errorf("unexpected %s %s", r.Method, r.URL)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)
	return "ws" + strings.TrimPrefix(srv.URL, "http") + "/v1/live/sessions", attaches
}

func readBody(t *testing.T, r *http.Request) string {
	b, err := io.ReadAll(r.Body)
	if err != nil {
		t.Error(err)
	}
	return strings.TrimSpace(string(b))
}

// isNotSupported reports whether err is base.ErrNotSupported for exactly
// options.
func isNotSupported(err error, options ...string) bool {
	e, ok := errors.AsType[*base.ErrNotSupported](err)
	return ok && slices.Equal(e.Options, options)
}

// newLivePeerClient returns a gpt-live-1.2 client with a test key whose
// requests reach local servers.
func newLivePeerClient(t *testing.T) *Client {
	c, err := New(t.Context(), genai.ProviderOptionAPIKey("sk-test"), genai.ProviderOptionModel("gpt-live-1.2"),
		genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return http.DefaultTransport }))
	if err != nil {
		t.Fatal(err)
	}
	return c
}
