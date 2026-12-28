// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests MOSS-Live WebRTC peers against scripted RTC endpoints and a scripted client relay, and their playback record against a trace of MOSS's browser SDK.

package moss_test

import (
	"bufio"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"io"
	"net/http"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/realtimetest"
	"github.com/maruel/genai/providers/moss"
	"github.com/maruel/roundtrippers"
)

// Bodies of the RTC endpoints. turn-secret and the *-cred values stand for
// credentials.
const (
	grantBody  = `{"connect_credential":"connect-cred-1","expires_in":120,"protocol":{"version":"moss-live-rtc-v1","trickle_ice":false},"rtc_configuration":{"bundlePolicy":"max-bundle","iceServers":[{"urls":["turn:turn.example:3478?transport=udp"],"username":"turn-user","credential":"turn-secret"}],"iceTransportPolicy":"relay"}}`
	answerBody = `{"type":"answer","sdp":"v=0 answer","session_id":"s1","control_credential":"control-cred-1","max_connection_seconds":3600,"resume_window_seconds":60}`
	closedBody = `{"state":"closed"}`
)

func TestRealtimePeer(t *testing.T) {
	t.Parallel()
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		t.Run("session", func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, testPeerSession)
		})
		t.Run("playback trace", func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, testPeerPlaybackTrace)
		})
		t.Run("closed without a session", func(t *testing.T) {
			t.Parallel()
			srv := &rtcServer{t: t, replies: []rtcReply{{200, grantBody}, {200, answerBody}, {200, closedBody}}}
			p := srv.prepare()
			if _, err := p.Plan(t.Context()); err != nil {
				t.Fatal(err)
			}
			if _, err := p.Answer(t.Context(), "v=0 offer"); err != nil {
				t.Fatal(err)
			}
			if err := p.Close(); err != nil {
				t.Fatal(err)
			}
			srv.checkLast("/v1/realtime/rtc/sessions/s1/close", "Bearer control-cred-1", `{}`)
		})
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		t.Run("closed while answering", func(t *testing.T) {
			t.Parallel()
			// The answer that Close did not wait for started a billed session.
			srv := &rtcServer{t: t, replies: []rtcReply{{200, grantBody}, {200, answerBody}, {200, closedBody}}}
			p := srv.prepare()
			if _, err := p.Plan(t.Context()); err != nil {
				t.Fatal(err)
			}
			srv.onOffer = func() {
				if err := p.Close(); err != nil {
					t.Error(err)
				}
			}
			if a, err := p.Answer(t.Context(), "v=0 offer"); err == nil || a != "" {
				t.Fatalf("answer %q, %v", a, err)
			}
			srv.checkLast("/v1/realtime/rtc/sessions/s1/close", "Bearer control-cred-1", `{}`)
		})
		t.Run("format", func(t *testing.T) {
			t.Parallel()
			_, err := newClient(t).PrepareRealtimePeer(t.Context(), &genai.RealtimeOptionAudio{OutputFormat: genai.AudioFormat{SampleRate: 24000}})
			if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
				t.Fatal(err)
			}
		})
		t.Run("concurrent connections", func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				srv := &rtcServer{t: t, replies: []rtcReply{{200, grantBody}, {429, `{"error":{"code":"106111008","message":"task concurrency limit exceeded","type":"rate_limit_error"}}`}}}
				p := srv.prepare()
				if _, err := p.Plan(t.Context()); err != nil {
					t.Fatal(err)
				}
				if _, err := p.Answer(t.Context(), "v=0 offer"); err == nil || !strings.Contains(err.Error(), "too many concurrent MOSS connections") {
					t.Fatal(err)
				}
				if n := len(srv.requests); n != 2 {
					t.Fatalf("%d requests, want the offer once", n)
				}
			})
		})
		t.Run("rejected settings", func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				srv := &rtcServer{t: t, replies: []rtcReply{{200, grantBody}, {200, answerBody}, {200, closedBody}}}
				p := srv.prepare()
				if _, err := p.Plan(t.Context()); err != nil {
					t.Fatal(err)
				}
				if _, err := p.Answer(t.Context(), "v=0 offer"); err != nil {
					t.Fatal(err)
				}
				c := newPeerClient(t)
				c.In <- genai.RealtimeRelayMessage{Label: "control", Data: []byte(`{"action":"session_attached","data":{"session_id":"s1"}}`)}
				c.In <- genai.RealtimeRelayMessage{Label: "control", Data: []byte(`{"action":"session.updated","data":{"error":"bad"}}`)}
				if _, err := p.Session(t.Context(), c); err == nil || !strings.Contains(err.Error(), `"bad"`) {
					t.Fatal(err)
				}
				// The peer still owns the session that MOSS bills.
				if err := p.Close(); err != nil {
					t.Fatal(err)
				}
				srv.checkLast("/v1/realtime/rtc/sessions/s1/close", "Bearer control-cred-1", `{}`)
			})
		})
		t.Run("silent past the limit", func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				srv := &rtcServer{t: t, replies: []rtcReply{{200, grantBody}, {200, answerBody}, {200, closedBody}}}
				p := srv.prepare()
				if _, err := p.Plan(t.Context()); err != nil {
					t.Fatal(err)
				}
				if _, err := p.Answer(t.Context(), "v=0 offer"); err != nil {
					t.Fatal(err)
				}
				c := newPeerClient(t)
				s := c.open(p, [2]string{`control {"action":"session.update","session":{}}`, `{"action":"session.updated","data":{"error":""}}`})
				ended := make(chan error, 1)
				go func() {
					for _, err := range s.Receive(t.Context()) {
						ended <- err
					}
				}()
				select {
				case err := <-ended:
					t.Fatalf("receive ended before MOSS could close the session: %v", err)
				case <-time.After(time.Hour):
				}
				if err := <-ended; err == nil || !strings.Contains(err.Error(), "limit of 60 minutes") {
					t.Fatalf("receive ended with %v", err)
				}
				if err := errors.Join(s.Close(), p.Close()); err != nil {
					t.Fatal(err)
				}
			})
		})
		t.Run("final usage", func(t *testing.T) {
			t.Parallel()
			// MOSS reports the usage on the control channel after it accepted
			// the end of the session. A lost client delays Close, but no more.
			for name, lost := range map[string]bool{"reported": false, "lost": true} {
				t.Run(name, func(t *testing.T) {
					t.Parallel()
					synctest.Test(t, func(t *testing.T) {
						srv := &rtcServer{t: t, replies: []rtcReply{{200, grantBody}, {200, answerBody}, {200, closedBody}}}
						p := srv.prepare()
						if _, err := p.Plan(t.Context()); err != nil {
							t.Fatal(err)
						}
						if _, err := p.Answer(t.Context(), "v=0 offer"); err != nil {
							t.Fatal(err)
						}
						c := newPeerClient(t)
						s := c.open(p, [2]string{`control {"action":"session.update","session":{}}`, `{"action":"session.updated","data":{"error":""}}`})
						c.receive(s)
						synctest.Wait()
						closed := make(chan error, 1)
						go func() { closed <- s.Close() }()
						synctest.Wait()
						select {
						case err := <-closed:
							t.Fatalf("Close did not wait: %v", err)
						default:
						}
						var want []string
						if !lost {
							c.moss("control", `{"action":"session.closed","data":{"usage":{"audio_duration_ms":1500,"video_duration_ms":0,"web_search_count":0}}}`)
							want = []string{"usage:", "provider:"}
						}
						start := time.Now()
						if err := <-closed; err != nil {
							t.Fatal(err)
						}
						if d := time.Since(start); lost != (d > 0) || d > 10*time.Second {
							t.Fatalf("Close waited %s", d)
						}
						c.events(want...)
						if !errors.Is(c.err, io.EOF) {
							t.Fatalf("receive ended with %v", c.err)
						}
						if err := p.Close(); err != nil {
							t.Fatal(err)
						}
					})
				})
			}
		})
		t.Run("ended during setup", func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				srv := &rtcServer{t: t, replies: []rtcReply{{200, grantBody}, {200, answerBody}, {200, closedBody}}}
				p := srv.prepare()
				if _, err := p.Plan(t.Context()); err != nil {
					t.Fatal(err)
				}
				if _, err := p.Answer(t.Context(), "v=0 offer"); err != nil {
					t.Fatal(err)
				}
				c := newPeerClient(t)
				c.In <- genai.RealtimeRelayMessage{Label: "control", Data: []byte(`{"action":"session.closed","data":{"usage":{"audio_duration_ms":0}}}`)}
				if _, err := p.Session(t.Context(), c); err == nil || !strings.Contains(err.Error(), "closed during setup") {
					t.Fatal(err)
				}
				if err := p.Close(); err != nil {
					t.Fatal(err)
				}
			})
		})
		for _, tc := range []struct {
			name    string
			replies []rtcReply
			want    string
		}{
			{"offer pending past the plan", []rtcReply{{200, grantBody}, {400, `{"error":{"code":"invalid_request","message":"rtc_admission_pending"}}`}}, "the plan expired"},
			// An error never shows what a grant or an answer holds.
			{"unsupported grant", []rtcReply{{200, strings.Replace(grantBody, "rtc-v1", "rtc-v2", 1)}}, "unsupported grant"},
			{"malformed grant", []rtcReply{{200, grantBody + "}"}}, "invalid response"},
			{"incomplete answer", []rtcReply{{200, grantBody}, {200, strings.Replace(answerBody, `"s1"`, `""`, 1)}}, "invalid answer"},
			{"proxy failure", []rtcReply{{502, "bad gateway"}}, "HTTP 502"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				synctest.Test(t, func(t *testing.T) {
					srv := &rtcServer{t: t, replies: tc.replies}
					p := srv.prepare()
					_, err := p.Plan(t.Context())
					if err == nil {
						_, err = p.Answer(t.Context(), "v=0 offer")
					}
					if err == nil || !strings.Contains(err.Error(), tc.want) {
						t.Fatalf("got %v, want %q", err, tc.want)
					}
					for _, secret := range []string{"cred-", "turn-", "local-test"} {
						if strings.Contains(err.Error(), secret) {
							t.Errorf("the error shows a credential: %v", err)
						}
					}
					if err := p.Close(); err != nil {
						t.Fatal(err)
					}
				})
			})
		}
	})
}

// testPeerSession runs one connection from the plan to MOSS's end of the
// session.
func testPeerSession(t *testing.T) {
	pending := rtcReply{400, `{"error":{"code":"invalid_request","message":"rtc_admission_pending"}}`}
	srv := &rtcServer{t: t, replies: []rtcReply{{200, grantBody}, pending, pending, {200, answerBody}, {200, closedBody}}}
	p := srv.prepare(&genai.RealtimeOptionAudio{Voice: "v1", OutputLanguage: "en-US"})
	if _, err := p.Answer(t.Context(), "v=0 offer"); err == nil {
		t.Fatal("answered without a plan")
	}
	plan, err := p.Plan(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if want := (genai.RealtimePeerPlan{
		ICEServers: []genai.RealtimeICEServer{{URLs: []string{"turn:turn.example:3478?transport=udp"}, Username: "turn-user", Credential: "turn-secret"}},
		RelayOnly:  true,
		DataChannels: []genai.RealtimeDataChannel{
			{Label: "control", NegotiatedID: new(uint16(0)), Relay: true},
			{Label: "rtc-ctl", NegotiatedID: new(uint16(1)), Relay: true},
			{Label: "telemetry", NegotiatedID: new(uint16(2)), Unordered: true, MaxRetransmits: new(uint16(0)), Relay: true},
		},
	}); !reflect.DeepEqual(plan, want) {
		t.Fatalf("plan\ngot  %+v\nwant %+v", plan, want)
	}
	srv.checkLast("/v1/realtime/rtc/grants", "Bearer local-test", `{"model":"moss-live-1.1"}`)
	if a, err := p.Answer(t.Context(), "v=0 offer"); err != nil || a != "v=0 answer" {
		t.Fatalf("answer %q, %v", a, err)
	}
	srv.checkLast("/v1/realtime/rtc/offers", "Bearer connect-cred-1", `{"type":"offer","sdp":"v=0 offer","protocol_version":"moss-live-rtc-v1"}`)
	if _, err := p.Plan(t.Context()); !isNotSupported(err) {
		t.Fatalf("second plan: %v", err)
	}
	if _, err := p.Answer(t.Context(), "v=0 offer"); !isNotSupported(err) {
		t.Fatalf("second answer: %v", err)
	}
	if n := len(srv.requests); n != 4 || srv.requests[1].key == "" || srv.requests[1] != srv.requests[3] {
		t.Fatalf("%d requests; the retries of a pending offer differ: %+v", n, srv.requests[1:])
	}

	c := newPeerClient(t)
	s := c.open(p,
		[2]string{`control {"action":"change_voice","voice_name":"v1"}`, `{"action":"voice_changed","data":{"name":"v1"}}`},
		[2]string{`control {"action":"session.update","session":{"reply_language":"en"}}`, `{"action":"session.updated","data":{"error":""}}`})
	if _, err := p.Session(t.Context(), c); err == nil {
		t.Fatal("second session accepted")
	}
	info := s.Info()
	if err := info.Validate(); err != nil || !info.PeerMedia || !info.Capabilities.PlaybackReports || info.ID != "s1" {
		t.Fatalf("info %+v, %v", info, err)
	}
	if _, ok := errors.AsType[*base.ErrNotSupported](s.Send(t.Context(), genai.RealtimeInputContent{Audio: []byte{0, 0}})); !ok {
		t.Fatal("audio accepted")
	}

	c.receive(s)
	c.moss("rtc-ctl", `{"action":"rtc.scope_start","data":{"run_id":"r1","turn_id":"1","start_sample":0}}`)
	// A long reply describes more chunks than a WebSocket session may have in
	// flight; their audio goes to the client.
	for range 300 {
		c.moss("control", `{"action":"response.audio.context","data":{"run_id":"r1","turn_id":"1"}}`)
	}
	// MOSS stops a run before the client reported anything, then one whose
	// start the other channel still carries.
	c.moss("control", `{"action":"response.audio.stop","data":{"run_id":"r1","turn_id":"1"}}`)
	c.sent(`rtc-ctl {"action":"rtc.settle","data":{"run_id":"r1","turn_id":"1","kind":"stopped","stopped":true,"confirmed_only":true}}`)
	if err := s.Send(t.Context(), genai.RealtimePlayback{
		JitterBufferEmittedCount: 505, RemovedSamplesForAcceleration: 3, InsertedSamplesForDeceleration: 8, ConcealedSamples: 21, TotalSamplesReceived: 610,
	}); err != nil {
		t.Fatal(err)
	}
	c.moss("control", `{"action":"response.audio.stop","data":{"run_id":"r2","turn_id":"2"}}`)
	c.sent()
	c.moss("rtc-ctl", `{"action":"rtc.scope_start","data":{"run_id":"r2","turn_id":"2","start_sample":400}}`)
	c.sent(`rtc-ctl {"action":"rtc.settle","data":{"jitterBufferEmittedCount":505,"removedSamplesForAcceleration":3,"insertedSamplesForDeceleration":8,"concealedSamples":21,"totalSamplesReceived":610,"run_id":"r2","turn_id":"2","kind":"stopped","stopped":true}}`)
	c.events("interrupted:r1", "interrupted:r2")
	// Each report during a run yields one numbered position.
	c.moss("rtc-ctl", `{"action":"rtc.scope_start","data":{"run_id":"r3","turn_id":"3","start_sample":600}}`)
	for _, want := range []string{`"seq":1`, `"seq":2`} {
		if err := s.Send(t.Context(), genai.RealtimePlayback{JitterBufferEmittedCount: 700, TotalSamplesReceived: 720}); err != nil {
			t.Fatal(err)
		}
		c.sent(`telemetry {"action":"rtc.pos","data":{"jitterBufferEmittedCount":700,"removedSamplesForAcceleration":0,"insertedSamplesForDeceleration":0,"concealedSamples":0,"totalSamplesReceived":720,"run_id":"r3","turn_id":"3","scoped":true,` + want + `}}`)
	}
	// A run that MOSS ended or interrupted yields no more positions.
	c.moss("control", `{"action":"response.ended","data":{"run_id":"r3","turn_id":"3","status":"completed"}}`)
	c.events("generation_done:r3", "turn_done:r3")
	c.moss("rtc-ctl", `{"action":"rtc.scope_start","data":{"run_id":"r4","turn_id":"4","start_sample":750}}`)
	c.moss("control", `{"action":"response.interrupted","data":{"run_id":"r4","turn_id":"4","text":"","reason":"barge_in"}}`)
	c.events("interrupted:r4", "generation_done:r4", "turn_done:r4")
	if err := s.Send(t.Context(), genai.RealtimePlayback{JitterBufferEmittedCount: 800, TotalSamplesReceived: 820}); err != nil {
		t.Fatal(err)
	}
	c.sent()

	// MOSS offers a resume at the limit of a connection.
	c.moss("control", `{"action":"session.closing","data":{"reason":"max_connection_duration","reconnect":true}}`)
	c.moss("control", `{"action":"session.closed","data":{"usage":{"audio_duration_ms":1000,"video_duration_ms":0,"web_search_count":0}}}`)
	c.events("provider:", "usage:", "provider:")
	if !errors.Is(c.err, io.EOF) {
		t.Fatalf("receive ended with %v", c.err)
	}
	if err := errors.Join(s.Close(), p.Close()); err != nil {
		t.Fatal(err)
	}
	srv.checkLast("/v1/realtime/rtc/sessions/s1/close", "Bearer control-cred-1", `{}`)
	if n := len(srv.requests); n != 5 {
		t.Fatalf("%d requests, want one to end the session", n)
	}
}

// testPeerPlaybackTrace replays what MOSS and the receiver told MOSS's browser
// SDK while the user interrupted a reply, and compares what each reports. The
// trace is one session of @mossai/mosslive 0.2.0 in Chromium on moss-live-1.1,
// 2026-12-20, without the conversation's text, the original IDs, 7 s of steady
// playback, and the scoped and seq fields of the positions.
func testPeerPlaybackTrace(t *testing.T) {
	srv := &rtcServer{t: t, replies: []rtcReply{{200, grantBody}, {200, answerBody}, {200, closedBody}}}
	p := srv.prepare()
	if _, err := p.Plan(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Answer(t.Context(), "v=0 offer"); err != nil {
		t.Fatal(err)
	}
	c := newPeerClient(t)
	s := c.open(p, [2]string{`control {"action":"session.update","session":{}}`, `{"action":"session.updated","data":{"error":""}}`})
	c.receive(s)
	f, err := os.Open("testdata/playback/barge-in.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := f.Close(); err != nil {
			t.Error(err)
		}
	})
	var got, want []moss.PlaybackMessage
	lines := bufio.NewScanner(f)
	for lines.Scan() {
		var r struct {
			Channel  string                 `json:"channel"`
			FromMOSS jsontext.Value         `json:"from_moss"`
			FromSDK  *moss.PlaybackMessage  `json:"from_sdk"`
			Stats    *moss.PlaybackCounters `json:"stats"`
		}
		if err := json.Unmarshal(lines.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		switch {
		case r.FromMOSS != nil:
			c.moss(r.Channel, string(r.FromMOSS))
		case r.Stats != nil:
			if err := s.Send(t.Context(), new(genai.RealtimePlayback(*r.Stats))); err != nil {
				t.Fatal(err)
			}
		default:
			want = append(want, *r.FromSDK)
		}
		for _, m := range c.take() {
			_, data, _ := strings.Cut(m, " ")
			var msg moss.PlaybackMessage
			if err := json.Unmarshal([]byte(data), &msg); err != nil {
				t.Fatal(err)
			}
			got = append(got, msg)
		}
	}
	if err := lines.Err(); err != nil {
		t.Fatal(err)
	}
	settles := func(msgs []moss.PlaybackMessage) []moss.PlaybackMessage {
		return slices.DeleteFunc(slices.Clone(msgs), func(m moss.PlaybackMessage) bool { return m.Action != moss.PlaybackSettle })
	}
	g, w := settles(got), settles(want)
	if len(g) != len(w) || len(w) != 2 {
		t.Fatalf("%d settles, the SDK sent %d", len(g), len(w))
	}
	for i := range w {
		if g[i].Data.RunID != w[i].Data.RunID || g[i].Data.TurnID != w[i].Data.TurnID || g[i].Data.Kind != w[i].Data.Kind {
			t.Errorf("settle %d\ngot  %+v\nwant %+v", i, g[i].Data, w[i].Data)
		}
		// The SDK reads the receiver at the stop, up to one report later.
		if d := w[i].Data.JitterBufferEmittedCount - g[i].Data.JitterBufferEmittedCount; d < -4800 || d > 4800 {
			t.Errorf("settle %d is %d samples behind the SDK", i, d)
		}
	}
	// Both report a position for each run at the same pace.
	if g, w := len(got)-2, len(want)-2; g < w*8/10 || g > w*12/10 {
		t.Errorf("%d positions, the SDK sent %d", g, w)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
}

// rtcReply is one scripted HTTP response.
type rtcReply struct {
	status int
	body   string
}

// rtcRequest is one received RTC request.
type rtcRequest struct{ path, authorization, key, body string }

// rtcServer is a transport that answers the RTC endpoints with replies in
// order, then repeats the last one.
type rtcServer struct {
	t        *testing.T
	replies  []rtcReply
	requests []rtcRequest
	// onOffer runs before the answer to an offer, unless nil.
	onOffer func()
}

func (s *rtcServer) RoundTrip(r *http.Request) (*http.Response, error) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		return nil, err
	}
	reply := s.replies[min(len(s.requests), len(s.replies)-1)]
	s.requests = append(s.requests, rtcRequest{r.URL.Path, r.Header.Get("Authorization"), r.Header.Get("Idempotency-Key"), string(body)})
	if s.onOffer != nil && strings.HasSuffix(r.URL.Path, "/offers") {
		s.onOffer()
	}
	return &http.Response{StatusCode: reply.status, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(reply.body)), Request: r}, nil
}

func (s *rtcServer) prepare(opts ...genai.RealtimeOption) genai.RealtimePeer {
	c, err := moss.New(s.t.Context(), genai.ProviderOptionAPIKey("local-test"), genai.ProviderOptionModel(string(genai.ModelSOTA)),
		genai.ProviderOptionTransportWrapper(func(t http.RoundTripper) http.RoundTripper {
			// Keep the client's retries.
			r := *t.(*roundtrippers.Retry) //nolint:forcetypeassert // The type is the client's own.
			r.Transport = s
			return &r
		}))
	if err != nil {
		s.t.Fatal(err)
	}
	p, err := c.PrepareRealtimePeer(s.t.Context(), opts...)
	if err != nil {
		s.t.Fatal(err)
	}
	return p
}

func (s *rtcServer) checkLast(path, authorization, body string) {
	got := s.requests[len(s.requests)-1]
	got.key = ""
	if want := (rtcRequest{path, authorization, "", body}); got != want {
		s.t.Fatalf("request\ngot  %+v\nwant %+v", got, want)
	}
}

func isNotSupported(err error) bool {
	_, ok := errors.AsType[*base.ErrNotSupported](err)
	return ok
}

// attachMessages opens the connection.
var attachMessages = []string{
	`rtc-ctl {"action":"rtc.timing","data":{"enabled":true}}`,
	`control {"action":"attach_session","session_id":"s1"}`,
}

// peerClient is the remote client of a peer: the relay to its data channels.
// Its methods run in one synctest bubble and return once the session is idle.
type peerClient struct {
	*realtimetest.FakeRelay

	t *testing.T
	// got lists the unread events, and err is what ended Receive.
	got []string
	err error
}

func newPeerClient(t *testing.T) *peerClient {
	return &peerClient{FakeRelay: realtimetest.NewFakeRelay(), t: t}
}

// open attaches p's session. setup lists each message that the session sends
// after it attached, with MOSS's answer.
func (c *peerClient) open(p genai.RealtimePeer, setup ...[2]string) genai.RealtimeSession {
	var s genai.RealtimeSession
	done := make(chan error, 1)
	go func() {
		var err error
		s, err = p.Session(c.t.Context(), c)
		done <- err
	}()
	c.sent(attachMessages...)
	c.moss("control", `{"action":"session_attached","data":{"session_id":"s1"}}`)
	for _, m := range setup {
		c.sent(m[0])
		c.moss("control", m[1])
	}
	select {
	case err := <-done:
		if err != nil {
			c.t.Fatal(err)
		}
	default:
		c.t.Fatal("the session waits for more than its settings")
	}
	return s
}

// receive collects the events of s until it ends.
func (c *peerClient) receive(s genai.RealtimeSession) {
	go func() {
		for e, err := range s.Receive(c.t.Context()) {
			if err != nil {
				c.err = err
				return
			}
			c.got = append(c.got, string(e.Kind)+":"+e.ResponseID)
		}
	}()
}

// moss delivers a message of MOSS on the channel labelled label.
func (c *peerClient) moss(label, data string) {
	c.In <- genai.RealtimeRelayMessage{Label: label, Data: []byte(data)}
	synctest.Wait()
}

// take returns the unread messages that the session sent.
func (c *peerClient) take() []string {
	synctest.Wait()
	var got []string
	for {
		select {
		case m := <-c.Out:
			got = append(got, m.Label+" "+string(m.Data))
		default:
			return got
		}
	}
}

// sent checks the unread messages that the session sent.
func (c *peerClient) sent(want ...string) {
	if got := c.take(); !slices.Equal(got, want) {
		c.t.Fatalf("sent\ngot  %s\nwant %s", strings.Join(got, "\n     "), strings.Join(want, "\n     "))
	}
}

// events checks the unread events, each a kind and a response ID.
func (c *peerClient) events(want ...string) {
	synctest.Wait()
	got := c.got
	c.got = nil
	if !slices.Equal(got, want) {
		c.t.Fatalf("events\ngot  %q\nwant %q", got, want)
	}
}
