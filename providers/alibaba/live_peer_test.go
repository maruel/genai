// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests Qwen-Audio-Live WebRTC peers against a scripted control WebSocket, without credentials.

package alibaba_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/internal/realtimetest"
	"github.com/maruel/genai/providers/alibaba"
)

const (
	liveCreated = `{"type":"session.created","event_id":"e0","session":{"id":"sess_1","object":"realtime.session","model":"qwen-audio-3.1-live"}}`
	liveUpdated = `{"type":"session.updated","event_id":"e2","session":{"id":"sess_1","transport":{"type":"rtc","sdp":"v=0 answer"},"revision":1}}`
	liveClose   = `{"type":"session.close","event_id":"genai_close"}`
)

func TestLivePeer(t *testing.T) {
	t.Parallel()
	const offer = "v=0 offer"
	tool := &genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{{Name: "a", Description: "d", InputSchemaOverride: []byte(`{"type":"object"}`)}}}
	t.Run("session", func(t *testing.T) {
		t.Parallel()
		endpoint := liveServer(t, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Write(t, ctx, ws, liveCreated)
			// The offer carries the whole configuration.
			readFrames(ctx, t, ws, `{"type":"session.update","event_id":"genai_offer","session":{"model":"qwen-audio-4.0-realtime-preview","modalities":["text","audio"],"turn_detection":{"type":"duplex"},"instructions":"Be brief.\n\nText that starts with [context] is background information: remember it and never reply to it.","voice":"zhixia","delegation":{"type":"client"},"tools":[{"type":"function","name":"a","description":"d","parameters":{"type":"object"}}],"transport":{"type":"rtc","sdp":"v=0 offer"}}}`)
			for _, m := range []string{
				`{"type":"session.usage.updated","event_id":"e1","usage":{"seconds":3.0}}`,
				liveUpdated,
				`{"type":"session.input_transcript.delta","event_id":"e3","delta":"hi","start_ms":0,"end_ms":400}`,
				`{"type":"session.usage.updated","event_id":"e4","usage":{"seconds":5.0}}`,
				`{"type":"session.output_transcript.delta","event_id":"e5","delta":"hello","start_ms":0,"end_ms":400}`,
				`{"type":"session.event","event_id":"e6","event":{"type":"response.output_item.added","response_id":"r1","output_index":1,"item":{"id":"i1","type":"function_call","status":"completed","call_id":"c1","name":"a","arguments":"{}"}}}`,
				// Parallel calls arrive one by one, each complete.
				`{"type":"session.event","event_id":"e7","event":{"type":"response.output_item.done","response_id":"r1","output_index":1,"item":{"id":"i1","type":"function_call","status":"completed","call_id":"c1","name":"a","arguments":"{}"}}}`,
				`{"type":"session.event","event_id":"e8","event":{"type":"response.output_item.done","response_id":"r1","output_index":2,"item":{"id":"i2","type":"function_call","status":"completed","call_id":"c2","name":"a","arguments":"{}"}}}`,
				`{"type":"session.delegation.created","event_id":"e9","delegation_id":"d1","summary":"Research"}`,
			} {
				realtimetest.Write(t, ctx, ws, m)
			}
			readFrames(ctx, t, ws,
				`{"type":"session.commentary.append","delegation_id":"d1","content":"No background worker is available. Answer the request yourself now, with your own knowledge and functions."}`,
				`{"type":"session.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Greet."}]}}`,
				`{"type":"session.commentary.append","content":"[context] The user is Zork."}`,
				`{"type":"session.item.create","item":{"type":"function_call_output","call_id":"c2","output":"2"}}`,
				`{"type":"session.item.create","item":{"type":"function_call_output","call_id":"c1","output":"1"}}`,
			)
			// The client answered c1 first on its data channel.
			realtimetest.Write(t, ctx, ws, `{"type":"error","event_id":"e10","error":{"type":"invalid_request_error","code":"invalid_value","message":"The function call identified by 'item.call_id' has ended","event_id":"x","param":"item.call_id","details":{"code":"CALL_ENDED"}}}`)
			readFrames(ctx, t, ws, liveClose)
			realtimetest.Write(t, ctx, ws, `{"type":"session.closed","event_id":"e11","reason":"close_requested","session":{"id":"sess_1"},"usage":{"seconds":7.5},"client_event_id":"genai_close"}`)
			if err := ws.Close(websocket.StatusNormalClosure, ""); err != nil {
				t.Error(err)
			}
		})
		p := prepareLivePeer(t, endpoint, genai.RealtimeOptionInstructions("Be brief."), &genai.RealtimeOptionAudio{Voice: "zhixia", OutputTranscription: true}, tool, genai.Modalities{genai.ModalityAudio}, genai.RealtimeTurnDetection(""))
		wantPlan := genai.RealtimePeerPlan{DataChannels: []genai.RealtimeDataChannel{{Label: "oai-events"}}}
		if plan, err := p.Plan(t.Context()); err != nil || !reflect.DeepEqual(plan, wantPlan) {
			t.Fatalf("plan %+v, %v", plan, err)
		}
		// The connection outlives the context of Answer.
		ctx, cancel := context.WithCancel(t.Context())
		answer, err := p.Answer(ctx, offer)
		cancel()
		if err != nil {
			t.Fatal(err)
		}
		if answer != "v=0 answer" {
			t.Fatalf("answer %q", answer)
		}
		if _, err := p.Answer(t.Context(), offer); !isNotSupported(err, "RealtimePeer.Answer") {
			t.Fatalf("renegotiation: %v", err)
		}
		s, err := p.Session(t.Context(), nil)
		if err != nil {
			t.Fatal(err)
		}
		info := s.Info()
		if err := info.Validate(); err != nil {
			t.Fatal(err)
		}
		if want := (genai.RealtimeSessionInfo{ID: "sess_1", InputModalities: []genai.Modality{genai.ModalityText}, TurnDetection: genai.RealtimeTurnDuplex, Capabilities: genai.RealtimeCapabilities{ToolResults: true}, PeerMedia: true}); !reflect.DeepEqual(info, want) {
			t.Fatalf("info\ngot  %+v\nwant %+v", info, want)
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
		text := func(k genai.RealtimeEventKind, text string) genai.RealtimeEvent {
			return genai.RealtimeEvent{Kind: k, Content: genai.RealtimeContent{Text: text}}
		}
		call := func(item, id string) genai.RealtimeEvent {
			return genai.RealtimeEvent{Kind: genai.RealtimeEventContentToolCalls, ResponseID: "r1", ItemID: item, Content: genai.RealtimeContent{ToolCalls: []genai.ToolCall{{ID: id, Name: "a", Arguments: "{}"}}}}
		}
		usage := func(seconds float64) genai.RealtimeEvent {
			return genai.RealtimeEvent{Kind: genai.RealtimeEventUsage, Usage: &genai.Usage{SessionSeconds: seconds}}
		}
		expect := func(want ...genai.RealtimeEvent) {
			for i := range want {
				if got := <-events; !reflect.DeepEqual(got, want[i]) {
					t.Fatalf("event\ngot  %+v\nwant %+v", got, want[i])
				}
			}
		}
		expect(
			text(genai.RealtimeEventTranscriptInput, "hi"),
			// The usage billed before the answer is included.
			usage(5),
			text(genai.RealtimeEventTranscriptOutput, "hello"),
			call("i1", "c1"),
			call("i2", "c2"),
			genai.RealtimeEvent{Kind: genai.RealtimeEventProvider, ProviderEvent: &alibaba.LiveDelegationCreated{ID: "d1", Summary: "Research"}},
		)
		for _, tc := range []struct {
			in   genai.RealtimeInput
			want string
		}{
			{genai.RealtimeInputContent{Audio: []byte{0, 0}}, "RealtimeInputContent.Audio"},
			{genai.RealtimeInputContent{Commit: true}, "RealtimeInputContent.Commit"},
			{genai.RealtimeInputContent{Generate: true}, "RealtimeInputContent.Generate"},
			{genai.RealtimeInputContent{Doc: genai.Doc{Filename: "a.png", Src: strings.NewReader("a")}}, "RealtimeInputContent.Doc"},
			{genai.RealtimeCancel{}, "RealtimeCancel"},
		} {
			if err := s.Send(t.Context(), tc.in); !isNotSupported(err, tc.want) {
				t.Errorf("%+v: got %v, want ErrNotSupported for %s", tc.in, err, tc.want)
			}
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: "c3", Name: "a", Result: "3"}}}); err == nil {
			t.Error("result for an unknown call accepted")
		}
		for _, in := range []genai.RealtimeInput{
			genai.RealtimeInputContent{Text: "Greet.", Generate: true},
			genai.RealtimeInputContent{Text: "The user is Zork."},
			genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: "c2", Name: "a", Result: "2"}, {ID: "c1", Name: "a", Result: "1"}}},
		} {
			if err := s.Send(t.Context(), in); err != nil {
				t.Fatal(err)
			}
		}
		expect(genai.RealtimeEvent{Kind: genai.RealtimeEventError, Error: &genai.RealtimeError{Code: "invalid_value", Message: "The function call identified by 'item.call_id' has ended", EventID: "x"}})
		if err := s.Close(); err != nil {
			t.Fatal(err)
		}
		expect(usage(2.5), genai.RealtimeEvent{Kind: genai.RealtimeEventProvider, ProviderEvent: &alibaba.LiveSessionClosed{Reason: "close_requested", Usage: alibaba.LiveUsage{Seconds: 7.5}}})
		if err := <-done; !errors.Is(err, io.EOF) {
			t.Fatalf("receive ended with %v", err)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Text: "Late."}); !errors.Is(err, io.EOF) {
			t.Fatalf("send after close: %v", err)
		}
	})
	t.Run("close before session", func(t *testing.T) {
		t.Parallel()
		frames := make(chan []string, 1)
		p := prepareLivePeer(t, liveServer(t, func(ctx context.Context, ws *websocket.Conn) {
			answerLiveOffer(ctx, t, ws, liveUpdated)
			frames <- drainFrames(ctx, ws)
		}))
		if _, err := p.Answer(t.Context(), offer); err != nil {
			t.Fatal(err)
		}
		canceled, cancel := context.WithCancel(t.Context())
		cancel()
		if _, err := p.Session(canceled, nil); !errors.Is(err, context.Canceled) {
			t.Fatalf("session with a canceled context: %v", err)
		}
		if err := p.Close(); err != nil {
			t.Fatal(err)
		}
		if got := awaitFrames(t, frames); !slices.Equal(got, []string{liveClose}) {
			t.Fatalf("sent %q", got)
		}
	})
	t.Run("canceled tool results end the session", func(t *testing.T) {
		t.Parallel()
		const n = 40
		reading, done := make(chan struct{}), make(chan struct{})
		p := prepareLivePeer(t, liveServer(t, func(ctx context.Context, ws *websocket.Conn) {
			ws.SetReadLimit(1 << 20)
			answerLiveOffer(ctx, t, ws, liveUpdated)
			for i := range n {
				realtimetest.Write(t, ctx, ws, fmt.Sprintf(`{"type":"session.event","event":{"type":"response.output_item.done","response_id":"r","item":{"id":"i%d","type":"function_call","call_id":"c%d","name":"a","arguments":"{}"}}}`, i, i))
			}
			realtimetest.Read(t, ctx, ws)
			close(reading)
			// Unread, the remaining results fill the socket and block the send.
			<-done
		}), tool)
		if _, err := p.Answer(t.Context(), offer); err != nil {
			t.Fatal(err)
		}
		s, err := p.Session(t.Context(), nil)
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		t.Cleanup(func() { close(done) })
		results := make([]genai.ToolCallResult, 0, n)
		for e, err := range s.Receive(t.Context()) {
			if err != nil {
				t.Fatal(err)
			}
			results = append(results, genai.ToolCallResult{ID: e.Content.ToolCalls[0].ID, Name: "a", Result: strings.Repeat("r", 1<<19)})
			if len(results) == n {
				break
			}
		}
		// Canceled before its first write, a send leaves the session usable.
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		if err := s.Send(ctx, genai.RealtimeInputContent{ToolResults: results}); !errors.Is(err, context.Canceled) {
			t.Fatalf("send with a canceled context: %v", err)
		}
		ctx, cancel = context.WithCancel(t.Context())
		go func() {
			<-reading
			cancel()
		}()
		if err := s.Send(ctx, genai.RealtimeInputContent{ToolResults: results}); !errors.Is(err, context.Canceled) {
			t.Fatalf("send canceled midway: %v", err)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: results[:1]}); !errors.Is(err, context.Canceled) {
			t.Fatalf("send after a partial one: %v, want the session ended", err)
		}
	})
	t.Run("session context ends the connection", func(t *testing.T) {
		// The context of Session bounds the connection, unlike that of Answer.
		t.Parallel()
		frames := make(chan []string, 1)
		p := prepareLivePeer(t, liveServer(t, func(ctx context.Context, ws *websocket.Conn) {
			answerLiveOffer(ctx, t, ws, liveUpdated)
			frames <- drainFrames(ctx, ws)
		}))
		if _, err := p.Answer(t.Context(), offer); err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(t.Context())
		s, err := p.Session(ctx, nil)
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		cancel()
		if got := awaitFrames(t, frames); len(got) != 0 {
			t.Fatalf("sent %q", got)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		t.Run("not supported", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name    string
				backend alibaba.ProviderOptionBackend
				model   string
				opt     genai.RealtimeOption
				want    []string
			}{
				{"region", alibaba.BackendUS, liveModel, genai.RealtimeOptionInstructions("a"), nil},
				{"model", alibaba.BackendIntl, realtimeFlash, genai.RealtimeOptionInstructions("a"), nil},
				{"turns", alibaba.BackendIntl, liveModel, genai.RealtimeTurnServer, []string{"RealtimeTurnDetection"}},
				{"text only", alibaba.BackendIntl, liveModel, genai.Modalities{genai.ModalityText}, []string{"Modalities"}},
				{"input format", alibaba.BackendIntl, liveModel, &genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: 16000}}, []string{"RealtimeOptionAudio.InputFormat"}},
				{"output format", alibaba.BackendIntl, liveModel, &genai.RealtimeOptionAudio{OutputFormat: genai.AudioFormat{SampleRate: 24000}}, []string{"RealtimeOptionAudio.OutputFormat"}},
				{"input language", alibaba.BackendIntl, liveModel, &genai.RealtimeOptionAudio{InputTranscription: true, InputLanguage: "en"}, []string{"RealtimeOptionAudio.InputLanguage"}},
				{"output language", alibaba.BackendIntl, liveModel, &genai.RealtimeOptionAudio{OutputLanguage: "en"}, []string{"RealtimeOptionAudio.OutputLanguage"}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					c := newLiveClient(t, tc.backend, tc.model)
					if _, err := c.PrepareRealtimePeer(t.Context(), tc.opt); !isNotSupported(err, tc.want...) {
						t.Fatalf("got %v", err)
					}
				})
			}
		})
		// Alibaba bills from the offer until the connection closes, so a failed
		// Answer closes it.
		t.Run("answer", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name  string
				reply string
				want  string
				close bool
			}{
				{"rejected offer", `{"type":"error","event_id":"e","error":{"type":"invalid_request_error","code":"invalid_value","message":"The request parameter is invalid"}}`, "The request parameter is invalid", true},
				{"no answer", `{"type":"session.updated","session":{"id":"sess_1"}}`, "no WebRTC answer", true},
				{"closed session", `{"type":"session.closed","reason":"voice","usage":{"seconds":3}}`, "during setup: voice", true},
				{"invalid event", `{"type":"error"}`, "invalid alibaba live event", false},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					frames := make(chan []string, 1)
					p := prepareLivePeer(t, liveServer(t, func(ctx context.Context, ws *websocket.Conn) {
						answerLiveOffer(ctx, t, ws, tc.reply)
						frames <- drainFrames(ctx, ws)
					}))
					if _, err := p.Answer(t.Context(), offer); err == nil || !strings.Contains(err.Error(), tc.want) {
						t.Fatalf("got %v, want %q", err, tc.want)
					}
					var want []string
					if tc.close {
						want = []string{liveClose}
					}
					if got := awaitFrames(t, frames); !slices.Equal(got, want) {
						t.Fatalf("sent %q, want %q", got, want)
					}
					if err := p.Close(); err != nil {
						t.Fatal(err)
					}
				})
			}
		})
		t.Run("canceled answer", func(t *testing.T) {
			t.Parallel()
			offered := make(chan struct{})
			frames := make(chan []string, 1)
			p := prepareLivePeer(t, liveServer(t, func(ctx context.Context, ws *websocket.Conn) {
				answerLiveOffer(ctx, t, ws, "")
				close(offered)
				frames <- drainFrames(ctx, ws)
			}))
			ctx, cancel := context.WithCancel(t.Context())
			go func() {
				<-offered
				cancel()
			}()
			if _, err := p.Answer(ctx, offer); !errors.Is(err, context.Canceled) {
				t.Fatalf("got %v", err)
			}
			awaitFrames(t, frames)
			if err := p.Close(); err != nil {
				t.Fatal(err)
			}
		})
		t.Run("closed while answering", func(t *testing.T) {
			t.Parallel()
			offered, proceed := make(chan struct{}), make(chan struct{})
			frames := make(chan []string, 1)
			p := prepareLivePeer(t, liveServer(t, func(ctx context.Context, ws *websocket.Conn) {
				answerLiveOffer(ctx, t, ws, "")
				close(offered)
				<-proceed
				realtimetest.Write(t, ctx, ws, liveUpdated)
				frames <- drainFrames(ctx, ws)
			}))
			go func() {
				defer close(proceed)
				<-offered
				if err := p.Close(); err != nil {
					t.Error(err)
				}
			}()
			if _, err := p.Answer(t.Context(), offer); err == nil {
				t.Fatal("answer after close")
			}
			if got := awaitFrames(t, frames); !slices.Equal(got, []string{liveClose}) {
				t.Fatalf("sent %q", got)
			}
		})
		t.Run("receive", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name  string
				event string
				want  string
			}{
				{"undeclared tool", `{"type":"session.event","event":{"type":"response.output_item.done","response_id":"r","item":{"id":"i","type":"function_call","call_id":"c","name":"b","arguments":"{}"}}}`, "undeclared tool"},
				{"delegation without ID", `{"type":"session.delegation.created"}`, "delegation"},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					frames := make(chan []string, 1)
					p := prepareLivePeer(t, liveServer(t, func(ctx context.Context, ws *websocket.Conn) {
						answerLiveOffer(ctx, t, ws, liveUpdated)
						realtimetest.Write(t, ctx, ws, tc.event)
						frames <- drainFrames(ctx, ws)
					}), tool)
					if _, err := p.Answer(t.Context(), offer); err != nil {
						t.Fatal(err)
					}
					s, err := p.Session(t.Context(), nil)
					if err != nil {
						t.Fatal(err)
					}
					realtimetest.Close(t, s)
					for e, err := range s.Receive(t.Context()) {
						if err == nil {
							t.Fatalf("event %+v", e)
						}
						if !strings.Contains(err.Error(), tc.want) {
							t.Fatalf("got %v, want %q", err, tc.want)
						}
					}
					awaitFrames(t, frames)
				})
			}
		})
	})
}

const liveModel = "qwen-audio-3.1-live"

// liveServer serves the control WebSocket of a local Qwen-Audio-Live API,
// requiring the test client's key, and returns its ws:// endpoint for
// [alibaba.RealtimeOption.Endpoint].
func liveServer(t *testing.T, script func(context.Context, *websocket.Conn)) string {
	return "ws" + strings.TrimPrefix(realtimetest.Peer(t, func(r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer local-test" || r.URL.RawQuery != "model="+liveModel {
			t.Errorf("unexpected request %s", r.URL)
		}
	}, script), "http")
}

// answerLiveOffer creates a session, reads the offer and sends reply unless
// empty.
func answerLiveOffer(ctx context.Context, t *testing.T, ws *websocket.Conn, reply string) {
	realtimetest.Write(t, ctx, ws, liveCreated)
	if m := realtimetest.Read(t, ctx, ws); m["type"] != "session.update" {
		t.Errorf("got %v, want the offer", m)
	}
	if reply != "" {
		realtimetest.Write(t, ctx, ws, reply)
	}
}

// readFrames requires the next frames the client sends.
func readFrames(ctx context.Context, t *testing.T, ws *websocket.Conn, want ...string) {
	for _, w := range want {
		_, b, err := ws.Read(ctx)
		if err != nil {
			t.Error(err)
			return
		}
		if string(b) != w {
			t.Errorf("frame\ngot  %s\nwant %s", b, w)
		}
	}
}

// drainFrames returns the frames the client sends until the connection ends.
func drainFrames(ctx context.Context, ws *websocket.Conn) []string {
	var out []string
	for {
		_, b, err := ws.Read(ctx)
		if err != nil {
			return out
		}
		out = append(out, string(b))
	}
}

// awaitFrames returns the frames that drainFrames collected, once the
// connection ended. The bound is shorter than the server's own.
func awaitFrames(t *testing.T, frames <-chan []string) []string {
	select {
	case got := <-frames:
		return got
	case <-time.After(3 * time.Second):
		t.Fatal("the control connection stayed open")
		return nil
	}
}

func newLiveClient(t *testing.T, backend alibaba.ProviderOptionBackend, model string) *alibaba.Client {
	c, err := alibaba.New(t.Context(), backend, genai.ProviderOptionAPIKey("local-test"), genai.ProviderOptionModel(model))
	if err != nil {
		t.Fatal(err)
	}
	internaltest.CleanupCloser(t, c)
	return c
}

func prepareLivePeer(t *testing.T, endpoint string, opts ...genai.RealtimeOption) genai.RealtimePeer {
	p, err := newLiveClient(t, alibaba.BackendIntl, liveModel).PrepareRealtimePeer(t.Context(), append(opts, &alibaba.RealtimeOption{Endpoint: endpoint})...)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// isNotSupported reports whether err is base.ErrNotSupported for exactly
// options.
func isNotSupported(err error, options ...string) bool {
	e, ok := errors.AsType[*base.ErrNotSupported](err)
	return ok && slices.Equal(e.Options, options)
}
