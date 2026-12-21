// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests OpenAI Realtime WebRTC peers against a scripted HTTP and sideband server, without credentials.

package openaibase_test

import (
	"context"
	"errors"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/realtimetest"
	"github.com/maruel/genai/providers/openaibase"
	"github.com/maruel/genai/providers/openaichat"
	"github.com/maruel/genai/providers/openairesponses"
)

func TestRealtimePeer(t *testing.T) {
	t.Parallel()
	const offer = "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n"
	const location = "/v1/realtime/calls/rtc_1"
	tool := &genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{{Name: "a", Description: "d", InputSchemaOverride: []byte(`{"type":"object"}`)}}}
	t.Run("session", func(t *testing.T) {
		t.Parallel()
		p, hangups := newPeer(t, newChat, func(w http.ResponseWriter, r *http.Request) {
			// The model and the session configuration ride the offer.
			want := []formPart{
				{"sdp", "application/sdp", offer},
				{"session", "application/json", `{"type":"realtime","model":"gpt-realtime-2.1-mini","instructions":"Be brief.","output_modalities":["audio"],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":{"type":"server_vad","create_response":true,"interrupt_response":true},"transcription":null},"output":{"format":{"type":"audio/pcm","rate":24000},"voice":"marin"}},"tools":[{"type":"function","name":"a","description":"d","parameters":{"type":"object"}}],"parallel_tool_calls":true}`},
			}
			if got := readForm(t, r); !slices.Equal(got, want) {
				t.Errorf("form\ngot  %q\nwant %q", got, want)
			}
			w.Header().Set("Location", location)
			w.WriteHeader(http.StatusCreated)
			_, _ = io.WriteString(w, "v=0 answer")
		}, func(ctx context.Context, ws *websocket.Conn) {
			for _, m := range []string{
				`{"type":"response.created","event_id":"e1","response":{"id":"r1","status":"in_progress"}}`,
				`{"type":"output_audio_buffer.started","event_id":"e2","response_id":"r1"}`,
				`{"type":"response.output_audio_transcript.done","event_id":"e3","response_id":"r1","item_id":"i1","content_index":0,"transcript":"Hi."}`,
				`{"type":"response.done","event_id":"e4","response":{"id":"r1","status":"completed","output":[{"id":"i2","type":"function_call","status":"completed","name":"a","call_id":"c1","arguments":"{}"}],"usage":{"total_tokens":3,"input_tokens":1,"output_tokens":2}}}`,
				// The user speaks over audio of a response that finished generating.
				`{"type":"input_audio_buffer.speech_started","event_id":"e5","item_id":"i3","audio_start_ms":1}`,
				`{"type":"output_audio_buffer.cleared","event_id":"e6","response_id":"r1"}`,
			} {
				realtimetest.Write(t, ctx, ws, m)
			}
			// The exact frames: no session.update or audio.
			expectFrames(t, ctx, ws,
				`{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"c1","output":"1"}}`,
				`{"type":"response.create"}`)
			realtimetest.Write(t, ctx, ws, `{"type":"response.created","event_id":"e7","response":{"id":"r2","status":"in_progress"}}`)
			realtimetest.Write(t, ctx, ws, `{"type":"input_audio_buffer.speech_stopped","event_id":"e71","item_id":"i3","audio_end_ms":2}`)
			expectFrames(t, ctx, ws,
				`{"type":"response.cancel"}`,
				`{"type":"output_audio_buffer.clear"}`)
			for _, m := range []string{
				`{"type":"response.done","event_id":"e8","response":{"id":"r2","status":"cancelled","output":[]}}`,
				`{"type":"output_audio_buffer.cleared","event_id":"e9","response_id":"r2"}`,
			} {
				realtimetest.Write(t, ctx, ws, m)
			}
			// No response is active: the cancel only clears audio, and its error
			// is not reported.
			expectFrames(t, ctx, ws,
				`{"event_id":"genai_cancel_0","type":"response.cancel"}`,
				`{"type":"output_audio_buffer.clear"}`)
			realtimetest.Write(t, ctx, ws, `{"type":"error","event_id":"e10","error":{"type":"invalid_request_error","code":"response_cancel_not_active","message":"m","event_id":"genai_cancel_0"}}`)
			realtimetest.Write(t, ctx, ws, `{"type":"input_audio_buffer.speech_stopped","event_id":"e11","item_id":"i4","audio_end_ms":2}`)
			_, _, _ = ws.Read(ctx)
		}, genai.RealtimeOptionInstructions("Be brief."), &genai.RealtimeOptionAudio{Voice: "marin", OutputTranscription: true}, tool)
		if plan, err := p.Plan(t.Context()); err != nil || !reflect.DeepEqual(plan, genai.RealtimePeerPlan{}) {
			t.Fatalf("plan %+v, %v, want no data channel", plan, err)
		}
		if _, err := p.Session(t.Context(), nil); err == nil {
			t.Fatal("session before answer")
		}
		// A data channel would let the client command the session.
		if _, err := p.Answer(t.Context(), offer+"m=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n"); err == nil || !strings.Contains(err.Error(), "data channel") {
			t.Fatalf("offer with a data channel: %v", err)
		}
		if got, err := p.Answer(t.Context(), offer); err != nil || got != "v=0 answer" {
			t.Fatalf("answer %q, %v", got, err)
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
		wantInfo := genai.RealtimeSessionInfo{
			ID: "rtc_1", InputModalities: []genai.Modality{genai.ModalityImage, genai.ModalityText}, TurnDetection: genai.RealtimeTurnServer, PeerMedia: true,
			Capabilities: genai.RealtimeCapabilities{
				CancelResponse: true, ToolResults: true, TurnEvents: true,
				Update: genai.RealtimeUpdateCapabilities{Instructions: true, Tools: true, ToolChoice: true, ToolChoiceRequired: true, MaxOutputTokens: true, OutputModalities: true, VoiceBeforeOutput: true},
			},
		}
		if !reflect.DeepEqual(info, wantInfo) {
			t.Fatalf("info\ngot  %+v\nwant %+v", info, wantInfo)
		}
		for _, kind := range []genai.RealtimeEventKind{genai.RealtimeEventProvider, genai.RealtimeEventTranscriptOutput} {
			realtimetest.Receive(t, s, kind)
		}
		if e := realtimetest.Receive(t, s, genai.RealtimeEventContentToolCalls); !reflect.DeepEqual(e.Content.ToolCalls, []genai.ToolCall{{ID: "c1", Name: "a", Arguments: "{}"}}) {
			t.Fatalf("tool calls %+v", e)
		}
		if e := realtimetest.Receive(t, s, genai.RealtimeEventUsage); e.Usage.InputTokens != 1 || e.Usage.OutputTokens != 2 {
			t.Fatalf("usage %+v", e.Usage)
		}
		for _, kind := range []genai.RealtimeEventKind{genai.RealtimeEventGenerationDone, genai.RealtimeEventInputSpeechStart, genai.RealtimeEventProvider} {
			realtimetest.Receive(t, s, kind)
		}
		if e := realtimetest.Receive(t, s, genai.RealtimeEventInterrupted); e.ResponseID != "r1" {
			t.Fatalf("interrupted %+v", e)
		}
		// The WebRTC client carries the audio: rejected commands write nothing.
		for _, tc := range []struct {
			in   genai.RealtimeInput
			want string
		}{
			{genai.RealtimeInputContent{Audio: []byte{0, 0}}, "RealtimeInputContent.Audio"},
			{genai.RealtimeInputContent{Commit: true}, "RealtimeInputContent.Commit"},
			{genai.RealtimeTruncate{ItemID: "i1"}, "RealtimeTruncate"},
			{genai.RealtimeUpdate{TurnDetection: new(genai.RealtimeTurnManual)}, "RealtimeUpdate.TurnDetection"},
		} {
			if err := s.Send(t.Context(), tc.in); !isNotSupported(err, tc.want) {
				t.Errorf("%+v: got %v, want ErrNotSupported for %s", tc.in, err, tc.want)
			}
		}
		// The voice is fixed once audio played, though the session sees none.
		if err := s.Send(t.Context(), genai.RealtimeUpdate{Voice: new("cedar")}); err == nil {
			t.Error("voice change after audio output accepted")
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: "c1", Name: "a", Result: "1"}}}); err != nil {
			t.Fatal(err)
		}
		// speech_stopped follows r2's response.created, which yields no event.
		realtimetest.Receive(t, s, genai.RealtimeEventInputSpeechEnd)
		if err := s.Send(t.Context(), genai.RealtimeCancel{}); err != nil {
			t.Fatal(err)
		}
		for _, kind := range []genai.RealtimeEventKind{genai.RealtimeEventInterrupted, genai.RealtimeEventGenerationDone, genai.RealtimeEventTurnDone, genai.RealtimeEventProvider} {
			realtimetest.Receive(t, s, kind)
		}
		if err := s.Send(t.Context(), genai.RealtimeCancel{}); err != nil {
			t.Fatal(err)
		}
		realtimetest.Receive(t, s, genai.RealtimeEventInputSpeechEnd)
		if hangups.Load() != 0 {
			t.Fatal("hung up before Close")
		}
		if err := s.Close(); err != nil {
			t.Fatal(err)
		}
		// The session owned the call.
		if err := p.Close(); err != nil || hangups.Load() != 1 {
			t.Fatalf("%d hangups, %v", hangups.Load(), err)
		}
	})
	t.Run("interrupt", func(t *testing.T) {
		t.Parallel()
		created := func(id string) string {
			return `{"type":"response.created","event_id":"e","response":{"id":"` + id + `","status":"in_progress"}}`
		}
		done := func(id, status string) string {
			return `{"type":"response.done","event_id":"e","response":{"id":"` + id + `","status":"` + status + `","output":[]}}`
		}
		// spoken is the transcript that shows that a response has audio.
		spoken := func(id string) string {
			return `{"type":"response.output_audio_transcript.done","event_id":"e","response_id":"` + id + `","item_id":"i","content_index":0,"transcript":"Hi."}`
		}
		buffer := func(event, id string) string {
			return `{"type":"output_audio_buffer.` + event + `","event_id":"e","response_id":"` + id + `"}`
		}
		const speech = `{"type":"input_audio_buffer.speech_started","event_id":"e","item_id":"u","audio_start_ms":1}`
		for _, tc := range []struct {
			name   string
			events []string
			want   []string
		}{
			// Observed orders and names; see docs/WEBRTC.md.
			{"speech over a generating reply", []string{created("r1"), buffer("started", "r1"), spoken("r1"), speech, buffer("cleared", "r1"), done("r1", "cancelled")}, []string{"r1"}},
			{"queued reply", []string{created("r1"), buffer("started", "r1"), spoken("r1"), done("r1", "completed"), created("r2"), spoken("r2"), done("r2", "completed"), buffer("cleared", "r1")}, []string{"r1", "r2"}},
			{"queued reply is playing", []string{created("r1"), buffer("started", "r1"), spoken("r1"), done("r1", "completed"), created("r2"), spoken("r2"), done("r2", "completed"), buffer("cleared", "r2")}, []string{"r2"}},
			// The buffer drained before the second reply, without a stopped event.
			{"played reply", []string{created("r1"), buffer("started", "r1"), spoken("r1"), done("r1", "completed"), created("r2"), buffer("started", "r2"), spoken("r2"), done("r2", "completed"), buffer("cleared", "r2")}, []string{"r2"}},
			{"stopped names the last reply", []string{created("r1"), buffer("started", "r1"), spoken("r1"), done("r1", "completed"), created("r2"), spoken("r2"), done("r2", "completed"), buffer("stopped", "r2"), created("r3"), spoken("r3"), buffer("started", "r3"), buffer("cleared", "r3")}, []string{"r3"}},
			// Inferred: no probe cleared the buffer in these states.
			{"queued reply is generating", []string{created("r1"), buffer("started", "r1"), spoken("r1"), done("r1", "completed"), created("r2"), spoken("r2"), buffer("cleared", "r1"), done("r2", "cancelled")}, []string{"r1", "r2"}},
			{"queued reply is cancelled first", []string{created("r1"), buffer("started", "r1"), spoken("r1"), done("r1", "completed"), created("r2"), spoken("r2"), done("r2", "cancelled"), buffer("cleared", "r1")}, []string{"r2", "r1"}},
			{"queued reply without audio", []string{created("r1"), buffer("started", "r1"), spoken("r1"), done("r1", "completed"), created("r2"), done("r2", "completed"), buffer("cleared", "r1")}, []string{"r1"}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				s := answeredSession(t, offer, location, func(ctx context.Context, ws *websocket.Conn) {
					for _, m := range tc.events {
						realtimetest.Write(t, ctx, ws, m)
					}
					// The end mark.
					realtimetest.Write(t, ctx, ws, `{"type":"input_audio_buffer.speech_stopped","event_id":"e","item_id":"u","audio_end_ms":2}`)
					_, _, _ = ws.Read(ctx)
				})
				var got []string
				for e, err := range s.Receive(t.Context()) {
					if err != nil {
						t.Fatal(err)
					}
					if e.Kind == genai.RealtimeEventInterrupted {
						got = append(got, e.ResponseID)
					}
					if e.Kind == genai.RealtimeEventInputSpeechEnd {
						break
					}
				}
				if !slices.Equal(got, tc.want) {
					t.Errorf("interrupted %q, want %q", got, tc.want)
				}
			})
		}
		t.Run("cancel by ID", func(t *testing.T) {
			t.Parallel()
			s := answeredSession(t, offer, location, func(ctx context.Context, ws *websocket.Conn) {
				for _, m := range []string{created("r1"), buffer("started", "r1"), spoken("r1"), done("r1", "completed")} {
					realtimetest.Write(t, ctx, ws, m)
				}
				// r1 finished generating: the cancel only clears its audio.
				expectFrames(t, ctx, ws, `{"event_id":"genai_cancel_0","type":"response.cancel"}`, `{"type":"output_audio_buffer.clear"}`)
				for _, m := range []string{
					`{"type":"error","event_id":"e","error":{"type":"invalid_request_error","code":"response_cancel_not_active","message":"m","event_id":"genai_cancel_0"}}`,
					buffer("cleared", "r1"), created("r2"), buffer("started", "r2"), spoken("r2"), done("r2", "completed"), created("r3"), spoken("r3"),
				} {
					realtimetest.Write(t, ctx, ws, m)
				}
				// r2 plays while r3 generates behind it.
				expectFrames(t, ctx, ws, `{"type":"response.cancel","response_id":"r3"}`, `{"type":"output_audio_buffer.clear"}`)
				_, _, _ = ws.Read(ctx)
			})
			for _, kind := range []genai.RealtimeEventKind{genai.RealtimeEventProvider, genai.RealtimeEventTranscriptOutput, genai.RealtimeEventGenerationDone, genai.RealtimeEventTurnDone} {
				realtimetest.Receive(t, s, kind)
			}
			if err := s.Send(t.Context(), genai.RealtimeCancel{ResponseID: "r0"}); err == nil {
				t.Error("cancel of an unknown response accepted")
			}
			if err := s.Send(t.Context(), genai.RealtimeCancel{ResponseID: "r1"}); err != nil {
				t.Fatal(err)
			}
			for _, kind := range []genai.RealtimeEventKind{
				genai.RealtimeEventProvider, genai.RealtimeEventInterrupted,
				genai.RealtimeEventProvider, genai.RealtimeEventTranscriptOutput, genai.RealtimeEventGenerationDone, genai.RealtimeEventTurnDone,
				genai.RealtimeEventTranscriptOutput,
			} {
				realtimetest.Receive(t, s, kind)
			}
			if err := s.Send(t.Context(), genai.RealtimeCancel{ResponseID: "r1"}); err == nil {
				t.Error("cancel of a dropped response accepted")
			}
			if err := s.Send(t.Context(), genai.RealtimeCancel{ResponseID: "r2"}); err != nil {
				t.Fatal(err)
			}
		})
	})
	t.Run("close before session", func(t *testing.T) {
		t.Parallel()
		p, hangups := newPeer(t, newResponses, func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Location", location)
			w.WriteHeader(http.StatusCreated)
			_, _ = io.WriteString(w, "v=0 answer")
		}, nil)
		if _, err := p.Answer(t.Context(), offer); err != nil {
			t.Fatal(err)
		}
		// The failed attach leaves the call to Close.
		if _, err := p.Session(t.Context(), nil); err == nil || !strings.Contains(err.Error(), "HTTP 404") {
			t.Fatalf("session: %v", err)
		}
		if err := p.Close(); err != nil || hangups.Load() != 1 {
			t.Fatalf("%d hangups, %v", hangups.Load(), err)
		}
		if _, err := p.Session(t.Context(), nil); err == nil {
			t.Fatal("session after close")
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		t.Run("not supported", func(t *testing.T) {
			t.Parallel()
			for _, model := range []string{"gpt-5.5", "gpt-live-1.2", "gpt-realtime-translate", "gpt-realtime-whisper"} {
				if _, err := newChat(t, model).PrepareRealtimePeer(t.Context()); !isNotSupported(err) {
					t.Errorf("%s: %v", model, err)
				}
			}
			for _, tc := range []struct {
				opt  genai.RealtimeOption
				want []string
			}{
				// The SDP negotiates the codec.
				{&genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: 24000}, OutputFormat: genai.AudioFormat{SampleRate: 24000}}, []string{"RealtimeOptionAudio.InputFormat", "RealtimeOptionAudio.OutputFormat"}},
				{genai.RealtimeTurnManual, []string{"RealtimeTurnDetection"}},
				{genai.RealtimeOptionTranscription{}, []string{"RealtimeOptionTranscription"}},
			} {
				if _, err := newChat(t, "gpt-realtime-2.1").PrepareRealtimePeer(t.Context(), tc.opt); !isNotSupported(err, tc.want...) {
					t.Errorf("%T: %v", tc.opt, err)
				}
			}
		})
		t.Run("answer", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name, location string
				status         int
				length         int
				body, want     string
				hangups        int32
			}{
				{"rejected", "", http.StatusBadRequest, 0, `{"error":{"message":"Invalid SDP","type":"invalid_request_error","code":"invalid_sdp"}}`, "Invalid SDP", 0},
				// The call runs after a 201: a failure to use its answer ends it.
				{"no answer", location, http.StatusCreated, 0, "", "no WebRTC answer", 1},
				{"cut answer", location, http.StatusCreated, 100, "v=0", "unexpected EOF", 1},
				{"large answer", location, http.StatusCreated, 0, strings.Repeat("a", 1<<20+1), "exceeds 1 MiB", 1},
				{"no call ID", "", http.StatusCreated, 0, "v=0 answer", "no call ID", 0},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					p, hangups := newPeer(t, newChat, func(w http.ResponseWriter, _ *http.Request) {
						w.Header().Set("Location", tc.location)
						if tc.length != 0 {
							w.Header().Set("Content-Length", strconv.Itoa(tc.length))
						}
						w.WriteHeader(tc.status)
						_, _ = io.WriteString(w, tc.body)
					}, nil)
					if _, err := p.Answer(t.Context(), offer); err == nil || !strings.Contains(err.Error(), tc.want) {
						t.Fatalf("got %v, want %q", err, tc.want)
					}
					if err := p.Close(); err != nil || hangups.Load() != tc.hangups {
						t.Fatalf("%d hangups, want %d, %v", hangups.Load(), tc.hangups, err)
					}
				})
			}
		})
	})
}

// answeredSession answers offer at location and returns the call's session,
// whose sideband runs script. The test's cleanup closes it.
func answeredSession(t *testing.T, offer, location string, script func(context.Context, *websocket.Conn)) genai.RealtimeSession {
	p, _ := newPeer(t, newChat, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Location", location)
		w.WriteHeader(http.StatusCreated)
		_, _ = io.WriteString(w, "v=0 answer")
	}, script)
	if _, err := p.Answer(t.Context(), offer); err != nil {
		t.Fatal(err)
	}
	s, err := p.Session(t.Context(), nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := s.Close(); err != nil {
			t.Error(err)
		}
	})
	return s
}

// newPeer prepares a gpt-realtime-2.1-mini peer against a local Realtime API
// that requires the test key. create answers the offer and attach, which may be
// nil to refuse it, runs the sideband. It returns the hangup count.
func newPeer(t *testing.T, client func(*testing.T, string) genai.Provider, create http.HandlerFunc, attach func(context.Context, *websocket.Conn), opts ...genai.RealtimeOption) (genai.RealtimePeer, *atomic.Int32) {
	hangups := &atomic.Int32{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer sk-test" {
			t.Errorf("authorization %q", got)
		}
		switch u := r.Method + " " + r.URL.String(); {
		case u == "POST /v1/realtime/calls":
			create(w, r)
		case u == "GET /v1/realtime?call_id=rtc_1" && attach != nil:
			ws, err := websocket.Accept(w, r, nil)
			if err != nil {
				t.Error(err)
				return
			}
			defer func() { _ = ws.CloseNow() }()
			ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
			defer cancel()
			attach(ctx, ws)
		case u == "GET /v1/realtime?call_id=rtc_1":
			w.WriteHeader(http.StatusNotFound)
		case u == "POST /v1/realtime/calls/rtc_1/hangup":
			hangups.Add(1)
		default:
			t.Errorf("unexpected %s", u)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)
	p, err := client(t, "gpt-realtime-2.1-mini").PrepareRealtimePeer(t.Context(), append(opts, &openaibase.RealtimeOption{Endpoint: "ws" + strings.TrimPrefix(srv.URL, "http") + "/v1/realtime"})...)
	if err != nil {
		t.Fatal(err)
	}
	return p, hangups
}

func newChat(t *testing.T, model string) genai.Provider {
	c, err := openaichat.New(t.Context(), clientOptions(model)...)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func newResponses(t *testing.T, model string) genai.Provider {
	c, err := openairesponses.New(t.Context(), clientOptions(model)...)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// clientOptions selects model with a test key and requests that reach local
// servers.
func clientOptions(model string) []genai.ProviderOption {
	return []genai.ProviderOption{
		genai.ProviderOptionAPIKey("sk-test"), genai.ProviderOptionModel(model),
		genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return http.DefaultTransport }),
	}
}

type formPart struct{ name, contentType, body string }

func readForm(t *testing.T, r *http.Request) []formPart {
	typ, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || typ != "multipart/form-data" {
		t.Errorf("content type %q: %v", typ, err)
		return nil
	}
	var out []formPart
	for mr := multipart.NewReader(r.Body, params["boundary"]); ; {
		p, err := mr.NextPart()
		if errors.Is(err, io.EOF) {
			return out
		}
		if err != nil {
			t.Error(err)
			return out
		}
		b, err := io.ReadAll(p)
		if err != nil {
			t.Error(err)
		}
		out = append(out, formPart{p.FormName(), p.Header.Get("Content-Type"), string(b)})
	}
}

func expectFrames(t *testing.T, ctx context.Context, ws *websocket.Conn, want ...string) {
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

// isNotSupported reports whether err is base.ErrNotSupported for exactly
// options.
func isNotSupported(err error, options ...string) bool {
	e, ok := errors.AsType[*base.ErrNotSupported](err)
	return ok && slices.Equal(e.Options, options)
}
