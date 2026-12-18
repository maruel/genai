// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests GPT-Live sessions against a scripted WebSocket peer, without credentials.

package openaibase

import (
	"context"
	"errors"
	"io"
	"iter"
	"net/http"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/coder/websocket"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/realtimetest"
)

const liveSessionJSON = `{"id":"sess_1","expires_at":1,"model":"gpt-live-1.2","status":"active","audio":{"format":{"type":"audio/pcm","rate":16000},"output":{"voice":"marin"}},"client":null,"delegation":null,"instructions":"Be brief.","store":false}`

// noDial fails a test that reaches the network.
type noDial struct{ t *testing.T }

func (n noDial) RoundTrip(r *http.Request) (*http.Response, error) {
	n.t.Errorf("unexpected request to %s", r.URL)
	return nil, errors.New("no network")
}

func TestConnectLiveSession(t *testing.T) {
	t.Parallel()
	wsURL := func(endpoint string) *RealtimeOption {
		return &RealtimeOption{Endpoint: "ws" + strings.TrimPrefix(endpoint, "http")}
	}
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		hc := &http.Client{Transport: noDial{t}}
		t.Run("not supported", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name string
				opts []genai.RealtimeOption
				want []string
			}{
				// Tools are rejected until Responses delegation is implemented.
				{"tools", []genai.RealtimeOption{&genai.RealtimeOptionTools{}}, []string{"RealtimeOptionTools"}},
				{"manual", []genai.RealtimeOption{genai.RealtimeTurnManual}, []string{"RealtimeTurnDetection"}},
				{"effort", []genai.RealtimeOption{genai.EffortLow, genai.ReasoningOutput{}}, []string{"EffortLevel"}},
				{"text output", []genai.RealtimeOption{genai.Modalities{genai.ModalityText}}, []string{"Modalities"}},
				{"languages", []genai.RealtimeOption{&genai.RealtimeOptionAudio{InputLanguage: "fr", OutputLanguage: "fr"}}, []string{"RealtimeOptionAudio.InputLanguage", "RealtimeOptionAudio.OutputLanguage"}},
				{"rates", []genai.RealtimeOption{&genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: 8000}, OutputFormat: genai.AudioFormat{SampleRate: 48000}}}, []string{"RealtimeOptionAudio.InputFormat", "RealtimeOptionAudio.OutputFormat"}},
				// Input and output share one PCM rate: both supported but unequal is rejected.
				{"rate mismatch", []genai.RealtimeOption{&genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: 16000}, OutputFormat: genai.AudioFormat{SampleRate: 24000}}}, []string{"RealtimeOptionAudio.InputFormat", "RealtimeOptionAudio.OutputFormat"}},
				{"provider option", []genai.RealtimeOption{&RealtimeOption{
					InputTranscriptionModel:     "m",
					InputTranscriptionPrompt:    "p",
					InputTranscriptionLanguages: []string{"en"},
					InputTranscriptionKeywords:  []string{"k"},
					InputTranscriptionDelay:     TranscriptDelayLow,
					IncludeLogprobs:             true,
					NoiseReduction:              &NoiseReduction{Type: NoiseNearField},
					TurnDetection:               &TurnDetection{Type: TurnServerVAD},
					AudioOutputSpeed:            1.2,
					MaxOutputTokens:             1,
					Truncation:                  &Truncation{Strategy: TruncationAuto},
					Tracing:                     &Tracing{Auto: true},
					ParallelToolCalls:           new(false),
					ImageDetail:                 DetailHigh,
					MCPTools:                    []Tool{{Type: ToolMCP, ServerLabel: "s", ServerURL: "https://mcp.example"}},
				}}, []string{
					"RealtimeOption.InputTranscriptionModel",
					"RealtimeOption.InputTranscriptionPrompt",
					"RealtimeOption.InputTranscriptionLanguages",
					"RealtimeOption.InputTranscriptionKeywords",
					"RealtimeOption.InputTranscriptionDelay",
					"RealtimeOption.IncludeLogprobs",
					"RealtimeOption.NoiseReduction",
					"RealtimeOption.TurnDetection",
					"RealtimeOption.AudioOutputSpeed",
					"RealtimeOption.MaxOutputTokens",
					"RealtimeOption.Truncation",
					"RealtimeOption.Tracing",
					"RealtimeOption.ParallelToolCalls",
					"RealtimeOption.ImageDetail",
					"RealtimeOption.MCPTools",
				}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					_, err := ConnectLiveSession(t.Context(), hc, "gpt-live-1.2", tc.opts...)
					if e, ok := errors.AsType[*base.ErrNotSupported](err); !ok || !slices.Equal(e.Options, tc.want) {
						t.Fatalf("got %v, want ErrNotSupported for %v", err, tc.want)
					}
				})
			}
		})
		t.Run("invalid", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name  string
				model string
				opts  []genai.RealtimeOption
			}{
				{"empty model", "", nil},
				{"nil option", "gpt-live-1.2", []genai.RealtimeOption{nil}},
				{"duplicate", "gpt-live-1.2", []genai.RealtimeOption{genai.RealtimeOptionInstructions("a"), genai.RealtimeOptionInstructions("b")}},
				{"invalid option", "gpt-live-1.2", []genai.RealtimeOption{&RealtimeOption{Endpoint: "http://x"}}},
				{"voice and voice id", "gpt-live-1.2", []genai.RealtimeOption{&genai.RealtimeOptionAudio{Voice: "marin"}, &RealtimeOption{VoiceID: "voice_1"}}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					_, err := ConnectLiveSession(t.Context(), hc, tc.model, tc.opts...)
					if _, ok := errors.AsType[*base.ErrNotSupported](err); err == nil || ok {
						t.Fatalf("got %v", err)
					}
				})
			}
		})
		t.Run("rejected setup", func(t *testing.T) {
			t.Parallel()
			endpoint := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
				realtimetest.Read(t, ctx, ws)
				realtimetest.Write(t, ctx, ws, `{"type":"error","event_id":"e1","error":{"code":"invalid_model","message":"Model is not supported","type":"invalid_request_error","param":"session.model"}}`)
			})
			_, err := ConnectLiveSession(t.Context(), http.DefaultClient, "gpt-live-1.2", wsURL(endpoint))
			if e, ok := errors.AsType[*genai.RealtimeError](err); !ok || e.Code != "invalid_model" || e.Message != "Model is not supported" {
				t.Fatalf("got %v", err)
			}
		})
		t.Run("closed before start", func(t *testing.T) {
			t.Parallel()
			endpoint := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
				realtimetest.Read(t, ctx, ws)
				realtimetest.Write(t, ctx, ws, `{"type":"session.closed","event_id":"e1","reason":"expired","session":`+liveSessionJSON+`,"usage":{"seconds":0}}`)
			})
			if _, err := ConnectLiveSession(t.Context(), http.DefaultClient, "gpt-live-1.2", wsURL(endpoint)); err == nil || !strings.Contains(err.Error(), "expired") {
				t.Fatalf("got %v", err)
			}
		})
		t.Run("malformed event", func(t *testing.T) {
			t.Parallel()
			endpoint := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
				realtimetest.Read(t, ctx, ws)
				realtimetest.Write(t, ctx, ws, `{"type":"session.started","event_id":"e0","session":`+liveSessionJSON+`}`)
				realtimetest.Write(t, ctx, ws, `{"type":"session.output_audio.delta","delta":"AA=="}`)
				_, _, _ = ws.Read(ctx)
			})
			s, err := ConnectLiveSession(t.Context(), http.DefaultClient, "gpt-live-1.2", wsURL(endpoint), &genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: 16000}})
			if err != nil {
				t.Fatal(err)
			}
			realtimetest.Close(t, s)
			for _, err := range s.Receive(t.Context()) {
				if err == nil {
					t.Fatal("malformed audio accepted")
				}
				break
			}
		})
	})
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		endpoint := realtimetest.Peer(t, func(r *http.Request) {
			if r.URL.RawQuery != "" {
				t.Errorf("query %q", r.URL.RawQuery)
			}
		}, func(ctx context.Context, ws *websocket.Conn) {
			// The exact frames: setup, then only the accepted commands.
			for _, want := range []string{
				`{"type":"session.start","session":{"model":"gpt-live-1.2","instructions":"Be brief.","audio":{"format":{"type":"audio/pcm","rate":16000},"output":{"voice":"marin"}}}}`,
				`{"type":"session.input_audio.append","audio":"AQI="}`,
				`{"type":"session.instructions.append","delegation_id":null,"content":"Greet."}`,
				`{"type":"session.thinking.append","delegation_id":null,"content":"Context."}`,
			} {
				_, b, err := ws.Read(ctx)
				if err != nil {
					t.Error(err)
					return
				}
				if string(b) != want {
					t.Errorf("frame\ngot  %s\nwant %s", b, want)
				}
				if strings.Contains(want, "session.start") {
					realtimetest.Write(t, ctx, ws, `{"type":"session.info_unknown","event_id":"e"}`)
					realtimetest.Write(t, ctx, ws, `{"type":"session.started","event_id":"e0","session":`+liveSessionJSON+`}`)
				}
			}
			for _, m := range []string{
				`{"type":"session.output_audio.delta","delta":"AQI="}`,
				`{"type":"session.input_transcript.delta","event_id":"e2","delta":"","start_ms":0,"end_ms":0}`,
				`{"type":"session.input_transcript.delta","event_id":"e2","delta":"hi","start_ms":0,"end_ms":400}`,
				`{"type":"session.output_transcript.delta","event_id":"e3","delta":"Hello","start_ms":500,"end_ms":900}`,
				`{"type":"error","event_id":"e4","client_event_id":"c0","error":{"code":"token_limit","message":"Too long","type":"invalid_request_error","client_event_id":"c1"}}`,
				`{"type":"future.event","event_id":"e5","whatever":1}`,
				`{"type":"session.instructions.appended","event_id":"e6","client_event_id":"c2","start_ms":1,"end_ms":1}`,
				`{"type":"info","event_id":"e7","code":"data_channel_permissions","message":"m"}`,
				`{"type":"session.usage.updated","event_id":"e8","usage":{"seconds":2,"active_seconds":2,"paused_seconds":0},"context_window":{"usage_ratio":0.1}}`,
				`{"type":"session.closed","event_id":"e9","reason":"close_requested","session":` + liveSessionJSON + `,"usage":{"seconds":3}}`,
			} {
				realtimetest.Write(t, ctx, ws, m)
			}
			_, _, _ = ws.Read(ctx)
		})
		s, err := ConnectLiveSession(t.Context(), http.DefaultClient, "gpt-live-1.2",
			wsURL(endpoint),
			genai.RealtimeOptionInstructions("Be brief."),
			&genai.RealtimeOptionAudio{Voice: "marin", OutputFormat: genai.AudioFormat{SampleRate: 16000}, InputTranscription: true, OutputTranscription: true},
			genai.Modalities{genai.ModalityAudio},
			genai.RealtimeTurnDetection(""),
		)
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		f := genai.AudioFormat{SampleRate: 16000}
		want := genai.RealtimeSessionInfo{ID: "sess_1", InputFormat: f, OutputFormat: f, InputModalities: []genai.Modality{genai.ModalityAudio, genai.ModalityText}, TurnDetection: genai.RealtimeTurnDuplex}
		if got := s.Info(); !reflect.DeepEqual(got, want) {
			t.Fatalf("info\ngot  %+v\nwant %+v", got, want)
		}
		// Rejected commands write nothing; the peer checks the frames that follow.
		for _, tc := range []struct {
			in   genai.RealtimeInput
			want string
		}{
			{genai.RealtimeInputContent{Commit: true}, "RealtimeInputContent.Commit"},
			{genai.RealtimeInputContent{Audio: []byte{0, 0}, Generate: true}, "RealtimeInputContent.Generate"},
			{genai.RealtimeInputContent{Generate: true}, "RealtimeInputContent.Generate"},
			{genai.RealtimeInputContent{Doc: genai.Doc{Src: strings.NewReader("x"), Filename: "a.txt"}}, "RealtimeInputContent.Doc"},
			{genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: "1", Name: "n", Result: "r"}}}, "RealtimeInputContent.ToolResults"},
			{genai.RealtimeCancel{}, "RealtimeCancel"},
		} {
			err := s.Send(t.Context(), tc.in)
			if e, ok := errors.AsType[*base.ErrNotSupported](err); !ok || !slices.Equal(e.Options, []string{tc.want}) {
				t.Errorf("%+v: got %v, want ErrNotSupported for %s", tc.in, err, tc.want)
			}
		}
		for _, in := range []genai.RealtimeInput{
			genai.RealtimeInputContent{Audio: []byte{1, 2}},
			genai.RealtimeInputContent{Text: "Greet.", Generate: true},
			genai.RealtimeInputContent{Text: "Context."},
		} {
			if err := s.Send(t.Context(), in); err != nil {
				t.Fatal(err)
			}
		}
		next, stop := iter.Pull2(s.Receive(t.Context()))
		t.Cleanup(stop)
		var got []genai.RealtimeEvent
		for {
			e, err, ok := next()
			if !ok {
				t.Fatal("stream ended without error")
			}
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			got = append(got, e)
		}
		wantEvents := []genai.RealtimeEvent{
			{Kind: genai.RealtimeEventContentAudio, Content: genai.RealtimeContent{Audio: []byte{1, 2}}},
			{Kind: genai.RealtimeEventTranscriptInput, Content: genai.RealtimeContent{Text: "hi"}},
			{Kind: genai.RealtimeEventTranscriptOutput, Content: genai.RealtimeContent{Text: "Hello"}},
			{Kind: genai.RealtimeEventError, Error: &genai.RealtimeError{Code: "token_limit", Message: "Too long", EventID: "c1"}},
			{Kind: genai.RealtimeEventProvider, ProviderEvent: &LiveEvent{Type: LiveEventInstructionsAppended, ClientEventID: "c2"}},
			{Kind: genai.RealtimeEventProvider, ProviderEvent: &LiveInfoMessage{Type: LiveEventInfo, EventID: "e7", Code: "data_channel_permissions", Message: "m"}},
			{Kind: genai.RealtimeEventProvider, ProviderEvent: &LiveUsageUpdatedMessage{Type: LiveEventSessionUsageUpdated, EventID: "e8", Usage: LiveUsage{Seconds: 2, ActiveSeconds: 2}, ContextWindow: &LiveContextWindow{UsageRatio: 0.1}}},
		}
		if len(got) != len(wantEvents)+1 {
			t.Fatalf("got %d events: %+v", len(got), got)
		}
		if !reflect.DeepEqual(got[:len(wantEvents)], wantEvents) {
			t.Errorf("events\ngot  %+v\nwant %+v", got[:len(wantEvents)], wantEvents)
		}
		closed, ok := got[len(wantEvents)].ProviderEvent.(*LiveSessionClosedMessage)
		if !ok || closed.RealtimeEventName() != string(LiveEventSessionClosed) || closed.Reason != LiveCloseRequested || closed.Usage.Seconds != 3 || closed.Session.ID != "sess_1" {
			t.Errorf("closed = %#v", got[len(wantEvents)].ProviderEvent)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Audio: []byte{0, 0}}); !errors.Is(err, io.EOF) {
			t.Errorf("send after close: %v", err)
		}
	})
}
