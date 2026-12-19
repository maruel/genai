// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests GPT-Live sessions against a scripted WebSocket peer, without credentials.

package openairesponses

import (
	"context"
	"encoding/base64"
	"encoding/json/v2"
	"errors"
	"fmt"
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
	"github.com/maruel/genai/providers/openaibase"
)

const liveSessionJSON = `{"id":"sess_1","expires_at":1,"model":"gpt-live-1.2","status":"active","audio":{"format":{"type":"audio/pcm","rate":16000},"output":{"voice":"marin"}},"client":null,"delegation":null,"instructions":"Be brief.","store":false}`

// noDial fails a test that reaches the network.
type noDial struct{ t *testing.T }

func (n noDial) RoundTrip(r *http.Request) (*http.Response, error) {
	n.t.Errorf("unexpected request to %s", r.URL)
	return nil, errors.New("no network")
}

func TestLiveSession(t *testing.T) {
	t.Parallel()
	wsURL := func(endpoint string) *openaibase.RealtimeOption {
		return &RealtimeOption{Endpoint: "ws" + strings.TrimPrefix(endpoint, "http")}
	}
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		t.Run("not supported", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name string
				opts []genai.RealtimeOption
				want []string
			}{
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
					InputTranscriptionDelay:     openaibase.TranscriptDelayLow,
					IncludeLogprobs:             true,
					NoiseReduction:              &openaibase.NoiseReduction{Type: openaibase.NoiseNearField},
					TurnDetection:               &openaibase.TurnDetection{Type: openaibase.TurnServerVAD},
					AudioOutputSpeed:            1.2,
					MaxOutputTokens:             1,
					Truncation:                  &openaibase.Truncation{Strategy: openaibase.TruncationAuto},
					Tracing:                     &openaibase.Tracing{Auto: true},
					ImageDetail:                 openaibase.DetailHigh,
					MCPTools:                    []openaibase.Tool{{Type: openaibase.ToolMCP, ServerLabel: "s", ServerURL: "https://mcp.example"}},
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
					"RealtimeOption.ImageDetail",
					"RealtimeOption.MCPTools",
				}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					_, err := newLiveClient(t, noDial{t}).ConnectRealtime(t.Context(), tc.opts...)
					if e, ok := errors.AsType[*base.ErrNotSupported](err); !ok || !slices.Equal(e.Options, tc.want) {
						t.Fatalf("got %v, want ErrNotSupported for %v", err, tc.want)
					}
				})
			}
		})
		t.Run("invalid", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name string
				opts []genai.RealtimeOption
			}{
				{"nil option", []genai.RealtimeOption{nil}},
				{"duplicate", []genai.RealtimeOption{genai.RealtimeOptionInstructions("a"), genai.RealtimeOptionInstructions("b")}},
				{"invalid option", []genai.RealtimeOption{&RealtimeOption{Endpoint: "http://x"}}},
				{"voice and voice id", []genai.RealtimeOption{&genai.RealtimeOptionAudio{Voice: "marin"}, &RealtimeOption{VoiceID: "voice_1"}}},
				{"delegation without tools", []genai.RealtimeOption{&RealtimeOption{LiveDelegationModel: "gpt-6-sol"}}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					_, err := newLiveClient(t, noDial{t}).ConnectRealtime(t.Context(), tc.opts...)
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
			_, err := newLiveClient(t, http.DefaultTransport).ConnectRealtime(t.Context(), wsURL(endpoint))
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
			if _, err := newLiveClient(t, http.DefaultTransport).ConnectRealtime(t.Context(), wsURL(endpoint)); err == nil || !strings.Contains(err.Error(), "expired") {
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
			s, err := newLiveClient(t, http.DefaultTransport).ConnectRealtime(t.Context(), wsURL(endpoint), &genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: 16000}})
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
		// Text past 500 bytes splits after the last whitespace of the first 500
		// bytes, or at a rune boundary without whitespace; only a generating
		// input's last part prompts.
		words := strings.Repeat("words ", 90) + "Answer."
		runes := "x" + strings.Repeat("é", 300)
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
				`{"type":"session.thinking.append","delegation_id":null,"content":"` + words[:498] + `"}`,
				`{"type":"session.instructions.append","delegation_id":null,"content":"` + words[498:] + `"}`,
				`{"type":"session.thinking.append","delegation_id":null,"content":"` + runes[:499] + `"}`,
				`{"type":"session.thinking.append","delegation_id":null,"content":"` + runes[499:] + `"}`,
			} {
				b, err := readLiveCommand(ctx, ws)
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
				// Usage is cumulative; the event reports the increase.
				`{"type":"session.usage.updated","event_id":"e8b","usage":{"seconds":5}}`,
				`{"type":"session.closed","event_id":"e9","reason":"close_requested","session":` + liveSessionJSON + `,"usage":{"seconds":7}}`,
			} {
				realtimetest.Write(t, ctx, ws, m)
			}
			_, _, _ = ws.Read(ctx)
		})
		s, err := newLiveClient(t, http.DefaultTransport).ConnectRealtime(t.Context(), wsURL(endpoint),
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
			genai.RealtimeInputContent{Text: words, Generate: true},
			genai.RealtimeInputContent{Text: runes},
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
			{Kind: genai.RealtimeEventUsage, Usage: &genai.Usage{SessionSeconds: 2}},
			{Kind: genai.RealtimeEventUsage, Usage: &genai.Usage{SessionSeconds: 3}},
			// session.closed bills the seconds after the last update.
			{Kind: genai.RealtimeEventUsage, Usage: &genai.Usage{SessionSeconds: 2}},
		}
		if len(got) != len(wantEvents)+1 {
			t.Fatalf("got %d events: %+v", len(got), got)
		}
		if !reflect.DeepEqual(got[:len(wantEvents)], wantEvents) {
			t.Errorf("events\ngot  %+v\nwant %+v", got[:len(wantEvents)], wantEvents)
		}
		closed, ok := got[len(wantEvents)].ProviderEvent.(*LiveSessionClosedMessage)
		if !ok || closed.RealtimeEventName() != string(LiveEventSessionClosed) || closed.Reason != LiveCloseRequested || closed.Usage.Seconds != 7 || closed.Session.ID != "sess_1" {
			t.Errorf("closed = %#v", got[len(wantEvents)].ProviderEvent)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Audio: []byte{0, 0}}); !errors.Is(err, io.EOF) {
			t.Errorf("send after close: %v", err)
		}
	})
	t.Run("keepalive and close", func(t *testing.T) {
		t.Parallel()
		// An idle caller still streams silence, since the model's timeline
		// advances only with input audio. Close asks the server to end the
		// session, and a running Receive gets its final usage.
		endpoint := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Read(t, ctx, ws)
			realtimetest.Write(t, ctx, ws, `{"type":"session.started","event_id":"e0","session":`+liveSessionJSON+`}`)
			m := realtimetest.Read(t, ctx, ws)
			b64, _ := m["audio"].(string)
			pcm, _ := base64.StdEncoding.DecodeString(b64)
			if m["type"] != "session.input_audio.append" || m["event_id"] != LiveKeepaliveEventID || len(pcm) != 3200 || strings.Trim(string(pcm), "\x00") != "" {
				t.Errorf("keepalive = %v", m)
			}
			// The info event tells the test that its Receive runs.
			realtimetest.Write(t, ctx, ws, `{"type":"info","event_id":"e1","code":"c","message":"m"}`)
			b, err := readLiveCommand(ctx, ws)
			if err != nil {
				t.Error(err)
				return
			}
			if string(b) != `{"type":"session.close"}` {
				t.Errorf("close sent %s", b)
			}
			realtimetest.Write(t, ctx, ws, `{"type":"session.closed","event_id":"e9","reason":"close_requested","session":`+liveSessionJSON+`,"usage":{"seconds":3}}`)
			if err := ws.Close(websocket.StatusNormalClosure, ""); err != nil {
				t.Error(err)
			}
		})
		s, err := newLiveClient(t, http.DefaultTransport).ConnectRealtime(t.Context(), wsURL(endpoint), &genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: 16000}})
		if err != nil {
			t.Fatal(err)
		}
		receiving := make(chan struct{})
		closed := make(chan *LiveSessionClosedMessage, 1)
		go func() {
			defer close(closed)
			for e, err := range s.Receive(t.Context()) {
				if err != nil {
					return
				}
				switch m := e.ProviderEvent.(type) {
				case *LiveInfoMessage:
					close(receiving)
				case *LiveSessionClosedMessage:
					closed <- m
				}
			}
		}()
		// The peer sends info only after a keepalive, without caller audio.
		<-receiving
		if err := s.Close(); err != nil {
			t.Fatal(err)
		}
		if m := <-closed; m == nil || m.Usage.Seconds != 3 {
			t.Fatalf("session.closed = %+v", m)
		}
	})
	t.Run("unknown nested field", func(t *testing.T) {
		t.Parallel()
		endpoint := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
			if _, _, err := ws.Read(ctx); err != nil {
				t.Error(err)
				return
			}
			realtimetest.Write(t, ctx, ws, `{"type":"session.started","event_id":"e0","session":`+strings.Replace(liveSessionJSON, `"rate":16000`, `"rate":24000`, 1)+`}`)
			realtimetest.Write(t, ctx, ws, `{"type":"response.event","event_id":"e","delegation_id":"d1","event":{"type":"response.completed","response":{"id":"resp_1"},"unexpected":1}}`)
			_, _, _ = ws.Read(ctx)
		})
		s, err := newLiveClient(t, http.DefaultTransport).ConnectRealtime(t.Context(), wsURL(endpoint))
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		for _, err := range s.Receive(t.Context()) {
			if err == nil || !strings.Contains(err.Error(), "unexpected") {
				t.Fatalf("got %v, want an unknown field error", err)
			}
			return
		}
		t.Fatal("no event")
	})
	t.Run("tools", func(t *testing.T) {
		t.Parallel()
		call := func(id, name string) string {
			return `{"type":"response.event","event_id":"e","delegation_id":"d1","event":{"type":"response.output_item.done","output_index":0,"item":{"id":"fc","type":"function_call","status":"completed","call_id":"` + id + `","name":"` + name + `","arguments":"{}"}}}`
		}
		endpoint := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
			for _, want := range []string{
				`{"type":"session.start","session":{"model":"gpt-live-1.2","instructions":"Backend tools:\n- a: d\n- b: d\nDelegate to the backend when the user asks for anything these tools provide.\nDelegate to the backend before giving an answer that depends on backend work. Do not guess the result while waiting.","audio":{"format":{"type":"audio/pcm","rate":24000}},"delegation":{"type":"responses","responses":{"model":"gpt-6-luna","tools":[{"type":"function","name":"a","description":"d","parameters":{"type":"object"}},{"type":"function","name":"b","description":"d","parameters":{"type":"object"}}]}}}}`,
				// Results follow call order, then resume the backend.
				`{"type":"response.item.create","item":{"type":"function_call_output","call_id":"c1","output":"1"}}`,
				`{"type":"response.item.create","item":{"type":"function_call_output","call_id":"c2","output":"2"}}`,
				`{"type":"response.create"}`,
			} {
				b, err := readLiveCommand(ctx, ws)
				if err != nil {
					t.Error(err)
					return
				}
				if string(b) != want {
					t.Errorf("frame\ngot  %s\nwant %s", b, want)
				}
				if strings.Contains(want, "session.start") {
					realtimetest.Write(t, ctx, ws, `{"type":"session.started","event_id":"e0","session":`+strings.Replace(liveSessionJSON, `"rate":16000`, `"rate":24000`, 1)+`}`)
					for _, m := range []string{
						call("c1", "a"),
						`{"type":"response.event","event_id":"e","delegation_id":"d1","event":{"type":"response.output_text.delta","delta":"x"}}`,
						call("c2", "b"),
						`{"type":"response.event","event_id":"e","delegation_id":"d1","event":{"type":"response.completed","response":{"id":"resp_1","output":[]}}}`,
						`{"type":"response.event","event_id":"e","delegation_id":"d2","event":{"type":"response.failed","response":{"id":"resp_2","error":{"code":"server_error","message":"boom"}}}}`,
					} {
						realtimetest.Write(t, ctx, ws, m)
					}
				}
			}
			realtimetest.Write(t, ctx, ws, `{"type":"session.closed","event_id":"e9","reason":"close_requested","session":`+liveSessionJSON+`,"usage":{"seconds":3}}`)
			_, _, _ = ws.Read(ctx)
		})
		s, err := newLiveClient(t, http.DefaultTransport).ConnectRealtime(t.Context(), wsURL(endpoint), &genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{
			{Name: "a", Description: "d", InputSchemaOverride: []byte(`{"type":"object"}`)},
			{Name: "b", Description: "d", InputSchemaOverride: []byte(`{"type":"object"}`)},
		}})
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		if !s.Info().Capabilities.ToolResults {
			t.Fatal("ToolResults capability not reported")
		}
		next, stop := iter.Pull2(s.Receive(t.Context()))
		t.Cleanup(stop)
		var got []genai.RealtimeEvent
		for len(got) < 5 {
			e, err, ok := next()
			if !ok || err != nil {
				t.Fatalf("receive: %v", err)
			}
			got = append(got, e)
		}
		kinds := make([]genai.RealtimeEventKind, len(got))
		for i := range got {
			kinds[i] = got[i].Kind
		}
		p, r, ce := genai.RealtimeEventProvider, genai.RealtimeEventContentToolCalls, genai.RealtimeEventError
		if want := []genai.RealtimeEventKind{p, p, p, r, ce}; !slices.Equal(kinds, want) {
			t.Fatalf("kinds %v, want %v", kinds, want)
		}
		wantCalls := []genai.ToolCall{{ID: "c1", Name: "a", Arguments: "{}"}, {ID: "c2", Name: "b", Arguments: "{}"}}
		if got[3].ResponseID != "resp_1" || !reflect.DeepEqual(got[3].Content.ToolCalls, wantCalls) {
			t.Errorf("tool calls %+v", got[3])
		}
		if e := got[4].Error; got[4].ResponseID != "resp_2" || e == nil || e.Code != "server_error" || e.Message != "boom" {
			t.Errorf("failed response %+v", got[4])
		}
		for _, results := range [][]genai.ToolCallResult{
			{{ID: "c1", Name: "a", Result: "1"}},
			{{ID: "c1", Name: "b", Result: "1"}, {ID: "c2", Name: "b", Result: "2"}},
		} {
			if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: results}); err == nil {
				t.Errorf("%+v accepted", results)
			}
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: "c2", Name: "b", Result: "2"}, {ID: "c1", Name: "a", Result: "1"}}}); err != nil {
			t.Fatal(err)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: "c1", Name: "a", Result: "1"}}}); err == nil {
			t.Error("answered call accepted twice")
		}
		// The peer closes the session once it read every expected frame.
		for {
			_, err, ok := next()
			if !ok {
				t.Fatal("stream ended without error")
			}
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
		}
	})
	t.Run("open batches bounded", func(t *testing.T) {
		t.Parallel()
		// Batches that never complete count against the pending call limit
		// together, whichever delegation holds them.
		endpoint := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Read(t, ctx, ws)
			realtimetest.Write(t, ctx, ws, `{"type":"session.started","event_id":"e0","session":`+strings.Replace(liveSessionJSON, `"rate":16000`, `"rate":24000`, 1)+`}`)
			for i := range maxTools + 1 {
				realtimetest.Write(t, ctx, ws, fmt.Sprintf(`{"type":"response.event","event_id":"e","delegation_id":"d%d","event":{"type":"response.output_item.done","item":{"type":"function_call","call_id":"c%d","name":"a","arguments":"{}"}}}`, i, i))
			}
			_, _, _ = ws.Read(ctx)
		})
		s, err := newLiveClient(t, http.DefaultTransport).ConnectRealtime(t.Context(), wsURL(endpoint), &genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{
			{Name: "a", Description: "d", InputSchemaOverride: []byte(`{"type":"object"}`)},
		}})
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		n := 0
		for _, err := range s.Receive(t.Context()) {
			if err != nil {
				if !strings.Contains(err.Error(), "correlation limit") {
					t.Fatal(err)
				}
				break
			}
			n++
		}
		if n != maxTools {
			t.Fatalf("accepted %d calls before the limit, want %d", n, maxTools)
		}
	})
}

// readLiveCommand returns the next client message that is not a keepalive,
// which a session sends whenever the caller is idle for a tick.
func readLiveCommand(ctx context.Context, ws *websocket.Conn) ([]byte, error) {
	for {
		_, b, err := ws.Read(ctx)
		if err != nil {
			return nil, err
		}
		var m LiveAudioAppendMessage
		keepalive := json.Unmarshal(b, &m) == nil && m.EventID == LiveKeepaliveEventID
		if !keepalive {
			return b, nil
		}
	}
}

// newLiveClient returns a gpt-live-1.2 client whose requests go through rt.
// The transport wrapper makes the API key optional.
func newLiveClient(t *testing.T, rt http.RoundTripper) *Client {
	c, err := New(t.Context(), genai.ProviderOptionModel("gpt-live-1.2"), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return rt }))
	if err != nil {
		t.Fatal(err)
	}
	return c
}
